//! Logic-based outer approximation (#2610): a MILP master proposes a case for every
//! disjunction, and the model with the rows of those cases only is solved for it.
//!
//! The master has the linear rows, those of a case under its binary, and for a
//! nonlinear function `f` planes below it:
//!
//! ```text
//! p x + c <= f(x),   c <= min over the box of f(x) - p x
//! ```
//!
//! with the slopes of `f` at a point and the proven bound of a small solve for `c`. For a
//! convex `f` that is the tangent, and it holds for any other `f` too, so the master is a
//! relaxation whatever the model is. The box is the one that the rows of the case leave.
//!
//! A proposal that was solved is left out of the master with all that contain its cases: they
//! have more rows, so none is better than its bound. The least of those bounds and the
//! master's is a bound of the model. From a proposal without a solution, cases are dropped
//! as long as it has none, which leaves out more at once.
//!
//! One method for the three of `discopt/gdp/algorithms`: `loa.py` (Turkay and Grossmann
//! 1996), `gloa.py` (Lee and Grossmann 2001) and `ric.py`, which is this one without planes.

use crate::benders::{lowered, near, sign, Run};
use crate::blocks;
use crate::cases::{Choice, Refusal, Search};
use crate::disjunct::{Parts, Writing};
use crate::logic::{implied_bounds, largest, Logic, LogicRow, Lowered, Writer, INF};
use crate::{Model, ModelError, Outcome};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, VarType};
use discopt_core::presolve::obbt::extract_linear_coeffs;

/// Most nodes of the solve behind a plane, whose bound is valid at any time.
const PLANE_NODES: usize = 100;
/// Slopes beyond this are not worth a plane.
const STEEP: f64 = 1e8;
/// A side counts as active at a point within this, relative to its size.
const ACTIVE: f64 = 1e-4;
/// Where a function has no slope, how far to go towards the middle of its box.
const INWARD: [f64; 4] = [0.0, 1e-6, 1e-3, 0.1];

type Row = LogicRow;

impl Model {
    /// Solve the model by logic-based outer approximation over the cases of its
    /// disjunctions ([`add_disjunction`](Self::add_disjunction)): a linear master problem
    /// proposes cases, and each proposal is a global solve with their rows only.
    ///
    /// The answer is a global one for any model. It is worth trying where a disjunction has
    /// many cases and the model is easy once they are chosen;
    /// [`solve_cases`](Self::solve_cases) needs fewer solves where few cases can be right.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, -4.0, 4.0)?;
    /// let no_end = f64::INFINITY;
    /// m.add_either(vec![vec![(3.0, x.into(), no_end)], vec![(-no_end, x.exp(), 0.5)]])?;
    /// m.set_objective(ObjectiveSense::Minimize, (x - 1.0).pow(2.0))?;
    /// assert!((m.solve_logic_oa()?.value(x)? - 0.5f64.ln()).abs() < 1e-3);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_logic_oa(&self) -> Result<Outcome, ModelError> {
        self.by_cases(|search, _| Master::new(search).run())
    }
}

/// `body <= side`, `body` being the terms and `sign` times the function.
struct Side {
    terms: Vec<(usize, f64)>,
    function: Option<(f64, ExprId)>,
    side: f64,
}

struct Master<'a> {
    of: &'a Search<'a>,
    bounds: Vec<(f64, f64)>,
    /// The model with the functions below in its arena.
    model: ModelRepr,
    /// The model's own rows that are not linear.
    curved: Vec<Side>,
    /// The objective, minimised, with a column of its own as the side.
    goal: Side,
    /// The box of each case of each disjunction.
    boxes: Vec<Vec<Vec<(f64, f64)>>>,
    /// Planes and linear rows: always, and per case.
    always: Vec<Row>,
    of_case: Vec<Vec<Vec<Row>>>,
    /// Cases, as disjunction and number, that need not be chosen together.
    left_out: Vec<Vec<(usize, usize)>>,
}

/// The cases of `choice`.
fn listed(choice: &Choice) -> Vec<(usize, usize)> {
    let one = |(e, c): (usize, &Vec<Option<usize>>)| {
        let cases = c.iter().flatten().map(move |&k| (e, k));
        cases.collect::<Vec<_>>()
    };
    choice.iter().enumerate().flat_map(one).collect()
}

/// `body` as linear terms, a constant and what is left.
fn parted(arena: &mut ExprArena, body: ExprId) -> (Vec<(usize, f64)>, f64, Option<ExprId>) {
    let parts = match arena.get(body) {
        ExprNode::SumOver { terms } => terms.clone(),
        _ => vec![body],
    };
    let (mut terms, mut constant, mut rest) = (Vec::new(), 0.0, Vec::new());
    for part in parts {
        match arena
            .is_linear(part)
            .then(|| extract_linear_coeffs(arena, part))
        {
            Some(Some((more, c))) => {
                terms.extend(more);
                constant += c;
            }
            _ => rest.push(part),
        }
    }
    let rest = (!rest.is_empty()).then(|| crate::model::sum_of(arena, rest));
    (merged(terms), constant, rest)
}

fn merged(mut terms: Vec<(usize, f64)>) -> Vec<(usize, f64)> {
    terms.sort_by_key(|t| t.0);
    terms.dedup_by(|b, a| {
        let same = a.0 == b.0;
        if same {
            a.1 += b.1;
        }
        same
    });
    terms
}

/// `row` as one or two sides.
fn sides(row: &Row) -> Vec<Side> {
    let each = [(1.0, row.upper), (-1.0, -row.lower)];
    (each.into_iter())
        .filter(|(_, side)| side.is_finite())
        .map(|(sign, side)| Side {
            terms: row.terms.iter().map(|&(j, a)| (j, sign * a)).collect(),
            function: row.rest.map(|f| (sign, f)),
            side,
        })
        .collect()
}

fn at_most(terms: Vec<(usize, f64)>, upper: f64) -> Row {
    Row {
        terms,
        rest: None,
        lower: f64::NEG_INFINITY,
        upper,
    }
}

impl<'a> Master<'a> {
    fn new(of: &'a Search<'a>) -> Self {
        let deadline = of
            .opts
            .time_limit
            .and_then(|t| Instant::now().checked_add(t));
        let base = of.base;
        let mut model = base.clone();
        let arena = &mut model.arena;
        let mut curved = Vec::new();
        for c in &base.constraints {
            if arena.is_linear(c.body) {
                continue;
            }
            let (terms, constant, rest) = parted(arena, c.body);
            let side = c.rhs - constant;
            curved.extend(sides(&Row {
                terms,
                rest,
                lower: if c.sense == ConstraintSense::Le {
                    f64::NEG_INFINITY
                } else {
                    side
                },
                upper: if c.sense == ConstraintSense::Ge {
                    f64::INFINITY
                } else {
                    side
                },
            }));
        }
        let sign = sign(base);
        let (terms, constant, rest) = parted(arena, base.objective);
        let mut terms: Vec<_> = terms.into_iter().map(|(j, a)| (j, sign * a)).collect();
        terms.push((base.n_vars, -1.0));
        let goal = Side {
            terms,
            function: rest.map(|f| (sign, f)),
            side: -sign * constant,
        };
        // A linear one is a row of the master as it is.
        let always = (goal.function.is_none())
            .then(|| at_most(goal.terms.clone(), goal.side))
            .into_iter()
            .collect();
        let bounds = implied_bounds(base, deadline);
        let (mut boxes, mut of_case) = (Vec::new(), Vec::new());
        for (e, either) in of.eithers.iter().enumerate() {
            let own = |k: usize| {
                let mut choice = of.nothing();
                // Which group it is in does not matter for the rows.
                choice[e][0] = Some(k);
                implied_bounds(&of.part(&choice), deadline)
            };
            boxes.push((0..either.alternatives.len()).map(own).collect());
            let linear = |rows: &Vec<Row>| {
                let rows = rows.iter().filter(|r| r.rest.is_none());
                rows.cloned().collect::<Vec<_>>()
            };
            of_case.push(either.alternatives.iter().map(linear).collect());
        }
        Master {
            of,
            bounds,
            curved,
            goal,
            model,
            boxes,
            always,
            of_case,
            left_out: Vec::new(),
        }
    }

    fn run(mut self) -> Result<Solution, Refusal> {
        let search = self.of;
        let mut run = Run::new(search.opts);
        let done =
            |run: &Run, status, bound, best| Ok(run.finish(search.base, status, bound, best));
        // Without the disjunctions.
        let first = search.ask(&search.nothing(), &mut run)?;
        if first.status == SolveStatus::Infeasible {
            return done(&run, first.status, f64::INFINITY, None);
        }
        let (floor, mut bound) = (first.bound, first.bound);
        let mut best: Option<(f64, Vec<f64>)> = None;
        if let Some((v, x)) = first.point {
            if search.worst(&search.nothing(), &x).is_none() {
                // A direction without an end may leave the cases that this point is in.
                if search.open_groups(&search.nothing()).is_empty() {
                    return done(&run, first.status, bound, Some((v, x)));
                }
                best = Some((v, x.clone()));
            }
            self.add_planes(None, &x, &mut run);
        }
        // Cases that propagation refutes.
        for (e, either) in search.eithers.iter().enumerate() {
            for (g, group) in either.groups.iter().enumerate() {
                for &k in &group.members {
                    let mut choice = search.nothing();
                    choice[e][g] = Some(k);
                    if search.refuted(&choice, &run) {
                        self.left_out.push(vec![(e, k)]);
                    }
                }
            }
        }
        // The least bound of what is left out.
        let mut rest = f64::INFINITY;
        let status = loop {
            let value = best.as_ref().map_or(f64::INFINITY, |b| b.0);
            if bound >= value || near(value, bound, search.opts) {
                break SolveStatus::Unresolved; // `finish` says if it is optimal
            }
            if let Some(why) = run.over() {
                break why;
            }
            let (found, choice) = self.propose(floor, &mut run)?;
            bound = bound.max(found.min(rest));
            let Some((choice, z)) = choice else {
                if found == f64::INFINITY {
                    let none = best.is_none() && rest == f64::INFINITY;
                    break match none {
                        true => SolveStatus::Infeasible,
                        false => SolveStatus::Unresolved,
                    };
                }
                break run.over().unwrap_or(SolveStatus::Unresolved);
            };
            if bound >= value || near(value, bound, search.opts) {
                continue;
            }
            let answer = search.ask(&choice, &mut run)?;
            match answer.status {
                SolveStatus::Unbounded => {
                    return done(&run, answer.status, answer.bound, answer.point);
                }
                SolveStatus::Infeasible => {
                    let small = self.shrunk(choice.clone(), &mut run)?;
                    self.left_out.push(listed(&small));
                }
                _ => {
                    self.left_out.push(listed(&choice));
                    rest = rest.min(answer.bound);
                }
            }
            let at = answer.point.as_ref().map_or(&z, |p| &p.1).clone();
            self.add_planes(Some(&choice), &at, &mut run);
            if let Some((v, x)) = answer.point {
                if best.as_ref().is_none_or(|b| v < b.0) {
                    best = Some((v, x));
                }
            }
        };
        done(&run, status, bound, best)
    }

    /// `choice`, which has no solution, without the cases that are not to blame.
    fn shrunk(&self, mut choice: Choice, run: &mut Run) -> Result<Choice, Refusal> {
        for e in 0..choice.len() {
            for g in (0..choice[e].len()).rev() {
                let Some(k) = choice[e][g] else { continue };
                choice[e][g] = None;
                if run.over().is_some()
                    || !(self.of.refuted(&choice, run)
                        || self.of.ask(&choice, run)?.status == SolveStatus::Infeasible)
                {
                    choice[e][g] = Some(k);
                }
            }
        }
        Ok(choice)
    }

    /// Solve the master: its bound, infinite if it has no solution, and its cases with the
    /// point it has them at.
    #[allow(clippy::type_complexity)]
    fn propose(
        &self,
        floor: f64,
        run: &mut Run,
    ) -> Result<(f64, Option<(Choice, Vec<f64>)>), Refusal> {
        let (mut model, switches) = self.written(floor);
        let mut s = run.solve(&model).map_err(Refusal::Model)?;
        let bound = match s.status {
            SolveStatus::Infeasible => return Ok((f64::INFINITY, None)),
            _ => (s.bound).map_or(f64::NEG_INFINITY, |b| lowered(b, b.abs())),
        };
        if s.x.is_none() && run.over().is_none() {
            // It may have no end: any proposal then.
            model.objective = model.arena.add(ExprNode::Constant(0.0));
            s = run.solve(&model).map_err(Refusal::Model)?;
            if s.status == SolveStatus::Infeasible {
                return Ok((f64::INFINITY, None));
            }
        }
        let Some(z) = s.x else {
            return Ok((bound, None));
        };
        let mut choice = self.of.nothing();
        // A group comes after the one it is under.
        while let Some((e, g)) = self.of.open_groups(&choice).first().copied() {
            let on = |&&k: &&usize| switches[e][k].is_some_and(|j| z[j].round() == 1.0);
            match self.of.eithers[e].groups[g].members.iter().find(on) {
                Some(&k) => choice[e][g] = Some(k),
                None => return Ok((bound, None)),
            }
        }
        Ok((bound, Some((choice, z[..self.of.base.n_vars].to_vec()))))
    }

    /// The master, and the columns of the cases of each disjunction.
    fn written(&self, floor: f64) -> (ModelRepr, Vec<Vec<Option<usize>>>) {
        let mut base = self.of.base.clone();
        let arena = &base.arena;
        base.constraints.retain(|c| arena.is_linear(c.body));
        for (v, b) in base.variables.iter_mut().zip(&self.bounds) {
            (v.lb[0], v.ub[0]) = *b;
        }
        let mut w = Writer::new(base);
        let t = w.column("objective", VarType::Continuous, floor, f64::INFINITY);
        let mut write = |row: &Row| w.row(&row.terms, row.lower, row.upper, "always");
        self.always.iter().for_each(&mut write);
        w.model.objective = w.sum(&[(t, 1.0)], 0.0);
        w.model.objective_sense = discopt_core::expr::ObjectiveSense::Minimize;
        // A row without a bound where it is off is left out: this is a relaxation.
        let mut bounds = self.bounds.clone();
        bounds.push((floor, f64::INFINITY));
        let bounded = |row: &&Row| sides(row).iter().all(|s| largest(&s.terms, &bounds) < INF);
        let mut logic: Vec<Logic> = (self.of.eithers.iter().zip(&self.of_case))
            .map(|(either, cases)| Logic::Either {
                name: "cases".into(),
                alternatives: (cases.iter())
                    .map(|rows| rows.iter().filter(bounded).cloned().collect())
                    .collect(),
                groups: either.groups.clone(),
                // The rows of a case fix them.
                names: vec![None; either.alternatives.len()],
                parts: Parts::Most(usize::MAX),
                how: match either.how {
                    Writing::Hull | Writing::WholeHull | Writing::Split => Writing::Hull,
                    _ => Writing::BigM,
                },
            })
            .collect();
        let count = logic.len();
        logic.extend(
            self.of
                .others
                .iter()
                .filter(|o| !matches!(o, Logic::Indicator { row, .. } if row.rest.is_some()))
                .cloned(),
        );
        let whole = Lowered::new(w.model.clone(), logic.clone(), None);
        let lowered = whole.unwrap_or_else(|_| {
            logic.truncate(count);
            Lowered::new(w.model, logic, None).expect("every row has bounds")
        });
        let mut switches = lowered.switches.clone();
        switches.truncate(count);
        let mut w = Writer::new(lowered.model().clone());
        for cases in &self.left_out {
            let on = |&(e, k): &(usize, usize)| switches[e][k].map(|j| (j, 1.0));
            let terms: Vec<_> = cases.iter().filter_map(on).collect();
            let most = cases.len() as f64 - 1.0;
            w.row(&terms, f64::NEG_INFINITY, most, "left out");
        }
        (w.model, switches)
    }

    /// Planes at `x` for the functions of the model's rows, the objective and the rows of
    /// the chosen cases, or of all cases, that `x` breaks or just keeps.
    fn add_planes(&mut self, choice: Option<&Choice>, x: &[f64], run: &mut Run) {
        let mut new = Vec::new();
        new.extend(self.plane(&self.goal, x, &self.bounds, true, run));
        for side in &self.curved {
            new.extend(self.plane(side, x, &self.bounds, false, run));
        }
        self.always.extend(new);
        let eithers = &self.of.eithers;
        let cases: Vec<(usize, usize)> = match choice {
            Some(choice) => listed(choice),
            None => (eithers.iter().enumerate())
                .flat_map(|(e, c)| (0..c.alternatives.len()).map(move |k| (e, k)))
                .collect(),
        };
        for (e, k) in cases {
            for side in eithers[e].alternatives[k].iter().flat_map(sides) {
                let row = self.plane(&side, x, &self.boxes[e][k], false, run);
                self.of_case[e][k].extend(row);
            }
        }
    }

    /// The function of `side` as a plane below it that is close at `x`. `None` where the
    /// side is linear or far from `x`, unless `always`, or where no plane was found.
    fn plane(
        &self,
        side: &Side,
        x: &[f64],
        bounds: &[(f64, f64)],
        always: bool,
        run: &mut Run,
    ) -> Option<Row> {
        let (sign, f) = side.function?;
        if run.over().is_some() {
            return None;
        }
        let there = sign * self.model.arena.evaluate(f, x);
        let linear = || side.terms.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
        if !always && there + linear() < side.side - ACTIVE * side.side.abs().max(1.0) {
            return None;
        }
        let own: Vec<usize> = blocks::columns(&self.model.arena, f)?.into_iter().collect();
        let slopes = INWARD
            .iter()
            .find_map(|&s| self.slopes(f, sign, &own, x, bounds, s))?;
        let mut w = blocks::Writer::new(&self.model, own.iter().copied());
        for (&j, p) in own.iter().zip(&slopes) {
            let here = w.at[&j];
            let v = &mut w.out.variables[here];
            v.var_type = VarType::Continuous;
            (v.lb[0], v.ub[0]) = bounds[j];
            let t = w.times(-p, here);
            w.aim(t);
        }
        let t = w.term((sign, f));
        w.aim(t);
        let opts = SolveOptions {
            time_limit: (run.deadline).map(|d| d.saturating_duration_since(Instant::now())),
            max_nodes: PLANE_NODES,
            rel_gap: 1e-6,
            start: None,
            log: None,
            ..self.of.opts.clone()
        };
        let s = crate::solve(&w.finish(), &opts).ok()?;
        run.nodes += s.nodes;
        let c = s.bound?;
        let size = |(&j, p): (&usize, &f64)| (p * x[j]).abs();
        let c = lowered(c, c.abs() + own.iter().zip(&slopes).map(size).sum::<f64>());
        let more = own.into_iter().zip(slopes);
        let terms = merged(side.terms.iter().copied().chain(more).collect());
        let row = at_most(terms, side.side - c);
        (row.upper.abs() < INF).then_some(row)
    }

    /// The slopes of `sign * f` near `x`, moved into the box and `inward` of it.
    fn slopes(
        &self,
        f: ExprId,
        sign: f64,
        own: &[usize],
        x: &[f64],
        bounds: &[(f64, f64)],
        inward: f64,
    ) -> Option<Vec<f64>> {
        let mut at = x.to_vec();
        for &j in own {
            let (l, u) = bounds[j];
            at[j] = at[j].max(l).min(u);
            if (u - l).is_finite() {
                at[j] += inward * (0.5 * (l + u) - at[j]);
            }
        }
        own.iter()
            .map(|&j| {
                let (here, h) = (at[j], 1e-6 * at[j].abs().max(1.0));
                let (a, b) = ((here - h).max(bounds[j].0), (here + h).min(bounds[j].1));
                if a >= b {
                    return Some(0.0); // fixed
                }
                let mut value = |v: f64| {
                    at[j] = v;
                    self.model.arena.evaluate(f, &at)
                };
                let slope = sign * (value(b) - value(a)) / (b - a);
                at[j] = here;
                (slope.abs() < STEEP).then_some(slope)
            })
            .collect()
    }
}
