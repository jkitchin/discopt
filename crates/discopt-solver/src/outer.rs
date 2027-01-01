//! Outer approximation over several trees (#2610): the models it takes and what it asks of
//! its options. The rounds are in [`discopt_core::bnb::outer_approx`].

use crate::cases::Way;
use crate::kept::Places;
use crate::{convex_only, linear, unstarted, Model, ModelError, Outcome, Point, Rows, Var};
use discopt_core::bnb::outer_approx::{OaHook, OaOptions, OaReply};
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions};
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::ModelRepr;

/// What a round of [`Model::solve_outer_approximation_with`] shows, in the model's own
/// objective.
pub struct OaEvent<'a> {
    /// Rounds so far, this one among them.
    pub round: usize,
    /// The bound of the model.
    pub bound: Option<f64>,
    /// The bound of this round's MILP. With [`OaOptions::exclude`] or
    /// [`OaOptions::reduction`] it holds only for the points these ask for, and it is
    /// infinite where there is none.
    pub master_bound: f64,
    /// The best point and its value.
    pub best: Option<(Point<'a>, f64)>,
    /// The points of the MILP, its last one first: they keep the cuts so far.
    pub points: Vec<Point<'a>>,
}

/// What the caller adds to a round.
///
/// Rows and a bound are taken at their word, and the answer of the solve is only as good as
/// they are. The solve is refused if a point it finds contradicts them.
#[derive(Clone, Debug, Default)]
pub struct OaAnswer {
    /// End the solve, as an interrupt does.
    pub stop: bool,
    /// Points to try, by the variables that are known. Each is checked, and the NLP is
    /// solved with its integers.
    pub points: Vec<Vec<(Var, f64)>>,
    /// Linear constraints that every point of the model keeps.
    pub rows: Rows,
    /// No point of the model is better than this, in the sense of its objective. It has to be
    /// proved: the value of a point or of a MILP that was not solved to its end is not one.
    pub bound: Option<f64>,
}

impl OaAnswer {
    /// By column.
    fn read(self, model: &Model, places: &Places) -> Result<OaReply, ModelError> {
        let mut out = OaReply {
            stop: self.stop,
            bound: self.bound,
            ..OaReply::default()
        };
        for point in self.points {
            let mut x = vec![f64::NAN; places.columns.len()];
            for (v, value) in point {
                model.var(v)?;
                x[places.column[v.slot]] = value;
            }
            out.points.push(x);
        }
        for (lower, body, upper) in self.rows {
            let body = model.checked_body(lower, &body, upper)?;
            if let Some(what) = model.no_row(&body) {
                return Err(ModelError::BadOption {
                    name: "rows".into(),
                    value: what.into(),
                    why: "a round takes linear constraints".into(),
                });
            }
            for (sign, side) in [(-1.0, lower), (1.0, upper)] {
                if side.is_finite() {
                    let terms = body.terms.iter();
                    let terms = terms.map(|&(slot, a)| (places.column[slot], sign * a));
                    let rhs = sign * (side - body.constant);
                    out.rows.push((terms.collect(), rhs));
                }
            }
        }
        Ok(out)
    }
}

impl Model {
    /// Solve a convex model by outer approximation over several trees: a MILP over linear
    /// cuts and the NLP with the integers of its solution fixed, in turn. [`OaOptions`] has
    /// the variants. The answer means what that of [`solve`](Self::solve) means.
    ///
    /// `solve` refines a single tree instead; try that first. Here every tree is searched to
    /// the end before the next cuts, unless an option says else. A linear model is one MILP. A
    /// model not proven convex, as it stands or as the crate can rewrite it, is refused ([`RefusalKind::NotConvex`]).
    ///
    /// ```
    /// use discopt_solver::{Model, OaOptions, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
    /// let n = m.add_var(VarType::Integer, 0.0, 5.0)?;
    /// m.add_constraint(f64::NEG_INFINITY, x.pow(2.0) + n.pow(2.0), 10.0)?;
    /// m.set_objective(ObjectiveSense::Maximize, x + 2.0 * n)?;
    /// let s = m.solve_outer_approximation(&OaOptions::default())?;
    /// assert_eq!(s.value(n)?, 3.0); // with x = 1
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_outer_approximation(&self, how: &OaOptions) -> Result<Outcome, ModelError> {
        check(how)?;
        self.solve_by(|model, opts| solve(model, opts, how, None))
    }

    /// [`solve_outer_approximation`](Self::solve_outer_approximation), with `hook` called
    /// after the MILP of every round. An error of the hook ends the solve with it. A linear
    /// model has no rounds. Where conditions have no finite bounds, the rounds are those of
    /// one case after the other, and the bounds and the best point shown are of that case.
    pub fn solve_outer_approximation_with(
        &self,
        how: &OaOptions,
        hook: &mut dyn FnMut(&OaEvent) -> Result<OaAnswer, ModelError>,
    ) -> Result<Outcome, ModelError> {
        check(how)?;
        let (mut failed, mut stopped) = (None, false);
        let found = self.solve_placed(Way::Bound, |model, opts, places| {
            let (id, column) = (self.id, &places.column[..]);
            solve(
                model,
                opts,
                how,
                Some(&mut |round| {
                    if stopped {
                        return OaReply {
                            stop: true,
                            ..OaReply::default()
                        };
                    }
                    let event = OaEvent {
                        round: round.round,
                        bound: round.bound,
                        master_bound: round.master_bound,
                        best: round.best.map(|(x, v)| (Point::new(id, x, column), v)),
                        points: round
                            .points
                            .iter()
                            .map(|x| Point::new(id, x, column))
                            .collect(),
                    };
                    let answer = hook(&event).and_then(|a| a.read(self, places));
                    let reply = answer.unwrap_or_else(|why| {
                        failed = Some(why);
                        OaReply {
                            stop: true,
                            ..OaReply::default()
                        }
                    });
                    stopped = reply.stop;
                    reply
                }),
            )
        });
        match failed {
            Some(why) => Err(why),
            None => found,
        }
    }
}

fn check(how: &OaOptions) -> Result<(), ModelError> {
    let bad = |name: &str, value: String, why: &str| ModelError::BadOption {
        name: name.into(),
        value,
        why: why.into(),
    };
    if !(how.level > 0.0 && how.level < 1.0) {
        let why = "it lies between 0 and 1";
        return Err(bad("level", how.level.to_string(), why));
    }
    if !(how.master_gap >= 0.0 && how.master_gap.is_finite()) {
        let why = "it is a number not below 0";
        return Err(bad("master_gap", how.master_gap.to_string(), why));
    }
    if how.points == 0 {
        return Err(bad("points", "0".into(), "at least one point is used"));
    }
    if !(how.reduction >= 0.0 && how.reduction < 1.0) {
        let why = "it is a share from 0 to below 1";
        return Err(bad("reduction", how.reduction.to_string(), why));
    }
    if !(how.cut_share > 0.0 && how.cut_share <= 1.0) {
        let why = "it is a share above 0 and at most 1";
        return Err(bad("cut_share", how.cut_share.to_string(), why));
    }
    Ok(())
}

fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    how: &OaOptions,
    hook: Option<&mut OaHook>,
) -> Result<Solution, BuildRefusal> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    if linear::is_linear(model) {
        return crate::solve(model, opts);
    }
    if let Some(found) = convex_only(model, opts, None, Some((how, hook)))? {
        return Ok(found);
    }
    let _watching = clock::watch(opts.interrupt.clone());
    if clock::over(deadline) {
        return Ok(unstarted(model, opts)); // before the proof was done
    }
    Err(BuildRefusal {
        kind: RefusalKind::NotConvex,
        detail: "outer approximation takes models proven convex only".into(),
    })
}
