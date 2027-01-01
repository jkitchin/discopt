//! An oximo model as plain numbers, and the solver's model made from and kept equal to them.

use crate::expression::{expression, Body, Reader, Step, INFINITE};
use crate::{backend, rejection};
use discopt_solver::{Constr, Expr, Model as Native, ModelError, Var, VarType};
use oximo_core::{AlgebraicConstraint, Domain, ModelCore, ObjectiveSense, SocHead, SosType};
use oximo_expr::ExprId;
use oximo_solver::prepare::LoweringContext;
use oximo_solver::SolverError;

/// What a variable is held to besides its bounds and its type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Gap {
    None,
    /// 0 or a value in this interval.
    Semi(f64, f64),
    /// The bounds are crossed, so no value is left.
    Empty,
}

#[derive(Clone, Debug)]
pub(crate) struct Column {
    pub(crate) name: String,
    pub(crate) start: Option<f64>,
    /// As the oximo model has them.
    pub(crate) domain: Domain,
    pub(crate) ends: (f64, f64),
    /// What the three above come to.
    pub(crate) kind: VarType,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
    pub(crate) gap: Gap,
}

impl Column {
    /// The variable with the ends `ends`.
    pub(crate) fn with_ends(&self, ends: (f64, f64)) -> Self {
        let (kind, lower, upper, gap) =
            column(self.domain, ends.0, ends.1).expect("a wider interval than a good one");
        Column {
            ends,
            kind,
            lower,
            upper,
            gap,
            ..self.clone()
        }
    }
}

/// `lower <= body <= upper`
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) name: String,
    pub(crate) body: Body,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

impl Row {
    fn is_crossed(&self) -> bool {
        self.lower > self.upper
    }

    fn is_free(&self) -> bool {
        self.lower == f64::NEG_INFINITY && self.upper == f64::INFINITY
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cone {
    pub(crate) name: String,
    pub(crate) terms: Vec<Body>,
    pub(crate) head: SocHead<Body>,
}

/// Neighbours in `members` of which at most `most` are not 0.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Ordered {
    pub(crate) name: String,
    pub(crate) most: usize,
    pub(crate) members: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Indicator {
    pub(crate) switch: usize,
    pub(crate) when: bool,
    pub(crate) row: Row,
}

/// A model with every parameter replaced by its number. A constraint that is not active is
/// `None`, so that the places are the identifiers of the oximo model.
#[derive(Clone, Debug)]
pub(crate) struct Problem {
    pub(crate) columns: Vec<Column>,
    pub(crate) rows: Vec<Option<Row>>,
    pub(crate) cones: Vec<Option<Cone>>,
    pub(crate) sets: Vec<Option<Ordered>>,
    pub(crate) indicators: Vec<Option<Indicator>>,
    pub(crate) objective: Body,
    pub(crate) maximize: bool,
}

impl Problem {
    /// Check `model` against the profile and read it.
    pub(crate) fn of(model: &ModelCore) -> Result<Self, SolverError> {
        crate::Discopt::static_profile()
            .check_model(model)
            .into_result()?;
        let context = LoweringContext::new(model)?;
        Self::read(&context).map_err(rejection)
    }

    /// Read a model the profile has been checked for, or say why the solver cannot have it.
    pub(crate) fn read(context: &LoweringContext) -> Result<Self, String> {
        let columns = context
            .variables()
            .iter()
            .map(|v| {
                column(v.domain, v.lb, v.ub)
                    .map(|(kind, lower, upper, gap)| Column {
                        name: v.name.to_string(),
                        start: v.initial.filter(|x| x.is_finite()),
                        domain: v.domain,
                        ends: (v.lb, v.ub),
                        kind,
                        lower,
                        upper,
                        gap,
                    })
                    .map_err(|why| format!("variable {}: {why}", v.name))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut reader = Reader::new(context.arena(), columns.len());
        let constraints = context.constraints();
        let mut row = |name: &str, body: ExprId, lower: f64, upper: f64| {
            let made = check_ends(lower, upper).and_then(|()| {
                let body = reader.read(body)?;
                Ok(Row {
                    name: name.into(),
                    body,
                    lower,
                    upper,
                })
            });
            made.map_err(|why| format!("constraint {name}: {why}"))
        };
        let active = |c: &AlgebraicConstraint| c.active;
        let rows = (constraints.algebraic().iter())
            .map(|c| {
                active(c)
                    .then(|| row(&c.name, c.lhs, c.lower, c.upper))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        let indicators = (constraints.indicators().iter())
            .map(|c| {
                let implied = c.active.then(|| row(&c.name, c.lhs, c.lower, c.upper));
                let with = |row| Indicator {
                    switch: c.trigger.index(),
                    when: c.active_value,
                    row,
                };
                Ok(implied.transpose()?.map(with))
            })
            .collect::<Result<_, String>>()?;
        let cones = (constraints.second_order_cones().iter())
            .map(|c| {
                let mut read = || {
                    Ok(Cone {
                        name: c.name.to_string(),
                        terms: (c.terms().iter())
                            .map(|&t| reader.read(t))
                            .collect::<Result<_, _>>()?,
                        head: c.head().try_map(|h| reader.read(h))?,
                    })
                };
                let made: Option<Result<Cone, String>> = c.active.then(&mut read);
                made.transpose()
                    .map_err(|why| format!("cone {}: {why}", c.name))
            })
            .collect::<Result<_, _>>()?;
        let sets = (constraints.special_ordered_sets().iter())
            .map(|s| {
                if !s.active {
                    return Ok(None);
                }
                if s.members.iter().any(|m| !m.weight.is_finite()) {
                    return Err(format!("ordered set {}: a weight is not finite", s.name));
                }
                // The weights are the order.
                let mut members = s.members.clone();
                members.sort_by(|a, b| a.weight.total_cmp(&b.weight));
                Ok(Some(Ordered {
                    name: s.name.to_string(),
                    most: match s.sos_type {
                        SosType::Sos1 => 1,
                        SosType::Sos2 => 2,
                    },
                    members: members.iter().map(|m| m.variable.index()).collect(),
                }))
            })
            .collect::<Result<_, _>>()?;
        let objective = match context.objective() {
            None => vec![Step::Number(0.0)],
            Some(o) => (reader.read(o.expr)).map_err(|why| format!("objective: {why}"))?,
        };
        Ok(Problem {
            columns,
            rows,
            cones,
            sets,
            indicators,
            objective,
            maximize: context.sense() == ObjectiveSense::Maximize,
        })
    }

    /// Why the solver would refuse the model for a function that the bounds do not keep in the
    /// part of its domain it has a method for ([`Native::refusal`]).
    pub(crate) fn refusal(&self) -> Option<String> {
        let of_row = |r: &Row| r.body.iter().any(is_partial);
        let of_cone = |c: &Cone| {
            let heads = match &c.head {
                SocHead::Standard(t) => vec![t],
                SocHead::Rotated(u, v) => vec![u, v],
            };
            c.terms.iter().chain(heads).flatten().any(is_partial)
        };
        let partial = self.objective.iter().any(is_partial)
            || self.rows.iter().flatten().any(of_row)
            || self.cones.iter().flatten().any(of_cone)
            || self.indicators.iter().flatten().any(|i| of_row(&i.row));
        if !partial {
            return None;
        }
        // A model that cannot be built or written as rows is for the solve to judge.
        let made = Resident::new(self).ok()?;
        made.native.refusal().ok()?.map(|why| why.to_string())
    }

    /// Whether the variables of `old`, an earlier state of this model, still have the initial
    /// values they had.
    pub(crate) fn begins_as(&self, old: &Problem) -> bool {
        let same = |(a, b): (&Column, &Column)| a.start == b.start;

        self.columns.iter().zip(&old.columns).all(same)
    }

    /// By variable, its value at the point `last` or else its initial value.
    fn starts(&self, last: Option<&[f64]>) -> Vec<Option<f64>> {
        let last = |k: usize| last.and_then(|x| x.get(k).copied());
        let of = |(k, c): (usize, &Column)| last(k).or(c.start);

        self.columns.iter().enumerate().map(of).collect()
    }

    /// Whether the model leaves a choice that is not one of real numbers.
    pub(crate) fn has_choices(&self) -> bool {
        let discrete = |c: &Column| c.kind != VarType::Continuous || matches!(c.gap, Gap::Semi(..));
        self.columns.iter().any(discrete)
            || self.sets.iter().any(Option::is_some)
            || self.indicators.iter().any(Option::is_some)
    }
}

/// Whether the solver has no method for a function on all of its domain.
fn is_partial(step: &Step) -> bool {
    matches!(step, Step::Angle | Step::PowerOf)
}

/// The type, the bounds and the gap of a variable of `domain` with the bounds `lower` and
/// `upper`.
fn column(domain: Domain, lower: f64, upper: f64) -> Result<(VarType, f64, f64, Gap), String> {
    check_ends(lower, upper)?;
    let kind = match domain {
        Domain::Real | Domain::SemiContinuous { .. } => VarType::Continuous,
        Domain::Integer | Domain::SemiInteger { .. } => VarType::Integer,
        Domain::Binary => VarType::Binary,
    };
    let (lower, upper) = match domain {
        Domain::Binary => (lower.max(0.0), upper.min(1.0)),
        _ => (lower, upper),
    };
    let Some(threshold) = domain.semi_threshold() else {
        return Ok(match lower > upper {
            // Any box will do.
            true => (kind, upper, lower, Gap::Empty),
            false => (kind, lower, upper, Gap::None),
        });
    };
    if !(0.0..INFINITE).contains(&threshold) {
        return Err(format!(
            "a semi-variable with the threshold {threshold}, which is not a number from 0 up"
        ));
    }
    if lower == upper && lower >= threshold {
        // Fixed, which 0 is no exception to.
        return Ok((kind, lower, upper, Gap::None));
    }
    // 0 is a value whatever the bounds are.
    let least = lower.max(threshold);
    Ok(if least > upper {
        (kind, 0.0, 0.0, Gap::None)
    } else if least == 0.0 {
        (kind, 0.0, upper, Gap::None)
    } else {
        (kind, 0.0, upper, Gap::Semi(least, upper))
    })
}

fn check_ends(lower: f64, upper: f64) -> Result<(), String> {
    let large = |v: f64| v.is_finite() && v.abs() >= INFINITE;
    if lower.is_nan() || upper.is_nan() || lower == f64::INFINITY || upper == f64::NEG_INFINITY {
        Err(format!("the ends {lower} and {upper} make no interval"))
    } else if large(lower) || large(upper) {
        Err(format!(
            "the ends {lower} and {upper}; write an end of 1e20 or more in size as infinity"
        ))
    } else {
        Ok(())
    }
}

/// The solver's model of a [`Problem`], with what each part of it became.
pub(crate) struct Resident {
    pub(crate) native: Native,
    pub(crate) vars: Vec<Var>,
    gaps: Vec<Option<Constr>>,
    pub(crate) rows: Vec<Option<Constr>>,
    pub(crate) cones: Vec<Option<Constr>>,
    pub(crate) sets: Vec<Option<Constr>>,
    pub(crate) indicators: Vec<Option<Constr>>,
    /// Constraints deleted so far; each leaves a place in the solver's model.
    deleted: usize,
}

/// Rebuild once a model has this many more deleted constraints than live ones.
const MOST_DELETED: usize = 1000;

impl Resident {
    pub(crate) fn new(problem: &Problem) -> Result<Self, SolverError> {
        let mut out = Resident {
            native: Native::new(),
            vars: Vec::new(),
            gaps: Vec::new(),
            rows: Vec::new(),
            cones: Vec::new(),
            sets: Vec::new(),
            indicators: Vec::new(),
            deleted: 0,
        };
        out.update(None, problem).map_err(backend)?;
        out.begin_at(problem, None).map_err(backend)?;
        for (&v, c) in out.vars.iter().zip(&problem.columns) {
            out.native.set_var_name(v, &c.name).map_err(backend)?;
        }
        for (made, row) in out.rows.iter().zip(&problem.rows) {
            if let (Some(made), Some(row)) = (made, row) {
                let named = out.native.set_constraint_name(*made, &row.name);
                named.map_err(backend)?;
            }
        }
        Ok(out)
    }

    /// Whether an update is worth less than a new model, or cannot be made.
    pub(crate) fn is_spent(&self, old: &Problem, new: &Problem) -> bool {
        let live = self.rows.len() + self.cones.len() + self.sets.len() + self.indicators.len();
        self.deleted > live + MOST_DELETED
            || new.columns.len() < old.columns.len()
            || new.rows.len() < old.rows.len()
            || new.cones.len() < old.cones.len()
            || new.sets.len() < old.sets.len()
            || new.indicators.len() < old.indicators.len()
    }

    /// Change the solver's model from `old`, which it is, to `new`, which has no fewer parts
    /// of any kind. After an error it is neither.
    pub(crate) fn update(
        &mut self,
        old: Option<&Problem>,
        new: &Problem,
    ) -> Result<(), ModelError> {
        for (k, c) in new.columns.iter().enumerate() {
            let was = old.and_then(|p| p.columns.get(k));
            match was {
                None => {
                    self.vars
                        .push(self.native.add_var(c.kind, c.lower, c.upper)?);
                    self.gaps.push(None);
                }
                Some(was) => {
                    if (was.lower, was.upper) != (c.lower, c.upper) {
                        self.native.set_bounds(self.vars[k], c.lower, c.upper)?;
                    }
                    if was.kind != c.kind {
                        self.native.set_type(self.vars[k], c.kind)?;
                    }
                }
            }
            if was.map_or(Gap::None, |was| was.gap) != c.gap {
                self.delete(|s| &mut s.gaps[k])?;
                let x = self.vars[k];
                self.gaps[k] = match c.gap {
                    Gap::None => None,
                    Gap::Semi(l, u) => Some(self.native.add_semicontinuous(x, l, u)?),
                    Gap::Empty => Some(self.nothing()?),
                };
            }
        }
        for (k, row) in new.rows.iter().enumerate() {
            let was = old.and_then(|p| p.rows.get(k));
            if was.is_none() {
                self.rows.push(None);
            }
            let was = was.and_then(Option::as_ref);
            if was == row.as_ref() {
                continue;
            }
            if let (Some(made), Some(was), Some(row)) = (self.rows[k], was, row) {
                let plain = |r: &Row| !r.is_crossed() && !r.is_free();
                if was.body == row.body && plain(was) && plain(row) {
                    self.native.set_sides(made, row.lower, row.upper)?;
                    continue;
                }
            }
            self.delete(|s| &mut s.rows[k])?;
            self.rows[k] = match row {
                Some(row) if row.is_crossed() => Some(self.nothing()?),
                Some(row) if !row.is_free() => {
                    let body = self.expression(&row.body);
                    Some(self.native.add_constraint(row.lower, body, row.upper)?)
                }
                _ => None,
            };
        }
        for (k, cone) in new.cones.iter().enumerate() {
            let was = old.and_then(|p| p.cones.get(k));
            if was.is_none() {
                self.cones.push(None);
            }
            if was.and_then(Option::as_ref) != cone.as_ref() {
                self.delete(|s| &mut s.cones[k])?;
                self.cones[k] = cone.as_ref().map(|c| self.cone(c)).transpose()?;
            }
        }
        for (k, set) in new.sets.iter().enumerate() {
            let was = old.and_then(|p| p.sets.get(k));
            if was.is_none() {
                self.sets.push(None);
            }
            if was.and_then(Option::as_ref) != set.as_ref() {
                self.delete(|s| &mut s.sets[k])?;
                self.sets[k] = set.as_ref().map(|s| self.ordered(s)).transpose()?;
            }
        }
        for (k, indicator) in new.indicators.iter().enumerate() {
            let was = old.and_then(|p| p.indicators.get(k));
            if was.is_none() {
                self.indicators.push(None);
            }
            if was.and_then(Option::as_ref) != indicator.as_ref() {
                self.delete(|s| &mut s.indicators[k])?;
                self.indicators[k] = match indicator {
                    Some(i) if !i.row.is_free() => Some(self.indicator(i)?),
                    _ => None,
                };
            }
        }
        let same = old.is_some_and(|p| p.objective == new.objective && p.maximize == new.maximize);
        if !same {
            let sense = match new.maximize {
                true => discopt_solver::ObjectiveSense::Maximize,
                false => discopt_solver::ObjectiveSense::Minimize,
            };
            let body = self.expression(&new.objective);
            self.native.set_objective(sense, body)?;
        }
        Ok(())
    }

    /// Let the next solve begin at the point `last`, and at the initial values of `problem` for
    /// the variables that it does not have.
    pub(crate) fn begin_at(
        &mut self,
        problem: &Problem,
        last: Option<&[f64]>,
    ) -> Result<(), ModelError> {
        let starts: Vec<(Var, f64)> = (self.vars.iter().zip(problem.starts(last)))
            .filter_map(|(&v, x)| Some((v, x?)))
            .collect();
        self.native.set_start(&starts)
    }

    fn delete(
        &mut self,
        place: impl Fn(&mut Self) -> &mut Option<Constr>,
    ) -> Result<(), ModelError> {
        if let Some(c) = place(self).take() {
            self.native.delete_constraint(c)?;
            self.deleted += 1;
        }
        Ok(())
    }

    fn expression(&self, body: &Body) -> Expr {
        expression(body, &self.vars)
    }

    /// A constraint that no point satisfies.
    fn nothing(&mut self) -> Result<Constr, ModelError> {
        let one_is_zero = Expr::from(1.0);
        self.native.add_constraint(0.0, one_is_zero, 0.0)
    }

    fn cone(&mut self, cone: &Cone) -> Result<Constr, ModelError> {
        let terms: Vec<Expr> = cone.terms.iter().map(|t| self.expression(t)).collect();
        match &cone.head {
            SocHead::Standard(t) => {
                let head = self.expression(t);
                self.native.add_norm(terms, head)
            }
            SocHead::Rotated(u, v) => {
                let (u, v) = (self.expression(u), self.expression(v));
                self.native.add_rotated_norm(terms, u, v)
            }
        }
    }

    fn ordered(&mut self, set: &Ordered) -> Result<Constr, ModelError> {
        let members: Vec<Var> = set.members.iter().map(|&k| self.vars[k]).collect();
        match set.most {
            1 => self.native.add_sos1(&members),
            _ => self.native.add_sos2(&members),
        }
    }

    fn indicator(&mut self, i: &Indicator) -> Result<Constr, ModelError> {
        let switch = self.vars[i.switch];
        let body = self.expression(&i.row.body);
        // Nothing is between crossed sides: the switch is off.
        let (lower, body, upper) = match i.row.is_crossed() {
            true => (0.0, Expr::from(1.0), 0.0),
            false => (i.row.lower, body, i.row.upper),
        };
        self.native
            .add_indicator(switch, i.when, lower, body, upper)
    }
}

#[cfg(test)]
mod tests {
    use super::Problem;
    use oximo_core::prelude::*;

    #[test]
    fn a_solve_begins_at_the_last_solution_or_at_new_initial_values() {
        let m = Model::untyped("starts");
        objective!(m, Feasibility);
        variable!(m, x);
        variable!(m, y);
        m.set_initial(x, 1.0).unwrap();
        let first = Problem::of(&m).unwrap();
        assert_eq!(first.starts(None), [Some(1.0), None]);
        assert_eq!(first.starts(Some(&[5.0, 6.0])), [Some(5.0), Some(6.0)]);

        m.set_bounds(x, 0.0, 9.0).unwrap();
        variable!(m, z);
        m.set_initial(z, 3.0).unwrap();
        let wider = Problem::of(&m).unwrap();
        assert!(wider.begins_as(&first));

        let want = [Some(5.0), Some(6.0), Some(3.0)];
        assert_eq!(wider.starts(Some(&[5.0, 6.0])), want);

        m.set_initial(y, 2.0).unwrap();
        let other = Problem::of(&m).unwrap();
        assert!(!other.begins_as(&wider));
        assert_eq!(other.starts(None), [Some(1.0), Some(2.0), Some(3.0)]);
    }
}
