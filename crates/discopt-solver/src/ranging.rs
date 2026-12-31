//! How far the numbers of a linear program move before its optimal basis is another one
//! (#3020).
//!
//! The basis stays optimal as long as its reduced costs keep their signs and its basic values
//! their bounds. A cost changes only the first and a bound only the second, each along a line,
//! so the ends of the range are the first crossings: the ratio tests of the simplex method.

use crate::lp_answer::BasisStatus;
use crate::tableau::Tableau;
use crate::{Constr, ModelError, Var};

/// One end of a [`Range`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeEnd {
    /// The number at this end; infinite if it can move without end.
    pub value: f64,
    /// The best objective with the number there, which changes along a line in between.
    pub objective: f64,
}

/// The values of one number of a linear program for which the optimal basis stays optimal,
/// with all others as they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    /// The least of them.
    pub lower: RangeEnd,
    /// The largest of them.
    pub upper: RangeEnd,
}

/// The ranges of the numbers of an [`LpAnswer`](crate::LpAnswer).
///
/// They are about the basis. Where a vertex has several, that is where more bounds and sides
/// hold as equations than it takes, the solution may stay the same beyond the end of a range.
///
/// ```
/// use discopt_solver::{Model, ObjectiveSense, VarType};
///
/// let mut m = Model::new();
/// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
/// let y = m.add_var(VarType::Continuous, 0.0, f64::INFINITY)?;
/// let c = m.add_constraint(f64::NEG_INFINITY, x + 2.0 * y, 10.0)?;
/// m.set_objective(ObjectiveSense::Maximize, x + y)?;
/// let ranging = m.solve_lp()?.ranging()?; // x = 4, y = 3
/// let cost = ranging.cost(y)?;
/// assert_eq!((cost.lower.value, cost.lower.objective), (0.0, 4.0));
/// assert_eq!((cost.upper.value, cost.upper.objective), (2.0, 10.0));
/// let side = ranging.upper_side(c)?;
/// assert_eq!((side.lower.value, side.lower.objective), (4.0, 4.0));
/// assert_eq!(side.upper.value, f64::INFINITY);
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
#[derive(Debug)]
pub struct Ranging {
    tableau: Tableau,
    /// By variable, then by constraint: where each stands, its value, and the rate of the
    /// objective as it is minimised with that value, 0 for a basic one.
    statuses: Vec<BasisStatus>,
    values: Vec<f64>,
    rates: Vec<f64>,
    objective: f64,
}

/// The two ends of a bound or of the sides of a constraint.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Lower,
    Upper,
}

impl Ranging {
    pub(crate) fn new(
        tableau: Tableau,
        statuses: Vec<BasisStatus>,
        x: Vec<f64>,
    ) -> Result<Ranging, ModelError> {
        let p = &tableau.program;
        let n = p.vars.len();
        let cost = |j: &usize| if *j < n { p.c[*j] } else { 0.0 };
        let y = tableau.btran(tableau.columns.iter().map(cost).collect())?;
        let rate = |k: usize| {
            let d = match k.checked_sub(n) {
                None => rest(p.c[k], p.priced(k, &y)),
                Some(i) => y[i],
            };
            // The wrong sign is within the tolerance of the optimum.
            match statuses[k] {
                BasisStatus::Basic | BasisStatus::Free => 0.0,
                _ if fixed(p.ends(k)) => d,
                BasisStatus::AtLower => d.max(0.0),
                BasisStatus::AtUpper => d.min(0.0),
            }
        };
        let rates = (0..statuses.len()).map(rate).collect();
        let objective = p.constant + p.c.iter().zip(&x).map(|(c, x)| c * x).sum::<f64>();
        let activity = p.activity(&x);
        Ok(Ranging {
            values: x.into_iter().chain(activity).collect(),
            rates,
            statuses,
            objective,
            tableau,
        })
    }

    /// The range of the coefficient of `v` in the objective.
    pub fn cost(&self, v: Var) -> Result<Range, ModelError> {
        let p = &self.tableau.program;
        let j = p.column(v)?;
        let (down, up) = match self.tableau.place[j] {
            Some(k) => self.until_a_rate_turns(k)?,
            None => match self.statuses[j] {
                _ if fixed(p.ends(j)) => (f64::NEG_INFINITY, f64::INFINITY),
                BasisStatus::AtLower => (-self.rates[j], f64::INFINITY),
                BasisStatus::AtUpper => (f64::NEG_INFINITY, -self.rates[j]),
                _ => (0.0, 0.0),
            },
        };
        let end = |by: f64| RangeEnd {
            value: p.sign * (p.c[j] + by) + 0.0,
            objective: self.objective_after(by, self.values[j]),
        };
        Ok(match p.sign > 0.0 {
            true => Range {
                lower: end(down),
                upper: end(up),
            },
            false => Range {
                lower: end(up),
                upper: end(down),
            },
        })
    }

    /// The range of the lower bound of `v`. A variable whose bounds are the same moves with
    /// both of them.
    pub fn lower_bound(&self, v: Var) -> Result<Range, ModelError> {
        self.end(self.tableau.program.column(v)?, Side::Lower)
    }

    /// The range of the upper bound of `v`, as [`lower_bound`](Self::lower_bound) says.
    pub fn upper_bound(&self, v: Var) -> Result<Range, ModelError> {
        self.end(self.tableau.program.column(v)?, Side::Upper)
    }

    /// The range of the lower side of `c`. The sides of an equation move together.
    pub fn lower_side(&self, c: Constr) -> Result<Range, ModelError> {
        self.side(c, Side::Lower)
    }

    /// The range of the upper side of `c`. The sides of an equation move together.
    pub fn upper_side(&self, c: Constr) -> Result<Range, ModelError> {
        self.side(c, Side::Upper)
    }

    fn side(&self, c: Constr, side: Side) -> Result<Range, ModelError> {
        let p = &self.tableau.program;
        let i = p.row(c)?;
        let mut range = self.end(p.vars.len() + i, side)?;
        range.lower.value += p.shift[i];
        range.upper.value += p.shift[i];
        Ok(range)
    }

    /// The range of an end of `k`, a variable or a constraint after all of those.
    fn end(&self, k: usize, side: Side) -> Result<Range, ModelError> {
        let (lower, upper) = self.tableau.program.ends(k);
        let same = fixed((lower, upper));
        let holds = match self.statuses[k] {
            BasisStatus::Basic | BasisStatus::Free => false,
            _ if same => true,
            BasisStatus::AtLower => side == Side::Lower,
            BasisStatus::AtUpper => side == Side::Upper,
        };
        let value = self.values[k];
        if !holds {
            // It only has to stay out of the way of the value.
            let end = |value| RangeEnd {
                value,
                objective: self.objective_after(0.0, 0.0),
            };
            return Ok(match side {
                // Both ends are at the value, on either side of it.
                _ if same => Range {
                    lower: end(value),
                    upper: end(value),
                },
                Side::Lower => Range {
                    lower: end(f64::NEG_INFINITY),
                    upper: end(value),
                },
                Side::Upper => Range {
                    lower: end(value),
                    upper: end(f64::INFINITY),
                },
            });
        }
        let at = if side == Side::Lower { lower } else { upper };
        let (mut down, mut up) = self.until_a_value_ends(k)?;
        if !same && side == Side::Lower {
            up = up.min(upper - lower);
        } else if !same {
            down = down.max(lower - upper);
        }
        let end = |by: f64| RangeEnd {
            value: at + by,
            objective: self.objective_after(by, self.rates[k]),
        };
        Ok(Range {
            lower: end(down),
            upper: end(up),
        })
    }

    /// The objective after a step `by` with which it changes at `rate`.
    fn objective_after(&self, by: f64, rate: f64) -> f64 {
        let change = if by == 0.0 || rate == 0.0 {
            0.0
        } else {
            by * rate
        };
        self.tableau.program.sign * (self.objective + change) + 0.0
    }

    /// How far the cost of the basic variable at `place` can go down and up until the rate of
    /// one that is not basic has the wrong sign.
    fn until_a_rate_turns(&self, place: usize) -> Result<(f64, f64), ModelError> {
        let p = &self.tableau.program;
        let row = self.tableau.inverse(place)?;
        let (mut down, mut up) = (f64::NEG_INFINITY, f64::INFINITY);
        for (k, status) in self.statuses.iter().enumerate() {
            if *status == BasisStatus::Basic || fixed(p.ends(k)) {
                continue;
            }
            // How the basic variable moves with this one.
            let by = match k.checked_sub(p.vars.len()) {
                None => -p.priced(k, &row),
                Some(i) => row[i],
            };
            if by == 0.0 {
                continue;
            }
            let step = -self.rates[k] / by;
            match status {
                BasisStatus::Free => (down, up) = (0.0, 0.0),
                _ if (*status == BasisStatus::AtLower) == (by > 0.0) => down = down.max(step),
                _ => up = up.min(step),
            }
        }
        Ok((down, up))
    }

    /// How far `k`, which is not basic, can go down and up until a basic value reaches an end.
    fn until_a_value_ends(&self, k: usize) -> Result<(f64, f64), ModelError> {
        let p = &self.tableau.program;
        let n = p.vars.len();
        let mut rhs = vec![0.0; p.rows.len()];
        match k.checked_sub(n) {
            None => {
                p.a.scatter(k, &mut rhs);
                rhs.iter_mut().for_each(|v| *v = -*v);
            }
            Some(i) => rhs[i] = 1.0,
        }
        let moves = self.tableau.ftran(rhs)?;
        let (mut down, mut up) = (f64::NEG_INFINITY, f64::INFINITY);
        for (&j, by) in self.tableau.columns.iter().zip(moves) {
            // The column of a constraint is that of minus its value.
            let by = if j < n { by } else { -by };
            if by == 0.0 {
                continue;
            }
            let (lower, upper) = p.ends(j);
            // The value may pass its end by the tolerance of the optimum.
            let below = (lower - self.values[j]).min(0.0) / by;
            let above = (upper - self.values[j]).max(0.0) / by;
            down = down.max(below.min(above));
            up = up.min(below.max(above));
        }
        Ok((down, up))
    }
}

fn fixed((lower, upper): (f64, f64)) -> bool {
    lower == upper
}

/// `a - b`, 0 where that is no more than rounding.
fn rest(a: f64, b: f64) -> f64 {
    match (a - b).abs() <= crate::program::NOISE * a.abs().max(b.abs()) {
        true => 0.0,
        false => a - b,
    }
}
