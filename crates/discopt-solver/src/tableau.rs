//! The matrix of an optimal basis, factorized (#3020).

use crate::lp_answer::BasisStatus;
use crate::program::{Program, NOISE};
use crate::{Constr, ModelError, Var};
use discopt_core::lp::simplex::linsolve::{FeralLU, LinError, LinearSolver};
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// A member of a basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Member {
    /// A variable.
    Variable(Var),
    /// A constraint, by the value of its body.
    Constraint(Constr),
}

/// The matrix `B` of the optimal basis of an [`LpAnswer`](crate::LpAnswer), and the simplex
/// tableau that belongs to it.
///
/// `B` has a row per constraint and a column per member of the basis, in the order of
/// [`basic`](Self::basic). The column of a variable holds its coefficients in the constraints.
/// That of a constraint has a 1 at the constraint and zeros elsewhere, as in HiGHS: with
/// `A x + r = 0` it belongs to `r`, minus the value of the body.
///
/// A vector over the constraints is a list of the entries that are not 0.
///
/// ```
/// use discopt_solver::{Member, Model, ObjectiveSense, VarType};
///
/// let mut m = Model::new();
/// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
/// let y = m.add_var(VarType::Continuous, 0.0, f64::INFINITY)?;
/// let c = m.add_constraint(f64::NEG_INFINITY, x + 2.0 * y, 10.0)?;
/// m.set_objective(ObjectiveSense::Maximize, x + y)?;
/// let t = m.solve_lp()?.tableau()?;
/// assert_eq!(t.basic(), [Member::Variable(y)]);
/// assert_eq!(t.inverse_row(0)?, [(c, 0.5)]);
/// assert_eq!(t.row(0)?, [(x, 0.5), (y, 1.0)]);
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
pub struct Tableau {
    pub(crate) program: Arc<Program>,
    basic: Vec<Member>,
    /// The basic columns, a variable's by its column and a constraint's after all of those.
    pub(crate) columns: Vec<usize>,
    /// The place in the basis of each column, if it has one.
    pub(crate) place: Vec<Option<usize>>,
    lu: Mutex<FeralLU>,
}

impl fmt::Debug for Tableau {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = f.debug_struct("Tableau");
        out.field("basic", &self.basic).finish_non_exhaustive()
    }
}

impl Tableau {
    pub(crate) fn new(
        program: Arc<Program>,
        statuses: &[BasisStatus],
    ) -> Result<Tableau, ModelError> {
        let (n, m) = (program.vars.len(), program.rows.len());
        let columns: Vec<usize> = (0..n + m)
            .filter(|&k| statuses[k] == BasisStatus::Basic)
            .collect();
        if columns.len() != m {
            let what = format!("{} members for {m} constraints", columns.len());
            return Err(ModelError::NoBasis(what));
        }
        let mut place = vec![None; n + m];
        for (k, &j) in columns.iter().enumerate() {
            place[j] = Some(k);
        }
        let entries = |&j: &usize| match j.checked_sub(n) {
            None => {
                let (rows, vals) = program.a.col(j);
                rows.iter().copied().zip(vals.iter().copied()).collect()
            }
            Some(i) => vec![(i, 1.0)],
        };
        let entries: Vec<Vec<(usize, f64)>> = columns.iter().map(entries).collect();
        let mut lu = FeralLU::new();
        if m > 0 {
            lu.factorize_sparse(m, &entries).map_err(failed)?;
        }
        let member = |&j: &usize| match j.checked_sub(n) {
            None => Member::Variable(program.var(j)),
            Some(i) => Member::Constraint(program.constr(i)),
        };
        Ok(Tableau {
            basic: columns.iter().map(member).collect(),
            columns,
            place,
            lu: Mutex::new(lu),
            program,
        })
    }

    /// The members of the basis, in the order of the columns of `B`.
    pub fn basic(&self) -> &[Member] {
        &self.basic
    }

    /// The `x` with `B x = rhs`, by member of the basis. A constraint that `rhs` names twice
    /// has the sum there.
    pub fn solve(&self, rhs: &[(Constr, f64)]) -> Result<Vec<f64>, ModelError> {
        let mut dense = vec![0.0; self.basic.len()];
        for &(c, v) in rhs {
            dense[self.program.row(c)?] += v;
        }
        self.ftran(dense)
    }

    /// The `y` with `Bᵀ y = rhs`, where `rhs` has a number for each member of the basis.
    pub fn solve_transposed(&self, rhs: &[f64]) -> Result<Vec<(Constr, f64)>, ModelError> {
        if rhs.len() != self.basic.len() {
            let what = format!("{} numbers for {} members", rhs.len(), self.basic.len());
            return Err(ModelError::NoBasis(what));
        }
        Ok(self.by_constraint(self.btran(rhs.to_vec())?))
    }

    /// The row of the inverse of `B` that belongs to the member `k` of the basis.
    pub fn inverse_row(&self, k: usize) -> Result<Vec<(Constr, f64)>, ModelError> {
        Ok(self.by_constraint(self.inverse(k)?))
    }

    /// The column of the inverse of `B` that belongs to the constraint `c`, by member of the
    /// basis.
    pub fn inverse_column(&self, c: Constr) -> Result<Vec<f64>, ModelError> {
        self.solve(&[(c, 1.0)])
    }

    /// The row of the tableau, the inverse of `B` times the matrix of the constraints, that
    /// belongs to the member `k` of the basis: the entries of the variables that are not 0.
    /// Those of the constraints are in [`inverse_row`](Self::inverse_row).
    pub fn row(&self, k: usize) -> Result<Vec<(Var, f64)>, ModelError> {
        let y = self.inverse(k)?;
        let entry = |j: usize| match self.place[j] {
            Some(at) if at == k => 1.0,
            Some(_) => 0.0,
            None => self.program.priced(j, &y),
        };
        let entries = (0..self.program.vars.len()).map(|j| (self.program.var(j), entry(j)));
        Ok(entries.filter(|e| e.1 != 0.0).collect())
    }

    /// The column of the tableau that belongs to `v`, by member of the basis. That of a
    /// constraint is its [`inverse_column`](Self::inverse_column).
    pub fn column(&self, v: Var) -> Result<Vec<f64>, ModelError> {
        let j = self.program.column(v)?;
        if let Some(at) = self.place[j] {
            let unit = |k| if k == at { 1.0 } else { 0.0 };
            return Ok((0..self.basic.len()).map(unit).collect());
        }
        let mut dense = vec![0.0; self.basic.len()];
        self.program.a.scatter(j, &mut dense);
        self.ftran(dense)
    }

    fn by_constraint(&self, y: Vec<f64>) -> Vec<(Constr, f64)> {
        let entries = y.into_iter().enumerate();
        let entries = entries.map(|(i, v)| (self.program.constr(i), v));
        entries.filter(|e| e.1 != 0.0).collect()
    }

    /// The row `k` of the inverse, by row of the program.
    pub(crate) fn inverse(&self, k: usize) -> Result<Vec<f64>, ModelError> {
        let m = self.basic.len();
        if k >= m {
            let what = format!("no member {k} among {m}");
            return Err(ModelError::NoBasis(what));
        }
        let mut unit = vec![0.0; m];
        unit[k] = 1.0;
        self.btran(unit)
    }

    /// `B x`, by row.
    fn times(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        let n = self.program.vars.len();
        for (&j, &v) in self.columns.iter().zip(x) {
            match j.checked_sub(n) {
                Some(i) => out[i] += v,
                None => {
                    let (rows, vals) = self.program.a.col(j);
                    rows.iter().zip(vals).for_each(|(&i, a)| out[i] += a * v);
                }
            }
        }
        out
    }

    /// `Bᵀ y`, by member.
    fn times_transposed(&self, y: &[f64]) -> Vec<f64> {
        let n = self.program.vars.len();
        let product = |&j: &usize| match j.checked_sub(n) {
            Some(i) => y[i],
            None => self.program.a.dot(j, y),
        };
        self.columns.iter().map(product).collect()
    }

    pub(crate) fn ftran(&self, rhs: Vec<f64>) -> Result<Vec<f64>, ModelError> {
        self.refined(rhs, |lu, v| lu.ftran(v), |x| self.times(x))
    }

    pub(crate) fn btran(&self, rhs: Vec<f64>) -> Result<Vec<f64>, ModelError> {
        self.refined(rhs, |lu, v| lu.btran(v), |y| self.times_transposed(y))
    }

    /// The solution of a system by `solve`, with one step of refinement and without entries
    /// that are only rounding.
    fn refined(
        &self,
        rhs: Vec<f64>,
        solve: impl Fn(&mut FeralLU, &mut [f64]) -> Result<(), LinError>,
        times: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Result<Vec<f64>, ModelError> {
        if rhs.iter().all(|v| *v == 0.0) {
            return Ok(rhs);
        }
        let mut lu = self.lu.lock().unwrap_or_else(PoisonError::into_inner);
        let mut x = rhs.clone();
        solve(&mut lu, &mut x).map_err(failed)?;
        let mut rest: Vec<f64> = rhs.iter().zip(times(&x)).map(|(b, v)| b - v).collect();
        solve(&mut lu, &mut rest).map_err(failed)?;
        x.iter_mut().zip(rest).for_each(|(x, d)| *x += d);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(failed(LinError::Singular));
        }
        let most = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let noise = |v: &&mut f64| v.abs() <= NOISE * most;
        x.iter_mut().filter(noise).for_each(|v| *v = 0.0);
        Ok(x)
    }
}

fn failed(why: LinError) -> ModelError {
    ModelError::NoBasis(match why {
        LinError::Backend(why) => why,
        _ => "its matrix is singular to rounding".into(),
    })
}
