//! The linear program or MILP that is left after presolve, as a matrix (#3020).

use crate::linear::INT_TOL;
use crate::program::Program;
use crate::{Compressed, Constr, Model, ModelArrays, ModelError, ObjectiveSense, Var, VarType};
use discopt_core::bnb::milp_driver::presolve_rows;
use discopt_core::bnb::milp_presolve::{Presolved, RowForm};
use discopt_core::clock::Instant;
use discopt_core::lp::basis::{Basis, AT_LOWER};
use discopt_core::lp::simplex::lp_presolve::{self, LpPresolved, RowLp};

/// A linear model after presolve, by [`Model::presolve`].
///
/// Its columns and rows are among those of the model, but their numbers can be others: bounds,
/// sides and coefficients were tightened, and a column of a MILP can stand for its variable
/// scaled and shifted. A continuous variable of a MILP can come out as an integer column, and
/// has to stay one: an integer variable that is gone may be whole only because that one is.
/// [`solution`](Self::solution) takes a point back.
#[derive(Clone, Debug)]
pub struct PresolvedModel {
    variables: Vec<Var>,
    constraints: Vec<Option<Constr>>,
    variable_names: Vec<String>,
    constraint_names: Vec<String>,
    sense: ObjectiveSense,
    constant: f64,
    cost: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    kind: Vec<VarType>,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    starts: Vec<usize>,
    index: Vec<usize>,
    values: Vec<f64>,
    /// Every variable of the model.
    all: Vec<Var>,
    how: How,
}

/// What takes a point back.
#[derive(Clone, Debug)]
enum How {
    Linear(Box<(RowLp, LpPresolved)>),
    Integer(Box<Presolved>),
}

impl PresolvedModel {
    /// The model that is left. [`Model::from_arrays`] makes one of it.
    pub fn arrays(&self) -> ModelArrays<'_> {
        ModelArrays {
            sense: self.sense,
            constant: self.constant,
            cost: &self.cost,
            lower: &self.lower,
            upper: &self.upper,
            kind: &self.kind,
            row_lower: &self.row_lower,
            row_upper: &self.row_upper,
            matrix: Compressed {
                starts: &self.starts,
                index: &self.index,
                values: &self.values,
            },
            hessian: None,
        }
    }

    /// The variable that each column was made of.
    pub fn variables(&self) -> &[Var] {
        &self.variables
    }

    /// The constraint that each row was made of. `None` for a new row, which presolve of a MILP
    /// makes of several constraints when it takes out a variable between them.
    pub fn constraints(&self) -> &[Option<Constr>] {
        &self.constraints
    }

    /// The names of [`variables`](Self::variables): those that
    /// [`Model::set_var_name`] gave, and else `x` and a number.
    pub fn variable_names(&self) -> &[String] {
        &self.variable_names
    }

    /// The names of [`constraints`](Self::constraints), without one `c` and a number. The
    /// number of a new row is one that no constraint has.
    pub fn constraint_names(&self) -> &[String] {
        &self.constraint_names
    }

    /// The value of every variable of the model at `x`, a point of the one that is left with a
    /// number for each column. An optimum gives an optimum. [`Model::set_start`] takes the list.
    pub fn solution(&self, x: &[f64]) -> Result<Vec<(Var, f64)>, ModelError> {
        if x.len() != self.cost.len() {
            let what = format!("{} values for {} columns", x.len(), self.cost.len());
            return Err(ModelError::BadArrays(what));
        }
        let x = match &self.how {
            How::Integer(p) => p.postsolve(x, self.all.len()),
            How::Linear(p) => {
                // The point does not depend on the duals and the basis.
                let (rows, columns) = (p.1.lp.rows.len(), p.1.lp.n);
                let basis = Basis {
                    dse: None,
                    col_status: vec![AT_LOWER; rows + columns],
                    basic_vars: Vec::new(),
                };
                p.1.postsolve(&p.0, x, &vec![0.0; rows], &basis).1
            }
        };
        Ok(self.all.iter().copied().zip(x).collect())
    }
}

impl Model {
    /// The linear program or MILP that is left after presolve. A part that is not linear is
    /// refused ([`ModelError::NotLinear`]).
    ///
    /// The rules are those with which [`solve`](Self::solve) begins on such a model, but for
    /// what `solve` takes on trust and checks at the end. So a solution of the model that is
    /// left gives one of this model, and an optimum gives an optimum, to the tolerances.
    ///
    /// `None` if presolve finds that there is no optimum, because there is no solution or none
    /// is the best. It works with tolerances and proves neither, but `solve` does. What it
    /// rounds can also take a proof away: if the costs are a combination of the constraints,
    /// a cost near 1e-16 can be left of a variable without bounds, and the model that is left
    /// is unbounded or stays open where this one has an optimum. `solve` notices that, and
    /// searches this model instead.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_vars(VarType::Integer, 0.0, 9.0, &[3])?;
    /// m.add_constraint(6.0, 2.0 * x[0], 6.0)?; // x0 = 3
    /// m.add_constraint(7.5, x[0] + 2.0 * x[1] + 3.0 * x[2], f64::INFINITY)?;
    /// m.set_objective(ObjectiveSense::Minimize, x[0] + 3.0 * x[1] + 4.0 * x[2])?;
    /// let p = m.presolve()?.expect("it has an optimum");
    /// assert!(p.variables().len() < 3 && p.constraints().len() < 2);
    ///
    /// let (small, y, _) = Model::from_arrays(&p.arrays())?;
    /// let s = small.solve()?;
    /// assert_eq!(s.objective, m.solve()?.objective);
    /// let y: Vec<f64> = y.iter().map(|&y| s.value(y)).collect::<Result<_, _>>()?;
    /// assert_eq!(p.solution(&y)?[0], (x[0], 3.0));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn presolve(&self) -> Result<Option<PresolvedModel>, ModelError> {
        let program = Program::of(self)?;
        let whole = |k: &VarType| *k != VarType::Continuous;
        let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![Default::default(); program.rows.len()];
        for j in 0..program.vars.len() {
            let (at, values) = program.a.col(j);
            for (&i, &v) in at.iter().zip(values) {
                rows[i].0.push(j);
                rows[i].1.push(v);
            }
        }
        if program.kind.iter().any(whole) {
            let (mut l, mut u) = (program.l.clone(), program.u.clone());
            for j in (0..l.len()).filter(|&j| whole(&program.kind[j])) {
                (l[j], u[j]) = ((l[j] - INT_TOL).ceil(), (u[j] + INT_TOL).floor());
                if l[j] > u[j] {
                    return Ok(None);
                }
            }
            let form = RowForm {
                n: program.vars.len(),
                rows,
                lo: program.lower.clone(),
                up: program.upper.clone(),
                c: program.c.clone(),
                l,
                u,
                is_int: program.kind.iter().map(whole).collect(),
            };
            let deadline = (self.options.time_limit).and_then(|t| Instant::now().checked_add(t));
            let p = presolve_rows(&form, deadline);
            if p.infeasible {
                return Ok(None);
            }
            let left = Left {
                rows: &p.form.rows,
                lower: &p.form.lo,
                upper: &p.form.up,
                l: &p.form.l,
                u: &p.form.u,
                c: &p.form.c,
                // Those that presolve found to be whole too: it can have taken out an integer
                // variable that only they keep whole.
                whole: p.form.is_int.clone(),
                offset: p.offset,
                columns: &p.keep_cols,
                constraints: &p.keep_rows,
            };
            let out = self.left(&program, left, How::Integer(Box::new(p.clone())));
            return Ok(Some(out));
        }
        let pairs = |r: (Vec<usize>, Vec<f64>)| r.0.into_iter().zip(r.1).collect();
        let lp = RowLp {
            n: program.vars.len(),
            rows: rows.into_iter().map(pairs).collect(),
            lo: program.lower.clone(),
            up: program.upper.clone(),
            c: program.c.clone(),
            l: program.l.clone(),
            u: program.u.clone(),
        };
        let Some(p) = lp_presolve::presolve(&lp, 1e-9, 100) else {
            return Ok(None);
        };
        let rows: Vec<(Vec<usize>, Vec<f64>)> =
            p.lp.rows
                .iter()
                .map(|r| r.iter().copied().unzip())
                .collect();
        let left = Left {
            rows: &rows,
            lower: &p.lp.lo,
            upper: &p.lp.up,
            l: &p.lp.l,
            u: &p.lp.u,
            c: &p.lp.c,
            whole: vec![false; p.lp.n],
            offset: p.offset,
            columns: &p.keep_cols,
            constraints: &p.keep_rows,
        };
        let how = How::Linear(Box::new((lp, p.clone())));
        Ok(Some(self.left(&program, left, how)))
    }

    /// `left` of `program` as the caller reads it.
    fn left(&self, program: &Program, left: Left, how: How) -> PresolvedModel {
        let n = left.columns.len();
        let mut starts = vec![0; n + 1];
        for &j in left.rows.iter().flat_map(|r| &r.0) {
            starts[j + 1] += 1;
        }
        (0..n).for_each(|j| starts[j + 1] += starts[j]);
        let mut next = starts.clone();
        let (mut index, mut values) = (vec![0; starts[n]], vec![0.0; starts[n]]);
        for (i, (columns, entries)) in left.rows.iter().enumerate() {
            for (&j, &v) in columns.iter().zip(entries) {
                (index[next[j]], values[next[j]]) = (i, v);
                next[j] += 1;
            }
        }
        let own = |v: f64| program.sign * v + 0.0;
        let kind = |j: usize| match (left.whole[j], left.l[j] >= 0.0 && left.u[j] <= 1.0) {
            (false, _) => VarType::Continuous,
            (true, true) => VarType::Binary,
            (true, false) => VarType::Integer,
        };
        let variables: Vec<Var> = left.columns.iter().map(|&j| program.var(j)).collect();
        let m = program.rows.len();
        let made = |i: usize| self.constraints.len() + (i - m);
        let row_name = |&i: &usize| match i < m {
            true => self.row_name(program.rows[i]),
            false => self.row_name(made(i)),
        };
        PresolvedModel {
            variable_names: variables.iter().map(|v| self.column_name(v.slot)).collect(),
            constraint_names: left.constraints.iter().map(row_name).collect(),
            variables,
            constraints: (left.constraints.iter())
                .map(|&i| (i < m).then(|| program.constr(i)))
                .collect(),
            sense: self.sense,
            constant: own(program.constant + left.offset),
            cost: left.c.iter().map(|&v| own(v)).collect(),
            lower: left.l.to_vec(),
            upper: left.u.to_vec(),
            kind: (0..n).map(kind).collect(),
            row_lower: left.lower.to_vec(),
            row_upper: left.upper.to_vec(),
            starts,
            index,
            values,
            all: (0..program.vars.len()).map(|j| program.var(j)).collect(),
            how,
        }
    }
}

/// What either presolve leaves.
struct Left<'a> {
    rows: &'a [(Vec<usize>, Vec<f64>)],
    lower: &'a [f64],
    upper: &'a [f64],
    l: &'a [f64],
    u: &'a [f64],
    c: &'a [f64],
    whole: Vec<bool>,
    offset: f64,
    /// The columns and rows of the program that these are.
    columns: &'a [usize],
    constraints: &'a [usize],
}
