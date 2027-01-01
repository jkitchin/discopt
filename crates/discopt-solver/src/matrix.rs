//! A whole model, or a block of rows, from compressed sparse arrays (#3020): what a caller has
//! that generates large models, without an expression per row.

use crate::model::{check_ends, usable, Body, ConstrData, Token};
use crate::{Constr, Expr, Model, ModelError, ObjectiveSense, Var, VarType};
use discopt_core::expr::BinOp;

/// The columns or the rows of a sparse matrix, one after the other.
///
/// The entries of the column (or row) `k` are those from `starts[k]` up to `starts[k + 1]` in
/// `index` and `values`, in any order, each place once. So `starts` has one number more than
/// there are columns, from 0 up to the number of entries.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Compressed<'a> {
    /// Where each column begins, and the end of the last one.
    pub starts: &'a [usize],
    /// The row of each entry.
    pub index: &'a [usize],
    /// The value of each entry.
    pub values: &'a [f64],
}

/// A linear or quadratic model as arrays: the best `cost·x + constant + ½ x·H x` with
/// `row_lower <= A x <= row_upper` and `lower <= x <= upper`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelArrays<'a> {
    /// Whether to minimise or maximise.
    pub sense: ObjectiveSense,
    /// The constant of the objective.
    pub constant: f64,
    /// The cost of each column. There are as many columns as costs.
    pub cost: &'a [f64],
    /// The lower bound of each column, `-inf` for none.
    pub lower: &'a [f64],
    /// The upper bound of each column, `inf` for none.
    pub upper: &'a [f64],
    /// The type of each column. Empty if all are continuous.
    pub kind: &'a [VarType],
    /// The lower side of each row, `-inf` for none. There are as many rows as lower sides.
    pub row_lower: &'a [f64],
    /// The upper side of each row, `inf` for none.
    pub row_upper: &'a [f64],
    /// `A` by its columns.
    pub matrix: Compressed<'a>,
    /// The lower triangle of `H` by its columns, with the diagonal: the entry at row `i` of
    /// column `j` stands for the one at row `j` of column `i` too.
    pub hessian: Option<Compressed<'a>>,
}

fn bad<T>(what: String) -> Result<T, ModelError> {
    Err(ModelError::BadArrays(what))
}

fn as_long(what: &str, have: usize, want: usize) -> Result<(), ModelError> {
    match have == want {
        true => Ok(()),
        false => bad(format!("{what} has {have} entries and not {want}")),
    }
}

impl<'a> Compressed<'a> {
    /// The entries of the list `k`.
    fn list(&self, k: usize) -> impl Iterator<Item = (usize, f64)> + 'a {
        let range = self.starts[k]..self.starts[k + 1];
        let index = self.index[range.clone()].iter();
        index.zip(&self.values[range]).map(|(&i, &v)| (i, v))
    }

    /// Whether these are `lists` lists with places below `size`, each at most once in one.
    fn check(&self, what: &str, lists: usize, size: usize) -> Result<(), ModelError> {
        as_long(&format!("starts of {what}"), self.starts.len(), lists + 1)?;
        let entries = self.index.len();
        as_long(&format!("values of {what}"), self.values.len(), entries)?;
        let ends = (self.starts[0], self.starts[lists]);
        if ends != (0, entries) || self.starts.windows(2).any(|w| w[0] > w[1]) {
            return bad(format!("starts of {what} do not go up from 0 to {entries}"));
        }
        let mut seen = vec![usize::MAX; size];
        for k in 0..lists {
            for (i, v) in self.list(k) {
                if i >= size {
                    return bad(format!("{what} has an index {i}, and the size is {size}"));
                }
                if std::mem::replace(&mut seen[i], k) == k {
                    return bad(format!("{what} has the place {i} twice in list {k}"));
                }
                if !usable(v) {
                    return Err(ModelError::BadNumber(format!("{v} in {what}")));
                }
            }
        }
        Ok(())
    }
}

/// `½ x·H x` for the lower triangle `h`, if there is any.
fn quadratic(vars: &[Var], h: &Compressed) -> Result<Option<Expr>, ModelError> {
    h.check("the Hessian", vars.len(), vars.len())?;
    let mut tokens = Vec::with_capacity(6 * h.values.len());
    for (j, &x) in vars.iter().enumerate() {
        for (i, v) in h.list(j).filter(|e| e.1 != 0.0) {
            if i < j {
                let what = format!("the Hessian has an entry at row {i} of column {j}, above");
                return bad(what + " the diagonal");
            }
            let first = tokens.is_empty();
            // The order in which an expression keeps `v * (x * y)`.
            tokens.extend(match i == j {
                true => [Token::Var(x), Token::Const(2.0), Token::Bin(BinOp::Pow)],
                false => [Token::Var(vars[i]), Token::Var(x), Token::Bin(BinOp::Mul)],
            });
            tokens.push(Token::Const(if i == j { 0.5 * v } else { v }));
            tokens.push(Token::Bin(BinOp::Mul));
            if !first {
                tokens.push(Token::Bin(BinOp::Add));
            }
        }
    }
    Ok((!tokens.is_empty()).then_some(Expr { tokens }))
}

fn row(terms: Vec<(usize, f64)>, lower: f64, upper: f64) -> ConstrData {
    let body = Body {
        terms,
        ..Body::default()
    };
    ConstrData::Row(body, lower, upper)
}

impl Model {
    /// A linear or quadratic model from arrays, with the variable of each column and the
    /// constraint of each row. It can be edited like any other.
    ///
    /// ```
    /// use discopt_solver::{Compressed, Model, ModelArrays, ObjectiveSense, VarType};
    /// const INF: f64 = f64::INFINITY;
    ///
    /// // max x + y with x + 2 y <= 10, x - y >= -3, 0 <= x <= 4 and y a whole number
    /// let (m, x, _) = Model::from_arrays(&ModelArrays {
    ///     sense: ObjectiveSense::Maximize,
    ///     constant: 0.0,
    ///     cost: &[1.0, 1.0],
    ///     lower: &[0.0, 0.0],
    ///     upper: &[4.0, INF],
    ///     kind: &[VarType::Continuous, VarType::Integer],
    ///     row_lower: &[-INF, -3.0],
    ///     row_upper: &[10.0, INF],
    ///     matrix: Compressed {
    ///         starts: &[0, 2, 4],
    ///         index: &[0, 1, 0, 1],
    ///         values: &[1.0, 1.0, 2.0, -1.0],
    ///     },
    ///     hessian: None,
    /// })?;
    /// let s = m.solve()?;
    /// assert_eq!((s.value(x[0])?, s.value(x[1])?), (4.0, 3.0));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn from_arrays(arrays: &ModelArrays) -> Result<(Model, Vec<Var>, Vec<Constr>), ModelError> {
        let a = arrays;
        let (n, m) = (a.cost.len(), a.row_lower.len());
        as_long("lower", a.lower.len(), n)?;
        as_long("upper", a.upper.len(), n)?;
        as_long("row_upper", a.row_upper.len(), m)?;
        if !a.kind.is_empty() {
            as_long("kind", a.kind.len(), n)?;
        }
        a.matrix.check("the matrix", n, m)?;
        let mut model = Model::new();
        let mut vars = Vec::with_capacity(n);
        for j in 0..n {
            let kind = a.kind.get(j).copied().unwrap_or(VarType::Continuous);
            vars.push(model.add_var(kind, a.lower[j], a.upper[j])?);
        }
        let mut count = vec![0; m];
        a.matrix.index.iter().for_each(|&i| count[i] += 1);
        let mut rows: Vec<Vec<(usize, f64)>> = count.into_iter().map(Vec::with_capacity).collect();
        for (j, x) in vars.iter().enumerate() {
            for (i, v) in a.matrix.list(j).filter(|e| e.1 != 0.0) {
                rows[i].push((x.slot, v));
            }
        }
        let mut constraints = Vec::with_capacity(m);
        for (terms, (&lower, &upper)) in rows.into_iter().zip(a.row_lower.iter().zip(a.row_upper)) {
            check_ends(lower, upper)?;
            constraints.push(model.push(row(terms, lower, upper)));
        }
        let none = vec![0; n + 1];
        let hessian = a.hessian.unwrap_or(Compressed {
            starts: &none,
            ..Compressed::default()
        });
        model.set_quadratic_objective(a.sense, a.constant, &vars, a.cost, hessian)?;
        Ok((model, vars, constraints))
    }

    /// Add the constraints `lower <= A x <= upper` for a matrix `A` by its rows, where the
    /// index `k` stands for `vars[k]`.
    ///
    /// ```
    /// use discopt_solver::{Compressed, Model, ObjectiveSense, VarType};
    /// const INF: f64 = f64::INFINITY;
    ///
    /// let mut m = Model::new();
    /// let x = [0; 2].map(|_| m.add_var(VarType::Continuous, 0.0, INF).unwrap());
    /// let rows = Compressed {
    ///     starts: &[0, 2, 3],
    ///     index: &[0, 1, 1],
    ///     values: &[1.0, 2.0, 1.0],
    /// };
    /// m.add_rows(&x, &[-INF, 1.0], rows, &[10.0, INF])?; // x + 2 y <= 10, y >= 1
    /// m.set_objective(ObjectiveSense::Maximize, x[0] + x[1])?;
    /// assert_eq!(m.solve()?.objective, Some(9.0));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn add_rows(
        &mut self,
        vars: &[Var],
        lower: &[f64],
        rows: Compressed,
        upper: &[f64],
    ) -> Result<Vec<Constr>, ModelError> {
        as_long("upper", upper.len(), lower.len())?;
        rows.check("the rows", lower.len(), vars.len())?;
        let slots = self.distinct(vars)?;
        for (&l, &u) in lower.iter().zip(upper) {
            check_ends(l, u)?;
        }
        let add = |k: usize| {
            let terms = rows.list(k).filter(|e| e.1 != 0.0);
            let terms = terms.map(|(j, v)| (slots[j], v)).collect();
            self.push(row(terms, lower[k], upper[k]))
        };
        Ok((0..lower.len()).map(add).collect())
    }

    /// Replace the objective by `cost·x + constant + ½ x·H x` over `vars`, with the lower
    /// triangle of `H` by its columns as in [`ModelArrays`]. It need not be convex.
    pub fn set_quadratic_objective(
        &mut self,
        sense: ObjectiveSense,
        constant: f64,
        vars: &[Var],
        cost: &[f64],
        hessian: Compressed,
    ) -> Result<(), ModelError> {
        as_long("cost", cost.len(), vars.len())?;
        let slots = self.distinct(vars)?;
        if let Some(v) = cost.iter().chain([&constant]).find(|v| !usable(**v)) {
            return Err(ModelError::BadNumber(format!("{v} in the objective")));
        }
        let nonlinear = quadratic(vars, &hessian)?;
        let terms = slots.into_iter().zip(cost.iter().copied());
        let body = Body {
            terms: terms.filter(|t| t.1 != 0.0).collect(),
            constant,
            nonlinear,
            ..Body::default()
        };
        self.replace_objective(sense, body);
        Ok(())
    }

    /// The slots of `vars`, if each is there once.
    fn distinct(&self, vars: &[Var]) -> Result<Vec<usize>, ModelError> {
        let mut seen = vec![false; self.vars.len()];
        (vars.iter())
            .map(|&v| {
                let slot = self.var(v)?;
                match std::mem::replace(&mut seen[slot], true) {
                    true => bad("a variable is named twice".into()),
                    false => Ok(slot),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrays_are_read_as_expressions_are() {
        const INF: f64 = f64::INFINITY;
        let (ours, ..) = Model::from_arrays(&ModelArrays {
            sense: ObjectiveSense::Maximize,
            constant: 3.0,
            cost: &[1.0, 0.0, -2.0],
            lower: &[0.0, -INF, -1.0],
            upper: &[4.0, INF, 1.0],
            kind: &[VarType::Integer, VarType::Continuous, VarType::Binary],
            row_lower: &[1.0, -INF],
            row_upper: &[1.0, 5.0],
            matrix: Compressed {
                starts: &[0, 2, 2, 4],
                index: &[1, 0, 0, 1],
                values: &[2.0, 3.0, 4.0, 0.0],
            },
            hessian: Some(Compressed {
                starts: &[0, 2, 3, 3],
                index: &[0, 2, 1],
                values: &[-2.0, 5.0, 0.0],
            }),
        })
        .unwrap();
        let mut m = Model::new();
        let x = m.add_var(VarType::Integer, 0.0, 4.0).unwrap();
        m.add_var(VarType::Continuous, -INF, INF).unwrap();
        let z = m.add_var(VarType::Binary, -1.0, 1.0).unwrap();
        m.add_constraint(1.0, 3.0 * x + 4.0 * z, 1.0).unwrap();
        m.add_constraint(-INF, 2.0 * x, 5.0).unwrap();
        let objective = x - 2.0 * z + -1.0 * x.pow(2.0) + 5.0 * (z * x) + 3.0;
        m.set_objective(ObjectiveSense::Maximize, objective)
            .unwrap();
        let read = |m: &Model| {
            let parts = format!("{:?} {:?} {:?}", m.vars, m.constraints, m.objective);
            parts.replace(&format!("model: {}", m.id), "model")
        };
        assert_eq!(read(&ours), read(&m));
    }
}
