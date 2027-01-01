//! A linear [`Model`] as one matrix: a row per constraint, a column per variable (#3020).
//!
//! The simplex method solves another form, in which a constraint with two sides is two rows.
//! Bases, tableaus and ranges are about the constraints as the caller wrote them.

use crate::linear::OPEN_SIDE;
use crate::model::{Body, ConstrData};
use crate::{Constr, Model, ModelError, Var};
use discopt_core::expr::{ObjectiveSense, VarType};
use discopt_core::lp::simplex::SparseCols;

/// What is smaller than this share of the numbers it was made from is their rounding.
pub(crate) const NOISE: f64 = 1e-11;

/// `min c'x + constant, lower <= A x <= upper, l <= x <= u`. An open side is infinite.
#[derive(Clone, Debug)]
pub(crate) struct Program {
    pub(crate) model: u64,
    /// The slot of each column and of each row, ascending.
    pub(crate) vars: Vec<usize>,
    pub(crate) rows: Vec<usize>,
    /// The column of each slot, and the row; `usize::MAX` for one that was deleted.
    column: Vec<usize>,
    row: Vec<usize>,
    pub(crate) a: SparseCols,
    /// The objective as it is minimised.
    pub(crate) c: Vec<f64>,
    pub(crate) constant: f64,
    pub(crate) l: Vec<f64>,
    pub(crate) u: Vec<f64>,
    pub(crate) lower: Vec<f64>,
    pub(crate) upper: Vec<f64>,
    /// The constant in the body of each constraint, which its sides here do not have.
    pub(crate) shift: Vec<f64>,
    pub(crate) kind: Vec<VarType>,
    /// `+1` to minimise, `-1` to maximise.
    pub(crate) sign: f64,
}

impl Program {
    /// `model`, if every part of it is linear.
    pub(crate) fn of(model: &Model) -> Result<Program, ModelError> {
        model.no_strict()?;
        let linear = |body: &Body, what: String| match model.no_row(body) {
            Some(why) => Err(ModelError::NotLinear(format!("{what} has {why}"))),
            None => Ok(()),
        };
        let vars: Vec<usize> = live(&model.vars);
        let rows: Vec<usize> = live(&model.constraints);
        let column = inverse(&vars, model.vars.len());
        let row = inverse(&rows, model.constraints.len());
        let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); vars.len()];
        let (mut lower, mut upper, mut shift) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &slot) in rows.iter().enumerate() {
            let Some(ConstrData::Row(body, lo, hi)) = &model.constraints[slot] else {
                let what = format!("constraint {slot} is no linear row but a choice");
                return Err(ModelError::NotLinear(what));
            };
            linear(body, format!("constraint {slot}"))?;
            for &(v, a) in &body.terms {
                entries[column[v]].push((i, a));
            }
            lower.push(lo - body.constant);
            upper.push(hi - body.constant);
            shift.push(body.constant);
        }
        linear(&model.objective, "the objective".into())?;
        let sign = match model.sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let mut c = vec![0.0; vars.len()];
        for &(v, a) in &model.objective.terms {
            c[column[v]] = sign * a;
        }
        let (mut col_ptr, mut row_idx, mut vals) = (vec![0], Vec::new(), Vec::new());
        for col in &entries {
            for &(i, v) in col {
                row_idx.push(i);
                vals.push(v);
            }
            col_ptr.push(row_idx.len());
        }
        let data = |slot: &usize| model.vars[*slot].expect("not deleted");
        let zero_one = |slot: &usize| data(slot).kind == VarType::Binary;
        let open = |v: f64| match v.abs() >= OPEN_SIDE {
            true => v.signum() * f64::INFINITY,
            false => v,
        };
        let low = |slot: &usize| match zero_one(slot) {
            true => data(slot).lower.max(0.0),
            false => open(data(slot).lower),
        };
        let high = |slot: &usize| match zero_one(slot) {
            true => data(slot).upper.min(1.0),
            false => open(data(slot).upper),
        };
        Ok(Program {
            model: model.id,
            l: vars.iter().map(low).collect(),
            u: vars.iter().map(high).collect(),
            kind: vars.iter().map(|slot| data(slot).kind).collect(),
            vars,
            rows,
            column,
            row,
            a: SparseCols::from_csc(col_ptr, row_idx, vals),
            c,
            constant: sign * model.objective.constant,
            lower,
            upper,
            shift,
            sign,
        })
    }

    pub(crate) fn var(&self, column: usize) -> Var {
        Var {
            model: self.model,
            slot: self.vars[column],
        }
    }

    pub(crate) fn constr(&self, row: usize) -> Constr {
        Constr {
            model: self.model,
            slot: self.rows[row],
        }
    }

    pub(crate) fn column(&self, v: Var) -> Result<usize, ModelError> {
        place(&self.column, self.model, v.model, v.slot)
    }

    pub(crate) fn row(&self, c: Constr) -> Result<usize, ModelError> {
        place(&self.row, self.model, c.model, c.slot)
    }

    /// The bounds of the column `k`, or of the activity of the row `k - n`.
    pub(crate) fn ends(&self, k: usize) -> (f64, f64) {
        let n = self.vars.len();
        match k.checked_sub(n) {
            None => (self.l[k], self.u[k]),
            Some(i) => (self.lower[i], self.upper[i]),
        }
    }

    /// The value of every row at `x`, without the constant of its body.
    pub(crate) fn activity(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.rows.len()];
        for (j, &v) in x.iter().enumerate() {
            let (rows, vals) = self.a.col(j);
            for (&i, &a) in rows.iter().zip(vals) {
                out[i] += a * v;
            }
        }
        out
    }

    /// The product of `y`, by row, and the column `j`; 0 where it is no more than rounding.
    pub(crate) fn priced(&self, j: usize, y: &[f64]) -> f64 {
        let (v, size, _) = self.a.dot_with_magnitude(j, y);
        match v.abs() <= NOISE * size {
            true => 0.0,
            false => v,
        }
    }
}

fn live<T>(slots: &[Option<T>]) -> Vec<usize> {
    (0..slots.len()).filter(|&s| slots[s].is_some()).collect()
}

fn inverse(slots: &[usize], len: usize) -> Vec<usize> {
    let mut out = vec![usize::MAX; len];
    for (k, &slot) in slots.iter().enumerate() {
        out[slot] = k;
    }
    out
}

fn place(at: &[usize], own: u64, model: u64, slot: usize) -> Result<usize, ModelError> {
    if model != own {
        return Err(ModelError::ForeignHandle);
    }
    match at.get(slot) {
        None => Err(ModelError::ForeignHandle),
        Some(&usize::MAX) => Err(ModelError::DeletedHandle),
        Some(&k) => Ok(k),
    }
}
