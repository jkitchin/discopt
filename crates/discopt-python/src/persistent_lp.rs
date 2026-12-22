//! `PersistentLp` pyclass: one LP re-solved for a sequence of objectives (#2676). The
//! logic, and the contract on its `infeasible` verdict, are in
//! `discopt_core::lp::simplex::persistent`; this file only marshals.

use discopt_core::lp::simplex::{LpStatus, PersistentLp as CoreLp, SparseCols};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::lp_bindings::{
    build_extended_basis, check_box_not_nan, parse_deadline, warm_lp_options,
};

#[pyclass(name = "PersistentLp", module = "discopt._rust")]
pub struct PyPersistentLp {
    m: usize,
    n: usize,
    inner: CoreLp,
}

#[pymethods]
impl PyPersistentLp {
    /// `A x = b` in CSC (`m` x `n`, the logical columns included), `lb <= x <= ub`
    /// with `1e20` for infinity.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: usize,
        n: usize,
        col_ptr: PyReadonlyArray1<'_, i64>,
        row_idx: PyReadonlyArray1<'_, i64>,
        vals: PyReadonlyArray1<'_, f64>,
        b: PyReadonlyArray1<'_, f64>,
        lb: PyReadonlyArray1<'_, f64>,
        ub: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let (cp, ri, v) = (col_ptr.as_slice()?, row_idx.as_slice()?, vals.as_slice()?);
        let (b, lb, ub) = (b.as_slice()?, lb.as_slice()?, ub.as_slice()?);
        if cp.len() != n + 1
            || cp[0] != 0
            || cp.windows(2).any(|w| w[1] < w[0])
            || cp[n] as usize != v.len()
            || ri.len() != v.len()
        {
            return Err(PyValueError::new_err(
                "PersistentLp: col_ptr must be non-decreasing, of length n+1, from 0 to \
                 the length of row_idx and vals",
            ));
        }
        if ri.iter().any(|&r| r < 0 || r as usize >= m) {
            return Err(PyValueError::new_err(
                "PersistentLp: row index out of range",
            ));
        }
        if b.len() != m || lb.len() != n || ub.len() != n {
            return Err(PyValueError::new_err(
                "PersistentLp: b must have length m, lb and ub length n",
            ));
        }
        check_box_not_nan(lb, ub)?;
        let a = SparseCols::from_csc(
            cp.iter().map(|&x| x as usize).collect(),
            ri.iter().map(|&x| x as usize).collect(),
            v.to_vec(),
        );
        Ok(Self {
            m,
            n,
            inner: CoreLp::new(a, m, n, b, lb, ub),
        })
    }

    /// Solve for the costs `c`: `(status, x, obj, iters)`, with the GIL released.
    #[pyo3(signature = (c, time_limit_s=None, tol=1e-9, max_iter=100_000))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        c: PyReadonlyArray1<'py, f64>,
        time_limit_s: Option<f64>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<(&'static str, Bound<'py, PyArray1<f64>>, f64, usize)> {
        let c = c.as_slice()?;
        if c.len() != self.n || c.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "PersistentLp.solve: c must be finite, of length n",
            ));
        }
        let opts = warm_lp_options(tol, max_iter, parse_deadline(time_limit_s)?, false);
        let inner = &mut self.inner;
        let sol = py.allow_threads(move || inner.solve(c, &opts));
        let status = match sol.status {
            LpStatus::Optimal => "optimal",
            LpStatus::Infeasible => "infeasible",
            LpStatus::Unbounded => "unbounded",
            LpStatus::IterLimit => "iter_limit",
            LpStatus::Numerical => "numerical",
        };
        Ok((status, PyArray1::from_vec(py, sol.x), sol.obj, sol.iters))
    }

    /// Start the next solve from `(col_status, basic_vars)`. `False`, and nothing
    /// changes, when it does not have this LP's shape.
    fn set_basis(
        &mut self,
        col_status: PyReadonlyArray1<'_, i8>,
        basic_vars: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<bool> {
        let (cs, bv) = (col_status.as_slice()?, basic_vars.as_slice()?);
        if cs.len() != self.n || bv.len() != self.m {
            return Ok(false);
        }
        Ok(match build_extended_basis(cs, bv, self.n, self.m) {
            Some(basis) => {
                self.inner.set_basis(basis);
                true
            }
            None => false,
        })
    }

    /// Start the next solve from column statuses alone (length `n`; 1 = basic), which
    /// need not mark `m` columns basic: the set is completed to a basis. `False`, and
    /// nothing changes, when that fails.
    fn set_start_statuses(&mut self, col_status: PyReadonlyArray1<'_, i8>) -> PyResult<bool> {
        Ok(self.inner.set_start_statuses(col_status.as_slice()?))
    }

    /// `(col_status, basic_vars)` of the last optimal basis, or `None`.
    #[allow(clippy::type_complexity)]
    fn basis<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<(Bound<'py, PyArray1<i8>>, Bound<'py, PyArray1<i64>>)> {
        self.inner.basis().map(|b| {
            (
                PyArray1::from_slice(py, &b.col_status),
                PyArray1::from_vec(py, b.basic_vars.iter().map(|&v| v as i64).collect()),
            )
        })
    }

    /// `(solves decided from the kept factorization, solves by the general route)`.
    fn counts(&self) -> (usize, usize) {
        self.inner.counts()
    }
}
