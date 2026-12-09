//! Native row store for the Python factorable relaxation build (#2469).
//!
//! `uniform_relax._Builder` used to keep its LP rows as a Python list of
//! `({col: coeff}, rhs)` tuples and emitted each product's 4 McCormick rows in a
//! Python loop. On the kernel build of a 100k-product model that loop was a third
//! of the build. [`PyRowBuffer`] keeps the rows in flat vectors and builds the
//! McCormick rows natively through
//! [`discopt_core::bnb::mccormick_patch::bilinear_linform_row_outcomes`], the same
//! core the spatial kernel regenerates them with per node box.
//!
//! The buffer is bound-neutral by construction: every check and every float is the
//! one `_Builder.add_row` / `_emit_mccormick` computed, in the same order, and
//! `test_2469_row_buffer.py` compares it with the Python reference bit for bit.

use numpy::PyArray1;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use discopt_core::bnb::mccormick_patch::{bilinear_linform_row_outcomes, py_finite, LinformRow};

/// Rows of a relaxation under construction, `cols . vals <= rhs` each, in order.
#[pyclass(module = "discopt._rust")]
pub struct PyRowBuffer {
    /// Row `r` holds entries `starts[r]..starts[r + 1]`.
    starts: Vec<usize>,
    cols: Vec<i64>,
    vals: Vec<f64>,
    rhs: Vec<f64>,
    /// Outcomes of the last `mccormick` call that did not push all 4 rows.
    pending: Vec<LinformRow>,
}

impl PyRowBuffer {
    fn push_row(&mut self, cols: &[usize], vals: &[f64], rhs: f64) {
        // `_Builder.add_row` keeps only the nonzero coefficients.
        for (&c, &v) in cols.iter().zip(vals) {
            if v != 0.0 {
                self.cols.push(c as i64);
                self.vals.push(v);
            }
        }
        self.rhs.push(rhs);
        self.starts.push(self.cols.len());
    }
}

fn dict_items(d: &Bound<'_, PyDict>) -> PyResult<(Vec<usize>, Vec<f64>)> {
    let mut cols = Vec::with_capacity(d.len());
    let mut vals = Vec::with_capacity(d.len());
    for (k, v) in d.iter() {
        cols.push(k.extract::<usize>()?);
        vals.push(v.extract::<f64>()?);
    }
    Ok((cols, vals))
}

#[pymethods]
impl PyRowBuffer {
    #[new]
    fn new() -> Self {
        PyRowBuffer {
            starts: vec![0],
            cols: Vec::new(),
            vals: Vec::new(),
            rhs: Vec::new(),
            pending: Vec::new(),
        }
    }

    fn __len__(&self) -> usize {
        self.rhs.len()
    }

    fn __bool__(&self) -> bool {
        !self.rhs.is_empty()
    }

    /// An empty `0 <= 0` row: a held slot (`skip_row` / `skip_tangent_row`).
    fn push_empty(&mut self) {
        self.rhs.push(0.0);
        self.starts.push(self.cols.len());
    }

    /// `_Builder.add_row`: push `coeffs . x <= rhs` and return True, or push
    /// nothing and return False when the rhs or any coefficient is not finite or
    /// reaches `_BIG` (the caller then holds the slot as `skip_row` does).
    fn push_dict(&mut self, coeffs: &Bound<'_, PyDict>, rhs: f64) -> PyResult<bool> {
        let (cols, vals) = dict_items(coeffs)?;
        if !py_finite(rhs) || vals.iter().any(|&v| !py_finite(v)) {
            return Ok(false);
        }
        self.push_row(&cols, &vals, rhs);
        Ok(true)
    }

    /// The 4 McCormick rows of `w = A*B` (`_emit_mccormick`), `A = a_const + a`
    /// and `B = b_const + b` with `a`/`b` the forms' `{col: coeff}` dicts, over the
    /// enclosures `[a_lo, a_hi]`, `[b_lo, b_hi]`.
    ///
    /// Pushes all 4 and returns None when every row is usable. Otherwise pushes
    /// nothing and returns one code per row, `0` usable, `1` spec not finite,
    /// `2` payload dropped; the caller then pushes the usable ones with
    /// `push_pending(k)` and holds the others' slots as its flags say.
    #[allow(clippy::too_many_arguments)]
    fn mccormick(
        &mut self,
        w: usize,
        a: &Bound<'_, PyDict>,
        a_const: f64,
        b: &Bound<'_, PyDict>,
        b_const: f64,
        a_lo: f64,
        a_hi: f64,
        b_lo: f64,
        b_hi: f64,
        guard: bool,
    ) -> PyResult<Option<Vec<u8>>> {
        let (a_cols, a_vals) = dict_items(a)?;
        let (b_cols, b_vals) = dict_items(b)?;
        let rows = bilinear_linform_row_outcomes(
            &a_cols,
            &a_vals,
            a_const,
            &b_cols,
            &b_vals,
            b_const,
            w,
            (a_lo, a_hi),
            (b_lo, b_hi),
            guard,
        );
        if rows.iter().all(|r| matches!(r, LinformRow::Row(..))) {
            for r in &rows {
                if let LinformRow::Row(cols, vals, rhs) = r {
                    self.push_row(cols, vals, *rhs);
                }
            }
            self.pending.clear();
            return Ok(None);
        }
        let codes = rows
            .iter()
            .map(|r| match r {
                LinformRow::Row(..) => 0u8,
                LinformRow::SpecSkipped => 1,
                LinformRow::Dropped => 2,
            })
            .collect();
        self.pending = rows.to_vec();
        Ok(Some(codes))
    }

    /// Push usable row `k` of the last `mccormick` call that returned codes.
    fn push_pending(&mut self, k: usize) -> PyResult<()> {
        match self.pending.get(k).cloned() {
            Some(LinformRow::Row(cols, vals, rhs)) => {
                self.push_row(&cols, &vals, rhs);
                Ok(())
            }
            _ => Err(PyIndexError::new_err(format!("no usable pending row {k}"))),
        }
    }

    /// Row `r` as `({col: coeff}, rhs)`, the old list entry.
    fn row<'py>(&self, py: Python<'py>, r: usize) -> PyResult<(Bound<'py, PyDict>, f64)> {
        if r >= self.rhs.len() {
            return Err(PyIndexError::new_err(format!("row {r} out of range")));
        }
        let d = PyDict::new(py);
        for k in self.starts[r]..self.starts[r + 1] {
            d.set_item(self.cols[k], self.vals[k])?;
        }
        Ok((d, self.rhs[r]))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, r: isize) -> PyResult<(Bound<'py, PyDict>, f64)> {
        let n = self.rhs.len() as isize;
        let i = if r < 0 { r + n } else { r };
        if i < 0 {
            return Err(PyIndexError::new_err(format!("row {r} out of range")));
        }
        self.row(py, i as usize)
    }

    /// Iterate the rows as `({col: coeff}, rhs)` (a materialized snapshot).
    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let rows = (0..self.rhs.len())
            .map(|r| self.row(py, r))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(pyo3::types::PyList::new(py, rows)?
            .as_any()
            .try_iter()?
            .into_any())
    }

    /// The rows in triplet form: `(row_idx, col_idx, data, rhs)` arrays.
    #[allow(clippy::type_complexity)]
    fn triplets<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ) {
        let mut row_idx = Vec::with_capacity(self.cols.len());
        for r in 0..self.rhs.len() {
            for _ in self.starts[r]..self.starts[r + 1] {
                row_idx.push(r as i64);
            }
        }
        (
            PyArray1::from_vec(py, row_idx),
            PyArray1::from_slice(py, &self.cols),
            PyArray1::from_slice(py, &self.vals),
            PyArray1::from_slice(py, &self.rhs),
        )
    }
}
