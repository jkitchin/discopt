//! Python binding for the a-priori first-factorization estimate (#2476).
//!
//! `discopt.solvers.nlp_pounce` calls it before handing a budgeted NLP to
//! POUNCE; see `discopt_core::kkt_work` for what is estimated and why.

use discopt_core::kkt_work::{ipm_kkt_work, KktWorkError};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn as_usize(name: &str, a: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    a.as_slice()?
        .iter()
        .map(|&v| {
            usize::try_from(v).map_err(|_| PyValueError::new_err(format!("{name} has {v} < 0")))
        })
        .collect()
}

/// FERAL's symbolic estimate of the first full-space KKT factorization of an
/// NLP: a dict with `dim`, `nnz`, `factor_flops`, `factor_nnz`, `peak_bytes`,
/// `max_front_rows`. `fixed` marks fixed columns, `is_eq` equality rows.
/// Raises `ValueError` on a malformed structure and `RuntimeError` when the
/// analysis itself fails.
#[pyfunction]
#[pyo3(name = "ipm_kkt_work")]
pub fn ipm_kkt_work_py<'py>(
    py: Python<'py>,
    fixed: PyReadonlyArray1<'py, bool>,
    is_eq: PyReadonlyArray1<'py, bool>,
    jac_rows: PyReadonlyArray1<'py, i64>,
    jac_cols: PyReadonlyArray1<'py, i64>,
    hess_rows: PyReadonlyArray1<'py, i64>,
    hess_cols: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let fixed = fixed.as_slice()?.to_vec();
    let is_eq = is_eq.as_slice()?.to_vec();
    let jr = as_usize("jac_rows", &jac_rows)?;
    let jc = as_usize("jac_cols", &jac_cols)?;
    let hr = as_usize("hess_rows", &hess_rows)?;
    let hc = as_usize("hess_cols", &hess_cols)?;
    let w = py
        .allow_threads(|| ipm_kkt_work(&fixed, &is_eq, &jr, &jc, &hr, &hc))
        .map_err(|e| match e {
            KktWorkError::InvalidInput(s) => PyValueError::new_err(s),
            KktWorkError::Analysis(s) => PyRuntimeError::new_err(s),
        })?;
    let d = PyDict::new(py);
    d.set_item("dim", w.dim)?;
    d.set_item("nnz", w.nnz)?;
    d.set_item("factor_flops", w.factor_flops)?;
    d.set_item("factor_nnz", w.factor_nnz)?;
    d.set_item("peak_bytes", w.peak_bytes)?;
    d.set_item("max_front_rows", w.max_front_rows)?;
    Ok(d)
}
