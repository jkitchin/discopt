//! Python bindings for the Rust MILP primal heuristics (#2441 step 0).
//!
//! `discopt.heuristics.feasibility_jump` / `trivial_points` call the same code the
//! MILP driver runs before its root LP (`discopt_core::bnb::feas_jump`), and
//! `discopt._heuristic_ledger` reads the driver's per-thread pre-root totals for
//! `solver_stats["heuristics"]`. No point returned here is trusted: the Python
//! caller verifies it on the declared model.

use discopt_core::bnb::feas_jump::{feasibility_jump_rows, trivial_points_rows};
use discopt_core::bnb::milp_driver::{pre_root_heur_totals, set_pre_root_heur_override};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn as_usize(name: &str, a: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    a.as_slice()?
        .iter()
        .map(|&v| {
            usize::try_from(v).map_err(|_| PyValueError::new_err(format!("{name} has {v} < 0")))
        })
        .collect()
}

/// Feasibility Jump on `lo <= A x <= up`, `l <= x <= u` (CSR `A`, `f64` infinities).
/// Returns `(x, effort)` or `None` when it found no point. Shapes are checked
/// here and raise `ValueError`.
#[pyfunction]
#[pyo3(name = "feasibility_jump_rows", signature = (
    row_ptr, row_idx, row_val, lo, up, l, u, c, is_int, start=None, time_limit=None
))]
#[allow(clippy::too_many_arguments)]
pub fn feasibility_jump_rows_py<'py>(
    py: Python<'py>,
    row_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    row_val: PyReadonlyArray1<'py, f64>,
    lo: PyReadonlyArray1<'py, f64>,
    up: PyReadonlyArray1<'py, f64>,
    l: PyReadonlyArray1<'py, f64>,
    u: PyReadonlyArray1<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    is_int: PyReadonlyArray1<'py, bool>,
    start: Option<PyReadonlyArray1<'py, f64>>,
    time_limit: Option<f64>,
) -> PyResult<Option<(Bound<'py, PyArray1<f64>>, usize)>> {
    let rp = as_usize("row_ptr", &row_ptr)?;
    let ri = as_usize("row_idx", &row_idx)?;
    let (rv, lo, up, l, u, c, ii) = (
        row_val.as_slice()?,
        lo.as_slice()?,
        up.as_slice()?,
        l.as_slice()?,
        u.as_slice()?,
        c.as_slice()?,
        is_int.as_slice()?,
    );
    check(&rp, &ri, rv, lo, up, l, u, c, ii)?;
    let st = match &start {
        Some(s) => {
            let s = s.as_slice()?;
            if s.len() != l.len() {
                return Err(PyValueError::new_err(format!(
                    "start has {} entries, expected {}",
                    s.len(),
                    l.len()
                )));
            }
            Some(s.to_vec())
        }
        None => None,
    };
    let deadline = match time_limit {
        Some(t) if !(t >= 0.0 && t.is_finite()) => {
            return Err(PyValueError::new_err(format!(
                "time_limit must be >= 0, got {t}"
            )))
        }
        Some(t) => Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(t)),
        None => None,
    };
    let out = feasibility_jump_rows(&rp, &ri, rv, lo, up, l, u, c, ii, st.as_deref(), deadline);
    Ok(out.map(|(x, effort)| (PyArray1::from_vec(py, x), effort)))
}

/// HiGHS's trivial points (pure-integer models only; otherwise an empty list).
#[pyfunction]
#[pyo3(name = "trivial_points_rows")]
#[allow(clippy::too_many_arguments)]
pub fn trivial_points_rows_py<'py>(
    py: Python<'py>,
    row_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    row_val: PyReadonlyArray1<'py, f64>,
    lo: PyReadonlyArray1<'py, f64>,
    up: PyReadonlyArray1<'py, f64>,
    l: PyReadonlyArray1<'py, f64>,
    u: PyReadonlyArray1<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    is_int: PyReadonlyArray1<'py, bool>,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    let rp = as_usize("row_ptr", &row_ptr)?;
    let ri = as_usize("row_idx", &row_idx)?;
    let (rv, lo, up, l, u, c, ii) = (
        row_val.as_slice()?,
        lo.as_slice()?,
        up.as_slice()?,
        l.as_slice()?,
        u.as_slice()?,
        c.as_slice()?,
        is_int.as_slice()?,
    );
    check(&rp, &ri, rv, lo, up, l, u, c, ii)?;
    Ok(trivial_points_rows(&rp, &ri, rv, lo, up, l, u, c, ii)
        .into_iter()
        .map(|x| PyArray1::from_vec(py, x))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn check(
    rp: &[usize],
    ri: &[usize],
    rv: &[f64],
    lo: &[f64],
    up: &[f64],
    l: &[f64],
    u: &[f64],
    c: &[f64],
    ii: &[bool],
) -> PyResult<()> {
    let (m, n) = (lo.len(), l.len());
    let bad = |msg: &str| Err(PyValueError::new_err(msg.to_string()));
    if up.len() != m || rp.len() != m + 1 {
        return bad("row bounds / row_ptr lengths disagree");
    }
    if u.len() != n || c.len() != n || ii.len() != n {
        return bad("column bounds / objective / integrality lengths disagree");
    }
    if ri.len() != rv.len() || rp[0] != 0 || rp[m] != ri.len() {
        return bad("CSR arrays are inconsistent");
    }
    if rp.windows(2).any(|w| w[0] > w[1]) || ri.iter().any(|&j| j >= n) {
        return bad("CSR row_ptr is decreasing or a column index is out of range");
    }
    if rv.iter().any(|v| !v.is_finite()) || c.iter().any(|v| !v.is_finite()) {
        return bad("matrix and objective entries must be finite");
    }
    Ok(())
}

/// Top-level Rust MILP-driver solves on this thread so far (accumulated; read the
/// difference across a solve). Nonzero means the `milp_*` switches of
/// `Model.solve(heuristics=...)` reached the engine that reads them (#2441).
#[pyfunction]
#[pyo3(name = "milp_driver_top_level_solves")]
pub fn milp_driver_top_level_solves_py() -> usize {
    pre_root_heur_totals().driver_solves
}

/// This thread's MILP-driver pre-root heuristic totals, as a dict (accumulated;
/// read the difference across a solve).
#[pyfunction]
#[pyo3(name = "milp_pre_root_heuristic_totals")]
pub fn milp_pre_root_heuristic_totals_py(
    py: Python<'_>,
) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    let s = pre_root_heur_totals();
    let d = pyo3::types::PyDict::new(py);
    for (name, calls, found, rejected, improvements, wall) in [
        (
            "milp_trivial",
            s.trivial_calls,
            s.trivial_found,
            s.trivial_rejected,
            s.trivial_improvements,
            s.trivial_wall,
        ),
        (
            "milp_feasibility_jump",
            s.fj_calls,
            s.fj_found,
            s.fj_rejected,
            s.fj_improvements,
            s.fj_wall,
        ),
    ] {
        let r = pyo3::types::PyDict::new(py);
        r.set_item("calls", calls)?;
        r.set_item("found", found)?;
        r.set_item("rejected", rejected)?;
        r.set_item("improvements", improvements)?;
        r.set_item("wall", wall)?;
        d.set_item(name, r)?;
    }
    Ok(d)
}

/// Set this thread's MILP pre-root switches `(trivial, feas_jump)`; `None` keeps
/// the `DISCOPT_MILP_TRIVIAL_HEUR` / `DISCOPT_MILP_FEAS_JUMP` default. Returns the
/// previous pair, for the caller to restore.
#[pyfunction]
#[pyo3(name = "set_milp_pre_root_heuristics", signature = (trivial=None, feas_jump=None))]
pub fn set_milp_pre_root_heuristics_py(
    trivial: Option<bool>,
    feas_jump: Option<bool>,
) -> (Option<bool>, Option<bool>) {
    set_pre_root_heur_override(trivial, feas_jump)
}
