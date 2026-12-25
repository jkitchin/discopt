//! PyO3 binding for the Python-free solver, `discopt-solver` (#2610).
//!
//! Built with the `solver` feature, which every maturin build turns on; it is a feature
//! because that crate links POUNCE, which needs a newer Rust than the rest of the
//! extension. `Model.solve(solver="rust")` is its one caller.

use crate::expr_bindings::PyModelRepr;
use discopt_solver::{solve, SolveOptions};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Time between two looks at Python's signals, so Ctrl-C ends the search.
const SIGNALS_EVERY: Duration = Duration::from_millis(50);

/// Solve `repr` with the Rust solver.
///
/// Returns a dict with `status`, `method`, `x`, `objective`, `bound`, `nodes`,
/// `local_calls` and `rejected_points`. Raises `ValueError` naming what a refused model
/// holds.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, threads=1, start=None))]
#[allow(clippy::too_many_arguments)]
pub fn solve_model_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
    rel_gap: f64,
    abs_gap: f64,
    max_nodes: Option<usize>,
    threads: usize,
    start: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let limit = |t: f64| {
        Duration::try_from_secs_f64(t)
            .map_err(|e| PyValueError::new_err(format!("time limit: {e}")))
    };
    let interrupt = Arc::new(AtomicBool::new(false));
    let opts = SolveOptions {
        time_limit: time_limit_s.map(limit).transpose()?,
        rel_gap,
        abs_gap,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        threads,
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        interrupt: Some(interrupt.clone()),
        ..SolveOptions::default()
    };
    if repr.has_complementarities() {
        // They stand beside the model: solving it would drop them.
        return Err(PyValueError::new_err("complementarity: lower it first"));
    }
    let model = repr.model();
    let work = move || solve(model, &opts).map_err(|e| e.to_string());
    // Pyodide has no threads: there the search runs on this one, without Ctrl-C.
    let threads = discopt_core::parallel::threads_available();
    let answer = std::thread::scope(|scope| -> PyResult<_> {
        if !threads {
            return Ok(work());
        }
        let search = scope.spawn(work);
        let mut raised = None;
        while !search.is_finished() {
            py.allow_threads(|| std::thread::park_timeout(SIGNALS_EVERY));
            if raised.is_none() {
                if let Err(e) = py.check_signals() {
                    interrupt.store(true, Ordering::Relaxed);
                    raised = Some(e);
                }
            }
        }
        let answer = search
            .join()
            .map_err(|_| PyRuntimeError::new_err("the Rust solver panicked"))?;
        raised.map_or(Ok(answer), Err)
    })?;
    let s = answer.map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("status", s.status.name())?;
    out.set_item("method", s.method.name())?;
    out.set_item("x", s.x.map(|x| PyArray1::from_vec(py, x)))?;
    out.set_item("objective", s.objective)?;
    out.set_item("bound", s.bound)?;
    out.set_item("nodes", s.nodes)?;
    out.set_item("local_calls", s.local_calls)?;
    out.set_item("rejected_points", s.rejected_points)?;
    Ok(out)
}
