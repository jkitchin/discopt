//! PyO3 binding for the Python-free solver, `discopt-solver` (#2610).
//!
//! Built with the `solver` feature, which every maturin build turns on; it is a feature
//! because that crate links POUNCE, which needs a newer Rust than the rest of the
//! extension. `Model.solve(solver="rust")` calls it, and so does a default `Model.solve()`
//! for linear, convex and nonconvex models with integers and nonconvex ones without
//! (`DISCOPT_LINEAR_CRATE`, `DISCOPT_CONVEX_CRATE`, `DISCOPT_SPATIAL_CRATE`).

use crate::expr_bindings::PyModelRepr;
use discopt_core::clock::Instant;
use discopt_core::expr::ModelRepr;
use discopt_solver::{
    is_rounded, solve, solve_convex_once, solve_geometric, solve_if_convex, solve_lp, BuildRefusal,
    Duals, FirstPoint, Log, OnePoint, PointFinder, Solution, SolveOptions,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Time between two looks at Python's signals, so Ctrl-C ends the search.
const SIGNALS_EVERY: Duration = Duration::from_millis(50);

/// Set when its owner is dropped, on a panic too.
struct Ended<'a>(&'a (Mutex<bool>, Condvar));

impl Drop for Ended<'_> {
    fn drop(&mut self) {
        *self.0 .0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0 .1.notify_all();
    }
}

/// Whether adding up the like terms of `repr` in floating point makes another model of it.
#[pyfunction]
pub fn is_rounded_py(py: Python<'_>, repr: &PyModelRepr) -> bool {
    let model = repr.model();
    py.allow_threads(|| is_rounded(model))
}

/// Solve `repr` with the Rust solver.
///
/// Returns a dict with `status`, `method`, `x`, `objective`, `bound`, `nodes`,
/// `local_calls`, `rejected_points` and `first_point_s`, the seconds until there was a point. Raises `ValueError` naming what a refused model
/// holds. `log` is called with each line of the search's progress, and `finder` without
/// arguments if a spatial search has no point after a while; it returns one, or `None`.
/// `switched` is for a model whose rows stand for conditions that an integer switches on.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, threads=1, start=None, log=None, finder=None, switched=false))]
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
    log: Option<PyObject>,
    finder: Option<PyObject>,
    switched: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let interrupt = Arc::new(AtomicBool::new(false));
    let (began, first) = (Instant::now(), FirstPoint::default());
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        threads,
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        interrupt: Some(interrupt.clone()),
        first_point: Some(first.clone()),
        log: log.map(lines_to),
        finder: finder.map(points_from),
        switched,
        ..SolveOptions::default()
    };
    let s = watched(py, repr, &interrupt, |model| solve(model, &opts))?;
    as_dict(py, s, began, &first)
}

/// Solve `repr` with the Rust solver's convex method if it is proven convex.
///
/// `None` when it is not proven so within `prove_time_s`, or when that is not the method
/// for it (a linear model, products with 0/1 variables only); otherwise the dict of
/// [`solve_model_py`]. `log` is called with each line of the search's progress.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, prove_time_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, threads=1, start=None, log=None, switched=false))]
#[allow(clippy::too_many_arguments)]
pub fn solve_if_convex_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
    prove_time_s: Option<f64>,
    rel_gap: f64,
    abs_gap: f64,
    max_nodes: Option<usize>,
    threads: usize,
    start: Option<PyReadonlyArray1<'py, f64>>,
    log: Option<PyObject>,
    switched: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let interrupt = Arc::new(AtomicBool::new(false));
    let (began, first) = (Instant::now(), FirstPoint::default());
    let prove_time = prove_time_s.map(seconds).transpose()?.flatten();
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        threads,
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        interrupt: Some(interrupt.clone()),
        first_point: Some(first.clone()),
        log: log.map(lines_to),
        switched,
        ..SolveOptions::default()
    };
    let found = watched(py, repr, &interrupt, |model| {
        solve_if_convex(model, &opts, prove_time)
    })?;
    found.map(|s| as_dict(py, s, began, &first)).transpose()
}

/// Solve `repr`, a continuous model, by one local solve if it is proven convex.
///
/// `None` when it is not proven so within `prove_time_s`, or when the solve does not close
/// it; otherwise the dict of [`solve_model_py`] and, of that solve, `rows`, `lower` and
/// `upper`, the multipliers of the scalar constraints and of the bounds, for the objective as
/// it is minimised; `kkt`, its residuals; and `report`, POUNCE's document of it as JSON.
/// `from_duals` is `(rows, lower, upper, barrier)` of an earlier solve, to begin with.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, prove_time_s=None, rel_gap=1e-4, abs_gap=1e-6, start=None, from_duals=None, log=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn solve_convex_once_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
    prove_time_s: Option<f64>,
    rel_gap: f64,
    abs_gap: f64,
    start: Option<PyReadonlyArray1<'py, f64>>,
    from_duals: Option<(Vec<f64>, Vec<f64>, Vec<f64>, Option<f64>)>,
    log: Option<PyObject>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let interrupt = Arc::new(AtomicBool::new(false));
    let began = Instant::now();
    let prove_time = prove_time_s.map(seconds).transpose()?.flatten();
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        interrupt: Some(interrupt.clone()),
        log: log.map(lines_to),
        ..SolveOptions::default()
    };
    let from = from_duals.map(|(rows, lower, upper, barrier)| Duals {
        rows,
        lower,
        upper,
        barrier,
    });
    let found = watched(py, repr, &interrupt, |model| {
        solve_convex_once(model, &opts, prove_time, from.as_ref())
    })?;
    let Some(OnePoint { solution, run }) = found else {
        return Ok(None);
    };
    let out = as_dict(py, solution, began, &FirstPoint::default())?;
    let kkt = PyDict::new(py);
    let s = &run.stats;
    for (name, value) in [
        ("primal_infeasibility", s.final_constr_viol),
        ("dual_infeasibility", s.final_dual_inf),
        ("complementarity", s.final_compl),
        ("kkt_error", s.final_kkt_error),
        (
            "primal_infeasibility_unscaled",
            s.final_unscaled_constr_viol,
        ),
        ("dual_infeasibility_unscaled", s.final_unscaled_dual_inf),
        ("complementarity_unscaled", s.final_unscaled_compl),
        ("kkt_error_unscaled", s.final_unscaled_kkt_error),
    ] {
        kkt.set_item(name, value)?;
    }
    if let Some(mu) = run.duals.barrier {
        kkt.set_item("barrier_parameter", mu)?;
    }
    out.set_item("kkt", kkt)?;
    out.set_item("rows", PyArray1::from_vec(py, run.duals.rows))?;
    out.set_item("lower", PyArray1::from_vec(py, run.duals.lower))?;
    out.set_item("upper", PyArray1::from_vec(py, run.duals.upper))?;
    out.set_item("report", run.report)?;
    Ok(Some(out))
}

/// Solve `repr`, a linear program, by the simplex method.
///
/// `None` when it is not one or a check of the answer fails; otherwise the dict of
/// [`solve_model_py`] and `rows` and `reduced`, the duals of the scalar constraints and the
/// reduced costs of the variables for the objective as it is minimised, empty without an
/// optimal point; and `pivots`.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6))]
pub fn solve_lp_model_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
    rel_gap: f64,
    abs_gap: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let interrupt = Arc::new(AtomicBool::new(false));
    let began = Instant::now();
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        interrupt: Some(interrupt.clone()),
        ..SolveOptions::default()
    };
    let found = watched(py, repr, &interrupt, |model| solve_lp(model, &opts))?;
    let Some(vertex) = found else {
        return Ok(None);
    };
    let out = as_dict(py, vertex.solution, began, &FirstPoint::default())?;
    out.set_item("rows", PyArray1::from_vec(py, vertex.rows))?;
    out.set_item("reduced", PyArray1::from_vec(py, vertex.reduced))?;
    out.set_item("pivots", vertex.pivots)?;
    Ok(Some(out))
}

/// Solve `repr`, a continuous geometric program, in the logarithms of its variables.
///
/// `None` when it is not one; otherwise the dict of [`solve_model_py`].
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, start=None, log=None))]
#[allow(clippy::too_many_arguments)]
pub fn solve_geometric_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
    rel_gap: f64,
    abs_gap: f64,
    max_nodes: Option<usize>,
    start: Option<PyReadonlyArray1<'py, f64>>,
    log: Option<PyObject>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let interrupt = Arc::new(AtomicBool::new(false));
    let (began, first) = (Instant::now(), FirstPoint::default());
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        interrupt: Some(interrupt.clone()),
        first_point: Some(first.clone()),
        log: log.map(lines_to),
        ..SolveOptions::default()
    };
    let found = watched(py, repr, &interrupt, |model| solve_geometric(model, &opts))?;
    found.map(|s| as_dict(py, s, began, &first)).transpose()
}

/// Whether a polynomial of `repr` has a product that no box makes convex. `False` says
/// nothing.
#[pyfunction]
pub fn plainly_nonconvex_py(py: Python<'_>, repr: &PyModelRepr) -> bool {
    let model = repr.model();
    py.allow_threads(|| discopt_solver::plainly_nonconvex(model))
}

/// A finder that calls `f`. An exception in it is reported and is no point.
fn points_from(f: PyObject) -> PointFinder {
    PointFinder::new(move || {
        Python::with_gil(|py| {
            let x = f.call0(py).and_then(|x| x.extract::<Option<Vec<f64>>>(py));
            x.unwrap_or_else(|e| {
                e.write_unraisable(py, None);
                None
            })
        })
    })
}

/// A log that calls `f` with each line.
fn lines_to(f: PyObject) -> Log {
    Log::new(move |line| {
        // The caller's thread holds no lock while it waits for the search.
        Python::with_gil(|py| {
            if let Err(e) = f.call1(py, (line,)) {
                e.write_unraisable(py, None);
            }
        })
    })
}

/// A limit of more seconds than this (30 years) is none: `inf` is no `Duration`, and an
/// `Instant` so far ahead would overflow.
const NO_LIMIT_S: f64 = 1e9;

/// The time limit of `t` seconds, `None` for no limit.
fn seconds(t: f64) -> PyResult<Option<Duration>> {
    if t > NO_LIMIT_S {
        return Ok(None);
    }
    let limit = Duration::try_from_secs_f64(t);
    (limit.map(Some)).map_err(|e| PyValueError::new_err(format!("time limit: {e}")))
}

/// `work` on the model of `repr` in a thread of its own, while this one looks at Python's
/// signals and raises `interrupt` on one.
fn watched<T: Send>(
    py: Python<'_>,
    repr: &PyModelRepr,
    interrupt: &AtomicBool,
    work: impl FnOnce(&ModelRepr) -> Result<T, BuildRefusal> + Send,
) -> PyResult<T> {
    if repr.has_complementarities() {
        // They stand beside the model: solving it would drop them.
        return Err(PyValueError::new_err("complementarity: lower it first"));
    }
    let model = repr.model();
    let work = move || work(model).map_err(|e| e.to_string());
    // Pyodide has no threads: there the search runs on this one, without Ctrl-C.
    let threads = discopt_core::parallel::threads_available();
    let ended = (Mutex::new(false), Condvar::new());
    let ended = &ended;
    let answer = std::thread::scope(|scope| -> PyResult<_> {
        if !threads {
            return Ok(work());
        }
        let search = scope.spawn(move || {
            let _ended = Ended(ended);
            work()
        });
        let mut raised = None;
        // The end of the search wakes it: many models are solved, or not proven convex, in
        // a few ms.
        while !py.allow_threads(|| {
            let open = ended.0.lock().unwrap_or_else(|e| e.into_inner());
            let look = ended.1.wait_timeout_while(open, SIGNALS_EVERY, |e| !*e);
            *look.unwrap_or_else(|e| e.into_inner()).0
        }) {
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
    answer.map_err(PyValueError::new_err)
}

fn as_dict<'py>(
    py: Python<'py>,
    s: Solution,
    began: Instant,
    first: &FirstPoint,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    // A method that notes no point, such as an elimination, has its first one at its end.
    let since = (s.x.as_ref()).map(|_| first.at().map_or(began.elapsed(), |t| t - began));
    out.set_item("first_point_s", since.map(|t| t.as_secs_f64()))?;
    out.set_item("status", s.status.name())?;
    out.set_item("method", s.method.name())?;
    out.set_item("x", s.x.map(|x| PyArray1::from_vec(py, x)))?;
    out.set_item("objective", s.objective)?;
    out.set_item("bound", s.bound)?;
    out.set_item("root_bound", s.root_bound)?;
    out.set_item("infeasible_how", s.infeasible_how)?;
    out.set_item("refuted", s.refuted.map(|m| m.name()))?;
    out.set_item("nodes", s.nodes)?;
    out.set_item("local_calls", s.local_calls)?;
    out.set_item("rejected_points", s.rejected_points)?;
    Ok(out)
}
