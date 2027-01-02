//! PyO3 binding for the Python-free solver, `discopt-solver` (#2610).
//!
//! Built with the `solver` feature, which every maturin build turns on; it is a feature
//! because that crate links POUNCE, which needs a newer Rust than the rest of the
//! extension. `Model.solve(solver="rust")` calls it, and so does every default
//! `Model.solve()` and `solve_model` call that uses no Python-only feature; the crate's
//! answer is final.

use crate::debug_bindings::{left, Bridge, Calls, Job};
use crate::expr_bindings::PyModelRepr;
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::spatial_solve::root_box;
use discopt_core::clock::Instant;
use discopt_core::debug::stands_as_it_is;
use discopt_core::expr::{ModelRepr, VarInfo};
use discopt_core::tally::{self, Counts, Tally};
use discopt_solver::debug::{Ended as Over, Report};
use discopt_solver::{
    cut_at_nodes, is_rounded, solve, solve_convex_once, solve_geometric, solve_if_convex,
    solve_judged, solve_lp, watch_nodes, BuildRefusal, Caller, CutNode, CutReport, Duals,
    FirstPoint, Log, NodeDone, OnePoint, PointFinder, Row, SoFar, Solution, SolveOptions,
    SolveStatus, Verdict, Vertex,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyKeyboardInterrupt, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::borrow::Cow;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Time between two looks at Python's signals, so Ctrl-C ends the search.
const SIGNALS_EVERY: Duration = Duration::from_millis(50);

/// Whether adding up the like terms of `repr` in floating point makes another model of it.
#[pyfunction]
pub fn is_rounded_py(py: Python<'_>, repr: &PyModelRepr) -> bool {
    let model = repr.model();
    py.allow_threads(|| is_rounded(model))
}

/// Solve `repr` with the Rust solver.
///
/// Returns a dict with `status`, `method`, `x`, `objective`, `bound`, `root_bound`, `nodes`,
/// `local_calls`, `local_improvements`, `rejected_points`, and the seconds until there was a point,
/// `first_point_s`, and until `root_bound` was known, `root_time_s`. Raises `ValueError`
/// naming what a refused model holds. `log` is called with each line of the search's
/// progress, and `finder` without arguments if a spatial search has no point after a while;
/// it returns one, or `None`.
/// `switched` is for a model whose rows stand for conditions that an integer switches on, and
/// `others_follow` for a caller with another method for a model that this one refuses. Without
/// `shrink` the model is searched as it is, for a caller that has made it smaller already.
///
/// `debug` is a `discopt.debug._crate.Bridge`. The dict has what is left of its session in
/// `debug` then.
///
/// `on_node` is called after each node of the tree whose relaxation has a point, with the
/// nodes so far, the bound, the value of the best point (either may be `None`), the bound of
/// the node and the point of its relaxation: all for the model of `repr`, whatever form of it
/// is searched. An exception in it ends the solve and is raised here.
///
/// `on_point` is asked about each point of the model that is better than those before it, with
/// the nodes so far, the bound, the value of the best point that was kept, the value of this one
/// (each of the three may be `None`) and the point. It returns `True` to keep it, `False` to
/// refuse it, or rows `(columns, coefficients, lower, upper)` that every solution keeps, of which
/// it breaks one; `writes_rows` says that it may do that. `None` refuses it as well, but then
/// nothing better than its value is proven. The answer is then the best point that is kept, and
/// the dict has `refused`, the number of the others, and `left_out`, whether the search left
/// open what a refusal says of other points with the same integers, or got a `None`. An
/// exception is as in `on_node`.
///
/// `on_cut` is called at each node of the tree whose relaxation has a point that may lead to a
/// better one, and again while its rows move that point: with the number of the node, the point,
/// the lower and the upper bounds of the node's box, the bound of the node, the nodes so far, the
/// bound and the value of the best point (each of the last four but the third may be `None`). It
/// returns rows as `on_point` does, which every solution keeps. The dict has `cuts` then: how
/// often it was `asked`, its `rows`, the `checks` of a row with a solution, the rows that are
/// `unchecked`, whether that there is no solution was `confirmed` without the rows, and
/// `excluded`, `None` or a solution that a row leaves out, by how much, and the row. That ends
/// the solve, and its answer is worth nothing. An exception is as in `on_node`.
///
/// `deterministic` is the option of the same name of `discopt_solver::Model`: the path of
/// the search no longer depends on the machine's speed, and `time_limit_s` alone is read
/// from the clock.
///
/// `one_thread` keeps the whole solve on one, its factorizations too, and `threads` is about
/// the tree alone: its default is not what a user asked for.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, threads=1, start=None, log=None, finder=None, switched=false, others_follow=false, shrink=true, debug=None, on_node=None, on_point=None, writes_rows=false, on_cut=None, deterministic=false, one_thread=false))]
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
    others_follow: bool,
    shrink: bool,
    debug: Option<Bound<'py, PyAny>>,
    on_node: Option<PyObject>,
    on_point: Option<PyObject>,
    writes_rows: bool,
    on_cut: Option<PyObject>,
    deterministic: bool,
    one_thread: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        threads,
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        log: log.map(lines_to),
        finder: finder.map(points_from),
        switched,
        others_follow,
        deterministic,
        one_thread,
        ..SolveOptions::default()
    };
    opts.extra.shrink = shrink;
    let by = |model: &ModelRepr, opts: &SolveOptions| solve(model, opts).map(Some);
    let told = Told {
        on_node,
        on_point,
        writes_rows,
        on_cut,
    };
    let out = told.answered(py, repr, opts, debug, by)?;
    out.ok_or_else(|| PyRuntimeError::new_err("the solve gave no answer"))
}

/// Solve `repr` with the Rust solver's convex method if it is proven convex.
///
/// `None` when it is not proven so within `prove_time_s`, or when that is not the method
/// for it (a linear model, products with 0/1 variables only); otherwise the dict of
/// [`solve_model_py`]. `log` is called with each line of the search's progress. `debug`,
/// `on_node`, `on_point` and `on_cut` are as there, and hear of nothing if the answer is `None`;
/// the last two do not go together.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, prove_time_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, threads=1, start=None, log=None, switched=false, debug=None, on_node=None, on_point=None, writes_rows=false, on_cut=None, deterministic=false, one_thread=false))]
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
    debug: Option<Bound<'py, PyAny>>,
    on_node: Option<PyObject>,
    on_point: Option<PyObject>,
    writes_rows: bool,
    on_cut: Option<PyObject>,
    deterministic: bool,
    one_thread: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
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
        log: log.map(lines_to),
        switched,
        deterministic,
        one_thread,
        ..SolveOptions::default()
    };
    if on_point.is_some() && on_cut.is_some() {
        // [`solve_judged`] would not ask for a proof.
        return Err(PyValueError::new_err(
            "on_point and on_cut: use solve_model_py",
        ));
    }
    let by = |model: &ModelRepr, opts: &SolveOptions| solve_if_convex(model, opts, prove_time);
    let told = Told {
        on_node,
        on_point,
        writes_rows,
        on_cut,
    };
    told.answered(py, repr, opts, debug, by)
}

/// Who is called while a tree is searched: see [`solve_model_py`].
struct Told {
    on_node: Option<PyObject>,
    on_point: Option<PyObject>,
    writes_rows: bool,
    on_cut: Option<PyObject>,
}

impl Told {
    /// [`answered`] for them.
    fn answered<'py>(
        self,
        py: Python<'py>,
        repr: &PyModelRepr,
        opts: SolveOptions,
        debug: Option<Bound<'py, PyAny>>,
        by: impl Fn(&ModelRepr, &SolveOptions) -> Result<Option<Solution>, BuildRefusal> + Sync,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let by = |model: &ModelRepr, opts: &SolveOptions| Ok(by(model, opts)?.map(|s| (s, ())));
        let on_node = self.on_node.map(Arc::new);
        let on_cut = self.on_cut.map(Arc::new);
        let Some(on_point) = self.on_point.map(Arc::new) else {
            let how = |model: &ModelRepr, open: &ModelRepr, opts: &SolveOptions, calls: &Calls| {
                let cutting =
                    (on_cut.as_ref()).map(|f| cut_at_nodes(model, opts, writes(f, calls)));
                let _watching =
                    (on_node.as_ref()).map(|f| watch_nodes(model, opts, tells(f, calls)));
                let by = |opts: &SolveOptions| as_declared(model, open, opts, &by);
                let other = |m: &ModelRepr, opts: &SolveOptions| {
                    let open = without_default_bounds(m, opts.time_limit);
                    let by = |m: &ModelRepr, o: &SolveOptions| solve(m, o).map(|s| Some((s, ())));
                    let found = as_declared(m, &open, opts, by).ok()??;
                    Some(found.0)
                };
                let found = match &cutting {
                    Some(cutting) => cutting.solve(opts, |(s, ())| s, by, other),
                    None => by(opts),
                }?;
                Ok(found.map(|(s, ())| (s, cutting.map(|c| c.report()))))
            };
            let Some((out, cuts)) = answered(py, repr, opts, debug, how)? else {
                return Ok(None);
            };
            told_of(&out, cuts)?;
            return Ok(Some(out));
        };
        let limit = opts.time_limit;
        // Rows are added to the model as declared.
        let by = |model: &ModelRepr, opts: &SolveOptions| {
            let found = as_declared(model, &without_default_bounds(model, limit), opts, &by)?;
            Ok(found.map(|(s, ())| s))
        };
        let how = |model: &ModelRepr, _: &ModelRepr, opts: &SolveOptions, calls: &Calls| {
            let cutting = (on_cut.as_ref()).map(|f| cut_at_nodes(model, opts, writes(f, calls)));
            let answers = Mutex::new(SoFar::default());
            let solve_first = |opts: &SolveOptions| {
                let caller = Caller {
                    judge: Box::new(asks(&on_point, calls)),
                    writes_rows: self.writes_rows,
                    on_node: (on_node.as_ref()).map(|f| Box::new(tells(f, calls)) as _),
                };
                let answer = solve_judged(model, opts, caller, &by)?;
                if let (Some(a), Ok(mut now)) = (&answer, answers.lock()) {
                    let s = &a.solution;
                    (now.nodes, now.bound, now.best) = (s.nodes, s.bound, s.objective);
                }
                Ok(answer)
            };
            // He is asked about a point of the other model as one of this.
            let other = |m: &ModelRepr, opts: &SolveOptions| {
                let mut judge = asks(&on_point, calls);
                let now = *answers.lock().ok()?;
                let own = one_per_scalar(model).and_then(Result::ok);
                let own = own.unwrap_or_else(|| model.clone());
                let judge = move |_: &SoFar, x: &[f64]| {
                    let value = Some(own.evaluate_objective(x));
                    judge(&SoFar { value, ..now }, x)
                };
                let caller = Caller {
                    judge: Box::new(judge),
                    writes_rows: self.writes_rows,
                    on_node: None,
                };
                let found = solve_judged(m, opts, caller, &by).ok()??;
                (!found.left_out).then_some(found.solution)
            };
            let found = match &cutting {
                Some(cutting) => cutting.solve(opts, |a| &a.solution, solve_first, other),
                None => solve_first(opts),
            }?;
            let cuts = cutting.map(|c| c.report());
            Ok(found.map(|a| (a.solution, (a.refused, a.left_out, cuts))))
        };
        let Some((out, (refused, left_out, cuts))) = answered(py, repr, opts, debug, how)? else {
            return Ok(None);
        };
        out.set_item("refused", refused)?;
        out.set_item("left_out", left_out)?;
        told_of(&out, cuts)?;
        Ok(Some(out))
    }
}

/// Put what became of the rows of `on_cut` into the answer.
fn told_of(out: &Bound<'_, PyDict>, cuts: Option<CutReport>) -> PyResult<()> {
    let Some(cuts) = cuts else {
        return Ok(());
    };
    let py = out.py();
    let own = PyDict::new(py);
    own.set_item("asked", cuts.asked)?;
    own.set_item("rows", cuts.rows)?;
    own.set_item("checks", cuts.checks)?;
    own.set_item("unchecked", cuts.unchecked)?;
    own.set_item("proved", cuts.proved)?;
    own.set_item("unproved", cuts.unproved)?;
    let excluded = cuts.excluded.map(|e| {
        let (columns, coefficients): (Vec<_>, Vec<_>) = e.row.terms.into_iter().unzip();
        let row = (columns, coefficients, e.row.lower, e.row.upper);
        (PyArray1::from_vec(py, e.x), e.by, row)
    });
    own.set_item("excluded", excluded)?;
    out.set_item("cuts", own)
}

/// `by` for [`answered`], with nobody who is called while it runs.
fn alone<T>(
    by: impl Fn(&ModelRepr, &SolveOptions) -> Result<Option<(Solution, T)>, BuildRefusal> + Sync,
) -> impl Fn(
    &ModelRepr,
    &ModelRepr,
    &SolveOptions,
    &Calls,
) -> Result<Option<(Solution, T)>, BuildRefusal>
       + Sync {
    move |given, open, opts, _| as_declared(given, open, opts, &by)
}

thread_local! {
    /// What the last solve that Python asked for on this thread did.
    static LAST: Cell<Counts> = const { Cell::new(Counts::NONE) };
}

/// What the last call of `solve_model_py`, or of one like it, on this thread did in all of its
/// searches together, also if it raised or gave `None`: a dict with `mips`, the linear programs
/// with integers that the MILP engine searched, `mip_nodes` and `lp_iterations`, the nodes and
/// the simplex pivots of that engine, `nlps`, `nlp_iterations` and `nlp_time_s`, the runs of
/// the interior-point solver, their iterations and the seconds in them. A second look at the
/// same solve finds nothing.
#[pyfunction]
pub fn work_of_last_solve_py(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let did = LAST.replace(Counts::NONE);
    let out = PyDict::new(py);
    out.set_item("mips", did.mips)?;
    out.set_item("mip_nodes", did.mip_nodes)?;
    out.set_item("lp_iterations", did.lp_iterations)?;
    out.set_item("nlps", did.nlps)?;
    out.set_item("nlp_iterations", did.nlp_iterations)?;
    out.set_item("nlp_time_s", did.nlp_time.as_secs_f64())?;
    Ok(out)
}

/// [`searched`], with its work for [`work_of_last_solve_py`].
fn answered<'py, T: Send>(
    py: Python<'py>,
    repr: &PyModelRepr,
    opts: SolveOptions,
    debug: Option<Bound<'py, PyAny>>,
    by: impl Fn(
            &ModelRepr,
            &ModelRepr,
            &SolveOptions,
            &Calls,
        ) -> Result<Option<(Solution, T)>, BuildRefusal>
        + Sync,
) -> PyResult<Option<(Bound<'py, PyDict>, T)>> {
    let did = Arc::new(Tally::default());
    let counted = |model: &ModelRepr, open: &ModelRepr, opts: &SolveOptions, calls: &Calls| {
        let _count = tally::begin(Some(did.clone()));
        by(model, open, opts, calls)
    };
    let out = searched(py, repr, opts, debug, counted);
    // A solve that this one called back has had its own.
    LAST.set(did.counts());
    out
}

/// The answer of `by` for the model of `repr` with `opts`, and what `by` has beside it, while
/// `debug` listens. `by` gets that model and the same [`without_default_bounds`].
fn searched<'py, T: Send>(
    py: Python<'py>,
    repr: &PyModelRepr,
    mut opts: SolveOptions,
    debug: Option<Bound<'py, PyAny>>,
    by: impl Fn(
            &ModelRepr,
            &ModelRepr,
            &SolveOptions,
            &Calls,
        ) -> Result<Option<(Solution, T)>, BuildRefusal>
        + Sync,
) -> PyResult<Option<(Bound<'py, PyDict>, T)>> {
    let (interrupt, first) = (Arc::new(AtomicBool::new(false)), FirstPoint::default());
    opts.interrupt = Some(interrupt.clone());
    opts.first_point = Some(first.clone());
    let given = repr.model();
    let limit = opts.time_limit;
    let called = Instant::now();
    // With its times since `began`, on the clock of the search.
    let timed = |began: Instant, model: &ModelRepr, opts: &SolveOptions, calls: &Calls| {
        let Some((found, rest)) = by(given, model, opts, calls)? else {
            return Ok(None);
        };
        // A method that notes no point, such as an elimination, has its first one at its end.
        let since = found.x.is_some().then(|| {
            let at = first.at().map_or(began.elapsed(), |t| t - began);
            at.as_secs_f64()
        });
        let times = Times {
            first_point: since,
            root: found.root_time(began).map(|t| t.as_secs_f64()),
        };
        Ok(Some((found, (times, rest))))
    };
    let Some(debug) = debug else {
        let work = |model: &ModelRepr, calls: &Calls| {
            let model = &*without_default_bounds(model, limit);
            timed(called, model, &opts, calls).map_err(|e: BuildRefusal| e.to_string())
        };
        let Some((found, (times, rest))) = watched(py, repr, &interrupt, None, work)? else {
            return Ok(None);
        };
        return Ok(Some((as_dict(py, found, &times)?, rest)));
    };
    let bridge = Bridge::read(&debug)?;
    let report: Arc<Mutex<Report>> = Arc::default();
    let work = |model: &ModelRepr, calls: &Calls| {
        let model = &*without_default_bounds(model, limit);
        let how = bridge.debug(calls, report.clone());
        how.runs(bridge.file.as_deref(), &bridge.settings, |run| {
            let began = Instant::now();
            let own = run.options(&opts).map_err(|e| e.to_string())?;
            let mut beside = None;
            let found = run.hear(model, &own, |model, opts| {
                Ok(timed(began, model, opts, calls)?.map(|(found, own)| {
                    beside = Some(own);
                    found
                }))
            });
            let found = found.map_err(|e| e.to_string())?;
            // One local solve that proved nothing is only what another method begins with.
            let told = |s: &&Solution| run.heard() || s.status != SolveStatus::Unresolved;
            let over = found.as_ref().filter(told).map(Over::from);
            Ok((found.zip(beside), over))
        })
    };
    let pause = bridge.pauses().then_some(&*bridge.wanted);
    let Some((found, (times, rest))) = watched(py, repr, &interrupt, pause, work)? else {
        return Ok(None);
    };
    let out = as_dict(py, found, &times)?;
    out.set_item("debug", left(py, &report)?)?;
    Ok(Some((out, rest)))
}

/// Solve `repr`, a continuous model, by one local solve if it is proven convex.
///
/// `None` when it is not proven so within `prove_time_s`, or when the solve does not close
/// it; otherwise the dict of [`solve_model_py`] and, of that solve, `rows`, `lower` and
/// `upper`, the multipliers of the scalar constraints and of the bounds, for the objective as
/// it is minimised; `at_domain_end`, a variable at the end of a function's domain, whose
/// multiplier is of no bound of the model, or `None`; `kkt`, its residuals; and `report`,
/// POUNCE's document of it as JSON. There are none of these where the objective has no end.
/// `from_duals` is `(rows, lower, upper, barrier)` of an earlier solve, to begin with.
/// `debug` is as for [`solve_if_convex_py`].
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, prove_time_s=None, rel_gap=1e-4, abs_gap=1e-6, start=None, from_duals=None, log=None, debug=None, deterministic=false, one_thread=false))]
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
    debug: Option<Bound<'py, PyAny>>,
    deterministic: bool,
    one_thread: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let prove_time = prove_time_s.map(seconds).transpose()?.flatten();
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        log: log.map(lines_to),
        deterministic,
        one_thread,
        ..SolveOptions::default()
    };
    let from = from_duals.map(|(rows, lower, upper, barrier)| Duals {
        rows,
        lower,
        upper,
        barrier,
    });
    let by = |model: &ModelRepr, opts: &SolveOptions| {
        let found = solve_convex_once(model, opts, prove_time, from.as_ref())?;
        Ok(found.map(|one| {
            let OnePoint {
                solution,
                run,
                at_domain_end,
            } = one;
            (solution, (run, at_domain_end))
        }))
    };
    let Some((out, (run, at_domain_end))) = answered(py, repr, opts, debug, alone(by))? else {
        return Ok(None);
    };
    let Some(run) = run else {
        return Ok(Some(out)); // the objective has no end
    };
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
    out.set_item("at_domain_end", at_domain_end)?;
    out.set_item("report", run.report)?;
    Ok(Some(out))
}

/// Solve `repr`, a linear program, by the simplex method.
///
/// `None` when it is not one or a check of the answer fails; otherwise the dict of
/// [`solve_model_py`] and `rows` and `reduced`, the duals of the scalar constraints and the
/// reduced costs of the variables for the objective as it is minimised, empty without an
/// optimal point; and `pivots`. `debug` is as for [`solve_if_convex_py`].
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6, debug=None, deterministic=false, one_thread=false))]
pub fn solve_lp_model_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
    rel_gap: f64,
    abs_gap: f64,
    debug: Option<Bound<'py, PyAny>>,
    deterministic: bool,
    one_thread: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        deterministic,
        one_thread,
        ..SolveOptions::default()
    };
    let by = |model: &ModelRepr, opts: &SolveOptions| {
        let beside = |v: Vertex| (v.solution, (v.rows, v.reduced, v.pivots));
        Ok(solve_lp(model, opts)?.map(beside))
    };
    let Some((out, (rows, reduced, pivots))) = answered(py, repr, opts, debug, alone(by))? else {
        return Ok(None);
    };
    out.set_item("rows", PyArray1::from_vec(py, rows))?;
    out.set_item("reduced", PyArray1::from_vec(py, reduced))?;
    out.set_item("pivots", pivots)?;
    Ok(Some(out))
}

/// Solve `repr`, a continuous geometric program, in the logarithms of its variables.
///
/// `None` when it is not one; otherwise the dict of [`solve_model_py`]. `debug` is as for
/// [`solve_if_convex_py`].
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None, rel_gap=1e-4, abs_gap=1e-6, max_nodes=None, start=None, log=None, debug=None, deterministic=false, one_thread=false))]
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
    debug: Option<Bound<'py, PyAny>>,
    deterministic: bool,
    one_thread: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let opts = SolveOptions {
        time_limit: time_limit_s.map(seconds).transpose()?.flatten(),
        rel_gap,
        abs_gap,
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        start: start
            .map(|s| s.as_slice().map(<[f64]>::to_vec))
            .transpose()?,
        log: log.map(lines_to),
        deterministic,
        one_thread,
        ..SolveOptions::default()
    };
    let by =
        |model: &ModelRepr, opts: &SolveOptions| Ok(solve_geometric(model, opts)?.map(|s| (s, ())));
    Ok(answered(py, repr, opts, debug, alone(by))?.map(|(out, ())| out))
}

/// Whether a polynomial of `repr` has a product that no box makes convex. `False` says
/// nothing, as it does after `time_limit_s`.
#[pyfunction]
#[pyo3(signature = (repr, time_limit_s=None))]
pub fn plainly_nonconvex_py(
    py: Python<'_>,
    repr: &PyModelRepr,
    time_limit_s: Option<f64>,
) -> PyResult<bool> {
    let limit = time_limit_s.map(seconds).transpose()?.flatten();
    let model = repr.model();
    Ok(py.allow_threads(|| discopt_solver::plainly_nonconvex(model, limit)))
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

/// Calls `f` on Python's side of `calls`, for [`watch_nodes`].
fn tells(f: &Arc<PyObject>, calls: &Calls) -> impl FnMut(&NodeDone) + 'static {
    let (f, calls) = (f.clone(), calls.clone());
    move |node| {
        if calls.stop.load(Ordering::Relaxed) {
            return; // the solve ends, maybe because `f` raised
        }
        let (f, node) = (f.clone(), node.clone());
        calls.call(move |py| {
            let x = PyArray1::from_vec(py, node.x);
            let of = (node.nodes, node.bound, node.best, node.node_bound, x);
            f.call1(py, of).map(drop)
        });
    }
}

/// Asks `f` on Python's side of `calls`, for [`solve_judged`].
fn asks(f: &Arc<PyObject>, calls: &Calls) -> impl FnMut(&SoFar, &[f64]) -> Verdict + 'static {
    let (f, calls) = (f.clone(), calls.clone());
    move |now, x| {
        if calls.stop.load(Ordering::Relaxed) {
            return Verdict::Refuse; // the solve ends, and nobody has seen `x`
        }
        let (f, now, x) = (f.clone(), *now, x.to_vec());
        let n = x.len();
        let said = calls.call(move |py| {
            let x = PyArray1::from_vec(py, x);
            let said = f.call1(py, (now.nodes, now.bound, now.best, now.value, x))?;
            if said.is_none(py) {
                return Ok(Verdict::Doubt);
            }
            if let Ok(keeps) = said.extract::<bool>(py) {
                return Ok(match keeps {
                    true => Verdict::Keep,
                    false => Verdict::Refuse,
                });
            }
            rows_of(said.bind(py), n).map(Verdict::Rows)
        });
        said.unwrap_or(Verdict::Refuse)
    }
}

/// Asks `f` on Python's side of `calls`, for [`cut_at_nodes`].
fn writes(f: &Arc<PyObject>, calls: &Calls) -> impl FnMut(&CutNode) -> Vec<Row> + 'static {
    let (f, calls) = (f.clone(), calls.clone());
    move |at| {
        if calls.stop.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let (f, at) = (f.clone(), at.clone());
        let said = calls.call(move |py| {
            let n = at.x.len();
            let [x, lower, upper] = [at.x, at.lower, at.upper].map(|v| PyArray1::from_vec(py, v));
            let now = (at.node_bound, at.nodes, at.bound, at.best);
            let of = (at.node, x, lower, upper, now.0, now.1, now.2, now.3);
            rows_of(f.call1(py, of)?.bind(py), n)
        });
        said.unwrap_or_default()
    }
}

/// Rows of a model with `n` columns, as Python writes them.
fn rows_of(said: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<Row>> {
    /// Columns, coefficients and the two sides.
    type Written = (Vec<usize>, Vec<f64>, Option<f64>, Option<f64>);
    let mut rows = Vec::new();
    for (columns, coefficients, lower, upper) in said.extract::<Vec<Written>>()? {
        if columns.len() != coefficients.len() || columns.iter().any(|&j| j >= n) {
            // No `ValueError`, which says that the model is refused.
            return Err(PyIndexError::new_err("a row of other columns"));
        }
        rows.push(Row {
            terms: columns.into_iter().zip(coefficients).collect(),
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
        });
    }
    Ok(rows)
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

/// `DEFAULT_VARIABLE_BOUND` in Python, the bound of a variable that was given none.
const NO_BOUND: f64 = 9.999e19;

/// A side that the rows leave further out than this says no more than that there is none.
const FAR: f64 = 1e9;

/// `DISCOPT_OPEN_DEFAULT_BOUNDS` (default ON, `=0` opts out): the solver gets no side where a
/// variable has the default bound of Python ([`without_default_bounds`]). Without it 9.999e19 is
/// a side like any other. Measured in `docs/dev/performance-plan.md`, section 279.
fn open_default_bounds_enabled() -> bool {
    match std::env::var("DISCOPT_OPEN_DEFAULT_BOUNDS") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

/// `model` with an open side where a variable has the default bound or a larger one. Python
/// documents that as no bound. The solver took the default for a side of the box, so it
/// looked for no true one (`open_sides`, `near_points`) and split at 5e19, and its proof of
/// convexity reads nothing but an infinity as open.
///
/// The rows can still say more with the default than with none: `x^4 <= 5 + y` and
/// `y^2 <= 5 + x` give `x <= 1e5`, then `y <= 317`, and so on to a small box, or to none. A side
/// that only comes from there stays in the model, twice as far out: the search tightens it
/// again, and it takes no multiplier from the rows.
fn without_default_bounds(model: &ModelRepr, limit: Option<Duration>) -> Cow<'_, ModelRepr> {
    let default = |v: f64| v.is_finite() && v.abs() >= NO_BOUND;
    let sides = |v: &VarInfo| v.lb.iter().chain(&v.ub).any(|&b| default(b));
    if !model.variables.iter().any(sides) || !open_default_bounds_enabled() {
        return Cow::Borrowed(model);
    }
    let end = limit.and_then(|t| Instant::now().checked_add(t));
    let Some((low, high)) = root_box(model, end) else {
        return Cow::Borrowed(model); // the search says so
    };
    let mut own = model.clone();
    let mut near = Vec::new();
    for (i, v) in own.variables.iter_mut().enumerate() {
        let at = v.offset..v.offset + v.size;
        for (ends, found) in [(&mut v.lb, &low[at.clone()]), (&mut v.ub, &high[at])] {
            for (k, (b, &found)) in ends.iter_mut().zip(found).enumerate() {
                if !default(*b) {
                    continue;
                }
                if found.abs() <= FAR {
                    near.push((i, k, b.signum(), found));
                }
                *b = b.signum() * f64::INFINITY;
            }
        }
    }
    if near.is_empty() {
        return Cow::Owned(own);
    }
    let Some((low, high)) = root_box(&own, end) else {
        return Cow::Owned(own);
    };
    for (i, k, sign, found) in near {
        let v = &mut own.variables[i];
        let (ends, open) = if sign < 0.0 {
            (&mut v.lb, low[v.offset + k])
        } else {
            (&mut v.ub, high[v.offset + k])
        };
        if open.abs() > FAR {
            ends[k] = found + sign * (1.0 + found.abs());
        }
    }
    Cow::Owned(own)
}

/// The answer of `by` for `open`, which is `given` [`without_default_bounds`]. A point of it past
/// a default bound is none of `given`, which is unbounded or as good as that: then the answer
/// is that for `given`, from that point moved to the bound. Its box is what a default bound
/// means for a point in Python, which says so and claims nothing there.
fn as_declared<T>(
    given: &ModelRepr,
    open: &ModelRepr,
    opts: &SolveOptions,
    by: impl Fn(&ModelRepr, &SolveOptions) -> Result<Option<(Solution, T)>, BuildRefusal>,
) -> Result<Option<(Solution, T)>, BuildRefusal> {
    let began = Instant::now();
    let _form = stands_as_it_is(open, given);
    let found = by(open, opts)?;
    let Some((answer, _)) = &found else {
        return Ok(None);
    };
    let Some(x) = &answer.x else {
        return Ok(found);
    };
    let sides = (given.variables.iter()).flat_map(|v| v.lb.iter().zip(&v.ub));
    let within: Vec<f64> = (x.iter().zip(sides))
        .map(|(&x, (&l, &u))| match x {
            _ if x < l && -l >= NO_BOUND => l,
            _ if x > u && u >= NO_BOUND => u,
            _ => x,
        })
        .collect();
    if within == *x {
        return Ok(found);
    }
    let rest = SolveOptions {
        time_limit: opts.time_limit.map(|t| t.saturating_sub(began.elapsed())),
        max_nodes: opts.max_nodes.saturating_sub(answer.nodes).max(1),
        start: Some(within),
        ..opts.clone()
    };
    by(given, &rest)
}

/// `work` on the model of `repr` in a thread of its own, while this one does what a debugger
/// asks of Python and looks at Python's signals. A signal raises `interrupt`; the first Ctrl-C
/// raises `pause` instead, if there is one.
fn watched<T: Send>(
    py: Python<'_>,
    repr: &PyModelRepr,
    interrupt: &Arc<AtomicBool>,
    pause: Option<&AtomicBool>,
    work: impl FnOnce(&ModelRepr, &Calls) -> Result<T, String> + Send,
) -> PyResult<T> {
    if repr.has_complementarities() {
        // They stand beside the model: solving it would drop them.
        return Err(PyValueError::new_err("complementarity: lower it first"));
    }
    let model = repr.model();
    // Pyodide has no threads: there the search runs on this one, without Ctrl-C.
    let threads = discopt_core::parallel::threads_available();
    let (to, jobs) = channel::<Job>();
    let calls = Calls {
        to: threads.then_some(to),
        raised: Arc::default(),
        stop: interrupt.clone(),
    };
    let raised = calls.raised.clone();
    let mut wanted = None;
    // A caller's own scope holds for the thread that the search has here.
    let one_thread = discopt_core::parallel::is_one_thread();
    let answer = std::thread::scope(|scope| -> PyResult<_> {
        if !threads {
            return Ok(work(model, &calls));
        }
        // The end of the search drops its way to here and so wakes this thread: many models
        // are solved, or not proven convex, in a few ms.
        let search = scope.spawn(move || {
            let _one = discopt_core::parallel::one_thread(one_thread);
            work(model, &calls)
        });
        let jobs = Mutex::new(jobs);
        loop {
            let job = py.allow_threads(|| {
                let jobs = jobs.lock().unwrap_or_else(|e| e.into_inner());
                jobs.recv_timeout(SIGNALS_EVERY)
            });
            match job {
                Ok(job) => job(py),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
            let Err(e) = py.check_signals() else {
                continue;
            };
            let pauses = pause.filter(|p| {
                e.is_instance_of::<PyKeyboardInterrupt>(py) && !p.load(Ordering::Relaxed)
            });
            if let Some(pause) = pauses {
                pause.store(true, Ordering::Relaxed);
                wanted = Some(e);
                continue;
            }
            interrupt.store(true, Ordering::Relaxed);
            let mut raised = raised.lock().unwrap_or_else(|e| e.into_inner());
            raised.get_or_insert(e);
        }
        search
            .join()
            .map_err(|_| PyRuntimeError::new_err("the Rust solver panicked"))
    })?;
    // A Ctrl-C that came to no pause ends the solve as without a debugger.
    let missed = pause.is_some_and(|p| p.load(Ordering::Relaxed));
    let raised = raised.lock().unwrap_or_else(|e| e.into_inner()).take();
    match raised.or(wanted.filter(|_| missed)) {
        Some(e) => Err(e),
        None => answer.map_err(PyValueError::new_err),
    }
}

/// Seconds from the start of a solve.
struct Times {
    /// Until there was a point.
    first_point: Option<f64>,
    /// Until the bound of the root was known.
    root: Option<f64>,
}

fn as_dict<'py>(py: Python<'py>, s: Solution, times: &Times) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("first_point_s", times.first_point)?;
    out.set_item("root_time_s", times.root)?;
    out.set_item("status", s.status.name())?;
    out.set_item("method", s.method.name())?;
    out.set_item("x", s.x.map(|x| PyArray1::from_vec(py, x)))?;
    out.set_item("objective", s.objective)?;
    out.set_item("bound", s.bound)?;
    out.set_item("root_bound", s.root_bound)?;
    out.set_item("infeasible_how", s.infeasible_how)?;
    out.set_item("refuted", s.refuted.map(|m| m.name()))?;
    out.set_item("bound_contradicted", s.bound_contradicted)?;
    out.set_item("warning", s.warning)?;
    out.set_item("nodes", s.nodes)?;
    out.set_item("local_calls", s.local_calls)?;
    out.set_item("local_improvements", s.local_improvements)?;
    out.set_item("rejected_points", s.rejected_points)?;
    Ok(out)
}
