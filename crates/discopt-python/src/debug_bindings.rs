//! The debugger of the Rust solver for Python (#2933): `discopt.debug._crate` says who is
//! there, and [`discopt_solver::debug`] does the rest.
//!
//! The search runs on a thread of its own and Python is asked on the thread that called
//! `Model.solve`: a debugger is attached to a thread, only the main one is interrupted by
//! Ctrl-C, and a notebook asks for input only there.

use discopt_solver::debug::paint::{Choice, Depth};
use discopt_solver::debug::{replay, Debug, Guide, Report, Screen, Stand, Talk};
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Time between two looks for a command while the solve runs.
const LOOKS_EVERY: Duration = Duration::from_millis(50);

/// Something to do on the thread that waits for the search.
pub(crate) type Job = Box<dyn FnOnce(Python<'_>) + Send>;

/// The way from the search to Python.
#[derive(Clone)]
pub(crate) struct Calls {
    /// `None` where the search runs on the caller's thread.
    pub(crate) to: Option<Sender<Job>>,
    /// The first exception. It ends the solve, and the caller of the solve gets it.
    pub(crate) raised: Arc<Mutex<Option<PyErr>>>,
    pub(crate) stop: Arc<AtomicBool>,
}

impl Calls {
    /// `f` there, or `None` if it raises.
    pub(crate) fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(Python<'_>) -> PyResult<T> + Send + 'static,
    ) -> Option<T> {
        let found = match &self.to {
            None => Python::with_gil(f),
            Some(to) => {
                let (answer, there) = channel();
                let job: Job = Box::new(move |py| {
                    // Nobody waits for it only if the search is gone.
                    let _ = answer.send(f(py));
                });
                to.send(job).ok()?;
                there.recv().ok()?
            }
        };
        found.map_err(|e| self.raise(e)).ok()
    }

    fn raise(&self, e: PyErr) {
        self.stop.store(true, Ordering::Relaxed);
        let mut raised = self.raised.lock().unwrap_or_else(|e| e.into_inner());
        raised.get_or_insert(e);
    }
}

/// `discopt.debug._crate.Bridge`: who debugs, and how.
pub(crate) struct Bridge {
    by: Arc<PyObject>,
    kind: String,
    /// The frontend's own decision: it knows what it writes to (#3011).
    color: bool,
    on_error: bool,
    goes_on: bool,
    steer: bool,
    overhears: bool,
    first: Vec<String>,
    trace: Option<String>,
    page: Option<String>,
    pub(crate) file: Option<String>,
    pub(crate) settings: Vec<(String, String)>,
    /// Ctrl-C: a pause at the next checkpoint.
    pub(crate) wanted: Arc<AtomicBool>,
}

impl Bridge {
    pub(crate) fn read(by: &Bound<'_, PyAny>) -> PyResult<Bridge> {
        fn get<'py, T: FromPyObject<'py>>(by: &Bound<'py, PyAny>, name: &str) -> PyResult<T> {
            by.getattr(name)?.extract()
        }
        Ok(Bridge {
            by: Arc::new(by.clone().unbind()),
            kind: get(by, "kind")?,
            color: get(by, "color")?,
            on_error: get(by, "on_error")?,
            goes_on: get(by, "goes_on")?,
            steer: get(by, "steer")?,
            overhears: get(by, "overhears")?,
            first: get(by, "first")?,
            trace: get(by, "trace")?,
            page: get(by, "page")?,
            file: get(by, "file")?,
            settings: get(by, "settings")?,
            wanted: Arc::default(),
        })
    }

    /// Whether a raised [`wanted`](Self::wanted) comes to a pause.
    pub(crate) fn pauses(&self) -> bool {
        ["terminal", "screen", "json"].contains(&self.kind.as_str())
    }

    /// The debugger, on the thread of the search.
    pub(crate) fn debug(&self, calls: &Calls, report: Arc<Mutex<Report>>) -> Debug {
        let python = || Asked {
            by: self.by.clone(),
            calls: calls.clone(),
            looked: Instant::now(),
            overhears: self.overhears,
        };
        let mut how = match self.kind.as_str() {
            "terminal" => Debug::at_the_terminal(),
            "screen" => {
                // Not a question to the environment any more: `CLICOLOR_FORCE`, which every
                // notebook kernel sets, is about this process's own output.
                let color = match self.color {
                    true => Choice::Always,
                    false => Choice::Never,
                };
                Debug::on(python(), Depth::of(color, true))
            }
            "json" => Debug::over(python()),
            "guide" => Debug::by(python()),
            _ => Debug::quiet(),
        };
        how = how.lent().first(self.first.clone()).report(report);
        how = how.stopped_by(calls.stop.clone());
        if self.pauses() {
            how = how.interrupt(self.wanted.clone());
        }
        if self.on_error {
            how = how.on_error();
        }
        if self.goes_on {
            how = how.goes_on();
        }
        if self.steer {
            how = how.steer();
        }
        if let Some(to) = &self.trace {
            how = how.trace(to);
        }
        if let Some(to) = &self.page {
            how = how.page(to);
        }
        how
    }
}

/// The Python object that is asked.
struct Asked {
    by: Arc<PyObject>,
    calls: Calls,
    looked: Instant,
    overhears: bool,
}

impl Asked {
    /// The method `name` with one line of text.
    fn method<T>(&self, name: &'static str, line: Option<String>) -> Option<T>
    where
        T: Send + 'static + for<'py> FromPyObject<'py>,
    {
        let by = self.by.clone();
        self.calls.call(move |py| {
            let found = match line {
                Some(line) => by.call_method1(py, name, (line,)),
                None => by.call_method0(py, name),
            };
            found?.extract::<T>(py)
        })
    }
}

impl Talk for Asked {
    fn next(&mut self) -> Option<String> {
        self.method("next", None).flatten()
    }

    fn waiting(&mut self) -> Option<String> {
        if !self.overhears || self.looked.elapsed() < LOOKS_EVERY {
            return None;
        }
        let line = self.method("waiting", None).flatten();
        if line.is_none() {
            self.looked = Instant::now();
        }
        line
    }

    fn overhears(&self) -> bool {
        self.overhears
    }

    fn say(&mut self, line: &str) -> bool {
        self.method("say", Some(line.into())).unwrap_or(false)
    }
}

impl Screen for Asked {
    fn ask(&mut self, prompt: &str) -> Option<String> {
        self.method("ask", Some(prompt.into())).flatten()
    }

    fn show(&mut self, line: &str) {
        self.method::<Option<bool>>("show", Some(line.into()));
    }
}

/// What the thread of a guide tells the search.
enum Guided {
    /// Do this command.
    Command(String),
    /// The guide is through; `false` ends the solve.
    Through(PyResult<bool>),
}

/// Does commands of the debugger while its guide looks at the solve.
#[pyclass(module = "discopt._rust")]
pub struct Console {
    /// `None` where there are no threads: then the search cannot answer meanwhile.
    way: Option<(Sender<Guided>, Mutex<Receiver<String>>)>,
}

#[pymethods]
impl Console {
    /// The answer to `command`, a JSON object with `ok`, `output` and `data`.
    fn run(&self, py: Python<'_>, command: String) -> PyResult<String> {
        let gone = || PyRuntimeError::new_err("the debugger has gone on from this pause");
        let (to, answers) = self.way.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("no command of the Rust debugger works without threads")
        })?;
        to.send(Guided::Command(command)).map_err(|_| gone())?;
        py.allow_threads(|| {
            let answers = answers.lock().unwrap_or_else(|e| e.into_inner());
            answers.recv()
        })
        .map_err(|_| gone())
    }
}

/// `by.at(..)`: `None` or `True` goes on, `False` ends the solve.
fn ask_guide(py: Python<'_>, by: &PyObject, stand: Stand, console: Console) -> PyResult<bool> {
    let array = |v: Vec<f64>| PyArray1::from_vec(py, v);
    let (lo, hi) = stand.domain.unzip();
    let of = (
        stand.event,
        stand.names,
        stand.own,
        lo.map(array),
        hi.map(array),
        stand.point.map(array),
        Py::new(py, console)?,
    );
    let found = by.bind(py).call_method1("at", of)?;
    Ok(found.extract::<Option<bool>>()?.unwrap_or(true))
}

impl Guide for Asked {
    fn at(&mut self, stand: Stand, run: &mut dyn FnMut(&str) -> String) -> bool {
        let by = self.by.clone();
        let Some(to) = &self.calls.to else {
            let console = Console { way: None };
            let asked = self
                .calls
                .call(move |py| ask_guide(py, &by, stand, console));
            return asked.unwrap_or(false);
        };
        let (tell, told) = channel();
        let (answer, answers) = channel();
        let job: Job = Box::new(move |py| {
            let console = Console {
                way: Some((tell.clone(), Mutex::new(answers))),
            };
            // Nobody waits for it only if the search is gone.
            let _ = tell.send(Guided::Through(ask_guide(py, &by, stand, console)));
        });
        if to.send(job).is_err() {
            return false;
        }
        while let Ok(what) = told.recv() {
            match what {
                Guided::Command(text) => {
                    let _ = answer.send(run(&text));
                }
                Guided::Through(Ok(goes_on)) => return goes_on,
                Guided::Through(Err(e)) => {
                    self.calls.raise(e);
                    return false;
                }
            }
        }
        false
    }
}

/// What is left of a session, for `Model.solve` and the next solve.
pub(crate) fn left<'py>(py: Python<'py>, report: &Mutex<Report>) -> PyResult<Bound<'py, PyDict>> {
    let r = report.lock().unwrap_or_else(|e| e.into_inner());
    let out = PyDict::new(py);
    out.set_item("steps", r.steps)?;
    out.set_item("held", r.held)?;
    out.set_item("last", r.last)?;
    out.set_item("stops", &r.stops)?;
    out.set_item("steered", &r.steered)?;
    out.set_item("unwritten", &r.unwritten)?;
    Ok(out)
}

/// Look at the solve whose trace is in the file `path`, by the `Bridge` `debug`.
#[pyfunction]
pub fn replay_trace_py(py: Python<'_>, path: &str, debug: &Bound<'_, PyAny>) -> PyResult<()> {
    let bridge = Bridge::read(debug)?;
    let calls = Calls {
        to: None,
        raised: Arc::default(),
        stop: Arc::default(),
    };
    let found = py.allow_threads(|| replay(path, bridge.debug(&calls, Arc::default())));
    if let Some(e) = calls
        .raised
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        return Err(e);
    }
    found.map_err(PyValueError::new_err)
}
