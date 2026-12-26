//! Runs a solve with a debugger, again as often as a command asks for it.

use super::editor::Terminal;
use super::event::Event;
use super::front::{Front, Json, Talk};
use super::hear::Hear;
use super::paint::Depth;
use super::record::Record;
use super::session::{Again, Ear, Go, Manner, Place, Session, Stops, OVER};
use super::{commands, view};
use crate::{Model, ModelError, Outcome};
use discopt_core::bnb::point_check::CheckedPoint;
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::debug as core;
use discopt_core::expr::{ModelRepr, ObjectiveSense};
use serde_json::json;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// `NAME`, `VALUE`, as on the command line.
type Setting = (String, String);

/// What listens to a solve: nobody, a person or a program, and what is written down.
#[derive(Default)]
pub struct Debug {
    manner: Manner,
    front: Option<Box<dyn Front>>,
    script: Vec<String>,
    trace: Option<PathBuf>,
    page: Option<PathBuf>,
    interrupt: Option<Arc<AtomicBool>>,
}

impl Debug {
    /// One that only writes down what it is told to ([`trace`](Self::trace),
    /// [`page`](Self::page)).
    pub fn quiet() -> Debug {
        Debug::default()
    }

    /// A person at the terminal, in color if it has some.
    pub fn at_the_terminal() -> Debug {
        use std::io::IsTerminal;
        let terminal = std::io::stdout().is_terminal();
        Debug::in_color(Depth::of(Default::default(), terminal), true)
    }

    /// A person at the terminal in these colors, or, if `reads` is false, the transcript of
    /// a [`script`](Self::script) there.
    pub fn in_color(depth: Depth, reads: bool) -> Debug {
        Debug {
            manner: Manner {
                at_once: true,
                ..Manner::default()
            },
            front: Some(Box::new(Terminal::new(depth, reads))),
            ..Debug::default()
        }
    }

    /// A program that speaks `discopt-dbg/1`: one JSON object per line. The first one it
    /// gets says what there is.
    pub fn over(talk: impl Talk + 'static) -> Debug {
        Debug {
            manner: Manner {
                at_once: true,
                ..Manner::default()
            },
            front: Some(Box::new(Json::new(talk))),
            ..Debug::default()
        }
    }

    /// Run these commands first, one per line; `#` begins a comment.
    pub fn script(mut self, text: &str) -> Debug {
        self.script.extend(commands::script(text));
        self
    }

    /// Pause only at the end of a solve that did not come to a proven answer.
    pub fn on_error(mut self) -> Debug {
        (self.manner.on_error, self.manner.at_once) = (true, false);
        self
    }

    /// Pause only once the flag of [`interrupt`](Self::interrupt) is raised.
    pub fn on_interrupt(mut self) -> Debug {
        self.manner.at_once = false;
        self
    }

    /// Let `inject` and `hint` change the search. [`STEERING`](super::STEERING) says what
    /// may come of it: it is for a person to decide.
    pub fn steer(mut self) -> Debug {
        self.manner.steer = true;
        self
    }

    /// A flag that pauses the solve once it is raised, or ends it where nothing pauses. It
    /// is cleared when it is seen.
    pub fn interrupt(mut self, flag: Arc<AtomicBool>) -> Debug {
        self.interrupt = Some(flag);
        self
    }

    /// Write the solve to `path` as it goes: a JSON object per line, a line per node.
    pub fn trace(mut self, path: impl Into<PathBuf>) -> Debug {
        self.trace = Some(path.into());
        self
    }

    /// Write the solve to `path` as an HTML page once it is over.
    pub fn page(mut self, path: impl Into<PathBuf>) -> Debug {
        self.page = Some(path.into());
        self
    }

    /// Whether anything can pause the solve.
    fn pauses(&self) -> bool {
        self.front.is_some() || !self.script.is_empty()
    }

    fn session(self) -> Session {
        let flag = self.interrupt.clone().unwrap_or_default();
        let (stop, wanted) = match self.pauses() {
            true => (Arc::default(), flag),
            false => (flag, Arc::default()),
        };
        Session {
            hear: Hear::empty(),
            given: None,
            front: self.front,
            manner: self.manner,
            stops: Stops::default(),
            mode: Some(Go::Step),
            script: self.script.into(),
            stop,
            wanted,
            asked: false,
            greeted: false,
            progress: None,
            progressed: 0.0,
            again: None,
            left: 0,
            settings: Vec::new(),
            seek: None,
            pictures: 0,
            steering: Default::default(),
            paused: 0,
        }
    }

    /// Solve by `run`, and again as often as a command wants another run. `file` and
    /// `settings` are only shown.
    pub fn runs<T, E: std::fmt::Display>(
        mut self,
        file: Option<&str>,
        settings: &[Setting],
        mut run: impl FnMut(&Run) -> Result<(T, Ended), E>,
    ) -> Result<T, E> {
        let (trace, page) = (self.trace.take(), self.page.take());
        let session = Rc::new(RefCell::new(self.session()));
        let mut before: Option<Record> = None;
        loop {
            let this = Run {
                session: session.clone(),
                file: file.map(str::to_string),
                settings: settings.to_vec(),
                trace: trace.clone(),
                x: RefCell::default(),
            };
            let s = || session.borrow_mut();
            let pending = s().again.take();
            if let Some(again) = pending {
                s().prepare(again, before.as_ref());
            } else {
                let at_once = s().manner.at_once;
                s().mode = Some(if at_once { Go::Step } else { Go::Continue });
            }
            // A pause takes none of the solve's time.
            let holdable = discopt_core::clock::holdable();
            let found = run(&this);
            drop(holdable);
            let (out, ended) = match found {
                Ok(found) => found,
                Err(e) => {
                    let event = json!({"event": "error", "message": e.to_string()});
                    if let Some(front) = &mut s().front {
                        front.tell(&event);
                    }
                    return Err(e);
                }
            };
            let t = s().hear.t();
            s().over(Event::Done {
                t,
                status: ended.status,
                objective: ended.objective,
                bound: ended.bound,
                nodes: ended.nodes,
                x: this.x.take(),
            });
            let mut s = s();
            if s.again.is_some() {
                before = Some(std::mem::take(&mut s.hear.record));
                continue;
            }
            if let Some(why) = &s.hear.torn {
                eprintln!("discopt: the trace is not whole: {why}");
            }
            if let Some(path) = &page {
                if let Err(e) = std::fs::write(path, view::page(s.record(), s.hear.t())) {
                    eprintln!("discopt: {}: {e}", path.display());
                }
            }
            return Ok(out);
        }
    }
}

/// How a run ended, for the record.
#[derive(Clone, Debug, Default)]
pub struct Ended {
    /// [`SolveStatus::name`].
    pub status: String,
    /// The best value.
    pub objective: Option<f64>,
    /// What is proved.
    pub bound: Option<f64>,
    /// Nodes searched.
    pub nodes: usize,
}

/// One run of a solve that a debugger listens to.
pub struct Run {
    session: Rc<RefCell<Session>>,
    file: Option<String>,
    settings: Vec<Setting>,
    trace: Option<PathBuf>,
    /// The point of its answer.
    x: RefCell<Vec<(usize, f64)>>,
}

impl Run {
    /// Settings that a command changed since the first run.
    pub fn settings(&self) -> Vec<Setting> {
        self.session.borrow().settings.clone()
    }

    /// What commands did to the search, each once.
    pub fn steered(&self) -> Vec<String> {
        let session = self.session.borrow();
        session
            .record()
            .steered
            .iter()
            .map(|s| s.1.clone())
            .collect()
    }

    /// Solve `model` with `opts` by `by`, while the debugger listens.
    pub fn hear(
        &self,
        model: &ModelRepr,
        opts: &SolveOptions,
        by: impl FnOnce(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
    ) -> Result<Solution, BuildRefusal> {
        let mut own = opts.clone();
        {
            let s = &mut *self.session.borrow_mut();
            let trace = self.trace.as_ref().map(File::create).transpose();
            let (trace, torn) = match trace {
                Ok(file) => (file, None),
                Err(e) => (None, Some(e.to_string())),
            };
            let mut settings = self.settings.clone();
            settings.extend(s.settings.iter().cloned());
            let solver = concat!("discopt-solver ", env!("CARGO_PKG_VERSION"));
            s.hear = Hear::new(solver, model, self.file.clone(), settings, trace);
            s.hear.torn = torn;
            s.given = Some(Rc::new(model.clone()));
            s.stop.store(false, Ordering::Relaxed);
            own.interrupt = Some(s.stop.clone());
            if let Some(x) = s.start(model.n_vars) {
                own.start = Some(x);
                let t = s.hear.t();
                s.hear.take(Event::Steer {
                    t,
                    node: None,
                    command: "start from the injected point".into(),
                    outcome: "given to the solve as its start".into(),
                });
            }
        }
        let listening = core::listen(Box::new(Ear(self.session.clone())));
        let found = by(model, &own);
        drop(listening);
        let found = found.map(|f| match &self.session.borrow().steering.kept {
            Some(p) => with_point(f, p, model, opts),
            None => f,
        })?;
        let x = found.x.iter().flatten().copied().enumerate();
        *self.x.borrow_mut() = x.filter(|e| e.1 != 0.0).collect();
        Ok(found)
    }
}

/// `found` with the point `p` that a person gave, if it is better. The model accepts `p`, so
/// a proof that there is nothing as good is none.
fn with_point(
    mut found: Solution,
    p: &CheckedPoint,
    model: &ModelRepr,
    opts: &SolveOptions,
) -> Solution {
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let v = sign * p.objective;
    if found.objective.is_some_and(|o| sign * o <= v) {
        return found;
    }
    let room = opts.abs_gap + opts.rel_gap * v.abs().max(1.0);
    let past = |b: f64| sign * b > v + room;
    if found.status == SolveStatus::Infeasible || found.bound.is_some_and(past) {
        (found.status, found.bound) = (SolveStatus::Unresolved, None);
    }
    if found.status == SolveStatus::InfeasibleOrUnbounded {
        found.status = SolveStatus::Unbounded;
    }
    found.bound = found.bound.map(|b| sign * (sign * b).min(v));
    (found.x, found.objective) = (Some(p.x.clone()), Some(p.objective));
    found.solutions += 1;
    found
}

impl Session {
    /// Get ready for another run.
    fn prepare(&mut self, again: Again, before: Option<&Record>) {
        for (name, value) in again.settings {
            self.settings.retain(|s| s.0 != name);
            self.settings.push((name, value));
        }
        self.mode = Some(match again.to {
            Some(_) => Go::Continue,
            None => Go::Step,
        });
        self.seek = again.to.map(|(search, node)| {
            let old = before.and_then(|r| r.searches.get(search - 1)?.get(node).cloned());
            (search, node, old)
        });
        self.stop.store(false, Ordering::Relaxed);
        self.wanted.store(false, Ordering::Relaxed);
        self.progressed = 0.0;
    }
}

/// Solve `model` with the debugger `how`. `file` and `settings` are what the debugger shows
/// of where it comes from; settings that a command changes stay changed in the model.
pub fn solve(
    model: &mut Model,
    file: Option<&str>,
    settings: &[Setting],
    how: Debug,
) -> Result<Outcome, ModelError> {
    how.runs(file, settings, |run| {
        crate::cli::set_all(model, &run.settings())?;
        let relaxation = model.relaxation();
        let mut out = model.solve_by(|repr, opts| {
            run.hear(repr, opts, |repr, opts| {
                crate::relaxation::solve_after(repr, opts, relaxation)
            })
        })?;
        out.steered = run.steered();
        let ended = Ended {
            status: out.status.name().into(),
            objective: out.objective,
            bound: out.bound,
            nodes: out.nodes,
        };
        Ok((out, ended))
    })
}

/// Look at the solve whose [trace](Debug::trace) is in `path`, with all commands that do not
/// need the solver. `Err` says why it cannot be read.
pub fn replay(path: impl AsRef<Path>, mut how: Debug) -> Result<(), String> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let record = Record::read(BufReader::new(file).lines())
        .map_err(|e| format!("{}: not a trace: {e}", path.display()))?;
    let page = how.page.take();
    let pauses = how.pauses();
    let mut session = how.session();
    session.hear = Hear::of(record);
    if pauses {
        let place = Place {
            name: OVER,
            step: None,
        };
        let why = match session.record().done {
            Some(_) => "",
            None => "the trace ends in the middle of the solve",
        };
        session.pause(&place, why);
    }
    match page {
        None => Ok(()),
        Some(to) => std::fs::write(&to, view::page(session.record(), session.hear.t()))
            .map_err(|e| format!("{}: {e}", to.display())),
    }
}
