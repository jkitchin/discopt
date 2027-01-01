//! When a solve pauses, and what is said of it then. What a command does is in
//! [`commands`](super::commands).

use super::event::{Event, Node};
use super::front::{Command, Front, Guide, Stand};
use super::hear::{column, Hand, Hear};
use super::paint::{Line, Tone};
use super::record::{gap, Record, Search};
use super::{num, some, HELPERS, STEERING};
use discopt_core::debug::{self as core, At, Fate, Listener, Step};
use serde_json::{json, Value};
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// The protocol's name. A later one with more events and fields has the same; a client goes
/// by the capabilities.
pub(crate) const PROTOCOL: &str = "discopt-dbg/1";

/// The place of a pause after the whole solve.
pub(crate) const OVER: &str = "terminated";

/// What a breakpoint can wait for.
pub(crate) const EVENTS: [&str; 3] = ["new_incumbent", "search_ended", "search_started"];

/// The numbers that a condition can compare.
pub(crate) const METRICS: [&str; 9] = [
    "bound",
    "depth",
    "elapsed",
    "gap",
    "incumbent",
    "iter",
    "nodes",
    "open",
    "search",
];

/// The names of the pauses.
pub(crate) fn checkpoints() -> Vec<&'static str> {
    let own = At::ALL.iter().map(|&a| checkpoint(a));
    own.chain([OVER]).collect()
}

/// A search ends more often than a solve.
pub(crate) fn checkpoint(at: At) -> &'static str {
    match at {
        At::Terminated => "search_ended",
        at => at.name(),
    }
}

/// `metric OP value`, all of them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Condition {
    pub(crate) text: String,
    clauses: Vec<(String, String, f64)>,
}

impl Condition {
    pub(crate) fn read(text: &str) -> Result<Condition, String> {
        if text.contains("||") {
            return Err("'||' not supported; register separate 'break if' conditions".into());
        }
        let clean = text.replace(['(', ')'], " ");
        let clause = |atom: &str| -> Option<(String, String, f64)> {
            let atom = atom.trim();
            let at = atom.find(['<', '>', '='])?;
            let len = if atom[at + 1..].starts_with('=') {
                2
            } else {
                1
            };
            let (metric, op) = (atom[..at].trim(), &atom[at..at + len]);
            let value: f64 = atom[at + len..].trim().parse().ok()?;
            let known = METRICS.contains(&metric) && op != "=" && !value.is_nan();
            known.then(|| (metric.into(), op.into(), value))
        };
        let clauses = clean.split("&&").map(|atom| {
            clause(atom).ok_or(format!(
                "cannot parse condition atom: {:?}; it is METRIC OP NUMBER with one of {}",
                atom.trim(),
                METRICS.join(", ")
            ))
        });
        Ok(Condition {
            text: text.trim().into(),
            clauses: clauses.collect::<Result<_, _>>()?,
        })
    }

    fn holds(&self, metric: impl Fn(&str) -> Option<f64>) -> bool {
        self.clauses.iter().all(|(name, op, v)| {
            metric(name).is_some_and(|m| match op.as_str() {
                "<" => m < *v,
                "<=" => m <= *v,
                ">" => m > *v,
                ">=" => m >= *v,
                _ => (m - v).abs() <= 1e-9 * v.abs().max(1.0),
            })
        })
    }
}

/// How far to go on.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Go {
    /// To the next node.
    Step,
    /// To the next pause of any kind.
    Stepi,
    /// To a breakpoint or the end.
    Continue,
    /// To the end, without another pause.
    Detach,
    /// End the solve.
    Quit,
    /// Solve again.
    Again(Again),
}

/// Another run of the same model.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Again {
    /// Settings that are other ones than before.
    pub(crate) settings: Vec<(String, String)>,
    /// The search and the node to stop at.
    pub(crate) to: Option<(usize, u64)>,
    /// A point to start from.
    pub(crate) start: Option<Vec<(String, f64)>>,
}

/// Breakpoints and what else outlives a run.
#[derive(Clone, Debug, Default)]
pub(crate) struct Stops {
    pub(crate) nodes: BTreeSet<usize>,
    pub(crate) once: BTreeSet<usize>,
    pub(crate) conditions: Vec<Condition>,
    pub(crate) events: BTreeSet<String>,
    /// Pause where the search splits one of these variables.
    pub(crate) variables: BTreeSet<String>,
    /// Pause at each of these, by name.
    pub(crate) at: BTreeSet<String>,
    pub(crate) watches: Vec<String>,
}

/// What a command answers.
#[derive(Clone, Debug, Default)]
pub(crate) struct Reply {
    pub(crate) failed: bool,
    pub(crate) lines: Vec<Line>,
    pub(crate) data: Option<Value>,
    pub(crate) go: Option<Go>,
}

impl Reply {
    pub(crate) fn say(lines: impl IntoIterator<Item = impl Into<Line>>) -> Reply {
        Reply {
            lines: lines.into_iter().map(Into::into).collect(),
            ..Reply::default()
        }
    }

    pub(crate) fn fail(why: impl Into<String>) -> Reply {
        Reply {
            failed: true,
            lines: vec![Line::new().put(Tone::Bad, why)],
            ..Reply::default()
        }
    }

    pub(crate) fn with(mut self, data: Value) -> Reply {
        self.data = Some(data);
        self
    }

    pub(crate) fn go(mut self, go: Go) -> Reply {
        self.go = Some(go);
        self
    }
}

/// Where the solve stands when a command is run.
pub(crate) struct Place<'a> {
    pub(crate) name: &'static str,
    /// `None` after the solve.
    pub(crate) step: Option<&'a Step<'a>>,
}

/// How a debugger behaves, and what it may do.
#[derive(Clone, Debug, Default)]
pub(crate) struct Manner {
    /// Pause only at the end, and only at one without an optimum.
    pub(crate) on_error: bool,
    /// Pause at the first node. If not, only where a breakpoint, Ctrl-C or the end does.
    pub(crate) at_once: bool,
    /// As if someone had said `continue` before the first node.
    pub(crate) goes_on: bool,
    /// The solve is one of another program, which gives the options of the search only.
    pub(crate) lent: bool,
    /// Whether the search may be changed.
    pub(crate) steer: bool,
    /// Give the data of a picture in the answer, and not in a file.
    pub(crate) inline: bool,
}

/// The debugger of one solve and of those that a command starts after it.
pub(crate) struct Session {
    pub(crate) hear: Hear,
    /// The model as given; none for a trace.
    pub(crate) given: Option<std::rc::Rc<discopt_core::expr::ModelRepr>>,
    pub(crate) front: Option<Box<dyn Front>>,
    /// One who is asked everywhere instead.
    pub(crate) guide: Option<Box<dyn Guide>>,
    /// The search whose columns the guide knows.
    pub(crate) guided: (usize, usize),
    pub(crate) manner: Manner,
    pub(crate) stops: Stops,
    /// How it goes on; `None` where it never pauses again.
    pub(crate) mode: Option<Go>,
    /// Commands of a script, before those of the front.
    pub(crate) script: VecDeque<String>,
    /// The files whose commands are being done, each with how many commands of the script
    /// come after its own.
    pub(crate) sources: Vec<(std::path::PathBuf, usize)>,
    /// Ends the solve.
    pub(crate) stop: Arc<AtomicBool>,
    /// Someone wants a pause (Ctrl-C).
    pub(crate) wanted: Arc<AtomicBool>,
    /// A pause was asked for by the front.
    pub(crate) asked: bool,
    pub(crate) greeted: bool,
    /// Seconds between two `progress` events, and when the last was.
    pub(crate) progress: Option<f64>,
    pub(crate) progressed: f64,
    pub(crate) again: Option<Again>,
    /// Steps to go before the next pause for one.
    pub(crate) left: usize,
    /// Settings that `resolve` changed.
    pub(crate) settings: Vec<(String, String)>,
    /// Where the run before was asked to go back to, and the node it had there.
    pub(crate) seek: Option<(usize, u64, Option<Node>)>,
    /// The files that pictures went to.
    pub(crate) pictures: usize,
    pub(crate) steering: super::steer::Steering,
    pub(crate) paused: usize,
    /// Checkpoints of the searches.
    pub(crate) steps: usize,
    /// How the last pause went on.
    pub(crate) last: Go,
}

/// The [`Listener`] of a session.
pub(crate) struct Ear(pub(crate) std::rc::Rc<std::cell::RefCell<Session>>);

impl Listener for Ear {
    fn looks(&self) -> bool {
        self.0.borrow().hear.looks()
    }

    fn begins(&mut self, search: &core::Search<'_>) {
        self.0.borrow_mut().hear.begins(search);
    }

    fn columns(&mut self, own: Vec<core::Own>) {
        self.0.borrow_mut().hear.columns(own);
    }

    fn step(&mut self, step: &Step<'_>) {
        let mut session = self.0.borrow_mut();
        session.hear.hold(true);
        session.step(step);
        session.hear.hold(false);
    }

    fn drops(&mut self, node: &core::Node) {
        self.0.borrow_mut().hear.drops(node);
    }

    fn enters(&mut self, part: &'static str) {
        self.0.borrow_mut().part(part, true);
    }

    fn leaves(&mut self, part: &'static str) {
        self.0.borrow_mut().part(part, false);
    }
}

impl Session {
    pub(crate) fn record(&self) -> &Record {
        &self.hear.record
    }

    /// The search in hand.
    pub(crate) fn search(&self) -> Option<&Search> {
        self.hear.record.search()
    }

    pub(crate) fn hand(&self) -> Option<&Hand> {
        self.hear.hand()
    }

    fn part(&mut self, part: &'static str, enters: bool) {
        let (t, part) = (self.hear.t(), part.to_string());
        self.hear.take(match enters {
            true => Event::Enter { t, part },
            false => Event::Leave { t, part },
        });
        self.meanwhile(&Place {
            name: "running",
            step: None,
        });
    }

    /// Whether the search in hand only helps another one.
    fn helps(&self) -> bool {
        let path = self.search().map_or(&[][..], |s| &s.path);
        path.iter().any(|p| HELPERS.contains(&p.as_str()))
    }

    fn step(&mut self, step: &Step<'_>) {
        // The first pause of a search is before its first node.
        let first = step.at == At::IterStart && self.search().is_some_and(|s| s.now.nodes == 0);
        let helps = self.helps();
        self.hear.step(step);
        self.steps += 1;
        let place = Place {
            name: checkpoint(step.at),
            step: Some(step),
        };
        self.meanwhile(&place);
        if self.guide.is_some() {
            if !helps && step.at != At::Terminated {
                self.guided(&place, "");
            }
            return;
        }
        if self.front.is_none() && self.script.is_empty() {
            return;
        }
        if self.mode.is_none() {
            // No pause is wanted any more: Ctrl-C then ends the solve. The flag stays, for
            // whoever raised it to see that no pause came of it.
            if self.wanted.load(Ordering::Relaxed) {
                self.stop.store(true, Ordering::Relaxed);
            }
            return;
        }
        if let Some(why) = self.reason(step, first, helps) {
            self.pause(&place, &why);
        }
    }

    /// Why it pauses here, if it does.
    fn reason(&mut self, step: &Step<'_>, first: bool, helps: bool) -> Option<String> {
        if std::mem::take(&mut self.asked) {
            return Some("pause".into());
        }
        if self.wanted.swap(false, Ordering::Relaxed) {
            return Some("interrupt".into());
        }
        if self.manner.on_error {
            return None;
        }
        if let Some((search, node, _)) = &self.seek {
            let there = step.at == At::AfterSelect
                && self.search().is_some_and(|s| s.id == *search)
                && step.node.is_some_and(|n| n.id == *node);
            if !there {
                return None;
            }
            return Some(format!("goto {node}"));
        }
        if helps {
            return None;
        }
        let event = match step.at {
            At::IncumbentFound => Some("new_incumbent"),
            At::Terminated => Some("search_ended"),
            At::IterStart if first => Some("search_started"),
            _ => None,
        };
        if let Some(e) = event.filter(|e| self.stops.events.contains(*e)) {
            return Some(format!("event: {e}"));
        }
        if step.at == At::IterStart {
            let at = self.iter();
            let once = self.stops.once.remove(&at);
            if once || self.stops.nodes.contains(&at) {
                return Some(format!("iteration {at}"));
            }
        }
        // There is a depth only once a node is chosen.
        let of_node = match step.at {
            At::IterStart => Some(false),
            At::AfterSelect => Some(true),
            _ => None,
        };
        if let Some(of_node) = of_node {
            let here = |c: &&Condition| c.clauses.iter().any(|c| c.0 == "depth") == of_node;
            let holds = |c: &&Condition| here(c) && c.holds(|m| self.metric(m));
            if let Some(c) = self.stops.conditions.iter().find(holds) {
                return Some(format!("condition: {}", c.text));
            }
        }
        if let Some(Fate::Branched(col, _)) = step.node.and_then(|n| n.fate) {
            let s = self.search()?;
            let name = s.column(column(col, s.form.names.len()));
            if self.stops.variables.contains(&name) {
                return Some(format!("split of {name}"));
            }
        }
        match self.mode {
            Some(Go::Step | Go::Stepi)
                if self.left > 0 && (self.mode == Some(Go::Stepi) || step.at == At::IterStart) =>
            {
                self.left -= 1;
            }
            Some(Go::Stepi) => return Some("stepi".into()),
            Some(Go::Step) if step.at == At::IterStart => return Some("step".into()),
            _ => {}
        }
        let name = checkpoint(step.at);
        (self.stops.at.contains(name)).then(|| format!("stop-at {name}"))
    }

    /// Nodes taken up in the search in hand.
    pub(crate) fn iter(&self) -> usize {
        self.search().map_or(0, |s| s.now.nodes)
    }

    pub(crate) fn metric(&self, name: &str) -> Option<f64> {
        let record = self.record();
        let s = self.search();
        let over = record.done.as_ref();
        match name {
            "elapsed" => Some(over.map_or(self.hear.t(), |d| d.t)),
            "nodes" => Some(over.map_or(self.iter(), |d| d.nodes) as f64),
            "iter" => Some(self.iter() as f64),
            "open" => Some(s?.now.open as f64),
            "search" => Some(s?.id as f64),
            "depth" => Some(f64::from(self.hand()?.node.depth)),
            "bound" => over.map_or_else(|| s?.now.bound, |d| d.bound),
            "incumbent" => over.map_or_else(|| s?.now.best, |d| d.objective),
            "gap" => gap(self.metric("bound"), self.metric("incumbent")),
            _ => None,
        }
    }

    pub(crate) fn metrics(&self) -> Value {
        let all = METRICS.map(|m| (m.to_string(), json!(self.metric(m))));
        Value::Object(all.into_iter().collect())
    }

    /// Ask the guide, and answer until it goes on.
    fn guided(&mut self, place: &Place<'_>, why: &str) {
        let Some(mut guide) = self.guide.take() else {
            return;
        };
        let (at, names, terms) = match self.search() {
            Some(s) => ((s.id, s.terms.len()), &s.form.names[..], &s.terms[..]),
            None => ((0, 0), &[][..], &[][..]),
        };
        let n = names.len();
        let new_search = at.0 != self.guided.0;
        let hand = self.hand().filter(|_| place.name != OVER);
        let own = |v: &[f64]| v[..n.min(v.len())].to_vec();
        let stand = Stand {
            event: self.pause_event(place, why).to_string(),
            names: new_search.then(|| names.to_vec()),
            own: (at != self.guided).then(|| terms.iter().map(|t| t.text.clone()).collect()),
            domain: hand
                .and_then(|h| h.domain.as_ref())
                .map(|d| (own(&d.0), own(&d.1))),
            point: hand.and_then(|h| h.point.as_ref()).map(|x| own(x)),
        };
        self.guided = at;
        let goes_on = guide.at(stand, &mut |text| {
            let mut reply = self.run(text, place);
            if reply.go.is_some() {
                reply = Reply::fail("how this solve goes on is not for a command here");
            }
            let output: Vec<String> = reply.lines.iter().map(Line::plain).collect();
            json!({"ok": !reply.failed, "output": output, "data": reply.data}).to_string()
        });
        if !goes_on {
            self.stop.store(true, Ordering::Relaxed);
            self.last = Go::Quit;
            return; // It is not asked again.
        }
        self.guide = Some(guide);
    }

    fn greet(&mut self) {
        if !std::mem::replace(&mut self.greeted, true) {
            let hello = self.hello();
            if let Some(front) = &mut self.front {
                front.hello(&hello);
            }
        }
    }

    /// Answer what came while the solve ran, and tell how far it is.
    fn meanwhile(&mut self, place: &Place<'_>) {
        // A program is greeted before anything else, a person at the first pause.
        if self.front.as_ref().is_some_and(|f| !f.draws()) {
            self.greet();
        }
        while let Some(command) = self.front.as_mut().and_then(|f| f.meanwhile()) {
            let reply = self.run(&command.text, place);
            if let Some(front) = &mut self.front {
                front.answer(&command, &reply);
            }
            match reply.go {
                Some(Go::Continue) | None => {}
                Some(Go::Step | Go::Stepi) => self.asked = true,
                Some(go) => self.follow(go),
            }
        }
        let t = self.hear.t();
        let due = (self.progress).is_some_and(|every| t - self.progressed >= every);
        if due {
            self.progressed = t;
            let event = self.progress_event();
            if let Some(front) = &mut self.front {
                front.tell(&event);
            }
        }
    }

    pub(crate) fn progress_event(&self) -> Value {
        let mut out = json!({
            "event": "progress",
            "part": self.record().part_now(),
        });
        self.stand(&mut out);
        out
    }

    /// The numbers of an event.
    fn stand(&self, out: &mut Value) {
        out["iter"] = json!(self.iter());
        out["nodes"] = json!(self.metric("nodes").map(|v| v as usize));
        out["open_nodes"] = json!(self.metric("open").unwrap_or(0.0) as usize);
        for name in ["incumbent", "bound", "gap", "elapsed"] {
            out[name] = json!(self.metric(name));
        }
    }

    pub(crate) fn hello(&self) -> Value {
        let form = &self.record().form;
        let overhears = self.front.as_ref().is_some_and(|f| f.overhears());
        let meanwhile: &[&str] = if overhears {
            &["pause", "progress"]
        } else {
            &[]
        };
        let mut out = json!({
            "event": "hello",
            "protocol": PROTOCOL,
            "engine": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "checkpoints": checkpoints(),
            "events": EVENTS,
            "commands": super::commands::NAMES,
            "metrics": METRICS,
            "capabilities": {
                "inspect": true,
                "safe_steer": self.manner.steer,
                "mutate_iterate": false,
                "conditional_breakpoints": "compound_and",
                "event_breakpoints": true,
                "request_ids": true,
                // By another run, whose nodes are compared with those of the last.
                "rewind": "rerun",
                "resolve": true,
                "progress_events": true,
                "terminal_checkpoint": true,
                "pause_batch_lineage": true,
                "pause_created": true,
                "pause_command": overhears,
                // Answered at the next checkpoint.
                "commands_while_running": meanwhile,
                "ask_prompt_only": true,
                "inline_artifacts": true,
                "diagnose": super::diagnose::CODES,
                "viz": super::viz::VIEWS,
            },
            "model": {
                "file": self.record().file,
                "sense": form.sense,
                "variables": form.names.len(),
                "integers": form.integers.len(),
                "constraints": form.n_rows,
            },
            "settings": self.record().settings.iter().map(|(n, v)| json!([n, v])).collect::<Value>(),
        });
        out["steering"] = match self.manner.steer {
            true => json!({"allowed": true, "warning": STEERING}),
            false => json!({"allowed": false, "why": super::READ_ONLY}),
        };
        out
    }

    fn pause_event(&self, place: &Place<'_>, why: &str) -> Value {
        let over = place.name == OVER;
        let mut out = json!({
            "event": if over { "terminated" } else { "pause" },
            "checkpoint": place.name,
            "reason": why,
        });
        self.stand(&mut out);
        let s = self.search();
        out["search"] = json!(s.map(|s| json!({
            "id": s.id, "method": s.method, "path": s.path,
            "ended": s.ended.as_ref().map(|e| &e.1),
        })));
        let hand = self.hand().filter(|_| !over);
        out["n_batch"] = json!(usize::from(hand.is_some()));
        if let (Some(hand), Some(s)) = (hand, s) {
            let node = &hand.node;
            let n = s.form.names.len();
            let batch = |split: Option<core::Split>, status: &str| {
                let var = split.and_then(|s| column(s.col, n));
                json!([
                    var.map_or(-1, |v| v as i64),
                    split.map_or("", |s| if s.upper { "down" } else { "up" }),
                    split.map(|s| s.at),
                    status,
                    split_text(s, split.as_ref()),
                ])
            };
            let rows = |ids: Vec<i64>, up: i64, depth: u32, all: Vec<Value>| {
                let pick = |k: usize| all.iter().map(|r| r[k].clone()).collect::<Value>();
                json!({
                    "ids": ids,
                    "parent": all.iter().map(|_| up).collect::<Vec<_>>(),
                    "depth": all.iter().map(|_| depth).collect::<Vec<_>>(),
                    "branch_var": pick(0),
                    "branch_side": pick(1),
                    "branch_value": pick(2),
                    "status": pick(3),
                    "branch": pick(4),
                })
            };
            let up = node.parent.map_or(-1, |p| p as i64);
            let own = vec![batch(node.split, status(node))];
            out["batch"] = rows(vec![node.id as i64], up, node.depth, own);
            out["node"] = self.node_data(s, node);
            if place.name == "after_process" {
                let children = match node.fate {
                    Some(Fate::Branched(col, at)) => [true, false]
                        .map(|upper| batch(Some(core::Split { col, upper, at }), "pending"))
                        .to_vec(),
                    _ => Vec::new(),
                };
                // They get their numbers when the search takes them up. The parent and the side
                // of the split say which node each of them is then.
                let ids = vec![-1; children.len()];
                out["created"] = rows(ids, node.id as i64, node.depth + 1, children);
            }
        }
        if let Some(d) = self.record().done.as_ref().filter(|_| over) {
            out["status"] = json!(d.status);
            out["hint"] = json!("the solve is over; all commands that look still work");
        }
        out
    }

    /// A node as data.
    pub(crate) fn node_data(&self, s: &Search, node: &core::Node) -> Value {
        let n = s.form.names.len();
        let lp = node.relaxed.map(|l| {
            json!({"status": l.status, "bound": l.bound, "value": l.value,
                   "iterations": l.iterations})
        });
        json!({
            "id": node.id,
            "parent": node.parent,
            "depth": node.depth,
            "branch": split_text(s, node.split.as_ref()),
            "bound": node.bound,
            "relaxation": lp,
            "status": status(node),
            "fate": node.fate.map(Fate::name),
            "split_at": match node.fate {
                Some(Fate::Branched(c, v)) => json!([s.column(column(c, n)), v]),
                _ => Value::Null,
            },
        })
    }

    /// The line over a pause, and one of the node in hand.
    pub(crate) fn header(&self, place: &Place<'_>, why: &str) -> Vec<Line> {
        let s = self.search();
        let title = |line: Line, text: &str| line.put(Tone::Title, text);
        let mut line = title(Line::new().dim("── "), "discopt-dbg").dim(" ── ");
        if place.name == OVER && self.record().done.is_none() {
            line = self.numbers(line.put(Tone::Warn, why).dim("  "));
            return vec![Line::new(), line];
        }
        if let Some(d) = self.record().done.as_ref().filter(|_| place.name == OVER) {
            let tone = match d.status.as_str() {
                "optimal" | "infeasible" => Tone::Good,
                _ => Tone::Warn,
            };
            line = line.text("the solve is over: ").put(tone, &d.status);
            line = self.numbers(line.dim("  "));
            return vec![Line::new(), line];
        }
        if let Some(s) = s {
            let search = match s.id {
                1 => format!("{} search", s.method),
                k => format!("{} search {k}", s.method),
            };
            line = line.text(search).dim(" · ");
        }
        line = line.text("node ").text(self.iter().to_string());
        line = line.put(Tone::Key, format!(" @{}", place.name)).dim("  ");
        let mut out = vec![Line::new(), self.numbers(line)];
        let quiet = ["step", "stepi"].contains(&why);
        if !quiet && !why.is_empty() {
            out.push(Line::new().dim("   because of ").text(why));
        }
        if let Some(path) = s.map(|s| &s.path).filter(|p| !p.is_empty()) {
            out.push(Line::new().dim(format!("   on the model {}", path.join(", "))));
        }
        if let (Some(hand), Some(s)) = (self.hand(), s) {
            out.push(self.node_line(s, &hand.node));
        }
        if let Some((at, x)) = place.step.and_then(|p| Some((p.at, p.found?))) {
            if at == At::IncumbentFound {
                let names = s.map_or(&[][..], |s| &s.form.names);
                out.push(Line::new().dim("   point  ").and(point_line(names, x)));
            }
        }
        out
    }

    /// `bound 1 best 2 gap 50% open 3  0.4s`.
    pub(crate) fn numbers(&self, line: Line) -> Line {
        let get = |m| self.metric(m);
        let mut line = line.dim("bound ");
        line = match get("bound") {
            Some(b) => line.text(num(b)),
            None => line.put(Tone::Bad, "none"),
        };
        line = line.dim("  best ");
        line = match get("incumbent") {
            Some(v) => line.text(num(v)),
            None => line.put(Tone::Warn, "none"),
        };
        if let Some(g) = get("gap") {
            line = line.dim("  gap ").put(Tone::Gap(g), percent(g));
        }
        let open = get("open").unwrap_or(0.0);
        line = line.dim("  open ").text(num(open));
        line.dim(format!("  {}s", some(get("elapsed").map(round))))
    }

    /// `   node 7 from 3, depth 2: x <= 1  bound ..`.
    pub(crate) fn node_line(&self, s: &Search, node: &core::Node) -> Line {
        let mut line = Line::new().dim("   node ").text(node.id.to_string());
        line = match node.parent {
            None => line.dim(", a root"),
            Some(up) => (line.dim(" from ").text(up.to_string()))
                .dim(format!(", depth {}: ", node.depth))
                .name(split_text(s, node.split.as_ref())),
        };
        if let Some(l) = &node.relaxed {
            let tone = match l.status {
                "optimal" => Tone::Plain,
                "infeasible" => Tone::Good,
                _ => Tone::Warn,
            };
            line = line.dim("  relaxation ").put(tone, l.status);
            if let Some(v) = l.bound {
                line = line.dim(" bound ").text(num(v));
            }
        }
        match node.fate {
            Some(Fate::Branched(c, v)) => {
                let name = s.column(column(c, s.form.names.len()));
                (line.dim("  split ").name(name).dim(" at ")).text(num(v))
            }
            Some(fate) => line.dim("  ").put(fate_tone(fate.name()), fate.name()),
            None => line,
        }
    }

    /// Pause here until a command goes on.
    pub(crate) fn pause(&mut self, place: &Place<'_>, why: &str) {
        self.paused += 1;
        self.left = 0;
        self.wanted.store(false, Ordering::Relaxed);
        self.greet();
        let event = self.pause_event(place, why);
        let mut lines = self.header(place, why);
        if let Some((_, _, before)) = self.seek.take() {
            lines.push(self.sought(before.as_ref()));
        }
        for watch in self.stops.watches.clone() {
            let shown = self.run(&format!("print {watch}"), place);
            let indent = |l: Line| Line::from("   ").and(l);
            lines.extend(shown.lines.into_iter().map(indent));
        }
        if let Some(front) = &mut self.front {
            front.paused(&event, &lines);
        }
        loop {
            let command = match self.script.pop_front() {
                Some(text) => {
                    let left = self.script.len();
                    self.sources.retain(|s| s.1 <= left);
                    let command = Command::own(text);
                    if let Some(front) = &mut self.front {
                        front.echo(&command);
                    }
                    Some(command)
                }
                None => {
                    self.sources.clear();
                    let mut front = self.front.take();
                    let read = front
                        .as_mut()
                        .and_then(|f| f.read(&|text| self.complete(text)));
                    self.front = front;
                    read
                }
            };
            let Some(command) = command else {
                // Nobody is there any more: the solve goes on by itself.
                return self.follow(Go::Detach);
            };
            let reply = self.run(&command.text, place);
            if let Some(front) = &mut self.front {
                front.answer(&command, &reply);
            }
            if let Some(go) = reply.go {
                return self.follow(go);
            }
        }
    }

    /// Whether the node that was sought is the one the run before had.
    fn sought(&self, before: Option<&Node>) -> Line {
        let same = |hand: &Hand, before: &Node| {
            let n = self.search().map_or(0, |s| s.form.names.len());
            let split = hand.node.split.map(|s| (column(s.col, n), s.upper, s.at));
            let old = before.split.map(|s| (s.column, s.upper, s.at));
            split == old && hand.node.parent == before.parent
        };
        match (self.hand(), before) {
            (Some(h), Some(b)) if same(h, b) => {
                Line::new().dim("   the same node as in the run before")
            }
            (Some(_), Some(b)) => {
                let s = self.search().expect("it has a node");
                let text = b.split.as_ref().map_or("a root".into(), |c| s.cut(c));
                Line::new().put(
                    Tone::Warn,
                    format!(
                        "   not the node of the run before, which was {text}: \
                         the search went another way"
                    ),
                )
            }
            _ => Line::new().dim("   the run before had no such node"),
        }
    }

    pub(crate) fn follow(&mut self, go: Go) {
        self.last = go.clone();
        self.mode = match go {
            Go::Detach => None,
            Go::Quit => {
                self.stop.store(true, Ordering::Relaxed);
                None
            }
            Go::Again(again) => {
                self.again = Some(again);
                self.stop.store(true, Ordering::Relaxed);
                None
            }
            go => Some(go),
        };
    }

    /// The solve is over: `event` says how.
    pub(crate) fn over(&mut self, event: Event) {
        self.hear.finish(event);
        let missed = self.seek.take();
        let place = Place {
            name: OVER,
            step: None,
        };
        let done = self.record().done.as_ref();
        let status = done.map_or(String::new(), |d| d.status.clone());
        let optimal = status == "optimal";
        if self.guide.is_some() {
            return self.guided(&place, if optimal { "" } else { &status });
        }
        let there = self.front.is_some() || !self.script.is_empty();
        if !there || self.again.is_some() {
            return;
        }
        let quiet = match self.manner.on_error {
            true => optimal,
            // It was only to pause for Ctrl-C, and that did not come.
            false => !self.manner.at_once && !self.manner.goes_on && self.paused == 0,
        };
        if self.mode.is_none() || quiet {
            // A program is told of the end in any case.
            if self.front.as_ref().is_some_and(|f| !f.draws()) {
                self.greet();
            }
            let mut event = self.pause_event(&place, "");
            event["waiting"] = json!(false);
            if let Some(front) = &mut self.front {
                front.tell(&event);
            }
            return;
        }
        let why = match self.manner.on_error {
            true => format!("on-error: {status}"),
            false => match missed {
                Some((_, node, _)) => format!("goto {node}: this run had no such node"),
                None => String::new(),
            },
        };
        self.pause(&place, &why);
    }
}

pub(crate) fn percent(g: f64) -> String {
    match 100.0 * g {
        p if p < 0.0001 => "0%".into(),
        p if p < 1.0 => format!("{}%", discopt_core::text::digits(p, 2)),
        p if p < 1000.0 => format!("{p:.1}%"),
        _ => ">1000%".into(),
    }
}

/// Seconds to a hundredth.
fn round(t: f64) -> f64 {
    (100.0 * t).round() / 100.0
}

/// Whether a fate closes a part of the search for good, or leaves something open.
pub(crate) fn fate_tone(fate: &str) -> Tone {
    match fate {
        "branched" | "again" | "resumed" => Tone::Dim,
        "narrow" | "left" => Tone::Warn,
        "solved" => Tone::Best,
        _ => Tone::Good,
    }
}

/// The words of the protocol for a node.
pub(crate) fn status(node: &core::Node) -> &'static str {
    match node.fate {
        None if node.relaxed.is_some() => "evaluated",
        None => "pending",
        Some(Fate::Branched(..)) => "branched",
        Some(Fate::Solved | Fate::Narrow) => "fathomed",
        Some(Fate::Again) => "pending",
        Some(_) => "pruned",
    }
}

/// `root`, or the split that made a node.
pub(crate) fn split_text(s: &Search, split: Option<&core::Split>) -> String {
    let n = s.form.names.len();
    split.map_or("root".into(), |c| {
        s.cut(&super::event::Cut {
            column: column(c.col, n),
            upper: c.upper,
            at: c.at,
        })
    })
}

/// The values of a point that are not 0.
pub(crate) fn point_line(names: &[String], x: &[f64]) -> Line {
    const MOST: usize = 8;
    let mut line = Line::new();
    let own = x.iter().enumerate().filter(|e| *e.1 != 0.0);
    let all = own.clone().count();
    for (k, (j, v)) in own.take(MOST).enumerate() {
        let name = names.get(j).cloned().unwrap_or(format!("column {j}"));
        line = line.text(if k > 0 { ", " } else { "" }).name(name);
        line = line.text(format!(" = {}", num(*v)));
    }
    match all {
        0 => line.dim("all 0"),
        n if n > MOST => line.dim(format!(", and {} more", n - MOST)),
        _ => line,
    }
}
