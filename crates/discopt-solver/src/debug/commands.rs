//! What each command does.

use super::diagnose::diagnose;
use super::event::{Form, Gap};
use super::hear::finite;
use super::paint::{Line, Tone};
use super::record::Search;
use super::session::{
    fate_tone, percent, point_line, split_text, Again, Condition, Go, Place, Reply, Session,
    EVENTS, METRICS, OVER,
};
use super::{count, num, some, viz};
use discopt_core::bnb::point_check::PointCheck;
use serde_json::{json, Value};

/// Rows that a list shows. `all` as the last word shows more.
const SHOWN: usize = 20;
/// And with `all`.
const ALL: usize = 2000;

/// Where a command wants the node in hand and there is none.
const NO_NODE: &str = "no node live at this checkpoint; 'print node N' shows an earlier one";

fn no_such_node(search: usize, known: usize) -> String {
    match known {
        0 => format!("search {search} has no nodes yet"),
        n => format!("search {search} has the nodes 1 to {n}"),
    }
}

/// Every command: its group, its forms, and what it does.
const HELP: [(&str, &str, &str, &str); 34] = [
    (
        "go on",
        "step",
        "step [N] (s, n)",
        "to the next node, or N on",
    ),
    (
        "go on",
        "stepi",
        "stepi [N] (si)",
        "to the next pause within a node, or N on",
    ),
    (
        "go on",
        "continue",
        "continue (c)",
        "to a breakpoint or the end",
    ),
    ("go on", "run", "run N", "until N nodes are taken up, once"),
    (
        "go on",
        "detach",
        "detach",
        "to the end, without another pause",
    ),
    (
        "go on",
        "quit",
        "quit (q)",
        "end the solve, with the best point and bound so far",
    ),
    (
        "go on",
        "pause",
        "pause",
        "from a program while the solve runs: pause at the next checkpoint",
    ),
    (
        "stop at",
        "break",
        "break N | if COND | on EVENT | var NAME",
        "a breakpoint; alone, the list",
    ),
    (
        "stop at",
        "break",
        "break del N | clear [cond|events|vars]",
        "remove one, or all of a kind",
    ),
    (
        "stop at",
        "tbreak",
        "tbreak N",
        "a breakpoint that works once",
    ),
    (
        "stop at",
        "stop-at",
        "stop-at CHECKPOINT | clear",
        "pause there in every node",
    ),
    (
        "stop at",
        "watch",
        "watch WHAT | clear",
        "print WHAT at every pause",
    ),
    ("look", "info", "info (i)", "where the solve stands"),
    (
        "look",
        "print",
        "print bound | incumbent | gap | point",
        "the numbers, and the best point",
    ),
    (
        "look",
        "print",
        "print node [N] | path [N] | created | open",
        "a node, how the search came to it, its children, the open ones",
    ),
    (
        "look",
        "print",
        "print relax | box [NAME|all]",
        "the relaxation's point, the node's box",
    ),
    (
        "look",
        "print",
        "print var NAME | term NAME | terms",
        "all about a variable or a nonlinear term",
    ),
    (
        "look",
        "print",
        "print equation NAME | objective | model",
        "the model, with its values here",
    ),
    (
        "look",
        "print",
        "print time | searches | stats",
        "where the time went, and what was searched",
    ),
    (
        "look",
        "diff",
        "diff [A [B]]",
        "what this node has that its parent has not, or B and A",
    ),
    (
        "explain",
        "diagnose",
        "diagnose",
        "what holds the solve back, and what to look at next",
    ),
    (
        "explain",
        "viz",
        "viz VIEW [NAME]",
        "draw it: tree progress terms term box branching open lp",
    ),
    (
        "explain",
        "ask",
        "ask QUESTION --prompt-only",
        "a prompt for a language model, with the state in it",
    ),
    ("again", "goto", "goto N", "solve again up to node N"),
    ("again", "restart", "restart", "solve again from the start"),
    (
        "again",
        "resolve",
        "resolve NAME=VALUE ...",
        "solve again with other settings",
    ),
    (
        "change",
        "inject",
        "inject [NAME=VALUE ...]",
        "offer a point; alone, the relaxation's (needs --allow-steer)",
    ),
    (
        "change",
        "hint",
        "hint NAME",
        "split this node at a variable (needs --allow-steer)",
    ),
    (
        "other",
        "save",
        "save FILE",
        "the solve so far, as a .html page or .json",
    ),
    (
        "other",
        "artifacts",
        "artifacts inline | file",
        "where the data of a picture goes",
    ),
    (
        "other",
        "progress",
        "progress on | off | SECONDS",
        "tell how far it is while it runs",
    ),
    (
        "other",
        "source",
        "source FILE",
        "run the commands of a file",
    ),
    ("other", "complete", "complete TEXT", "what a word can be"),
    ("other", "help", "help [COMMAND]", "this"),
];

/// The names of the commands.
pub(crate) const NAMES: [&str; 28] = [
    "step",
    "stepi",
    "continue",
    "run",
    "stop-at",
    "detach",
    "quit",
    "pause",
    "break",
    "tbreak",
    "info",
    "print",
    "watch",
    "diff",
    "diagnose",
    "viz",
    "ask",
    "goto",
    "restart",
    "resolve",
    "inject",
    "hint",
    "save",
    "artifacts",
    "progress",
    "source",
    "complete",
    "help",
];

/// What `print` takes.
const PRINTS: [&str; 21] = [
    "bound",
    "box",
    "created",
    "equation",
    "gap",
    "incumbent",
    "model",
    "node",
    "nodes",
    "objective",
    "open",
    "path",
    "point",
    "relax",
    "searches",
    "stats",
    "term",
    "terms",
    "time",
    "var",
    "rows",
];

fn full(name: &str) -> &str {
    match name {
        "s" | "n" => "step",
        "si" => "stepi",
        "c" => "continue",
        "r" => "run",
        "q" | "exit" => "quit",
        "b" => "break",
        "tb" => "tbreak",
        "i" => "info",
        "p" => "print",
        "h" | "?" => "help",
        "why" => "diagnose",
        "eq" => "equation",
        name => name,
    }
}

/// `name=1 other=2`, with spaces around the `=` or not.
fn pairs(words: &[&str]) -> Result<Vec<(String, String)>, String> {
    let text = words.join(" ").replace(" =", "=").replace("= ", "=");
    let pair = |w: &str| {
        let (a, b) = w
            .split_once('=')
            .ok_or(format!("{w:?} is not NAME=VALUE"))?;
        match a.is_empty() || b.is_empty() {
            true => Err(format!("{w:?} is not NAME=VALUE")),
            false => Ok((a.to_string(), b.to_string())),
        }
    };
    text.split_whitespace().map(pair).collect()
}

/// A node to compare: its lower and upper bounds, its search and its name.
type Side<'a> = (Vec<f64>, Vec<f64>, &'a Search, String);

/// The event that `break on` means by `word`.
fn known_event(word: &str) -> Option<&'static str> {
    let word = match word {
        "incumbent" => "new_incumbent",
        "search" => "search_started",
        word => word,
    };
    EVENTS.into_iter().find(|e| *e == word)
}

/// A bound for a person and for JSON.
fn ends(lo: f64, hi: f64) -> (String, Value) {
    let end = |v: f64| match v.abs() >= 1e20 {
        true => v.signum() * f64::INFINITY,
        false => v,
    };
    let (lo, hi) = (end(lo), end(hi));
    let text = match num(lo) == num(hi) {
        true => format!("= {}", num(lo)),
        false => format!("in [{}, {}]", num(lo), num(hi)),
    };
    (text, json!([finite(lo), finite(hi)]))
}

impl Session {
    /// Do what `text` says.
    pub(crate) fn run(&mut self, text: &str, place: &Place<'_>) -> Reply {
        let words: Vec<&str> = text.split_whitespace().collect();
        let Some((&first, args)) = words.split_first() else {
            return Reply::default();
        };
        let lower = first.to_ascii_lowercase();
        let name = full(&lower);
        let done = self.command(name, args, place);
        done.unwrap_or_else(Reply::fail)
    }

    fn command(&mut self, name: &str, args: &[&str], place: &Place<'_>) -> Result<Reply, String> {
        let whole = |k: usize| -> Result<usize, String> {
            let word = args.get(k).ok_or("a number is missing")?;
            word.parse()
                .map_err(|_| format!("{word:?} is not a whole number"))
        };
        let over = place.name == OVER;
        let flow = |go: Go| Reply::default().go(go);
        Ok(match name {
            "help" => help(args.first().map(|a| full(a))),
            "step" | "stepi" => {
                self.left = args.first().map_or(Ok(1), |_| whole(0))?.max(1) - 1;
                flow(match name {
                    "step" => Go::Step,
                    _ => Go::Stepi,
                })
            }
            "continue" => flow(Go::Continue),
            "detach" if over => flow(Go::Detach),
            "detach" => Reply::say(["detached; the solve runs to its end"]).go(Go::Detach),
            "quit" if over => flow(Go::Quit),
            "quit" => Reply::say(["ending the solve"]).go(Go::Quit),
            "pause" => {
                if place.name == "running" || !self.asked && self.mode == Some(Go::Continue) {
                    self.asked = true;
                }
                Reply::say(["pausing at the next checkpoint"])
            }
            "run" => {
                let n = whole(0)?;
                self.stops.once.insert(n);
                Reply::say([format!("running until {} are taken up", count(n, "node"))])
                    .go(Go::Continue)
            }
            "tbreak" => {
                let n = whole(0)?;
                self.stops.once.insert(n);
                Reply::say([format!("one-shot break at iteration {n}")])
            }
            "break" => self.breaks(args)?,
            "stop-at" => self.stop_at(args)?,
            "watch" => match args {
                [] => {
                    let all = &self.stops.watches;
                    let none = all.is_empty();
                    let text = if none {
                        "(none)".into()
                    } else {
                        all.join(", ")
                    };
                    Reply::say([format!("watches: {text}")]).with(json!({"watches": all}))
                }
                ["clear"] => {
                    self.stops.watches.clear();
                    Reply::say(["watches cleared"])
                }
                what => {
                    let what = what.join(" ");
                    let shown = self.run(&format!("print {what}"), place);
                    if shown.failed {
                        return Ok(shown);
                    }
                    self.stops.watches.push(what.clone());
                    Reply::say([format!("watching: {what}")])
                }
            },
            "info" => self.info(place),
            "print" => self.print(args, place)?,
            "diff" => self.diff(args)?,
            "diagnose" => {
                let findings = diagnose(self.record(), self.hear.t());
                super::diagnose::reply(self.record(), &findings)
            }
            "viz" => self.viz(args, place)?,
            "ask" => self.ask(args, place),
            "goto" => {
                let n = whole(0)? as u64;
                let s = self.search().ok_or("there was no search")?;
                let (id, known) = (s.id, s.nodes.len());
                if n == 0 || (over && n as usize > known) {
                    return Err(no_such_node(id, known));
                }
                self.rerun(
                    Again {
                        to: Some((id, n)),
                        ..Again::default()
                    },
                    format!("solving again, up to node {n}"),
                )
            }
            "restart" => self.rerun(Again::default(), "solving again from the start".into()),
            "resolve" => {
                let settings = pairs(args)?;
                if settings.is_empty() {
                    return Err("usage: resolve NAME=VALUE ..., as on the command line".into());
                }
                let mut model = crate::Model::new();
                crate::cli::set_all(&mut model, &settings).map_err(|e| e.to_string())?;
                let outer = |s: &&(String, String)| super::run::OUTER.contains(&s.0.as_str());
                if let Some((name, _)) = settings.iter().find(outer).filter(|_| self.manner.lent) {
                    return Err(format!(
                        "{name} is an option of the discopt-solver command; here the search \
                         takes time_limit, rel_gap, abs_gap, max_nodes, threads and nlp.*"
                    ));
                }
                let text = settings.iter().map(|(a, b)| format!("{a}={b}"));
                let text = text.collect::<Vec<_>>().join(" ");
                self.rerun(
                    Again {
                        settings,
                        ..Again::default()
                    },
                    format!("solving again with {text}"),
                )
            }
            "inject" => self.inject(args, place)?,
            "hint" => self.hint(args, place)?,
            "save" => self.save(args)?,
            "artifacts" => {
                match args {
                    [] => {}
                    ["inline"] => self.manner.inline = true,
                    ["file"] => self.manner.inline = false,
                    _ => return Err("usage: artifacts inline | file".into()),
                }
                let now = if self.manner.inline { "inline" } else { "file" };
                Reply::say([format!("artifacts: {now}")]).with(json!({"artifacts": now}))
            }
            "progress" => {
                self.progress = match args {
                    [] => return Ok(Reply::default().with(self.progress_event())),
                    ["on"] => Some(1.0),
                    ["off"] => None,
                    [t] => match t.parse::<f64>() {
                        Ok(t) if t >= 0.0 => Some(t),
                        _ => return Err("usage: progress on | off | SECONDS".into()),
                    },
                    _ => return Err("usage: progress on | off | SECONDS".into()),
                };
                let text = match self.progress {
                    Some(t) => format!("progress every {} s", num(t)),
                    None => "no progress".into(),
                };
                Reply::say([text]).with(json!({"every": self.progress}))
            }
            "source" => {
                let path = args.join(" ");
                let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let commands = script(&text);
                let n = commands.len();
                for c in commands.into_iter().rev() {
                    self.script.push_front(c);
                }
                Reply::say([format!("{} from {path}", count(n, "command"))])
            }
            "complete" => {
                let found = self.complete(&args.join(" "));
                Reply::say([found.join(" ")]).with(json!({"candidates": found}))
            }
            other => return Err(format!("unknown command: '{other}' (try 'help')")),
        })
    }

    fn rerun(&mut self, again: Again, text: String) -> Reply {
        if self.given.is_none() {
            return Reply::fail("this is the trace of a solve; there is no model to solve again");
        }
        Reply::say([text]).go(Go::Again(again))
    }

    fn breaks(&mut self, args: &[&str]) -> Result<Reply, String> {
        let stops = &mut self.stops;
        let text = match args {
            [] => {
                let list = |all: Vec<String>| match all.is_empty() {
                    true => "(none)".into(),
                    false => all.join(", "),
                };
                let numbers = |s: &std::collections::BTreeSet<usize>| {
                    list(s.iter().map(ToString::to_string).collect())
                };
                let words =
                    |s: &std::collections::BTreeSet<String>| list(s.iter().cloned().collect());
                let conditions = stops.conditions.iter().map(|c| c.text.clone()).collect();
                let lines = [
                    ("iter breaks: ", numbers(&stops.nodes)),
                    ("temp breaks: ", numbers(&stops.once)),
                    ("conditions:  ", list(conditions)),
                    ("events:      ", words(&stops.events)),
                    ("variables:   ", words(&stops.variables)),
                ];
                let data = json!({
                    "iterations": stops.nodes, "once": stops.once, "events": stops.events,
                    "conditions": stops.conditions.iter().map(|c| &c.text).collect::<Vec<_>>(),
                    "variables": stops.variables,
                });
                let lines = lines.map(|(a, b)| Line::new().dim(a).text(b));
                return Ok(Reply::say(lines).with(data));
            }
            ["if", rest @ ..] => {
                let c = Condition::read(&rest.join(" "))?;
                let text = format!("break if {}", c.text);
                stops.conditions.push(c);
                text
            }
            ["on", event] | [event] if known_event(event).is_some() => {
                let event = known_event(event).unwrap_or_default();
                stops.events.insert(event.to_string());
                format!("break on {event}")
            }
            ["on", ..] => return Err(format!("events: {}", EVENTS.join(", "))),
            ["var", name @ ..] => {
                let name = name.join(" ");
                let found = self.search().map(|s| find(s, &name)).transpose()?;
                let name = match (found, self.search()) {
                    (Some(c), Some(s)) => s.column(Some(c)),
                    _ => name,
                };
                self.stops.variables.insert(name.clone());
                format!("break where the search splits {name}")
            }
            ["del", n] => {
                let n: usize = n
                    .parse()
                    .map_err(|_| format!("{n:?} is not a whole number"))?;
                let had = stops.nodes.remove(&n) | stops.once.remove(&n);
                if !had {
                    return Err(format!("no break at iteration {n}"));
                }
                format!("removed break {n}")
            }
            ["clear", what @ ..] => {
                let what = what.first().copied().unwrap_or("all");
                let all = what == "all";
                if !["all", "cond", "conditions", "events", "vars"].contains(&what) {
                    return Err("usage: break clear [cond|events|vars]".into());
                }
                if all || what.starts_with("cond") {
                    stops.conditions.clear();
                }
                if all || what == "events" {
                    stops.events.clear();
                }
                if all || what == "vars" {
                    stops.variables.clear();
                }
                if all {
                    stops.nodes.clear();
                    stops.once.clear();
                }
                format!("cleared {what} breakpoints")
            }
            [n] => {
                let n: usize = (n.parse()).map_err(|_| format!("{n:?}: see 'help break'"))?;
                stops.nodes.insert(n);
                format!("break at iteration {n}")
            }
            _ => return Err("see 'help break'".into()),
        };
        Ok(Reply::say([text]))
    }

    fn stop_at(&mut self, args: &[&str]) -> Result<Reply, String> {
        let known = super::session::checkpoints();
        let stops = &mut self.stops.at;
        match args {
            [] => {
                let all: Vec<&String> = stops.iter().collect();
                let text = match all.is_empty() {
                    true => "(none)".to_string(),
                    false => stops.iter().cloned().collect::<Vec<_>>().join(", "),
                };
                Ok(Reply::say([format!("stopping at: {text}")]).with(json!({"stop_at": all})))
            }
            ["clear"] => {
                stops.clear();
                Ok(Reply::say(["stop-at cleared"]))
            }
            [name] => {
                let name = match *name {
                    "start" => "iter_start",
                    "sel" | "select" => "after_select",
                    "steer" | "import" => "before_import",
                    "process" | "branch" => "after_process",
                    "incumbent" => "incumbent_found",
                    "end" | "done" => OVER,
                    name => name,
                };
                if !known.contains(&name) {
                    return Err(format!("checkpoints: {}", known.join(", ")));
                }
                stops.insert(name.into());
                Ok(Reply::say([format!("will stop at {name}")]))
            }
            _ => Err("usage: stop-at CHECKPOINT | clear".into()),
        }
    }

    fn info(&self, place: &Place<'_>) -> Reply {
        let get = |m| self.metric(m);
        let line = Line::new().put(Tone::Key, format!("[{}]", place.name));
        let line = line.text(format!(
            " iter={} nodes={} open={} incumbent={} bound={} gap={} t={:.2}s",
            self.iter(),
            some(get("nodes")),
            some(get("open")),
            some(get("incumbent")),
            some(get("bound")),
            get("gap").map_or("none".into(), percent),
            get("elapsed").unwrap_or(0.0),
        ));
        let mut lines = vec![line];
        let record = self.record();
        if let Some(s) = self.search() {
            let mut line = Line::new().dim("search ").text(s.id.to_string());
            line = line.dim(", method ").text(&s.method);
            if !s.path.is_empty() {
                line = line.dim(", on the model ").text(s.path.join(", "));
            }
            let fates = s.fates();
            let fates = fates.iter().map(|(f, n)| format!("{n} {f}"));
            let fates = fates.collect::<Vec<_>>().join(", ");
            lines.push(line);
            if !fates.is_empty() {
                lines.push(Line::new().dim("nodes: ").text(fates));
            }
        }
        if let Some(part) = record.part_now() {
            lines.push(Line::new().dim("doing: ").text(part));
        }
        Reply::say(lines).with(json!({
            "metrics": self.metrics(),
            "checkpoint": place.name,
            "search": self.search().map(|s| json!({
                "id": s.id, "method": s.method, "path": s.path, "fates": s.fates(),
                "points": s.points.len(),
            })),
            "part": record.part_now(),
            "status": record.done.as_ref().map(|d| &d.status),
        }))
    }

    fn print(&mut self, args: &[&str], place: &Place<'_>) -> Result<Reply, String> {
        let Some((&what, rest)) = args.split_first() else {
            return Err(format!("usage: print WHAT, one of {}", PRINTS.join(", ")));
        };
        let lower = what.to_ascii_lowercase();
        let (rest, most) = match rest.split_last() {
            Some((&"all", rest)) => (rest, ALL),
            _ => (rest, SHOWN),
        };
        let one = |name: &str, v: Option<f64>| {
            let line = Line::new().dim(format!("{name} = ")).text(some(v));
            Reply::say([line]).with(json!({ name: v }))
        };
        let found = match full(&lower) {
            "incumbent" | "inc" => {
                let mut out = one("incumbent", self.metric("incumbent"));
                if let Some((form, x)) = self.best_point() {
                    out.lines.push(point_line(&form.names, &x));
                    let data = point_data(form, &x, most);
                    let value = self.metric("incumbent");
                    out.data = Some(json!({"incumbent": value, "point": data}));
                }
                out
            }
            "bound" | "lb" => one("bound", self.metric("bound")),
            "gap" => one("gap", self.metric("gap")),
            "stats" => return Ok(self.info(place)),
            "point" => {
                let (form, x) = self.best_point().ok_or("there is no point yet")?;
                values(form, &x, most, "the best point")
            }
            "nodes" => {
                let Ok((s, hand)) = self.in_hand(place) else {
                    return Ok(Reply::say([NO_NODE]));
                };
                let row = self.node_data(s, &hand.node);
                let line = self.node_line(s, &hand.node);
                Reply::say([line]).with(json!({"node_ids": [hand.node.id], "nodes": [row]}))
            }
            "node" => self.print_node(rest, most, place)?,
            "path" => self.print_path(rest)?,
            "created" => {
                let Ok((s, hand)) = self.in_hand(place) else {
                    return Ok(Reply::say([NO_NODE]));
                };
                let Some(discopt_core::debug::Fate::Branched(col, at)) = hand.node.fate else {
                    return Ok(Reply::say(["no children created at this checkpoint"])
                        .with(json!({"created": []})));
                };
                let child =
                    |upper| split_text(s, Some(&discopt_core::debug::Split { col, upper, at }));
                let both = [child(true), child(false)];
                let lines = (both.iter())
                    .map(|c| Line::new().dim("  ").name(c))
                    .collect::<Vec<_>>();
                let head = Line::from(format!("node {} was split in two:", hand.node.id));
                let rows = both.map(
                    |c| json!({"parent": hand.node.id, "depth": hand.node.depth + 1, "branch": c}),
                );
                Reply::say([vec![head], lines].concat()).with(json!({"created": rows}))
            }
            "relax" => {
                let (s, hand) = self.in_hand(place)?;
                let x = hand.point.clone().or_else(|| place.step?.look.point());
                let x =
                    x.ok_or("the relaxation has no point here; it is there at before_import")?;
                let bound = hand.node.relaxed.and_then(|r| r.bound);
                let mut out = values(
                    &s.form,
                    &x[..s.form.names.len().min(x.len())],
                    most,
                    "its point",
                );
                let head = Line::new().dim("bound = ").text(some(bound));
                out.lines.insert(0, head);
                let fractional = hand.fractional;
                if let Some(n) = fractional.filter(|&n| n > 0) {
                    let text = format!("{} with a fraction", count(n, "integer variable"));
                    out.lines.push(Line::new().put(Tone::Warn, text));
                }
                let known: Vec<Value> = x.iter().take(most).map(|&v| json!(finite(v))).collect();
                out.data = Some(json!({
                    "bound": bound, "x": known, "n": s.form.names.len(),
                    "feasible": hand.breaks.is_none() && fractional == Some(0),
                    "fractional": fractional,
                }));
                out
            }
            "box" => {
                let (lo, hi, s, whose) = self.domain(place)?;
                boxes(s, &lo, &hi, &rest.join(" "), most, &whose)?
            }
            "open" => {
                let s = self.search().ok_or("there was no search")?;
                let all = viz::open_nodes(s);
                let mut lines = vec![Line::from(format!(
                    "{}, the one with the worst bound first",
                    count(all.len(), "open node")
                ))];
                for o in all.iter().take(most) {
                    let line = Line::new().dim("  from node ").text(o.parent.to_string());
                    let line = line.dim(format!(", depth {}: ", o.depth)).name(&o.split);
                    lines.push(line.dim("  bound ").text(some(o.bound)));
                }
                more(&mut lines, all.len(), most);
                Reply::say(lines).with(json!({"n": all.len(), "open": (all.iter().take(most))
                    .map(|o| json!({"parent": o.parent, "depth": o.depth, "branch": o.split,
                                    "bound": o.bound})).collect::<Vec<_>>()}))
            }
            "var" => self.variable(&rest.join(" "), place)?,
            "terms" => {
                let s = self.search().ok_or("there was no search")?;
                let live = self
                    .hand()
                    .map(|h| h.gaps.clone())
                    .filter(|g| !g.is_empty());
                let gaps = live.unwrap_or_else(|| s.last_gaps().to_vec());
                terms(s, &gaps, most)
            }
            "term" => self.term(&rest.join(" "), place)?,
            "equation" | "row" => self.equation(&rest.join(" "), place)?,
            "rows" | "equations" => {
                let form = &self.search().map_or(&self.record().form, |s| &s.form);
                let line =
                    |r: &super::event::Row| Line::new().name(format!("{}: ", r.name)).text(&r.text);
                let mut lines: Vec<Line> = form.rows.iter().take(most).map(line).collect();
                more(&mut lines, form.n_rows, most);
                let rows: Vec<_> = form.rows.iter().take(most).collect();
                Reply::say(lines).with(json!({"n": form.n_rows, "rows": rows}))
            }
            "objective" => self.objective(),
            "model" => {
                let form = &self.record().form;
                let head = format!(
                    "{}, {} integer, {}",
                    count(form.names.len(), "variable"),
                    form.integers.len(),
                    count(form.n_rows, "constraint")
                );
                let mut lines = vec![Line::from(head)];
                lines.push(
                    Line::new()
                        .dim(format!("{} ", form.sense))
                        .text(&form.objective),
                );
                for r in form.rows.iter().take(most) {
                    lines.push(Line::new().name(format!("  {}: ", r.name)).text(&r.text));
                }
                more(&mut lines, form.n_rows, most);
                Reply::say(lines).with(json!({
                    "variables": form.names.len(), "integers": form.integers.len(),
                    "constraints": form.n_rows, "sense": form.sense,
                    "objective": form.objective,
                    "rows": form.rows.iter().take(most).collect::<Vec<_>>(),
                }))
            }
            "time" | "parts" => self.time(),
            "searches" => {
                let mut lines = Vec::new();
                let mut data = Vec::new();
                for s in &self.record().searches {
                    let ended = s.ended.as_ref().map_or("running", |e| &e.1);
                    let mut line = Line::new().text(format!("{:3}  ", s.id));
                    line = line.text(format!("{:8} {:8} nodes  ", s.method, s.now.nodes));
                    line = line
                        .put(Tone::Good, ended)
                        .dim("  bound ")
                        .text(some(s.now.bound));
                    line = line.dim("  best ").text(some(s.now.best));
                    if !s.path.is_empty() {
                        line = line.dim(format!("  on the model {}", s.path.join(", ")));
                    }
                    lines.push(line);
                    data.push(json!({"id": s.id, "method": s.method, "path": s.path,
                        "nodes": s.now.nodes, "ended": s.ended.as_ref().map(|e| &e.1),
                        "bound": s.now.bound, "best": s.now.best, "began": s.began}));
                }
                Reply::say(lines).with(json!({ "searches": data }))
            }
            view if super::viz::VIEWS.contains(&view) => {
                return Err(format!("a picture: see 'viz {view}'"));
            }
            other => {
                return Err(format!(
                    "unknown print target: '{other}'; it is one of {}",
                    PRINTS.join(", ")
                ))
            }
        };
        Ok(found)
    }

    /// The search and the node of this pause.
    fn in_hand<'a>(
        &'a self,
        place: &Place<'_>,
    ) -> Result<(&'a Search, &'a super::hear::Hand), String> {
        let hand = self.hand().filter(|_| place.name != OVER);
        match (self.search(), hand) {
            (Some(s), Some(h)) => Ok((s, h)),
            _ => Err(NO_NODE.into()),
        }
    }

    /// The best point of the search in hand, or of the solve when it is over.
    pub(crate) fn best_point(&self) -> Option<(&Form, Vec<f64>)> {
        let (form, x) = match &self.record().done {
            Some(d) => (&self.record().form, d.objective.map(|_| &d.x)?),
            None => {
                let s = self.search()?;
                (&s.form, &s.points.last()?.x)
            }
        };
        let mut out = vec![0.0; form.names.len()];
        for &(j, v) in x.iter().filter(|e| e.0 < form.names.len()) {
            out[j] = v;
        }
        Some((form, out))
    }

    /// The nodes from the root to one.
    fn print_path(&self, args: &[&str]) -> Result<Reply, String> {
        let s = self.search().ok_or("there was no search")?;
        // The one in hand is not among those that are done with.
        let hand = self
            .hand()
            .filter(|_| args.is_empty() && self.record().done.is_none());
        let mut at = match (args, hand) {
            ([], Some(h)) => h.node.parent,
            ([], None) => s.nodes.last().map(|n| n.node),
            ([n], _) => Some(
                n.parse()
                    .map_err(|_| format!("{n:?} is not a whole number"))?,
            ),
            _ => return Err("usage: print path [N]".into()),
        };
        let mut rows = Vec::new();
        if let Some(h) = hand {
            let split = h.node.split.as_ref().map(|c| split_text(s, Some(c)));
            rows.push((
                h.node.id,
                split,
                h.node.bound.and_then(finite),
                "in hand".to_string(),
            ));
        }
        while let Some(id) = at {
            let known = s.nodes.len();
            let node = s.get(id).ok_or_else(|| no_such_node(s.id, known))?;
            let split = node.split.as_ref().map(|c| s.cut(c));
            rows.push((id, split, node.bound, node.fate.clone()));
            at = node.parent;
        }
        rows.reverse();
        let lines = rows.iter().map(|(id, split, bound, fate)| {
            let line = Line::new().dim("  node ").text(format!("{id:<6} "));
            let line = line.name(split.as_deref().unwrap_or("a root"));
            line.dim("  bound ")
                .text(some(*bound))
                .put(fate_tone(fate), format!("  {fate}"))
        });
        let lines: Vec<Line> = lines.collect();
        let data = rows.iter().map(|(id, split, bound, fate)| {
            json!({"node": id, "split": split, "bound": bound, "fate": fate})
        });
        let data: Vec<Value> = data.collect();
        Ok(Reply::say(lines).with(json!({ "path": data })))
    }

    fn print_node(&self, args: &[&str], most: usize, place: &Place<'_>) -> Result<Reply, String> {
        let live = matches!(args, [] | ["0"]);
        if let (true, Ok((s, hand))) = (live, self.in_hand(place)) {
            let mut lines = vec![self.node_line(s, &hand.node)];
            let mut data = self.node_data(s, &hand.node);
            if let Some(d) = &hand.domain {
                let n = s.form.names.len();
                let known = |v: &[f64]| -> Vec<Value> {
                    v.iter()
                        .take(n.min(ALL))
                        .map(|&v| json!(finite(v)))
                        .collect()
                };
                (data["lb"], data["ub"]) = (json!(known(&d.0)), json!(known(&d.1)));
                let shown = boxes(s, &d.0[..n], &d.1[..n], "", most, "its box")?;
                lines.extend(shown.lines);
            }
            return Ok(Reply::say(lines).with(data));
        }
        let s = self.search().ok_or("there was no search")?;
        let id: u64 = match args {
            [] | ["0"] if s.nodes.is_empty() => return Ok(Reply::say([NO_NODE])),
            [] | ["0"] => s.nodes.len() as u64,
            [n] => n
                .parse()
                .map_err(|_| format!("{n:?} is not a whole number"))?,
            _ => return Err("usage: print node [N]".into()),
        };
        let known = s.nodes.len();
        let node = (s.get(id)).ok_or_else(|| no_such_node(s.id, known))?;
        let split = node.split.as_ref().map_or("root".into(), |c| s.cut(c));
        let mut line = Line::new().dim("node ").text(id.to_string());
        line = match node.parent {
            Some(up) => (line.dim(" from ").text(up.to_string()))
                .dim(format!(", depth {}: ", node.depth))
                .name(&split),
            None => line.dim(", a root"),
        };
        line = line.dim("  bound ").text(some(node.bound));
        line = line.dim("  ").put(fate_tone(&node.fate), &node.fate);
        if let Some((c, v)) = node.branch {
            line = line
                .dim(" at ")
                .name(s.column(c))
                .text(format!(" = {}", num(v)));
        }
        let mut lines = vec![line];
        if let Some(lp) = &node.lp {
            lines.push(
                (Line::new().dim("relaxation ").text(&lp.status)).dim(format!(
                    "  value {}  proved {}  {}",
                    some(lp.value),
                    some(lp.bound),
                    count(lp.iterations, "iteration")
                )),
            );
        }
        for g in &node.gaps {
            lines.push(gap_line(s, g));
        }
        for &(c, l, h) in node.moved.iter().take(most) {
            let (l, h) = (l.unwrap_or(f64::NEG_INFINITY), h.unwrap_or(f64::INFINITY));
            let line = Line::new().dim("  tighter: ").name(s.column(Some(c)));
            lines.push(line.text(format!(" {}", ends(l, h).0)));
        }
        more(&mut lines, node.moved.len(), most);
        let children: Vec<u64> = (s.nodes.iter())
            .filter(|n| n.parent == Some(id))
            .map(|n| n.node)
            .collect();
        if !children.is_empty() {
            let text = children.iter().map(u64::to_string).collect::<Vec<_>>();
            lines.push(Line::new().dim("children ").text(text.join(", ")));
        }
        let mut data = json!(node);
        data["bound"] = data["own_bound"].take();
        data["id"] = json!(id);
        data["branch"] = json!(split);
        data["split_at"] = json!(node.branch.map(|(c, v)| json!([s.column(c), v])));
        data["children"] = json!(children);
        data["moved"] = (node.moved.iter().take(most))
            .map(|&(c, l, h)| json!([s.column(Some(c)), l, h]))
            .collect();
        data["gaps"] = node.gaps.iter().map(|g| gap_data(s, g)).collect();
        Ok(Reply::say(lines).with(data))
    }

    /// The box in hand, or that of the last node.
    fn domain<'a>(&'a self, place: &Place<'_>) -> Result<Side<'a>, String> {
        let s = self.search().ok_or("there was no search")?;
        if place.name != OVER {
            let live = place.step.and_then(|p| p.look.domain());
            let live = live.or_else(|| {
                self.hand()
                    .and_then(|h| Some((**h.domain.as_ref()?).clone()))
            });
            if let (Some((lo, hi)), Some(h)) = (live, self.hand()) {
                return Ok((lo, hi, s, format!("the box of node {}", h.node.id)));
            }
        }
        let (id, whose) = match s.nodes.is_empty() {
            true => return Err("no node was taken up yet".into()),
            false => (1, "the box of node 1".to_string()),
        };
        let (lo, hi) = s.domain(id).ok_or("its box was not kept")?;
        Ok((lo, hi, s, whose))
    }

    fn variable(&self, name: &str, place: &Place<'_>) -> Result<Reply, String> {
        let s = self.search().ok_or("there was no search")?;
        let j = find(s, name)?;
        let n = s.form.names.len();
        if j >= n {
            return self.term(name, place);
        }
        let own = &s.form.names[j];
        let kind = match s.form.integers.binary_search(&j) {
            Ok(_) => "an integer variable",
            Err(_) => "a variable",
        };
        let mut lines = vec![Line::new().name(own).dim(format!(", {kind}"))];
        let mut data = json!({"name": own, "column": j, "integer": kind != "a variable"});
        let mut side = |label: &str, key: &str, lo: f64, hi: f64| {
            let (text, value) = ends(lo, hi);
            lines.push(Line::new().dim(format!("  {label:12}")).text(text));
            data[key] = value;
        };
        side(
            "as given",
            "declared",
            s.form.low[j].unwrap_or(f64::NEG_INFINITY),
            s.form.high[j].unwrap_or(f64::INFINITY),
        );
        if let Some((lo, hi)) = s.domain(1) {
            side("at the root", "root", lo[j], hi[j]);
        }
        if let Ok((_, h)) = self.in_hand(place) {
            if let Some(d) = &h.domain {
                side("in this node", "here", d.0[j], d.1[j]);
            }
        }
        if let Some(x) = self.hand().and_then(|h| h.point.as_ref()) {
            lines.push(
                Line::new()
                    .dim("  relaxation  ")
                    .text(format!("= {}", num(x[j]))),
            );
            data["relaxation"] = json!(finite(x[j]));
        }
        if let Some((_, x)) = self.best_point() {
            lines.push(
                Line::new()
                    .dim("  best point  ")
                    .text(format!("= {}", num(x[j]))),
            );
            data["best"] = json!(x[j]);
        }
        let splits = s
            .nodes
            .iter()
            .filter(|n| n.branch.is_some_and(|b| b.0 == Some(j)));
        let splits = splits.count();
        lines.push(
            Line::new()
                .dim("  split       ")
                .text(count(splits, "time")),
        );
        data["splits"] = json!(splits);
        let reading: Vec<&str> = (s.terms.iter())
            .filter(|t| t.reads.contains(&Some(j)))
            .map(|t| t.text.as_str())
            .collect();
        if !reading.is_empty() {
            let mut line = Line::new().dim("  in the terms  ");
            for (k, t) in reading.iter().take(SHOWN).enumerate() {
                line = line.text(if k > 0 { ", " } else { "" }).name(*t);
            }
            lines.push(line);
        }
        data["terms"] = json!(reading.iter().take(SHOWN).collect::<Vec<_>>());
        if let Some(m) = self.hear.model() {
            let rows: Vec<String> = (m.constraints.iter().enumerate())
                .filter(|(_, r)| super::hear::reads(m, r.body).contains(&j))
                .map(|(k, r)| r.name.clone().unwrap_or(format!("c{k}")))
                .take(SHOWN)
                .collect();
            if !rows.is_empty() {
                lines.push(Line::new().dim("  in the rows   ").text(rows.join(", ")));
            }
            data["rows"] = json!(rows);
        }
        Ok(Reply::say(lines).with(data))
    }

    fn term(&self, name: &str, place: &Place<'_>) -> Result<Reply, String> {
        let s = self.search().ok_or("there was no search")?;
        let n = s.form.names.len();
        let c = find_term(s, name)?;
        let t = &s.terms[c - n];
        let mut lines = vec![Line::new().name(&t.text).dim(format!(", term {}", c - n))];
        let reads: Vec<String> = t.reads.iter().map(|&r| s.column(r)).collect();
        let mut data = json!({"term": c - n, "text": t.text, "reads": reads});
        if let Ok((lo, hi, ..)) = self.domain(place) {
            for (label, k) in t
                .reads
                .iter()
                .map(|&r| (s.column(r), r))
                .chain([(t.text.clone(), Some(c))])
            {
                if let Some(k) = k.filter(|&k| k < lo.len()) {
                    let line = Line::new().dim("  ").name(label);
                    lines.push(line.text(format!(" {}", ends(lo[k], hi[k]).0)));
                }
            }
            if c < lo.len() {
                data["box"] = ends(lo[c], hi[c]).1;
            }
        }
        let live = self.hand().map_or(&[][..], |h| &h.gaps);
        let live = live.iter().find(|g| g.column == c);
        match live.or_else(|| s.last_gaps().iter().find(|g| g.column == c)) {
            Some(g) => {
                lines.push(gap_line(s, g));
                data["now"] = gap_data(s, g);
            }
            None => lines.push(Line::new().dim("  no distance from its function in the last node")),
        }
        if let Some(w) = s.worst().iter().find(|w| w.column == c) {
            lines.push(Line::new().dim("  so far: ").text(format!(
                "the furthest in {}, {} away on average where it was among the worst, {} at most",
                count(w.first, "node"),
                num(w.mean),
                num(w.most)
            )));
            data["worst_in"] = json!(w.first);
            data["mean"] = json!(finite(w.mean));
            data["most"] = json!(finite(w.most));
        }
        Ok(Reply::say(lines).with(data))
    }

    fn equation(&self, name: &str, place: &Place<'_>) -> Result<Reply, String> {
        let record = self.record();
        let s = self.search();
        let form = s.map_or(&record.form, |s| &s.form);
        let k = (form.rows.iter().position(|r| r.name == name))
            .or_else(|| name.parse().ok().filter(|&k: &usize| k < form.rows.len()))
            .ok_or_else(|| {
                let near = near(name, form.rows.iter().map(|r| r.name.as_str()));
                format!("no constraint {name:?}{near}")
            })?;
        let row = &form.rows[k];
        let mut lines = vec![Line::new().name(format!("{}: ", row.name)).text(&row.text)];
        let mut data = json!({"name": row.name, "row": k, "text": row.text});
        let mut judge = |label: &str, key: &str, x: &[f64]| {
            let Some(m) = self.hear.model() else { return };
            let Ok(mut check) = PointCheck::new(m) else {
                return;
            };
            let value = check.linearize(Some(k), x).0;
            let kept = check.row(k, x);
            let line = Line::new().dim(format!("  at {label}: ")).text(num(value));
            lines.push(match &kept {
                Ok(()) => line.put(Tone::Good, "  holds"),
                Err(why) => {
                    let why = why.split_once(" is ").map_or(why.as_str(), |w| w.1);
                    line.put(Tone::Bad, format!("  {why}"))
                }
            });
            data[key] = json!({"value": finite(value), "holds": kept.is_ok()});
        };
        if place.name != OVER {
            if let Some(x) = self.hand().and_then(|h| h.point.as_ref()) {
                judge("the relaxation's point", "relaxation", x);
            }
            if let Some((_, x)) = self.best_point() {
                judge("the best point", "best", &x);
            }
        }
        Ok(Reply::say(lines).with(data))
    }

    fn objective(&self) -> Reply {
        let record = self.record();
        let s = self.search();
        let form = s.map_or(&record.form, |s| &s.form);
        let head = Line::new()
            .dim(format!("{} ", form.sense))
            .text(&form.objective);
        let mut lines = vec![head];
        let parts = s.map_or(&[][..], |s| &s.parts);
        if !parts.is_empty() {
            lines.push(Line::new().dim("its parts, over the box of the root:"));
        }
        let up = form.sense != "maximize";
        for p in parts.iter().take(SHOWN) {
            let (lo, hi) = (
                p.low.unwrap_or(f64::NEG_INFINITY),
                p.high.unwrap_or(f64::INFINITY),
            );
            let open = if up { p.low } else { p.high }.is_none();
            let line = Line::new().dim("  ").name(&p.text);
            let tone = if open { Tone::Bad } else { Tone::Plain };
            lines.push(line.put(tone, format!("  {}", ends(lo, hi).0)));
        }
        more(&mut lines, parts.len(), SHOWN);
        Reply::say(lines).with(json!({
            "sense": form.sense, "objective": form.objective,
            "parts": parts.iter().take(SHOWN).collect::<Vec<_>>(), "n_parts": parts.len(),
        }))
    }

    fn time(&self) -> Reply {
        let record = self.record();
        let spent = record.spent_until(self.hear.t());
        let all: f64 = spent.iter().map(|s| s.seconds).sum();
        let mut lines = vec![Line::from(format!("{all:.3} s in all"))];
        for s in spent.iter().filter(|s| s.seconds > 0.0005 * all) {
            let share = s.seconds / all.max(1e-12);
            let line = Line::new().text(format!("  {:9.3} s ", s.seconds));
            let line = line.put(Tone::Heat(share), format!("{:>6} ", percent(share)));
            let line = line.put(Tone::Heat(share), format!("{:12}", viz::bar(share, 12)));
            let times = match s.calls {
                0 | 1 => String::new(),
                n => format!("  {n} times"),
            };
            lines.push(line.text(format!(" {}", s.name)).dim(times));
        }
        let data = (spent.iter())
            .map(|s| json!({"part": s.name, "seconds": s.seconds, "calls": s.calls}))
            .collect::<Vec<_>>();
        Reply::say(lines).with(json!({"seconds": all, "parts": data}))
    }

    fn diff(&self, args: &[&str]) -> Result<Reply, String> {
        let s = self.search().ok_or("there was no search")?;
        let number = |w: &str| -> Result<u64, String> {
            w.parse()
                .map_err(|_| format!("{w:?} is not a whole number"))
        };
        let last = self.hand().map_or(s.nodes.len() as u64, |h| h.node.id);
        let parent = |id: u64| {
            let live = self.hand().filter(|h| h.node.id == id);
            let up = live.map_or_else(|| s.get(id)?.parent, |h| h.node.parent);
            up.ok_or(format!("node {id} is a root"))
        };
        let (a, b) = match args {
            [] => (parent(last)?, last),
            [b] => (parent(number(b)?)?, number(b)?),
            [a, b] => (number(a)?, number(b)?),
            _ => return Err("usage: diff [A [B]]".into()),
        };
        let domain = |id: u64| {
            let live = self.hand().filter(|h| h.node.id == id);
            let live = live.and_then(|h| Some((**h.domain.as_ref()?).clone()));
            live.or_else(|| s.domain(id))
                .ok_or(format!("there is no node {id}"))
        };
        let ((la, ha), (lb, hb)) = (domain(a)?, domain(b)?);
        let n = s.form.names.len();
        let moved: Vec<usize> = (0..la.len().min(lb.len()))
            .filter(|&j| (la[j], ha[j]) != (lb[j], hb[j]) && !lb[j].is_nan() && !la[j].is_nan())
            .collect();
        let of = |id: u64| {
            let live = self
                .hand()
                .filter(|h| h.node.id == id)
                .map(|h| h.node.bound);
            live.unwrap_or_else(|| s.get(id).and_then(|n| n.bound))
        };
        let (ba, bb) = (of(a), of(b));
        let mut lines = vec![(Line::new().text(format!("node {a} -> node {b}")))
            .dim("  bound ")
            .text(format!("{} -> {}", some(ba), some(bb)))];
        if let (Some(x), Some(y)) = (ba, bb) {
            let gain = s.sign() * (y - x);
            let tone = if gain > 0.0 { Tone::Good } else { Tone::Dim };
            let last = lines.pop().expect("one line");
            lines.push(last.put(
                tone,
                format!("  {}{}", if gain >= 0.0 { "+" } else { "" }, num(gain)),
            ));
        }
        for &j in moved.iter().take(SHOWN) {
            let kind = if j < n { "" } else { " (term)" };
            let line = Line::new().dim("  ").name(s.column(Some(j))).dim(kind);
            let (x, y) = (ends(la[j], ha[j]).0, ends(lb[j], hb[j]).0);
            lines.push(line.text(format!("  {x} -> {y}")));
        }
        more(&mut lines, moved.len(), SHOWN);
        if moved.is_empty() {
            lines.push(Line::new().dim("  the same box"));
        }
        let data = (moved.iter().take(SHOWN))
            .map(|&j| {
                json!({"column": s.column(Some(j)), "from": ends(la[j], ha[j]).1,
                               "to": ends(lb[j], hb[j]).1})
            })
            .collect::<Vec<_>>();
        Ok(Reply::say(lines).with(json!({
            "from": a, "to": b, "bound": [ba, bb], "moved": data, "n_moved": moved.len(),
        })))
    }

    fn ask(&mut self, args: &[&str], place: &Place<'_>) -> Reply {
        let only = args.contains(&"--prompt-only");
        let question: Vec<&str> = (args.iter())
            .filter(|a| **a != "--prompt-only")
            .copied()
            .collect();
        let question = match question.is_empty() {
            true => "Why is this solve not done yet, and what should I try?".into(),
            false => question.join(" "),
        };
        let mut text = String::from(
            "You are looking at a paused global optimization solve (branch and bound) in the \
             discopt debugger. The bound is proved: no feasible point is better. The best \
             point is checked on the model.\n",
        );
        for command in [
            "info",
            "print model",
            "print objective",
            "print time",
            "diagnose",
            "print terms",
        ] {
            let shown = self.run(command, place);
            text += &format!("\n> {command}\n");
            for l in &shown.lines {
                text += &l.plain();
                text += "\n";
            }
        }
        text += &format!("\nQuestion: {question}\n");
        let data = json!({"prompt": text, "question": question});
        if !only {
            return Reply::fail(
                "this debugger calls no language model. 'ask QUESTION --prompt-only' gives the \
                 prompt; Model.solve(debug=...) in Python can send it",
            )
            .with(data);
        }
        Reply::say(text.lines()).with(data)
    }

    fn save(&mut self, args: &[&str]) -> Result<Reply, String> {
        let path = args.join(" ");
        if path.is_empty() {
            return Err("usage: save FILE.html or FILE.json".into());
        }
        let text = if path.ends_with(".html") {
            super::view::page(self.record(), self.hear.t())
        } else if path.ends_with(".json") {
            let all = viz::everything(self.record(), self.hear.t());
            format!("{all:#}\n")
        } else {
            return Err("it is FILE.html, a page to look at, or FILE.json, its data".into());
        };
        let new = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path);
        let mut file = new.map_err(|e| format!("{path}: {e}"))?;
        std::io::Write::write_all(&mut file, text.as_bytes())
            .map_err(|e| format!("{path}: {e}"))?;
        Ok(Reply::say([format!("saved {path}")]).with(json!({"path": path, "bytes": text.len()})))
    }

    /// What the last word of `text` can be.
    pub(crate) fn complete(&self, text: &str) -> Vec<String> {
        let ends_open = text.is_empty() || text.ends_with(' ');
        let mut words: Vec<&str> = text.split_whitespace().collect();
        let last = if ends_open {
            ""
        } else {
            words.pop().unwrap_or("")
        };
        let names = || -> Vec<String> {
            let form = self.search().map_or(&self.record().form, |s| &s.form);
            form.names.clone()
        };
        let strings = |all: &[&str]| all.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let first = words.first().map(|w| full(w));
        let all = match (first, words.len()) {
            (None, _) => strings(&NAMES),
            (Some("print" | "watch"), 1) => strings(&PRINTS),
            (Some("print" | "watch"), 2) => match full(words[1]) {
                "var" | "box" => names(),
                "term" => (self.search().iter())
                    .flat_map(|s| s.terms.iter().map(|t| t.text.replace(' ', "")))
                    .collect(),
                "equation" => {
                    let form = self.search().map_or(&self.record().form, |s| &s.form);
                    form.rows.iter().map(|r| r.name.clone()).collect()
                }
                _ => Vec::new(),
            },
            (Some("hint"), 1) => names(),
            (Some("inject"), _) => names().into_iter().map(|n| n + "=").collect(),
            (Some("viz"), 1) => strings(&viz::VIEWS),
            (Some("break"), 1) => strings(&["if", "on", "var", "del", "clear"]),
            (Some("break"), 2) if words[1] == "on" => strings(&EVENTS),
            (Some("break"), 2) if words[1] == "var" => names(),
            (Some("break"), 2) if words[1] == "if" => strings(&METRICS),
            (Some("stop-at"), 1) => {
                strings(&[&super::session::checkpoints()[..], &["clear"]].concat())
            }
            (Some("artifacts"), 1) => strings(&["inline", "file"]),
            (Some("progress"), 1) => strings(&["on", "off"]),
            (Some("help"), 1) => strings(&NAMES),
            _ => Vec::new(),
        };
        let fits = all.into_iter().filter(|w| w.starts_with(last));
        let mut out: Vec<String> = fits.take(200).collect();
        out.sort();
        out.dedup();
        out
    }
}

/// The commands of a script: a line each, without empty ones and comments.
pub(crate) fn script(text: &str) -> Vec<String> {
    let lines = text.lines().map(str::trim);
    let own = |l: &&str| !(l.is_empty() || l.starts_with('#') || l.starts_with("//"));
    lines.filter(own).map(str::to_string).collect()
}

fn help(of: Option<&str>) -> Reply {
    let rows: Vec<_> = HELP
        .iter()
        .filter(|h| of.is_none_or(|name| h.1 == name))
        .collect();
    if rows.is_empty() {
        return Reply::fail(format!("no command {:?}", of.unwrap_or_default()));
    }
    let mut lines = Vec::new();
    let mut group = "";
    for (own, _, form, text) in rows.iter().copied() {
        let label = if *own == group { "" } else { own };
        group = own;
        let wide = 43;
        let mut line = Line::new().put(Tone::Title, format!("{label:9}"));
        for (k, word) in form.split(' ').enumerate() {
            line = line.text(if k > 0 { " " } else { "" });
            let fixed = !word.chars().any(|c| c.is_uppercase()) && word != "|";
            line = line.put(if fixed { Tone::Key } else { Tone::Dim }, word);
        }
        let room = wide - form.chars().count().min(wide - 1);
        lines.push(line.text(" ".repeat(room)).dim(*text));
    }
    if of.is_none() {
        let list = |label: &str, all: String| Line::new().put(Tone::Title, label).dim(all);
        lines.push(list(
            "COND      ",
            format!("gap<0.05 && nodes>=100, with {}", METRICS.join(" ")),
        ));
        lines.push(list("EVENT     ", EVENTS.join(" ")));
        lines.push(list("CHECKPOINT ", super::session::checkpoints().join(" ")));
    } else if of == Some("inject") || of == Some("hint") {
        lines.push(Line::new().put(Tone::Warn, super::STEERING));
    }
    Reply::say(lines)
}

/// A hint at a name like `name`.
fn near<'a>(name: &str, all: impl Iterator<Item = &'a str>) -> String {
    let lower = name.to_lowercase();
    let like = |n: &&str| !lower.is_empty() && n.to_lowercase().contains(&lower);
    let found: Vec<&str> = all.filter(like).take(4).collect();
    match found.is_empty() {
        true => String::new(),
        false => format!("; there is {}", found.join(", ")),
    }
}

/// The column of a variable or a term by its name.
pub(crate) fn find(s: &Search, name: &str) -> Result<usize, String> {
    if name.is_empty() {
        return Err("a name is missing".into());
    }
    let own = s.form.names.iter().position(|n| n == name);
    own.or_else(|| find_term(s, name).ok()).ok_or_else(|| {
        let near = near(name, s.form.names.iter().map(String::as_str));
        format!("no variable {name:?} in this search{near}")
    })
}

/// The column of a term by its number, its formula, or a part of it that only it has.
pub(crate) fn find_term(s: &Search, name: &str) -> Result<usize, String> {
    let n = s.form.names.len();
    let plain = |t: &str| t.replace(' ', "");
    let own = plain(name);
    if own.is_empty() {
        return Err("a name is missing; 'print terms' lists the worst".into());
    }
    if let Ok(k) = own.parse::<usize>() {
        return match k < s.terms.len() {
            true => Ok(n + k),
            false => Err(format!("the search has {}", count(s.terms.len(), "term"))),
        };
    }
    if let Some(k) = s.terms.iter().position(|t| plain(&t.text) == own) {
        return Ok(n + k);
    }
    let like: Vec<usize> = (0..s.terms.len())
        .filter(|&k| plain(&s.terms[k].text).contains(&own))
        .collect();
    match like[..] {
        [k] => Ok(n + k),
        [] => Err(format!("no term {name:?} in this search")),
        _ => {
            let some: Vec<String> = (like.iter().take(4))
                .map(|&k| format!("{k} is {}", s.terms[k].text))
                .collect();
            Err(format!(
                "{} like it: {}",
                count(like.len(), "term"),
                some.join("; ")
            ))
        }
    }
}

fn more(lines: &mut Vec<Line>, all: usize, shown: usize) {
    if all > shown {
        lines.push(Line::new().dim(format!(
            "  and {} more; 'all' behind the command shows them",
            all - shown
        )));
    }
}

/// A point, its values that are not 0.
fn values(form: &Form, x: &[f64], most: usize, what: &str) -> Reply {
    let own: Vec<(usize, f64)> = (x.iter().copied().enumerate())
        .filter(|e| e.1 != 0.0)
        .collect();
    let head = format!(
        "{what}: {} of {} not 0",
        own.len(),
        count(x.len(), "variable")
    );
    let mut lines = vec![Line::new().dim(head)];
    for &(j, v) in own.iter().take(most) {
        let line = Line::new().dim("  ").name(&form.names[j]);
        lines.push(line.text(format!(" = {}", num(v))));
    }
    more(&mut lines, own.len(), most);
    Reply::say(lines).with(point_data(form, x, most))
}

fn point_data(form: &Form, x: &[f64], most: usize) -> Value {
    let own = x.iter().enumerate().filter(|e| *e.1 != 0.0);
    let n = own.clone().count();
    let some = own
        .take(most)
        .map(|(j, v)| (form.names[j].clone(), json!(finite(*v))));
    json!({"values": Value::Object(some.collect()), "not_zero": n, "variables": x.len()})
}

/// The bounds of a box: those of `name`, or those that are not the model's.
fn boxes(
    s: &Search,
    lo: &[f64],
    hi: &[f64],
    name: &str,
    most: usize,
    whose: &str,
) -> Result<Reply, String> {
    if !name.is_empty() {
        let j = find(s, name)?;
        if j >= lo.len() {
            return Err(format!("{name} has no bounds here"));
        }
        let (text, value) = ends(lo[j], hi[j]);
        let line = Line::new().name(s.column(Some(j))).text(format!(" {text}"));
        return Ok(Reply::say([line]).with(json!({"name": s.column(Some(j)), "box": value})));
    }
    let n = s.form.names.len().min(lo.len());
    let given = |j: usize| {
        (
            s.form.low[j].unwrap_or(f64::NEG_INFINITY),
            s.form.high[j].unwrap_or(f64::INFINITY),
        )
    };
    let all = most > SHOWN || n <= SHOWN;
    let shown: Vec<usize> = (0..n)
        .filter(|&j| !lo[j].is_nan() && (all || given(j) != (lo[j], hi[j])))
        .collect();
    let moved = (0..n).filter(|&j| !lo[j].is_nan() && given(j) != (lo[j], hi[j]));
    let moved = moved.count();
    let head = format!(
        "{whose}: {moved} of {} tighter than given",
        count(n, "variable")
    );
    let mut lines = vec![Line::new().dim(head)];
    let mut data = serde_json::Map::new();
    for &j in shown.iter().take(most) {
        let (text, value) = ends(lo[j], hi[j]);
        let open = lo[j].is_infinite() || hi[j].is_infinite();
        let line = Line::new().dim("  ").name(s.column(Some(j)));
        lines.push(line.put(
            if open { Tone::Warn } else { Tone::Plain },
            format!(" {text}"),
        ));
        data.insert(s.column(Some(j)), value);
    }
    more(&mut lines, shown.len(), most);
    Ok(Reply::say(lines).with(json!({"box": data, "moved": moved, "variables": n})))
}

/// `  x*y is 3 in the relaxation and 2.5 in truth, 0.5 off`.
fn gap_line(s: &Search, g: &Gap) -> Line {
    let line = Line::new().dim("  ").name(s.column(Some(g.column)));
    let line = line
        .dim(" is ")
        .text(num(g.value))
        .dim(" in the relaxation, ");
    match g.truth {
        Some(t) => (line.text(num(t)).dim(" in truth: ")).put(
            Tone::Heat((g.size() / t.abs().max(1.0)).min(1.0).sqrt()),
            format!("{} off", num(g.size())),
        ),
        None => line.put(Tone::Bad, "and has no value in truth"),
    }
}

pub(crate) fn gap_data(s: &Search, g: &Gap) -> Value {
    json!({
        "term": s.column(Some(g.column)), "value": finite(g.value), "truth": g.truth,
        "gap": finite(g.size()),
    })
}

fn terms(s: &Search, gaps: &[Gap], most: usize) -> Reply {
    let head = match (s.terms.is_empty(), gaps.is_empty()) {
        (true, _) => "this search has no nonlinear terms".to_string(),
        (_, true) => "no term is off in the last relaxation, or none is solved yet".into(),
        _ => format!(
            "of {}, those furthest from their functions in the last relaxation:",
            count(s.terms.len(), "term")
        ),
    };
    let mut lines = vec![Line::new().dim(head)];
    let off: Vec<&Gap> = gaps.iter().filter(|g| g.size() > 1e-9).collect();
    lines.extend(off.iter().take(most).map(|g| gap_line(s, g)));
    more(&mut lines, off.len(), most);
    let rows: Vec<Value> = off.iter().take(most).map(|g| gap_data(s, g)).collect();
    Reply::say(lines).with(json!({"n_terms": s.terms.len(), "terms": rows}))
}
