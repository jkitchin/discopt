//! The pictures of a solve. Each is data first, the same for an agent, for the page that
//! [`view`](super::view) writes and for the drawing in a terminal.

use super::commands::{find_term, gap_data, NO_NODE};
use super::event::{Cut, Node};
use super::hear::finite;
use super::paint::{Line, Tone};
use super::record::{Record, Search};
use super::session::{fate_tone, percent, Place, Reply, Session};
use super::{count, num, some};
use serde_json::{json, Value};
use std::collections::HashMap;

/// The pictures there are.
pub(crate) const VIEWS: [&str; 9] = [
    "tree",
    "progress",
    "terms",
    "term",
    "box",
    "branching",
    "open",
    "lp",
    "time",
];

/// Rows of a picture in a terminal, nodes of a tree in the data, and other rows there.
const ROWS: usize = 15;
const NODES: usize = 5000;
const MOST: usize = 500;

/// A picture: its data and its drawing.
pub(crate) struct Picture {
    pub(crate) data: Value,
    pub(crate) lines: Vec<Line>,
}

/// An open node, which no one has taken up yet.
pub(crate) struct Open {
    pub(crate) parent: u64,
    pub(crate) depth: u32,
    pub(crate) split: String,
    pub(crate) bound: Option<f64>,
}

/// A part of a bar `width` wide.
pub(crate) fn bar(share: f64, width: usize) -> String {
    let eighths = (share.clamp(0.0, 1.0) * 8.0 * width as f64).round() as usize;
    let last = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"][eighths % 8];
    "█".repeat(eighths / 8) + last
}

/// The children that nodes of `s` were split into and that are neither taken up nor closed,
/// the worst bound first.
pub(crate) fn open_nodes(s: &Search) -> Vec<Open> {
    type Side = (u64, bool);
    let mut seen: HashMap<Side, bool> = HashMap::new();
    let mut close = |parent: Option<u64>, split: &Option<Cut>| {
        if let (Some(p), Some(c)) = (parent, split) {
            seen.insert((p, c.upper), true);
        }
    };
    for n in &s.nodes {
        close(n.parent, &n.split);
    }
    for (parent, split, _) in &s.dropped {
        close(*parent, split);
    }
    if s.ended.as_ref().is_some_and(|e| closed(&e.1)) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for n in &s.nodes {
        let Some((column, at)) = n.branch else {
            continue;
        };
        for upper in [true, false] {
            if !seen.contains_key(&(n.node, upper)) {
                out.push(Open {
                    parent: n.node,
                    depth: n.depth + 1,
                    split: s.cut(&Cut { column, upper, at }),
                    bound: n.bound,
                });
            }
        }
    }
    let sign = s.sign();
    let key = |o: &Open| o.bound.map_or(f64::NEG_INFINITY, |b| sign * b);
    out.sort_by(|a, b| key(a).total_cmp(&key(b)));
    out
}

/// Whether a search with this end has no open node left.
fn closed(status: &str) -> bool {
    ["optimal", "infeasible"].contains(&status)
}

impl Session {
    /// `viz VIEW [NAME]`.
    pub(crate) fn viz(&mut self, args: &[&str], place: &Place<'_>) -> Result<Reply, String> {
        let Some((view, rest)) = args.split_first() else {
            return Err(format!("usage: viz VIEW, one of {}", VIEWS.join(", ")));
        };
        if !VIEWS.contains(view) {
            return Err(format!(
                "no view {view:?}; it is one of {}",
                VIEWS.join(", ")
            ));
        }
        let t = self.hear.t();
        let here = self
            .hand()
            .and_then(|h| Some((h.node.id, h.domain.clone()?)));
        let here = here.filter(|_| place.name != super::session::OVER);
        let picture = match *view {
            "box" => {
                let s = self.search().ok_or("there was no search")?;
                let (id, domain) = match (&here, s.nodes.last()) {
                    (Some((id, d)), _) => (*id, (**d).clone()),
                    (None, Some(n)) => (n.node, s.domain(n.node).ok_or("its box was not kept")?),
                    _ => return Err(s.no_nodes().unwrap_or(NO_NODE.into())),
                };
                boxes(s, id, &domain)
            }
            _ => draw(self.record(), view, &rest.join(" "), t)?,
        };
        let mut reply = Reply::say(picture.lines);
        let viewer = std::env::var("DISCOPT_DBG_VIEWER").ok().filter(|_| FILES);
        let program = !self.front.as_ref().is_some_and(|f| f.draws());
        if viewer.is_some() || (program && !self.inline()) {
            let path = self.picture_file(view, &picture.data)?;
            let line = match viewer {
                Some(viewer) => {
                    let started = std::process::Command::new(&viewer).arg(&path).spawn();
                    started.map_err(|e| format!("$DISCOPT_DBG_VIEWER, {viewer}: {e}"))?;
                    format!("{path} opened with {viewer}")
                }
                None => format!("data in {path}"),
            };
            reply.lines.push(Line::new().dim(line));
            reply.data = Some(json!({"path": path}));
        }
        if self.inline() {
            reply.data = Some(picture.data);
        }
        Ok(reply)
    }

    /// Whether the data of a picture is in the answer, and not in a file.
    pub(crate) fn inline(&self) -> bool {
        self.manner.inline || !FILES
    }

    fn picture_file(&mut self, view: &str, data: &Value) -> Result<String, String> {
        self.pictures += 1;
        let name = format!(
            "discopt-dbg-{}-{}-{view}.json",
            std::process::id(),
            self.pictures
        );
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, format!("{data}\n"))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(path.display().to_string())
    }
}

/// Whether there is a folder for a picture: WASI has none for temporary files, and its
/// `temp_dir` and `process::id` panic.
pub(crate) const FILES: bool = cfg!(not(target_family = "wasm"));

/// The picture `view` of a solve that has come to `t`.
pub(crate) fn draw(record: &Record, view: &str, name: &str, t: f64) -> Result<Picture, String> {
    if view == "time" {
        return Ok(time(record, t));
    }
    let s = record.search().ok_or("there was no search yet")?;
    let mut picture = match view {
        "tree" => tree(s),
        "progress" => progress(s),
        "terms" => terms(s),
        "term" => term(s, name)?,
        "branching" => branching(s),
        "open" => open(s),
        "lp" => lp(s),
        "box" => {
            let none = || s.no_nodes().unwrap_or(NO_NODE.into());
            let last = s.nodes.last().ok_or_else(none)?;
            let domain = s.domain(last.node).ok_or("its box was not kept")?;
            boxes(s, last.node, &domain)
        }
        _ => return Err(format!("no view {view:?}")),
    };
    let of_nodes = ["tree", "branching", "open", "lp"].contains(&view)
        || view == "progress" && s.ended.is_some();
    if let Some(none) = s.no_nodes().filter(|_| of_nodes) {
        picture.lines = vec![Line::new().dim(none)];
    }
    Ok(picture)
}

/// All pictures of all searches, for the page.
pub(crate) fn everything(record: &Record, t: f64) -> Value {
    let searches = record.searches.iter().map(|s| {
        let last = s.nodes.last().map(|n| n.node);
        let domain = last.and_then(|id| Some(boxes(s, id, &s.domain(id)?).data));
        json!({
            "id": s.id, "method": s.method, "path": s.path, "began": s.began,
            "ended": s.ended.as_ref().map(|e| &e.1),
            "form": {
                "sense": s.form.sense, "objective": s.form.objective,
                "variables": s.form.names.len(), "integers": s.form.integers.len(),
                "constraints": s.form.n_rows,
            },
            "tree": tree(s).data, "progress": progress(s).data, "terms": terms(s).data,
            "branching": branching(s).data, "open": open(s).data, "lp": lp(s).data,
            "box": domain,
        })
    });
    let searches: Vec<Value> = searches.collect();
    json!({
        "format": "discopt-debug/1",
        "solver": record.solver,
        "file": record.file,
        "settings": record.settings.iter().map(|(n, v)| format!("{n}={v}")).collect::<Vec<_>>(),
        "model": {
            "sense": record.form.sense, "objective": record.form.objective,
            "variables": record.form.names.len(), "integers": record.form.integers.len(),
            "constraints": record.form.n_rows,
            "rows": record.form.rows.iter().take(MOST).collect::<Vec<_>>(),
        },
        "result": record.done.as_ref().map(|d| json!({
            "status": d.status, "objective": d.objective, "bound": d.bound, "nodes": d.nodes,
            "seconds": d.t, "gap": super::record::gap(d.bound, d.objective),
        })),
        "steered": record.steered.iter().map(|(n, c, o)| json!({
            "node": n, "command": c, "outcome": o,
        })).collect::<Vec<_>>(),
        "main": record.main().map(|s| s.id),
        "findings": super::diagnose::diagnose(record, t),
        "time": time(record, t).data,
        "searches": searches,
    })
}

// --- the search over time ---

fn progress(s: &Search) -> Picture {
    let marks: Vec<_> = s
        .marks
        .iter()
        .chain((s.ended.is_none()).then_some(&s.now))
        .collect();
    let step = marks.len().div_ceil(2000).max(1);
    let some_marks: Vec<_> = marks.iter().step_by(step).chain(marks.last()).collect();
    let column = |f: fn(&super::event::Mark) -> Value| -> Vec<Value> {
        some_marks.iter().map(|m| f(m)).collect()
    };
    let data = json!({
        "view": "progress", "search": s.id, "sense": s.form.sense,
        "seconds": column(|m| json!(m.t)), "nodes": column(|m| json!(m.nodes)),
        "bound": column(|m| json!(m.bound)), "best": column(|m| json!(m.best)),
        "open": column(|m| json!(m.open)),
        "points": s.points.iter().take(MOST).map(|p| json!({
            "seconds": p.t, "nodes": p.nodes, "value": p.value,
        })).collect::<Vec<_>>(),
        "gap": s.gap(),
    });
    let pick = |f: fn(&super::event::Mark) -> Option<f64>| -> Vec<(f64, f64)> {
        let known = marks.iter().filter_map(|m| Some((m.nodes as f64, f(m)?)));
        known.collect()
    };
    let (bound, best) = (pick(|m| m.bound), pick(|m| m.best));
    let mut lines = Vec::new();
    if bound.is_empty() && best.is_empty() {
        lines.push(Line::new().put(Tone::Bad, "no bound and no point yet"));
        return Picture { data, lines };
    }
    let mut legend = Line::new().dim("over the nodes: ");
    legend = legend.put(BOUND, "━ bound ").text(some(s.now.bound));
    legend = legend.put(BEST, "   ━ best ").text(some(s.now.best));
    if let Some(g) = s.gap() {
        legend = legend.dim("   gap ").put(Tone::Gap(g), percent(g));
    }
    lines.push(legend);
    lines.extend(plot(&[(BOUND, bound), (BEST, best)], 64, 12));
    Picture { data, lines }
}

const BOUND: Tone = Tone::Name;
const BEST: Tone = Tone::Key;

/// Steps in a field of braille dots, with the ends of the axes.
fn plot(series: &[(Tone, Vec<(f64, f64)>)], width: usize, height: usize) -> Vec<Line> {
    let all = || series.iter().flat_map(|s| &s.1);
    let x1 = all().map(|p| p.0).fold(1.0, f64::max);
    // The first bounds may be far away: the last nine tenths are shown.
    let mut late: Vec<f64> = (all().filter(|p| p.0 >= 0.1 * x1)).map(|p| p.1).collect();
    late.extend(series.iter().filter_map(|s| s.1.last()).map(|p| p.1));
    let (mut lo, mut hi) = (late.iter()).fold((f64::INFINITY, f64::NEG_INFINITY), |a, &v| {
        (a.0.min(v), a.1.max(v))
    });
    if hi - lo <= 1e-9 * hi.abs().max(1.0) {
        let room = 0.5 * hi.abs().max(1.0) * 0.01;
        (lo, hi) = (lo - room, hi + room);
    }
    let (w, h) = (2 * width, 4 * height);
    let mut cells = vec![vec![(0u8, Tone::Plain); width]; height];
    let mut dot = |x: usize, y: usize, tone: Tone| {
        let (x, y) = (x.min(w - 1), y.min(h - 1));
        let bit = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]][y % 4][x % 2];
        let cell = &mut cells[y / 4][x / 2];
        *cell = (cell.0 | bit, tone);
    };
    let row = |v: f64| (((hi - v) / (hi - lo)).clamp(0.0, 1.0) * (h - 1) as f64).round() as usize;
    for (tone, points) in series {
        let mut last: Option<usize> = None;
        let mut next = points.iter().peekable();
        let mut now: Option<f64> = None;
        for x in 0..w {
            let until = x1 * (x as f64 + 0.5) / w as f64;
            while let Some(p) = next.next_if(|p| p.0 <= until || x + 1 == w) {
                now = Some(p.1);
            }
            let Some(v) = now else { continue };
            let y = row(v);
            let from = last.unwrap_or(y);
            (y.min(from)..=y.max(from)).for_each(|y| dot(x, y, *tone));
            last = Some(y);
        }
    }
    let mut out = Vec::new();
    for (k, line) in cells.iter().enumerate() {
        let label = match k {
            0 => num(hi),
            k if k + 1 == height => num(lo),
            _ => String::new(),
        };
        let mut l = Line::new().dim(format!("{label:>12} │"));
        for &(bits, tone) in line {
            let c = char::from_u32(0x2800 + u32::from(bits)).expect("a braille pattern");
            l = l.put(tone, if bits == 0 { ' ' } else { c }.to_string());
        }
        out.push(l);
    }
    let end = num(x1);
    out.push(Line::new().dim(format!("{:>12} └{}", "", "─".repeat(width))));
    out.push(Line::new().dim(format!("{:>14}0{end:>1$}", "", width - 1)));
    out
}

// --- the tree ---

fn tree(s: &Search) -> Picture {
    let shown = s.nodes.iter().take(NODES);
    let sign = s.sign();
    let rows: Vec<Value> = shown
        .map(|n| {
            json!({
                "id": n.node, "parent": n.parent, "depth": n.depth, "bound": n.bound,
                "fate": n.fate, "split": n.split.as_ref().map(|c| s.cut(c)),
                "at": n.branch.map(|(c, v)| format!("{} at {}", s.column(c), num(v))),
                "lp": n.lp.as_ref().map(|l| json!([l.status, l.iterations])),
                "worst": n.gaps.first().map(|g| gap_data(s, g)),
            })
        })
        .collect();
    let open = open_nodes(s);
    let data = json!({
        "view": "tree", "search": s.id, "sense": s.form.sense, "nodes": rows,
        "n_nodes": s.now.nodes, "fates": s.fates(),
        "open": open.iter().take(MOST).map(|o| json!({
            "parent": o.parent, "depth": o.depth, "split": o.split, "bound": o.bound,
        })).collect::<Vec<_>>(),
        "n_open": open.len(), "bound": s.now.bound, "best": s.now.best,
    });

    let mut below: HashMap<u64, Vec<&Node>> = HashMap::new();
    for n in &s.nodes {
        if let Some(p) = n.parent {
            below.entry(p).or_default().push(n);
        }
    }
    let mut waiting: HashMap<u64, Vec<&Open>> = HashMap::new();
    for o in &open {
        waiting.entry(o.parent).or_default().push(o);
    }
    // Nodes under each one, itself included: children have higher numbers.
    let mut size: HashMap<u64, (usize, usize)> = HashMap::new();
    for n in s.nodes.iter().rev() {
        let own = size.entry(n.node).or_insert((0, 0));
        *own = (own.0 + 1, own.1 + waiting.get(&n.node).map_or(0, Vec::len));
        let own = *own;
        if let Some(p) = n.parent {
            let up = size.entry(p).or_insert((0, 0));
            *up = (up.0 + own.0, up.1 + own.1);
        }
    }
    let mut lines = Vec::new();
    let roots: Vec<&Node> = s.nodes.iter().filter(|n| n.parent.is_none()).collect();
    // As deep as there is room for.
    let most = 40;
    let deep = (1..64)
        .take_while(|&d| {
            s.nodes.iter().filter(|n| n.depth < d).count() + open.len().min(d as usize) <= most
        })
        .last()
        .unwrap_or(1);
    let mut todo: Vec<(&Node, String, String)> = (roots.iter().rev())
        .map(|n| (*n, String::new(), String::new()))
        .collect();
    while let Some((n, lead, turn)) = todo.pop() {
        if lines.len() >= 3 * most {
            break;
        }
        let split = n.split.as_ref().map_or("root".into(), |c| s.cut(c));
        let line = Line::new()
            .dim(format!("{lead}{turn}"))
            .text(format!("{} ", n.node));
        let line = line.name(split).dim("  ").text(some(n.bound));
        let mut line = line.dim("  ").put(fate_tone(&n.fate), &n.fate);
        let children = below.get(&n.node).map_or(&[][..], |c| c);
        let open = waiting.get(&n.node).map_or(&[][..], |c| c);
        let next = match turn.as_str() {
            "" => lead.clone(),
            "└ " => format!("{lead}  "),
            _ => format!("{lead}│ "),
        };
        if n.depth + 1 >= deep && !(children.is_empty() && open.is_empty()) {
            let (all, left) = size[&n.node];
            let hidden = all - 1;
            line = line.dim(format!("  … {} below", count(hidden, "node")));
            if left > 0 {
                line = line.put(Tone::Warn, format!(", {left} open"));
            }
            lines.push(line);
            continue;
        }
        lines.push(line);
        for (k, o) in open.iter().enumerate() {
            let last = children.is_empty() && k + 1 == open.len();
            let turn = if last { "└ " } else { "├ " };
            let line = Line::new()
                .dim(format!("{next}{turn}"))
                .put(Tone::Warn, "open ");
            lines.push(line.name(&o.split).dim("  ").text(some(o.bound)));
        }
        for (k, c) in children.iter().enumerate().rev() {
            let turn = if k + 1 == children.len() {
                "└ "
            } else {
                "├ "
            };
            todo.push((c, next.clone(), turn.into()));
        }
    }
    let fates = s.fates();
    let fates = fates
        .iter()
        .map(|(f, n)| format!("{n} {f}"))
        .collect::<Vec<_>>();
    let mut head = Line::new().text(count(s.now.nodes, "node"));
    head = head.dim(format!(": {}", fates.join(", ")));
    if !open.is_empty() {
        head = head.put(Tone::Warn, format!(", {} open", open.len()));
    }
    lines.insert(0, head);
    // The node whose bound is the search's.
    let worst = open.first().and_then(|o| Some((o.parent, sign * o.bound?)));
    if let Some((id, b)) = worst {
        let text = format!(
            "the bound {} is that of an open child of node {id}",
            num(sign * b)
        );
        lines.push(Line::new().dim(text));
    }
    Picture { data, lines }
}

// --- lists of bars ---

/// Rows with a bar each: a label, what the bar shows, its text, and a note.
fn bars(rows: &[(String, f64, String, String)], tone: Tone) -> Vec<Line> {
    let most = rows.iter().map(|r| r.1).fold(0.0, f64::max).max(1e-300);
    let wide = rows
        .iter()
        .map(|r| r.0.chars().count())
        .max()
        .unwrap_or(0)
        .min(44);
    let value = rows.iter().map(|r| r.2.chars().count()).max().unwrap_or(0);
    let row = |(label, v, text, note): &(String, f64, String, String)| {
        let label = discopt_core::text::cut(label, wide);
        let pad = " ".repeat(wide - label.chars().count());
        let line = Line::new()
            .text("  ")
            .name(label)
            .text(format!("{pad} {text:>value$} "));
        let line = line.put(tone, format!("{:20}", bar(v / most, 20)));
        line.dim(format!(" {note}"))
    };
    rows.iter().map(row).collect()
}

fn terms(s: &Search) -> Picture {
    let all = s.worst();
    let data = json!({
        "view": "terms", "search": s.id, "n_terms": s.terms.len(),
        "terms": all.iter().take(MOST).map(|w| json!({
            "term": s.column(Some(w.column)), "first": w.first, "among_worst": w.nodes,
            "mean": finite(w.mean), "most": finite(w.most),
        })).collect::<Vec<_>>(),
        "last": s.last_gaps().iter().map(|g| gap_data(s, g)).collect::<Vec<_>>(),
    });
    if all.is_empty() {
        let text = match s.terms.is_empty() {
            true => "this search has no nonlinear terms",
            false => "no term was off in a relaxation so far",
        };
        return Picture {
            data,
            lines: vec![Line::new().dim(text)],
        };
    }
    let rows: Vec<_> = (all.iter().take(ROWS))
        .map(|w| {
            let note = format!("{} off on average", num(w.mean));
            (
                s.column(Some(w.column)),
                w.first as f64,
                w.first.to_string(),
                note,
            )
        })
        .collect();
    let head = "nodes in which a term was the furthest from its function";
    let mut lines = vec![Line::new().dim(head)];
    lines.extend(bars(&rows, Tone::Warn));
    more(&mut lines, all.len());
    Picture { data, lines }
}

fn more(lines: &mut Vec<Line>, all: usize) {
    if all > ROWS {
        lines.push(Line::new().dim(format!("  and {} more", all - ROWS)));
    }
}

fn term(s: &Search, name: &str) -> Result<Picture, String> {
    let c = match name.is_empty() {
        false => find_term(s, name)?,
        true => s.worst().first().ok_or("no term was off so far")?.column,
    };
    let t = s.term(c).ok_or("it is no term")?;
    let reads: Vec<String> = t.reads.iter().map(|&r| s.column(r)).collect();
    let seen: Vec<(u64, &super::event::Gap)> = (s.nodes.iter())
        .flat_map(|n| n.gaps.iter().filter(|g| g.column == c).map(|g| (n.node, g)))
        .collect();
    let data = json!({
        "view": "term", "search": s.id, "term": t.text, "reads": reads,
        "nodes": seen.iter().take(NODES).map(|(id, g)| json!({
            "node": id, "at": g.at, "value": finite(g.value), "truth": g.truth,
            "gap": finite(g.size()),
        })).collect::<Vec<_>>(),
    });
    let mut lines = vec![Line::new().name(&t.text)];
    if seen.is_empty() {
        lines.push(Line::new().dim("was never among the worst terms of a node"));
        return Ok(Picture { data, lines });
    }
    let points: Vec<(f64, f64)> = (seen.iter())
        .filter_map(|(id, g)| Some((*id as f64, finite(g.size())?)))
        .collect();
    lines[0] = Line::new()
        .dim("how far off ")
        .name(&t.text)
        .dim(" was, over the nodes");
    if !points.is_empty() {
        lines.extend(plot(&[(Tone::Warn, points)], 64, 8));
    }
    let (_, g) = seen.last().expect("there is one");
    let at = reads
        .iter()
        .zip(&g.at)
        .map(|(r, v)| format!("{r} = {}", some(*v)));
    let last = Line::new()
        .dim("last: ")
        .text(at.collect::<Vec<_>>().join(", "));
    lines.push(last.dim(format!(
        "; {} in the relaxation, {} in truth",
        num(g.value),
        g.truth.map_or("no value".into(), num)
    )));
    Ok(Picture { data, lines })
}

fn branching(s: &Search) -> Picture {
    let all = s.branched();
    let splits: usize = all.iter().map(|b| b.1).sum();
    let data = json!({
        "view": "branching", "search": s.id, "splits": splits,
        "columns": all.iter().take(MOST).map(|(c, n, gain)| json!({
            "column": s.column(*c), "term": c.is_some_and(|c| c >= s.form.names.len()),
            "splits": n, "mean_gain": gain,
        })).collect::<Vec<_>>(),
    });
    if all.is_empty() {
        let lines = vec![Line::new().dim("no node was split")];
        return Picture { data, lines };
    }
    let rows: Vec<_> = (all.iter().take(ROWS))
        .map(|(c, n, gain)| {
            let note = gain.map_or(String::new(), |g| {
                format!("the bound {} better for it on average", num(g))
            });
            (s.column(*c), *n as f64, n.to_string(), note)
        })
        .collect();
    let head = format!(
        "{} on {}",
        count(splits, "split"),
        count(all.len(), "column")
    );
    let mut lines = vec![Line::new().dim(head)];
    lines.extend(bars(&rows, Tone::Name));
    more(&mut lines, all.len());
    Picture { data, lines }
}

fn open(s: &Search) -> Picture {
    let all = open_nodes(s);
    let bounds: Vec<f64> = all.iter().filter_map(|o| o.bound).collect();
    let without = all.len() - bounds.len();
    let (lo, hi) = (bounds.iter()).fold((f64::INFINITY, f64::NEG_INFINITY), |a, &b| {
        (a.0.min(b), a.1.max(b))
    });
    let n = 12;
    let mut bins = vec![0usize; if bounds.is_empty() { 0 } else { n }];
    let width = ((hi - lo) / n as f64).max(1e-300);
    for b in &bounds {
        bins[(((b - lo) / width) as usize).min(n - 1)] += 1;
    }
    if hi == lo {
        bins.truncate(1);
    }
    let left = |k: usize| lo + k as f64 * width;
    let data = json!({
        "view": "open", "search": s.id, "n_open": all.len(), "without_bound": without,
        "best": s.now.best, "bound": s.now.bound,
        "bins": bins.iter().enumerate().map(|(k, n)| json!([
            left(k), if hi == lo { hi } else { left(k + 1) }, n,
        ])).collect::<Vec<_>>(),
        "nodes": all.iter().take(MOST).map(|o| json!({
            "parent": o.parent, "depth": o.depth, "split": o.split, "bound": o.bound,
        })).collect::<Vec<_>>(),
    });
    let mut lines = vec![Line::from(count(all.len(), "open node"))];
    if without > 0 {
        let text = format!("{without} of them without a bound");
        lines.push(Line::new().put(Tone::Bad, text));
    }
    if !bins.is_empty() {
        lines.push(Line::new().dim("by the bound they have:"));
        let rows: Vec<_> = (bins.iter().enumerate())
            .map(|(k, n)| (num(left(k)), *n as f64, n.to_string(), String::new()))
            .collect();
        lines.extend(bars(&rows, Tone::Name));
        if let Some(v) = s.now.best {
            lines.push(Line::new().dim("  best point ").text(num(v)));
        }
    }
    Picture { data, lines }
}

fn lp(s: &Search) -> Picture {
    let solved: Vec<(&Node, &super::event::Lp)> = (s.nodes.iter())
        .filter_map(|n| Some((n, n.lp.as_ref()?)))
        .collect();
    let mut by: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
    for (_, l) in &solved {
        let e = by.entry(l.status.as_str()).or_default();
        *e = (e.0 + 1, e.1 + l.iterations);
    }
    let total: usize = solved.iter().map(|l| l.1.iterations).sum();
    let mean = total as f64 / solved.len().max(1) as f64;
    // Relaxations with a value and no bound, or one much weaker than the value.
    let weak = solved
        .iter()
        .filter(|(_, l)| super::diagnose::weak(l, s.sign()))
        .count();
    let step = solved.len().div_ceil(MOST).max(1);
    let data = json!({
        "view": "lp", "search": s.id, "relaxations": solved.len(), "iterations": total,
        "mean_iterations": mean, "weak": weak,
        "status": by.iter().map(|(k, (n, i))| json!({
            "status": k, "relaxations": n, "iterations": i,
        })).collect::<Vec<_>>(),
        "nodes": solved.iter().step_by(step).map(|(n, l)| json!([
            n.node, l.iterations, l.status, l.value, l.bound,
        ])).collect::<Vec<_>>(),
    });
    let mut lines = vec![Line::from(format!(
        "{}, {} on average",
        count(solved.len(), "relaxation"),
        count(mean.round() as usize, "simplex iteration")
    ))];
    let rows: Vec<_> = (by.iter())
        .map(|(k, (n, i))| {
            (
                k.to_string(),
                *n as f64,
                n.to_string(),
                count(*i, "iteration"),
            )
        })
        .collect();
    lines.extend(bars(&rows, Tone::Name));
    if weak > 0 {
        let text = format!(
            "{} with a bound weaker than the value",
            count(weak, "relaxation")
        );
        lines.push(Line::new().put(Tone::Warn, text));
    }
    Picture { data, lines }
}

fn time(record: &Record, t: f64) -> Picture {
    let spent = record.spent_until(t);
    let all: f64 = spent.iter().map(|s| s.seconds).sum();
    let shown: Vec<_> = spent.iter().filter(|s| s.seconds > 0.001 * all).collect();
    let data = json!({
        "view": "time", "seconds": all,
        "parts": shown.iter().map(|s| json!({
            "part": s.name, "seconds": s.seconds, "calls": s.calls,
        })).collect::<Vec<_>>(),
    });
    let rows: Vec<_> = (shown.iter().take(ROWS))
        .map(|s| {
            let share = percent(s.seconds / all.max(1e-12));
            (
                s.name.clone(),
                s.seconds,
                format!("{:.3} s", s.seconds),
                share,
            )
        })
        .collect();
    let mut lines = vec![Line::new().dim(format!("{all:.3} s in all"))];
    lines.extend(bars(&rows, Tone::Name));
    more(&mut lines, shown.len());
    Picture { data, lines }
}

// --- the box ---

/// The box of node `id` in that of the root, a line per variable.
fn boxes(s: &Search, id: u64, domain: &(Vec<f64>, Vec<f64>)) -> Picture {
    let n = s.form.names.len();
    let root = s.domain(1);
    let ends = |j: usize| -> [f64; 4] {
        let r = root.as_ref().filter(|r| !r.0[j].is_nan());
        let (l, h) = r.map_or((f64::NEG_INFINITY, f64::INFINITY), |r| (r.0[j], r.1[j]));
        [l, h, domain.0[j], domain.1[j]]
    };
    // The variables that nonlinear terms read say most about the relaxation.
    let mut order: Vec<usize> = (0..n).filter(|&j| !domain.0[j].is_nan()).collect();
    let read: std::collections::HashSet<usize> = s
        .terms
        .iter()
        .flat_map(|t| t.reads.iter().flatten())
        .copied()
        .collect();
    let share = |j: usize| {
        let [l, h, a, b] = ends(j);
        match (h - l).is_finite() && h > l {
            true => (b - a) / (h - l),
            false => 1.0,
        }
    };
    order.sort_by(|&a, &b| {
        let key = |j: usize| {
            (
                !read.contains(&j),
                domain.0[j].is_finite() && domain.1[j].is_finite(),
            )
        };
        key(a)
            .cmp(&key(b))
            .then(share(b).total_cmp(&share(a)))
            .then(a.cmp(&b))
    });
    let data = json!({
        "view": "box", "search": s.id, "node": id, "n": n,
        "variables": order.iter().take(MOST).map(|&j| {
            let [l, h, a, b] = ends(j);
            json!({
                "name": s.column(Some(j)), "root": [finite(l), finite(h)],
                "box": [finite(a), finite(b)], "nonlinear": read.contains(&j),
                "share": finite(share(j)),
            })
        }).collect::<Vec<_>>(),
    });
    let wide = order
        .iter()
        .take(ROWS)
        .map(|&j| s.column(Some(j)).chars().count());
    let wide = wide.max().unwrap_or(0).min(30);
    let mut lines = vec![Line::new().dim(format!(
        "the box of node {id} in that of the root, first the variables of nonlinear terms"
    ))];
    for &j in order.iter().take(ROWS) {
        let [l, h, a, b] = ends(j);
        let name = discopt_core::text::cut(&s.column(Some(j)), wide);
        let pad = " ".repeat(wide - name.chars().count());
        let line = Line::new().text("  ").name(name).text(format!("{pad} "));
        let width = 24;
        let line = if (h - l).is_finite() && h > l {
            let at = |v: f64| (((v - l) / (h - l)).clamp(0.0, 1.0) * width as f64).round() as usize;
            let (from, to) = (at(a).min(width - 1), at(b));
            let to = to.max(from + 1);
            let line = line.dim("├").dim("─".repeat(from));
            line.put(Tone::Name, "█".repeat(to - from))
                .dim("─".repeat(width - to))
                .dim("┤ ")
        } else if l == h {
            line.dim(format!("{:width$}   ", "fixed"))
        } else {
            line.put(Tone::Bad, format!("{:width$}   ", "open at the root"))
        };
        let open = !(a.is_finite() && b.is_finite());
        let tone = if open { Tone::Bad } else { Tone::Plain };
        lines.push(line.put(tone, format!("[{}, {}]", num(a), num(b))));
    }
    more(&mut lines, order.len());
    Picture { data, lines }
}
