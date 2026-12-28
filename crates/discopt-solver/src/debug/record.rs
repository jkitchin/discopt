//! A solve as far as it has come, or one read from a trace: what the debugger's commands,
//! its diagnosis and its pictures are made of.

use super::event::{Cut, Event, Form, Gap, Mark, Node, Part, Term, TRACE};
use std::collections::BTreeMap;

/// Nodes of a search that are kept with their boxes and terms, and nodes that are kept.
const WHOLE: usize = 100_000;
const KEPT: usize = 1_000_000;
/// Marks of a search's progress before every other one is dropped.
const MARKS: usize = 4096;

/// A better point.
#[derive(Clone, Debug)]
pub(crate) struct Found {
    pub(crate) t: f64,
    pub(crate) nodes: usize,
    pub(crate) value: Option<f64>,
    pub(crate) x: Vec<(usize, f64)>,
}

/// One search.
#[derive(Clone, Debug, Default)]
pub(crate) struct Search {
    /// Its number, from 1.
    pub(crate) id: usize,
    pub(crate) method: String,
    pub(crate) path: Vec<String>,
    pub(crate) form: Form,
    pub(crate) terms: Vec<Term>,
    pub(crate) parts: Vec<Part>,
    pub(crate) began: f64,
    pub(crate) ended: Option<(f64, String)>,
    pub(crate) now: Mark,
    pub(crate) nodes: Vec<Node>,
    /// When each of them was done with.
    pub(crate) times: Vec<f64>,
    /// The parent, split and bound of the open nodes that were dropped.
    pub(crate) dropped: Vec<(Option<u64>, Option<Cut>, Option<f64>)>,
    pub(crate) marks: Vec<Mark>,
    /// Nodes between two marks.
    every: usize,
    pub(crate) points: Vec<Found>,
}

/// A part of the solve and the time it took, without the parts inside of it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Spent {
    pub(crate) name: String,
    pub(crate) calls: usize,
    pub(crate) seconds: f64,
}

/// How the solve ended.
#[derive(Clone, Debug)]
pub(crate) struct Done {
    pub(crate) status: String,
    pub(crate) objective: Option<f64>,
    pub(crate) bound: Option<f64>,
    pub(crate) nodes: usize,
    pub(crate) t: f64,
    pub(crate) x: Vec<(usize, f64)>,
}

/// A solve.
#[derive(Clone, Debug, Default)]
pub(crate) struct Record {
    pub(crate) solver: String,
    pub(crate) file: Option<String>,
    pub(crate) settings: Vec<(String, String)>,
    /// The model as given.
    pub(crate) form: Form,
    pub(crate) searches: Vec<Search>,
    /// The ones that run, outermost first.
    pub(crate) running: Vec<usize>,
    pub(crate) spent: Vec<Spent>,
    /// The parts that run, and since when no part inside of them does.
    parts: Vec<(usize, f64)>,
    pub(crate) steered: Vec<(Option<u64>, String, String)>,
    pub(crate) done: Option<Done>,
    /// The time of the last event.
    pub(crate) t: f64,
}

/// The part of the time that is in no part.
pub(crate) const REST: &str = "the rest";

impl Record {
    /// Read a trace. `Err` names the line that is none.
    pub(crate) fn read(
        lines: impl Iterator<Item = std::io::Result<String>>,
    ) -> Result<Record, String> {
        let mut out = Record::default();
        for (k, line) in lines.enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let event: Event = match serde_json::from_str(&line) {
                Ok(event) => event,
                // The process that wrote it was stopped in the middle of a line.
                Err(e) if e.is_eof() && k > 0 => break,
                Err(e) => return Err(format!("line {}: {e}", k + 1)),
            };
            match &event {
                Event::Solve { trace, .. } if trace != TRACE => {
                    return Err(format!("it is {trace}, and this reads {TRACE}"))
                }
                Event::Solve { .. } => {}
                _ if k == 0 => return Err("it does not begin like a trace".into()),
                _ => {}
            }
            out.take(&event);
        }
        match out.solver.is_empty() {
            true => Err("it is empty".into()),
            false => Ok(out),
        }
    }

    /// The search that runs, or the last one.
    pub(crate) fn search(&self) -> Option<&Search> {
        match self.running.last() {
            Some(&k) => self.searches.get(k),
            None => self.main(),
        }
    }

    /// The part of the solve that runs.
    pub(crate) fn part_now(&self) -> Option<&str> {
        let (k, _) = self.parts.last()?;
        Some(self.spent[*k].name.as_str())
    }

    /// The parts and their times, with that of the running part up to `t`; the longest first.
    pub(crate) fn spent_until(&self, t: f64) -> Vec<Spent> {
        let mut out = self.spent.clone();
        if let Some(&(k, since)) = self.parts.last() {
            out[k].seconds += (t - since).max(0.0);
        }
        for part in &mut out {
            let mut of = (self.searches.iter()).filter(|s| tree_of(&s.method) == part.name);
            if let Some(first) = of.next() {
                let treeless = |s: &Search| s.ended.is_some() && s.no_nodes().is_some();
                if treeless(first) && of.all(treeless) {
                    part.name = format!("{} method", first.method);
                }
            }
        }
        out.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
        out
    }

    fn current(&mut self) -> Option<&mut Search> {
        let k = *self.running.last()?;
        self.searches.get_mut(k)
    }

    /// The search that says most about the solve: the last with the most nodes.
    pub(crate) fn main(&self) -> Option<&Search> {
        self.searches.iter().max_by_key(|s| (s.now.nodes, s.id))
    }

    fn part(&mut self, name: &str) -> usize {
        match self.spent.iter().position(|s| s.name == name) {
            Some(k) => k,
            None => {
                self.spent.push(Spent {
                    name: name.into(),
                    ..Spent::default()
                });
                self.spent.len() - 1
            }
        }
    }

    /// Give the part that runs its time up to `t`.
    fn spend(&mut self, t: f64) {
        let rest = self.part(REST);
        let (k, since) = self.parts.last_mut().map_or((rest, None), |p| {
            (p.0, Some(std::mem::replace(&mut p.1, t)))
        });
        self.spent[k].seconds += t - since.unwrap_or(self.t).min(t);
    }

    /// Take in what happened next.
    pub(crate) fn take(&mut self, event: &Event) {
        match event {
            Event::Solve {
                solver,
                file,
                settings,
                form,
                ..
            } => {
                (self.solver, self.file) = (solver.clone(), file.clone());
                (self.settings, self.form) = (settings.clone(), form.clone());
            }
            Event::Enter { t, part } => {
                self.spend(*t);
                let k = self.part(part);
                self.spent[k].calls += 1;
                self.parts.push((k, *t));
                self.t = *t;
            }
            Event::Leave { t, .. } => {
                self.spend(*t);
                self.parts.pop();
                if let Some(p) = self.parts.last_mut() {
                    p.1 = *t;
                }
                self.t = *t;
            }
            Event::Search {
                t,
                method,
                path,
                form,
            } => {
                self.spend(*t);
                let name = tree_of(method);
                let k = self.part(&name);
                self.spent[k].calls += 1;
                self.parts.push((k, *t));
                self.running.push(self.searches.len());
                self.searches.push(Search {
                    id: self.searches.len() + 1,
                    method: method.clone(),
                    path: path.clone(),
                    form: form.clone(),
                    began: *t,
                    every: 1,
                    ..Search::default()
                });
                self.t = *t;
            }
            Event::Terms { terms, .. } => {
                if let Some(s) = self.current() {
                    s.terms = terms.clone();
                }
            }
            Event::Objective { parts } => {
                if let Some(s) = self.current() {
                    s.parts = parts.clone();
                }
            }
            Event::Node { at, node } => {
                self.t = at.t;
                if let Some(s) = self.current() {
                    s.node(at, node);
                }
            }
            Event::Drop {
                parent,
                split,
                bound,
                ..
            } => {
                if let Some(s) = self.current().filter(|s| s.dropped.len() < KEPT) {
                    s.dropped.push((*parent, *split, *bound));
                }
            }
            Event::Point { at, x } => {
                self.t = at.t;
                if let Some(s) = self.current() {
                    s.now = *at;
                    s.marks.push(*at);
                    s.points.push(Found {
                        t: at.t,
                        nodes: at.nodes,
                        value: at.best,
                        x: x.clone(),
                    });
                }
            }
            Event::Steer {
                node,
                command,
                outcome,
                ..
            } => self.steered.push((*node, command.clone(), outcome.clone())),
            Event::End { at, status } => {
                self.spend(at.t);
                self.parts.pop();
                if let Some(p) = self.parts.last_mut() {
                    p.1 = at.t;
                }
                self.t = at.t;
                if let Some(s) = self.current() {
                    s.now = Mark {
                        nodes: at.nodes.max(s.now.nodes),
                        ..*at
                    };
                    s.marks.push(s.now);
                    s.ended = Some((at.t, status.clone()));
                }
                self.running.pop();
            }
            Event::Done {
                t,
                status,
                objective,
                bound,
                nodes,
                x,
            } => {
                self.spend(*t);
                self.t = *t;
                self.done = Some(Done {
                    status: status.clone(),
                    objective: *objective,
                    bound: *bound,
                    nodes: *nodes,
                    t: *t,
                    x: x.clone(),
                });
            }
        }
    }
}

/// The name of the time in a search that is in no part of it.
pub(crate) fn tree_of(method: &str) -> String {
    format!("{method} tree")
}

impl Search {
    /// What to say of a search without nodes where one is asked for: a linear program and a
    /// convex one have an answer without a tree.
    pub(crate) fn no_nodes(&self) -> Option<String> {
        let id = self.id;
        match &self.ended {
            _ if !self.nodes.is_empty() || self.now.nodes > 0 => None,
            Some((_, how)) => Some(format!(
                "search {id} had no nodes: it ended ({how}) without a tree"
            )),
            None => Some(format!("search {id} has no nodes yet")),
        }
    }

    /// The name of column `c`.
    pub(crate) fn column(&self, c: Option<usize>) -> String {
        let Some(c) = c else {
            return "a column of presolve".into();
        };
        let n = self.form.names.len();
        match c < n {
            true => self.form.names[c].clone(),
            false => match self.terms.get(c - n) {
                Some(t) => t.text.clone(),
                None => format!("column {c}"),
            },
        }
    }

    /// The function that column `c` stands for.
    /// The names of the model's own variables that the column `c` is made of.
    pub(crate) fn made_of(&self, c: usize) -> Vec<String> {
        let n = self.form.names.len();
        let (mut left, mut seen) = (vec![c], std::collections::BTreeSet::new());
        while let Some(c) = left.pop() {
            if seen.insert(c) {
                let reads = self.term(c).map_or(&[][..], |t| &t.reads);
                left.extend(reads.iter().flatten());
            }
        }
        let own = seen.into_iter().filter(|&c| c < n);
        own.map(|c| self.form.names[c].clone()).collect()
    }

    pub(crate) fn term(&self, c: usize) -> Option<&Term> {
        self.terms.get(c.checked_sub(self.form.names.len())?)
    }

    /// `x <= 1.5`.
    pub(crate) fn cut(&self, cut: &Cut) -> String {
        let sign = if cut.upper { "<=" } else { ">=" };
        format!("{} {sign} {}", self.column(cut.column), super::num(cut.at))
    }

    /// The node with this number.
    pub(crate) fn get(&self, id: u64) -> Option<&Node> {
        self.nodes.get(usize::try_from(id).ok()?.checked_sub(1)?)
    }

    /// `1` where smaller is better, else `-1`.
    pub(crate) fn sign(&self) -> f64 {
        match self.form.sense.as_str() {
            "maximize" => -1.0,
            _ => 1.0,
        }
    }

    /// The relative gap: `None` without a bound or a point.
    pub(crate) fn gap(&self) -> Option<f64> {
        gap(self.now.bound, self.now.best)
    }

    fn node(&mut self, at: &Mark, node: &Node) {
        let moved = self.marks.last().is_none_or(|m| {
            m.bound != at.bound || m.best != at.best || at.nodes >= m.nodes + self.every
        });
        if moved {
            self.marks.push(*at);
        }
        if self.marks.len() > MARKS {
            // Every other one, and all where the best value is another.
            let mut k = 0;
            let old = std::mem::take(&mut self.marks);
            let mut best = None;
            self.marks = (old.into_iter())
                .filter(|m| {
                    k += 1;
                    k % 2 == 1 || std::mem::replace(&mut best, m.best) != m.best
                })
                .collect();
            self.every *= 2;
        }
        self.now = *at;
        // One that comes again with cuts takes its own place.
        let k = (node.node as usize).saturating_sub(1);
        if k < self.nodes.len() {
            self.nodes[k] = node.clone();
            self.times[k] = at.t;
        } else if k < KEPT {
            // A thread that was stopped leaves nodes that no one finished.
            while self.nodes.len() < k {
                self.nodes.push(Node {
                    node: self.nodes.len() as u64 + 1,
                    fate: "left".into(),
                    ..Node::default()
                });
                self.times.push(at.t);
            }
            let mut node = node.clone();
            if k >= WHOLE {
                (node.moved, node.gaps) = (Vec::new(), Vec::new());
            }
            self.nodes.push(node);
            self.times.push(at.t);
        }
    }

    /// The box of node `id` in the variables and terms, put together from those above it.
    pub(crate) fn domain(&self, id: u64) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.form.names.len() + self.terms.len();
        let open = |v: &[Option<f64>], none: f64| -> Vec<f64> {
            let known = v.iter().map(|v| v.unwrap_or(none));
            known.chain(std::iter::repeat(none)).take(n).collect()
        };
        let mut lo = open(&self.form.low, f64::NEG_INFINITY);
        let mut hi = open(&self.form.high, f64::INFINITY);
        for node in self.above(id)?.into_iter().rev() {
            for &(c, l, h) in &node.moved {
                if c < n {
                    lo[c] = l.unwrap_or(f64::NEG_INFINITY);
                    hi[c] = h.unwrap_or(f64::INFINITY);
                }
            }
        }
        Some((lo, hi))
    }

    /// Node `id` and those it came from, the root last.
    pub(crate) fn above(&self, id: u64) -> Option<Vec<&Node>> {
        let mut out = vec![self.get(id)?];
        while let Some(up) = out.last().and_then(|n| n.parent) {
            out.push(self.get(up)?);
        }
        Some(out)
    }

    /// How many nodes each fate had.
    pub(crate) fn fates(&self) -> BTreeMap<&str, usize> {
        let mut out = BTreeMap::new();
        for n in &self.nodes {
            *out.entry(n.fate.as_str()).or_insert(0) += 1;
        }
        if !self.dropped.is_empty() {
            // Closed without having been taken up.
            out.insert("dropped", self.dropped.len());
        }
        out
    }

    /// Columns by how often a node was split there, the most first: the column, the splits,
    /// and how much better the bound of a child was than that of its parent on average.
    pub(crate) fn branched(&self) -> Vec<(Option<usize>, usize, Option<f64>)> {
        let mut all: BTreeMap<Option<usize>, (usize, f64, usize)> = BTreeMap::new();
        for n in &self.nodes {
            if let Some((c, _)) = n.branch {
                all.entry(c).or_default().0 += 1;
            }
            let up = n.parent.and_then(|p| self.get(p));
            let gain = up.and_then(|u| Some(self.sign() * (n.bound? - u.bound?)));
            if let (Some(gain), Some(s)) = (gain, n.split) {
                let e = all.entry(s.column).or_default();
                (e.1, e.2) = (e.1 + gain.max(0.0), e.2 + 1);
            }
        }
        let mut out: Vec<_> = (all.into_iter())
            .filter(|(_, e)| e.0 > 0)
            .map(|(c, (n, gain, of))| (c, n, (of > 0).then_some(gain / of as f64)))
            .collect();
        out.sort_by_key(|e| std::cmp::Reverse(e.1));
        out
    }

    /// Terms by how much they hold the relaxations back: the column, the nodes where it was
    /// the furthest from its function, and the mean and greatest distance where it was
    /// among those.
    pub(crate) fn worst(&self) -> Vec<Worst> {
        let mut all: BTreeMap<usize, Worst> = BTreeMap::new();
        for n in &self.nodes {
            for (k, g) in n.gaps.iter().enumerate() {
                let w = all.entry(g.column).or_insert(Worst {
                    column: g.column,
                    first: 0,
                    nodes: 0,
                    valued: 0,
                    mean: f64::INFINITY,
                    most: 0.0,
                });
                w.first += usize::from(k == 0);
                w.nodes += 1;
                w.most = w.most.max(g.size());
                if g.size().is_finite() {
                    let before = if w.valued == 0 { 0.0 } else { w.mean };
                    w.valued += 1;
                    w.mean = before + (g.size() - before) / w.valued as f64;
                }
            }
        }
        let mut out: Vec<Worst> = all.into_values().collect();
        out.sort_by_key(|w| std::cmp::Reverse((w.first, w.nodes)));
        out
    }

    /// The terms furthest from their functions in the node that was done with last.
    pub(crate) fn last_gaps(&self) -> &[Gap] {
        let seen = self.nodes.iter().rev().find(|n| !n.gaps.is_empty());
        seen.map_or(&[], |n| &n.gaps)
    }
}

/// See [`Search::worst`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Worst {
    pub(crate) column: usize,
    pub(crate) first: usize,
    pub(crate) nodes: usize,
    /// In how many of these the function had a value at the relaxation's point.
    pub(crate) valued: usize,
    /// Over those, infinite if there is none.
    pub(crate) mean: f64,
    pub(crate) most: f64,
}

impl Worst {
    pub(crate) fn off(&self) -> String {
        match self.valued {
            0 => "without a value where the relaxation is".into(),
            _ => format!("{} off on average", super::num(self.mean)),
        }
    }
}

/// The relative gap between a bound and the best value, as the solver has it.
pub(crate) fn gap(bound: Option<f64>, best: Option<f64>) -> Option<f64> {
    let (b, v) = (bound?, best?);
    // Closed for every purpose, however small both are.
    if (v - b).abs() <= 1e-9 {
        return Some(0.0);
    }
    Some((v - b).abs() / v.abs().max(b.abs()))
}
