//! What holds a solve back, as far as its [`Record`] shows it: each finding with a code,
//! the numbers behind it, the names of the model it is about, and the commands to look at
//! next. A finding says what was measured and never more.

use super::event::Lp;
use super::paint::{Line, Tone};
use super::record::{Record, Search};
use super::session::{percent, Reply};
use super::{count, num, some};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;

/// What a finding can be about.
pub(crate) const CODES: [&str; 10] = [
    "no_bound",
    "bound_stalled",
    "no_incumbent",
    "same_variable",
    "same_term",
    "open_variable",
    "narrow_nodes",
    "lp_uncertified",
    "time_outside_tree",
    "steered",
];

/// Nodes before the search is judged by them.
const NODES: usize = 20;
/// Names in one finding.
const NAMES: usize = 5;

/// Something that holds the solve back.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Finding {
    pub(crate) code: &'static str,
    /// `error`: there is no proof with it. `warning`: it costs time. `info`: good to know.
    pub(crate) severity: &'static str,
    pub(crate) message: String,
    pub(crate) evidence: Value,
    /// Commands that show more.
    pub(crate) next: Vec<String>,
}

/// Whether the bound that a relaxation proved is much weaker than its value. `sign` is 1
/// where smaller is better. The bound may be the stronger one, as it is where the objective
/// takes only whole numbers.
pub(crate) fn weak(lp: &Lp, sign: f64) -> bool {
    let off = |v: f64, b: f64| sign * (v - b) > 1e-4 * v.abs().max(1.0);
    lp.status == "optimal" && lp.value.is_some_and(|v| lp.bound.is_none_or(|b| off(v, b)))
}

/// The search to judge: the one that runs if it has begun, else the longest.
fn judged(record: &Record) -> Option<&Search> {
    let now = record.search().filter(|s| s.now.nodes > 0);
    now.or_else(|| record.main())
}

/// The findings, the worst first.
pub(crate) fn diagnose(record: &Record, t: f64) -> Vec<Finding> {
    let mut out = Vec::new();
    let over = record.done.as_ref();
    let proved = over.is_some_and(|d| ["optimal", "infeasible"].contains(&d.status.as_str()));
    if let Some(s) = judged(record) {
        if !proved {
            out.extend(no_bound(s));
            out.extend(bound_stalled(s));
            out.extend(no_incumbent(s, over.is_some(), t));
            out.extend(narrow(s));
        }
        out.extend(same_variable(s));
        out.extend(same_term(s));
        out.extend(open_variable(s));
        out.extend(lp_uncertified(s));
    }
    out.extend(time_outside_tree(record, over.map_or(t, |d| d.t)));
    if !record.steered.is_empty() {
        let all: Vec<&String> = record.steered.iter().map(|s| &s.1).collect();
        out.push(Finding {
            code: "steered",
            severity: "info",
            message: format!(
                "This run was steered ({}). It does not show what a plain solve does.",
                count(all.len(), "command")
            ),
            evidence: json!({ "commands": all }),
            next: vec!["restart".into()],
        });
    }
    let rank = |f: &Finding| {
        ["error", "warning", "info"]
            .iter()
            .position(|s| *s == f.severity)
    };
    out.sort_by_key(rank);
    out
}

fn listed(names: &[String]) -> String {
    let some: Vec<&str> = names.iter().take(NAMES).map(String::as_str).collect();
    match names.len() - some.len() {
        0 => some.join(", "),
        n => format!("{} and {n} more", some.join(", ")),
    }
}

fn side(v: Option<f64>, none: &str) -> String {
    v.map_or(none.into(), num)
}

/// Nothing is proved: which parts of the objective have no end on the side of the bound.
fn no_bound(s: &Search) -> Option<Finding> {
    if s.now.bound.is_some() || s.nodes.is_empty() {
        return None;
    }
    let up = s.form.sense != "maximize";
    let open: Vec<_> = (s.parts.iter())
        .filter(|p| if up { p.low } else { p.high }.is_none())
        .collect();
    let end = if up { "lower" } else { "upper" };
    let domain = s.domain(1);
    let range = |j: usize| {
        let (lo, hi) = domain.as_ref()?;
        Some((super::hear::finite(lo[j]), super::hear::finite(hi[j])))
    };
    let mut reads: Vec<usize> = open.iter().flat_map(|p| p.reads.iter().copied()).collect();
    reads.sort_unstable();
    reads.dedup();
    let ranges: Vec<Value> = (reads.iter().take(2 * NAMES))
        .map(|&j| json!({"name": s.column(Some(j)), "box": range(j)}))
        .collect();
    let mut next: Vec<String> = vec!["print objective".into()];
    next.extend((reads.iter().take(2)).map(|&j| format!("print var {}", s.column(Some(j)))));
    let head = format!(
        "No bound is proved after {}: nothing says how good a point could be.",
        count(s.now.nodes, "node")
    );
    let message = if let [first, ..] = open[..] {
        let texts: Vec<String> = open.iter().map(|p| p.text.clone()).collect();
        // The variables that let it run away: open ones, or those that reach 0.
        let to_zero = |j: &&usize| {
            range(**j).is_some_and(|(l, h)| {
                l.is_none() || h.is_none() || l == Some(0.0) || h == Some(0.0)
            })
        };
        let loose: Vec<String> = (first.reads.iter().filter(to_zero))
            .map(|&j| {
                let (l, h) = range(j).unwrap_or((None, None));
                format!(
                    "{} in [{}, {}]",
                    s.column(Some(j)),
                    side(l, "-inf"),
                    side(h, "inf")
                )
            })
            .collect();
        let why = match loose.is_empty() {
            true => String::new(),
            false => format!(" It reads {}.", listed(&loose)),
        };
        format!(
            "{head} Over the box of the root the objective's {} no {end} end: {}.{why} A bound \
             on what it reads would give it one.",
            match open.len() {
                1 => "part here has".into(),
                n => format!("{n} parts here have"),
            },
            listed(&texts)
        )
    } else {
        let failed = s.nodes.iter().filter_map(|n| n.lp.as_ref());
        let failed = failed.filter(|l| l.bound.is_none()).count();
        next.push("viz lp".into());
        format!(
            "{head} Each part of the objective has its {end} end over the box of the root, so \
             the relaxations are at fault: {} of {} gave no bound.",
            failed,
            s.nodes.len()
        )
    };
    Some(Finding {
        code: "no_bound",
        severity: "error",
        message,
        evidence: json!({
            "nodes": s.now.nodes,
            "open_parts": open.iter().take(2 * NAMES).collect::<Vec<_>>(),
            "variables": ranges,
        }),
        next,
    })
}

/// The bound has not moved for a large part of the search.
fn bound_stalled(s: &Search) -> Option<Finding> {
    let (bound, gap) = (s.now.bound?, s.gap()?);
    if gap <= 1e-3 || s.now.nodes < 2 * NODES {
        return None;
    }
    let close = |m: &&super::event::Mark| {
        // Less than a hundredth of the gap that is left.
        m.bound
            .is_some_and(|b| (b - bound).abs() <= 0.01 * gap * bound.abs().max(1.0))
    };
    let since = s.marks.iter().rev().take_while(close).last()?;
    let (nodes, seconds) = (s.now.nodes - since.nodes, s.now.t - since.t);
    if 3 * nodes < s.now.nodes || nodes < NODES {
        return None;
    }
    let worst = s.worst();
    let term = worst.first().map(|w| s.column(Some(w.column)));
    let of = worst.first().map_or(vec![], |w| s.made_of(w.column));
    let open = super::viz::open_nodes(s);
    let holder = open.first().map(|o| o.parent);
    let mut next = vec!["viz progress".to_string(), "viz open".into()];
    next.extend(term.as_ref().map(|_| "viz terms".into()));
    next.extend(holder.map(|h| format!("print node {h}")));
    Some(Finding {
        code: "bound_stalled",
        severity: "warning",
        message: format!(
            "The bound has stood at {} for the last {} ({} s) with a gap of {}; {}.{}",
            num(bound),
            count(nodes, "node"),
            num((100.0 * seconds).round() / 100.0),
            percent(gap),
            count(s.now.open, "open node"),
            term.as_ref().map_or(String::new(), |t| format!(
                " The term {t} is the furthest from its function in most relaxations. \
                 Tighter bounds on {} make its relaxation better.",
                listed(&of)
            ))
        ),
        evidence: json!({
            "bound": bound, "gap": gap, "since_node": since.nodes, "nodes": nodes,
            "seconds": seconds, "open": s.now.open, "term": term, "variables": of, "node": holder,
        }),
        next,
    })
}

/// There is no point: what the relaxations' points break.
fn no_incumbent(s: &Search, over: bool, t: f64) -> Option<Finding> {
    let long = s.now.nodes >= NODES || t > 5.0 || over;
    if s.now.best.is_some() || !long || s.now.nodes == 0 {
        return None;
    }
    let mut rows: HashMap<usize, usize> = HashMap::new();
    let (mut fractional, mut most) = (0, 0);
    for n in &s.nodes {
        if let Some(k) = n.breaks {
            *rows.entry(k).or_default() += 1;
        }
        fractional += usize::from(n.fractional.is_some_and(|f| f > 0));
        most += n.fractional.unwrap_or(0);
    }
    let mut rows: Vec<(usize, usize)> = rows.into_iter().collect();
    rows.sort_by_key(|r| (std::cmp::Reverse(r.1), r.0));
    let name = |k: usize| {
        (s.form.rows.get(k)).map_or_else(|| format!("constraint {k}"), |r| r.name.clone())
    };
    let solved = s.nodes.iter().filter(|n| n.fractional.is_some()).count();
    let mut why = String::new();
    if fractional > 0 {
        why += &format!(
            " {fractional} of {} left integer variables with a fraction, {} on average.",
            count(solved, "relaxation"),
            num((most as f64 / fractional as f64 * 10.0).round() / 10.0)
        );
    }
    if let Some(&(k, n)) = rows.first() {
        why += &format!(
            " Where they were whole, {} was the first constraint broken {}.",
            name(k),
            match n {
                1 => "once".into(),
                n => format!("{n} times"),
            }
        );
    }
    let mut next: Vec<String> = Vec::new();
    next.extend(
        rows.first()
            .map(|r| format!("print equation {}", name(r.0))),
    );
    next.push("print relax".into());
    next.push("print time".into());
    Some(Finding {
        code: "no_incumbent",
        severity: "warning",
        message: format!(
            "No feasible point after {}.{why}",
            count(s.now.nodes, "node")
        ),
        evidence: json!({
            "nodes": s.now.nodes, "fractional_nodes": fractional,
            "broken": rows.iter().take(NAMES).map(|(k, n)| json!([name(*k), n]))
                .collect::<Vec<_>>(),
        }),
        next,
    })
}

/// Nodes that are too narrow to split keep their bounds for good.
fn narrow(s: &Search) -> Option<Finding> {
    let all: Vec<u64> = (s.nodes.iter())
        .filter(|n| n.fate == "narrow")
        .map(|n| n.node)
        .collect();
    let first = *all.first()?;
    Some(Finding {
        code: "narrow_nodes",
        severity: "error",
        message: format!(
            "{} became too narrow to split before {} bound reached the best value. The search \
             cannot prove more than the worst of those bounds, whatever time it gets.",
            count(all.len(), "node"),
            if all.len() == 1 { "its" } else { "their" }
        ),
        evidence: json!({"nodes": all.iter().take(NAMES).collect::<Vec<_>>(), "n": all.len()}),
        next: vec![format!("print node {first}"), "viz terms".into()],
    })
}

/// Most splits are on one column.
fn same_variable(s: &Search) -> Option<Finding> {
    let all = s.branched();
    let splits: usize = all.iter().map(|b| b.1).sum();
    let &(c, n, gain) = all.first()?;
    if splits < NODES || 2 * n < splits || all.len() < 2 && s.form.names.len() < 2 {
        return None;
    }
    let name = s.column(c);
    let gain_text = gain.map_or(String::new(), |g| {
        format!(
            " A split there made the bound {} better on average.",
            num(g)
        )
    });
    Some(Finding {
        code: "same_variable",
        severity: "info",
        message: format!(
            "{} of {} are on {name}.{gain_text} Tighter bounds on it, or on what it depends on, \
             save those nodes.",
            percent(n as f64 / splits as f64),
            count(splits, "split")
        ),
        evidence: json!({"column": name, "splits": n, "of": splits, "mean_gain": gain}),
        next: vec![format!("print var {name}"), "viz branching".into()],
    })
}

/// One term is the weak one in most relaxations.
fn same_term(s: &Search) -> Option<Finding> {
    let all = s.worst();
    let w = all.first()?;
    let nodes = s.nodes.iter().filter(|n| !n.gaps.is_empty()).count();
    if nodes < NODES || 2 * w.first < nodes || s.terms.len() < 2 {
        return None;
    }
    let term = s.term(w.column)?;
    let reads: Vec<String> = term.reads.iter().map(|&r| s.column(r)).collect();
    let of = s.made_of(w.column);
    Some(Finding {
        code: "same_term",
        severity: "info",
        message: format!(
            "The term {} is the furthest from its function in {} of {}, {} off on average. \
             Tighter bounds on {} make its relaxation better.",
            term.text,
            w.first,
            count(nodes, "relaxation"),
            num(w.mean),
            listed(&of)
        ),
        evidence: json!({
            "term": term.text, "reads": reads, "variables": of, "first": w.first, "of": nodes,
            "mean": super::hear::finite(w.mean), "most": super::hear::finite(w.most),
        }),
        next: vec![
            format!("viz term {}", term.text.replace(' ', "")),
            "viz terms".into(),
        ],
    })
}

/// A variable of a nonlinear term has no end, so that the term has no good relaxation.
fn open_variable(s: &Search) -> Option<Finding> {
    let (lo, hi) = s.domain(1).filter(|_| !s.nodes.is_empty())?;
    let n = s.form.names.len();
    let mut open: Vec<usize> = (s.terms.iter())
        .flat_map(|t| t.reads.iter().flatten().copied())
        .filter(|&j| j < n && !(lo[j].is_finite() && hi[j].is_finite()) && !lo[j].is_nan())
        .collect();
    open.sort_unstable();
    open.dedup();
    let first = *open.first()?;
    let names: Vec<String> = open.iter().map(|&j| s.column(Some(j))).collect();
    Some(Finding {
        code: "open_variable",
        severity: "warning",
        message: format!(
            "{} in nonlinear terms {} no finite range at the root: {}. The relaxations of those \
             terms are weak or missing there. Any valid bounds help.",
            count(open.len(), "variable"),
            if open.len() == 1 { "has" } else { "have" },
            listed(&names)
        ),
        evidence: json!({"variables": names.iter().take(50).collect::<Vec<_>>(), "n": open.len()}),
        next: vec![
            format!("print var {}", s.column(Some(first))),
            "viz box".into(),
        ],
    })
}

/// Relaxations that ended without an answer, or with much less proved than they found.
fn lp_uncertified(s: &Search) -> Option<Finding> {
    let all: Vec<&Lp> = s.nodes.iter().filter_map(|n| n.lp.as_ref()).collect();
    let answers = ["optimal", "infeasible", "excluded", "past the best value"];
    let answered = |l: &&&Lp| answers.contains(&l.status.as_str());
    let failed = all.iter().filter(|l| !answered(l)).count();
    let weak = all.iter().filter(|l| weak(l, s.sign())).count();
    if 20 * (failed + weak) < all.len() || failed + weak == 0 {
        return None;
    }
    let mut kinds: Vec<&str> = (all.iter().filter(|l| !answered(l)))
        .map(|l| l.status.as_str())
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    let mut why = Vec::new();
    if failed > 0 {
        why.push(format!(
            "{failed} ended without an answer ({})",
            kinds.join(", ")
        ));
    }
    if weak > 0 {
        why.push(format!("{weak} proved much less than the value they found"));
    }
    Some(Finding {
        code: "lp_uncertified",
        severity: if s.now.bound.is_none() {
            "error"
        } else {
            "warning"
        },
        message: format!(
            "Of {}, {}. Their nodes keep a weaker bound than they could. Large numbers in the \
             model, or a wide box, are the usual cause.",
            count(all.len(), "relaxation"),
            why.join(" and ")
        ),
        evidence: json!({
            "relaxations": all.len(), "failed": failed, "status": kinds, "weak": weak,
        }),
        next: vec!["viz lp".into(), "viz box".into()],
    })
}

/// Most of the time went into something else than a tree.
fn time_outside_tree(record: &Record, t: f64) -> Option<Finding> {
    let spent = record.spent_until(t);
    let all: f64 = spent.iter().map(|s| s.seconds).sum();
    let outside: Vec<_> = spent
        .iter()
        .filter(|s| !s.name.ends_with(" tree"))
        .collect();
    let own: f64 = outside.iter().map(|s| s.seconds).sum();
    if all < 1.0 || 2.0 * own < all {
        return None;
    }
    let parts: Vec<String> = (outside.iter().take(3))
        .filter(|s| s.seconds > 0.05 * all)
        .map(|s| {
            format!(
                "{} {} s",
                s.name,
                some(Some((s.seconds * 100.0).round() / 100.0))
            )
        })
        .collect();
    Some(Finding {
        code: "time_outside_tree",
        severity: "info",
        message: format!(
            "{} of {} s went into work before or around the trees: {}.",
            percent(own / all),
            num((all * 100.0).round() / 100.0),
            parts.join(", ")
        ),
        evidence: json!({
            "seconds": all, "outside": own,
            "parts": outside.iter().take(NAMES).map(|s| json!([s.name, s.seconds]))
                .collect::<Vec<_>>(),
        }),
        next: vec!["print time".into()],
    })
}

/// The answer to `diagnose`.
pub(crate) fn reply(record: &Record, findings: &[Finding]) -> Reply {
    let mut lines = Vec::new();
    for f in findings {
        let tone = match f.severity {
            "error" => Tone::Bad,
            "warning" => Tone::Warn,
            _ => Tone::Name,
        };
        let line = Line::new().put(tone, format!("[{}] {}", f.severity, f.code));
        lines.push(line.dim(": ").text(&f.message));
        let mut line = Line::new().dim("    see ");
        for (k, c) in f.next.iter().enumerate() {
            line = line.dim(if k > 0 { ", " } else { "" }).put(Tone::Key, c);
        }
        lines.push(line);
    }
    if findings.is_empty() {
        let text = match record.done.as_ref().map(|d| d.status.as_str()) {
            Some("optimal" | "infeasible") => "the solve has its proof, and nothing held it back",
            _ => "nothing stands out so far; 'viz progress' shows how it goes",
        };
        lines.push(Line::new().put(Tone::Good, text));
    }
    let s = judged(record);
    Reply::say(lines).with(json!({
        "findings": findings, "n_findings": findings.len(),
        "iter": s.map(|s| s.now.nodes), "search": s.map(|s| s.id),
    }))
}
