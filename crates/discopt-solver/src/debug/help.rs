//! What `help` says.

use super::paint::{Line, Tone};
use super::session::{Reply, EVENTS, METRICS};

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
    (
        "go on",
        "run",
        "run N | +N",
        "until N nodes are taken up, or N more",
    ),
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
        "draw it: tree progress terms term box branching open lp time",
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

/// Examples of the command `name`, and what each does. A line without an example goes on with
/// the one before.
pub(crate) fn more(name: &str) -> &'static [(&'static str, &'static str)] {
    match name {
        "step" => &[
            (
                "step",
                "a node is taken from the open ones at each iter_start",
            ),
            ("step 10", "ten nodes on"),
            ("", "Enter alone repeats it"),
        ],
        "stepi" => &[
            (
                "stepi",
                "on to after_select (its box), before_import (its relaxation),",
            ),
            (
                "",
                "after_process (what became of it), incumbent_found or the next iter_start",
            ),
        ],
        "continue" => &[(
            "continue",
            "breakpoints stay for the next solve too, after restart",
        )],
        "run" => &[
            (
                "run 200",
                "pause when 200 nodes are taken up, counted from the start",
            ),
            ("run +200", "200 more than now"),
        ],
        "detach" => &[(
            "detach",
            "the answer is that of a solve without the debugger",
        )],
        "quit" => &[(
            "quit",
            "the answer is what is proved by now: never a false optimum",
        )],
        "pause" => &[("pause", "at a terminal, Ctrl-C does this")],
        "break" => &[
            ("break 50", "when node 50 is taken up"),
            (
                "break if gap<0.05 && nodes>=100",
                "at every node where all of it holds",
            ),
            ("break on new_incumbent", "when a better point is found"),
            ("break var x1", "where the search splits x1"),
            (
                "break",
                "the list; break del 50 and break clear remove them",
            ),
        ],
        "tbreak" => &[("tbreak 50", "as break 50, and gone after that")],
        "stop-at" => &[
            (
                "stop-at before_import",
                "with each node's relaxation solved and not yet used",
            ),
            ("stop-at clear", "no longer"),
        ],
        "watch" => &[
            ("watch gap", "anything that print takes"),
            (
                "watch var x1",
                "x1 in each node's box, relaxation and best point",
            ),
            ("watch clear", "no longer"),
        ],
        "info" => &[(
            "info",
            "the checkpoint, the counts, both ends of the gap, the time",
        )],
        "print" => &[
            (
                "print node 7",
                "its bound, its split, its relaxation and what became of it",
            ),
            ("print path 7", "every split from the root down to it"),
            (
                "print var x1",
                "its range at the root and here, its values, its splits",
            ),
            (
                "print terms",
                "how far each nonlinear term is off in the relaxation",
            ),
            (
                "print equation c0",
                "a constraint, with its value at the relaxation's point",
            ),
            ("print objective", "the objective, part by part"),
            (
                "print time",
                "the seconds in each stage: first points, root tightening, tree",
            ),
        ],
        "diff" => &[
            ("diff", "which bounds this node has moved, and by how much"),
            ("diff 2 1", "the same for any two nodes"),
        ],
        "diagnose" => &[
            (
                "diagnose",
                "the worst first; what each finding says is measured in this solve",
            ),
            (
                "no_bound",
                "nothing is proved about the value, and the part of the objective to blame",
            ),
            (
                "bound_stalled",
                "a bound that stands still, and the terms to blame",
            ),
            ("no_incumbent", "no feasible point yet"),
            ("same_variable, same_term", "most splits go into one place"),
            (
                "open_variable",
                "a variable in a nonlinear term without a finite range",
            ),
            (
                "narrow_nodes",
                "nodes too narrow to split, whose bounds are still too weak",
            ),
            (
                "lp_uncertified",
                "relaxations that ended in numerical trouble",
            ),
            (
                "time_outside_tree",
                "most of the time went elsewhere than into the tree",
            ),
        ],
        "viz" => &[
            (
                "viz tree",
                "every node: what became of it, its bound, its split",
            ),
            ("viz progress", "bound and best value over the nodes"),
            ("viz terms", "the terms that the relaxation loses most on"),
            (
                "viz term",
                "how far the worst of them was off, node by node; or viz term NAME",
            ),
            (
                "viz box",
                "how much of its root range each variable has left",
            ),
            ("viz branching", "splits by variable, and what they gained"),
            ("viz open", "the bounds of the open nodes"),
            ("viz lp", "how the relaxations ended, and their iterations"),
            ("viz time", "where the seconds went"),
            (
                "",
                "Data for a program: see artifacts. $DISCOPT_DBG_VIEWER opens each picture's.",
            ),
        ],
        "ask" => &[(
            "ask why no bound --prompt-only",
            "text to paste; nothing is sent anywhere from here",
        )],
        "goto" => &[
            (
                "goto 7",
                "the solve is the same each time, so node 7 is the node 7 seen before",
            ),
            ("", "It stops there with its box and relaxation in hand."),
        ],
        "restart" => &[(
            "restart",
            "breakpoints stay, and so do the settings of resolve",
        )],
        "resolve" => &[
            (
                "resolve root_cuts=1",
                "to compare; the names are those of the command line",
            ),
            ("resolve nlp.max_iter=50 max_nodes=100", "several at a time"),
        ],
        "inject" => &[
            (
                "inject x0=1 x1=2.5",
                "the other variables get values that go with these, if there are any",
            ),
            ("inject", "the relaxation's point"),
            (
                "",
                "It counts only if it meets the model, and is better than the best point.",
            ),
        ],
        "hint" => &[(
            "hint x1",
            "at before_import; the bound of a hinted node stays valid",
        )],
        "save" => &[
            (
                "save run.html",
                "a page for a browser, with every picture and all nodes",
            ),
            ("save run.json", "the numbers behind it"),
        ],
        "artifacts" => &[
            (
                "artifacts file",
                "viz writes its data to a file and names it (the default)",
            ),
            ("artifacts inline", "viz answers with it"),
        ],
        "progress" => &[
            ("progress on", "every second"),
            ("progress 0.2", "every fifth of a second"),
        ],
        "source" => &[("source my.dbg", "one command per line; # starts a comment")],
        "complete" => &[("complete print va", "what the Tab key asks")],
        "help" => &[("help viz", "about one command, with examples")],
        _ => &[],
    }
}

/// The answer to `help`, or to `help NAME`.
pub(crate) fn help(of: Option<&str>) -> Reply {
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
    }
    if let Some(name) = of {
        lines.extend(more(name).iter().map(|(example, text)| {
            let room = 34 - example.chars().count().min(33);
            let line = Line::new().text("  ").put(Tone::Key, *example);
            line.text(" ".repeat(room)).text(*text)
        }));
        if ["inject", "hint"].contains(&name) {
            lines.push(Line::new().put(Tone::Warn, super::STEERING));
        }
    }
    Reply::say(lines)
}
