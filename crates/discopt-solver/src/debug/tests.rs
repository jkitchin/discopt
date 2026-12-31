//! Sessions from end to end, over [`Talk`] in memory: what a program is told, that looking
//! changes nothing, and that steering keeps the proof (#2933).

use super::paint::Depth;
use super::{solve, Debug, Guide, Report, Screen, Stand, Talk, READ_ONLY, STEERING};
use crate::{Model, ModelFile, Outcome, SolveStatus};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A program that sends `says` and keeps what it hears. It leaves when it has said all.
struct Program {
    says: VecDeque<String>,
    heard: Rc<RefCell<Vec<Value>>>,
}

impl Talk for Program {
    fn next(&mut self) -> Option<String> {
        self.says.pop_front()
    }

    fn say(&mut self, line: &str) -> bool {
        let event = serde_json::from_str(line).expect("one JSON object per line");
        self.heard.borrow_mut().push(event);
        true
    }
}

fn load(name: &str) -> Model {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/tests/data");
    let path = format!("{dir}/minlplib_nl/{name}.nl");
    ModelFile::read(path).unwrap().model
}

/// A knapsack problem with five limits, which needs a tree.
fn packing() -> Model {
    let mut seed = 2933u64;
    let mut int = |lo: u64, hi: u64| {
        seed = (seed.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + (seed >> 33) % (hi - lo + 1)) as f64
    };
    let mut m = Model::new();
    let x: Vec<_> = (0..30)
        .map(|_| m.add_var(crate::VarType::Binary, 0.0, 1.0).unwrap())
        .collect();
    let mut sum = |lo, hi| {
        let zero = crate::Expr::from(0.0);
        x.iter().fold(zero, |sum, &x| sum + int(lo, hi) * x)
    };
    let value = sum(20, 60);
    for _ in 0..5 {
        m.add_constraint(f64::NEG_INFINITY, sum(5, 50), 300.0)
            .unwrap();
    }
    m.set_objective(crate::ObjectiveSense::Maximize, value)
        .unwrap();
    m
}

/// Solve with a program that says `says`, one command per word or `{..}` line.
fn talk(
    model: &mut Model,
    says: &[&str],
    how: impl FnOnce(Debug) -> Debug,
) -> (Outcome, Vec<Value>) {
    let heard: Rc<RefCell<Vec<Value>>> = Rc::default();
    let program = Program {
        says: says.iter().map(ToString::to_string).collect(),
        heard: heard.clone(),
    };
    let out = solve(model, None, &[], how(Debug::over(program))).unwrap();
    let heard = heard.take();
    (out, heard)
}

/// For a test that compares two solves of a model bit for bit: the path of a solve becomes a
/// function of the model and its options. Without `deterministic` the searches near the best
/// point and the root's stages end on shares of the wall time, so a solve that the machine
/// pauses takes another path (documented at `Model::set_option`). On macOS CI nvs05 at 3 nodes
/// ended at 5.470934108235147 in one run and 5.470934110719307 in the other (#2988's run
/// 52785523968). Measured locally beside 16 busy loops, 30 runs each, without it:
/// `an_injected_point_counts` failed 8 times, `a_guide_is_asked_at_every_checkpoint` 5,
/// `looking_changes_nothing` 4 and `a_node_is_found_again_by_solving_again` 2; with it, none.
/// Stopping the solver's clock (`clock::hasten(0.0)`) was not enough: 8 failures among the
/// four in 30 runs, and `threads` = 1 on top of it changed nothing measurable (2 vs 3 in 25).
/// Under `deterministic` the relaxation's MILP and the dive after a look are left out, so these
/// tests no longer cover them.
fn same_path(m: &mut Model) {
    m.set_option("deterministic", 1).unwrap();
}

fn plain(d: Debug) -> Debug {
    d
}

/// The answer to `command`, the last one if there are more.
fn answer<'a>(heard: &'a [Value], command: &str) -> &'a Value {
    let all = heard.iter().rev();
    all.filter(|e| e["event"] == "result")
        .find(|e| e["command"] == command)
        .unwrap_or_else(|| panic!("{command} was not answered: {heard:#?}"))
}

fn text(answer: &Value) -> String {
    let lines = answer["output"].as_array().unwrap().iter();
    lines
        .map(|l| l.as_str().unwrap())
        .collect::<Vec<_>>()
        .join("\n")
}

fn file(name: &str) -> PathBuf {
    // WASI has neither of the two, and panics.
    let (folder, id) = match cfg!(target_family = "wasm") {
        true => (PathBuf::from("/tmp"), 0),
        false => (std::env::temp_dir(), std::process::id()),
    };
    folder.join(format!("discopt-debug-{id}-{name}"))
}

/// All commands that only look.
const LOOKS: [&str; 41] = [
    "help",
    "help break",
    "info",
    "print model",
    "print rows",
    "print equation c0",
    "print objective",
    "print var x1",
    "print bound",
    "print gap",
    "print incumbent",
    "print point",
    "print open",
    "print nodes",
    "print node",
    "print node 2",
    "print path 2",
    "print box",
    "print created",
    "print relax",
    "print terms",
    "print stats",
    "print searches",
    "print time",
    "diff 1 2",
    "diagnose",
    "viz tree",
    "viz progress",
    "viz terms",
    "viz box",
    "viz branching",
    "viz open",
    "viz lp",
    "viz time",
    "ask --prompt-only",
    "watch gap",
    "break",
    "stop-at",
    "artifacts",
    "progress 0",
    "complete print va",
];

/// Every command has a help with examples, and each example that looks works as it stands.
#[test]
fn the_examples_of_the_help_work() {
    // These go on, end, or start the solve again, or need a file.
    let moves = [
        "step", "stepi", "continue", "run", "detach", "quit", "goto", "restart", "resolve",
        "source", "save", "pause",
    ];
    let mut says = vec!["run 30", "stop-at before_import", "step"];
    let mut n = 0;
    for name in super::commands::NAMES {
        let more = super::help::more(name);
        assert!(!more.is_empty(), "help {name} has no example");
        let whole = super::help::help(Some(name));
        assert!(!whole.failed && whole.lines.len() > more.len(), "{name}");
        // Not all are commands: a line can go on with the one before, or name a finding.
        let own = more.iter().filter(|m| m.0.split(' ').next() == Some(name));
        let here = |e: &str| crate::debug::viz::FILES || e != "artifacts file";
        for (example, _) in own.filter(|m| !moves.contains(&name) && here(m.0)) {
            says.push(example);
            n += 1;
        }
    }
    assert!(n >= 40, "{n}");
    says.push("quit");
    let (_, heard) = talk(&mut load("nvs05"), &says, Debug::steer);
    let answers: Vec<_> = heard.iter().filter(|e| e["event"] == "result").collect();
    assert_eq!(answers.len(), says.len());
    for a in answers {
        // The point of the example, or that of the relaxation, need not be feasible.
        let maybe = a["command"].as_str().unwrap().starts_with("inject");
        assert!(a["ok"] == true || maybe, "{a:#}");
    }
}

/// `run N` counts from the start of the search and `run +N` from here.
#[test]
fn run_takes_a_count_from_the_start_or_from_here() {
    let says = ["run 5", "run 5", "run 3", "run +7", "run +x", "quit"];
    let (_, heard) = talk(&mut load("nvs05"), &says, plain);
    let at: Vec<_> = (heard.iter())
        .filter(|e| e["event"] == "pause")
        .map(|e| e["nodes"].as_u64().unwrap())
        .collect();
    assert_eq!(at, [0, 5, 12]);
    let ok: Vec<_> = (heard.iter())
        .filter(|e| e["event"] == "result")
        .map(|e| e["ok"] == true)
        .collect();
    assert_eq!(ok, [true, false, false, true, false, true]);
    assert!(text(answer(&heard, "run 3")).contains("run +100"));
}

/// A session that looks at everything all the way gives the tree and the answer of a plain
/// solve, bit for bit, for each of the three searches.
#[test]
fn looking_changes_nothing() {
    let (mut answers, mut pauses, mut methods) = (0, 0, HashMap::new());
    for (name, nodes) in [
        ("nvs05", 60),
        ("ex8_5_3", 40),
        ("nvs13", 40),
        ("ex14_1_7", 30),
        ("alan", 100),
        ("st_testgr3", 60),
        ("packing", 60), // linear
    ] {
        let fresh = || {
            let mut m = match name {
                "packing" => packing(),
                name => load(name),
            };
            m.set_option("max_nodes", nodes).unwrap();
            same_path(&mut m);
            m
        };
        let without = fresh().solve().unwrap();
        let mut says = vec!["artifacts inline"];
        for _ in 0..8 {
            says.extend(LOOKS);
            says.push("stepi 7");
        }
        let (with, heard) = talk(&mut fresh(), &says, plain);
        let key = |o: &Outcome| {
            let bits = |v: Option<f64>| v.map(f64::to_bits);
            (o.status, o.nodes, bits(o.objective), bits(o.bound))
        };
        assert_eq!(key(&without), key(&with), "{name}");
        assert!(with.steered.is_empty());
        pauses += heard.iter().filter(|e| e["event"] == "pause").count();
        for e in &heard {
            if let Some(method) = e["search"]["method"].as_str() {
                *methods.entry(method.to_string()).or_insert(0) += 1;
            }
            // What is not there at a pause is said in words.
            if e["event"] == "result" {
                answers += 1;
                assert!(e["ok"] == true || !text(e).is_empty(), "{e}");
                assert!(!text(e).contains("unknown"), "{e}");
            }
        }
        assert_eq!(heard[0]["event"], "hello");
        let ends = heard.iter().filter(|e| e["event"] == "terminated").count();
        assert_eq!(ends, 1, "{name}");
    }
    assert!(answers > 1000 && pauses > 30, "{answers} {pauses}");
    for method in ["spatial", "convex", "linear"] {
        assert!(methods.get(method).is_some_and(|&n| n > 4), "{methods:?}");
    }
}

/// The case that the issue names, a logarithm over a variable without an upper bound, as in
/// `ex8_5_3` but without its cubic row, which gives that model a bound now. The search closes
/// the open side of `x1` itself since #2925, so that is off here.
#[test]
fn a_solve_without_a_bound_is_explained() {
    let stuck = |nodes: i32| {
        let mut m = Model::new();
        let ends = [(0.01, 1.0), (1.0, f64::INFINITY), (0.0, 1.0), (0.0, 0.9)];
        let [a, b, c, d] = ends.map(|(l, u)| {
            let kind = crate::VarType::Continuous;
            m.add_var(kind, l, u).unwrap()
        });
        let row = b * (c + 0.1) - d * b * a;
        m.add_constraint(f64::NEG_INFINITY, row, 3.0).unwrap();
        let goal = a * (a + 0.0).log() - (b - d).log() + b * c;
        m.set_objective(crate::ObjectiveSense::Minimize, goal)
            .unwrap();
        m.set_option("max_nodes", nodes).unwrap();
        m.set_option("open_sides", 0).unwrap();
        m
    };
    let mut m = stuck(60);
    let (out, heard) = talk(&mut m, &["continue", "diagnose"], plain);
    assert_eq!((out.status, out.bound), (SolveStatus::NodeLimit, None));
    let found = &answer(&heard, "diagnose")["data"]["findings"];
    let first = &found[0];
    assert_eq!(first["code"], "no_bound", "{found}");
    assert_eq!(first["severity"], "error");
    let message = first["message"].as_str().unwrap();
    // `x log x` has a lower end, and is not blamed.
    assert!(
        message.contains("-log(x1 - x3)") && message.contains("inf]"),
        "{message}"
    );
    assert!(!message.contains("log(x0)"), "{message}");
    let codes: Vec<&str> = (found.as_array().unwrap().iter())
        .map(|f| f["code"].as_str().unwrap())
        .collect();
    assert!(
        codes.contains(&"open_variable") && codes.contains(&"lp_uncertified"),
        "{codes:?}"
    );
    for f in found.as_array().unwrap() {
        for next in f["next"].as_array().unwrap() {
            let mut m = stuck(5);
            let next = next.as_str().unwrap();
            let (_, heard) = talk(&mut m, &["continue", next], plain);
            assert_eq!(answer(&heard, next)["ok"], true, "{next}");
        }
    }
}

/// A linear program has an answer and no nodes: each command says so, or shows what there is.
#[test]
fn a_solve_without_a_tree_has_its_pause_and_its_point() {
    let mut m = Model::new();
    let x = m.add_var(crate::VarType::Continuous, 0.0, 10.0).unwrap();
    let y = m.add_var(crate::VarType::Continuous, 0.0, 10.0).unwrap();
    m.set_objective(crate::ObjectiveSense::Maximize, 3.0 * x + 2.0 * y)
        .unwrap();
    m.add_constraint(f64::NEG_INFINITY, x + y, 12.0).unwrap();
    let of_nodes = [
        "viz tree",
        "viz progress",
        "viz open",
        "viz lp",
        "viz branching",
        "viz box",
        "print node",
        "print nodes",
        "print path",
        "print box",
        "goto 1",
    ];
    let others = ["diagnose", "print point", "viz time"];
    let says: Vec<&str> = of_nodes.iter().chain(&others).copied().collect();
    let (out, heard) = talk(&mut m, &says, plain);
    assert_eq!((out.status, out.nodes), (SolveStatus::Optimal, 0));
    let of = |kind: &str| heard.iter().filter(|e| e["event"] == kind).count();
    assert_eq!((of("pause"), of("terminated")), (0, 1), "{heard:#?}");
    for command in of_nodes {
        let of = answer(&heard, command);
        let said = format!("{}{}", text(of), of["error"].as_str().unwrap_or(""));
        // `viz` also says where its data is.
        let none = "search 1 had no nodes: it ended (optimal) without a tree";
        assert_eq!(said.lines().next(), Some(none), "{command}");
    }
    assert!(text(answer(&heard, "print point")).contains("= 10"));
    let time = text(answer(&heard, "viz time"));
    assert!(
        time.contains("linear method") && !time.contains("tree"),
        "{time}"
    );
}

/// What a trace says is what the session knew.
#[test]
fn a_trace_holds_the_whole_solve() {
    let path = file("trace.jsonl");
    let mut m = load("nvs05");
    m.set_option("max_nodes", 80).unwrap();
    let looks = [
        "artifacts inline",
        "continue",
        "viz tree",
        "viz terms",
        "diagnose",
        "print point",
    ];
    let (out, heard) = talk(&mut m, &looks, |d| d.trace(&path));
    assert_eq!(out.nodes, 80);

    let again: Rc<RefCell<Vec<Value>>> = Rc::default();
    let program = Program {
        says: (looks.iter().filter(|l| **l != "continue"))
            .map(ToString::to_string)
            .chain(["restart".into()])
            .collect(),
        heard: again.clone(),
    };
    super::replay(&path, Debug::over(program)).unwrap();
    std::fs::remove_file(&path).unwrap();
    let again = again.take();
    for look in &looks[2..] {
        assert_eq!(answer(&heard, look), answer(&again, look), "{look}");
    }
    assert_eq!(answer(&again, "restart")["ok"], false);
    assert!(super::replay(&path, Debug::quiet()).is_err());
}

#[test]
fn a_name_cannot_leave_the_data_of_the_page() {
    let path = file("page.html");
    let mut m = Model::new();
    let x = m.add_var(crate::VarType::Integer, 0.0, 9.0).unwrap();
    m.set_var_name(x, "</script><b>").unwrap();
    m.set_objective(
        crate::ObjectiveSense::Minimize,
        (x * x - 5.0) * (x * x - 5.0),
    )
    .unwrap();
    solve(&mut m, Some("a<b.nl"), &[], Debug::quiet().page(&path)).unwrap();
    let page = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let (_, rest) = page.split_once("id=\"data\">").unwrap();
    let (data, _) = rest.split_once("</script>").unwrap();
    let data: Value = serde_json::from_str(data).unwrap();
    assert_eq!(data["format"], "discopt-debug/1");
    assert_eq!(data["file"], "a<b.nl");
    assert_eq!(data["result"]["status"], "optimal");
    assert!(data["model"]["objective"]
        .as_str()
        .unwrap()
        .contains("</script>"));
}

/// Without a person's word, nothing changes the search.
#[test]
fn a_session_only_looks_unless_someone_lets_it_steer() {
    let mut m = load("nvs05");
    m.set_option("max_nodes", 20).unwrap();
    let says = ["step", "hint x1", "inject x0=1", "inject"];
    let (out, heard) = talk(&mut m, &says, plain);
    assert!(out.steered.is_empty());
    assert_eq!(heard[0]["steering"]["allowed"], false);
    for command in &says[1..] {
        let a = answer(&heard, command);
        assert_eq!(
            (a["ok"].clone(), text(a)),
            (json!(false), READ_ONLY.to_string())
        );
    }
}

/// `inject` and `hint` change the tree and not what is proved.
#[test]
fn a_steered_search_still_proves_its_answer() {
    let optimum = 5.47093411;
    let mut m = load("nvs05");
    let says = [
        "print var x0",
        "step 3",
        "hint x1",
        "stop-at after_process",
        "continue",
        "print created",
        "stop-at clear",
        "hint x3",
        "inject x2=5 x3=1",
        "inject x2=5",
        "inject x2=5 x3=1 x9=2",
        "continue",
    ];
    let (out, heard) = talk(&mut m, &says, Debug::steer);
    assert_eq!(heard[0]["steering"]["allowed"], true);
    assert_eq!(heard[0]["steering"]["warning"], STEERING);
    // The first one says what may come of it, the next ones do not say it again.
    assert!(text(answer(&heard, "hint x1")).contains(STEERING));
    assert!(!text(answer(&heard, "hint x3")).contains(STEERING));
    let created = text(answer(&heard, "print created"));
    assert!(
        created.contains("x1 <= ") && created.contains("x1 >= "),
        "{created}"
    );
    assert_eq!(answer(&heard, "inject x2=5 x3=1")["ok"], true);
    let missing = text(answer(&heard, "inject x2=5"));
    assert!(missing.contains("x3 has none"), "{missing}");
    assert!(text(answer(&heard, "inject x2=5 x3=1 x9=2")).contains("no variable \"x9\""));

    assert_eq!(out.steered[..2], ["hint x1", "hint x3"]);
    assert_eq!(out.status, SolveStatus::Optimal);
    let (v, b) = (out.objective.unwrap(), out.bound.unwrap());
    assert!(
        (v - optimum).abs() <= 1e-4 * optimum && b <= optimum + 1e-6,
        "{b} {v}"
    );
}

/// Names with spaces and `=` in them can be given a value, each of them once; and a point that
/// changes nothing leaves a search that no one steered.
#[test]
fn a_point_is_read_by_the_names_of_the_model() {
    let mut m = Model::new();
    let names = ["a b", "x=1", "x", "y[0, 1]"];
    let x = names.map(|name| {
        let v = m.add_var(crate::VarType::Integer, 0.0, 9.0).unwrap();
        m.set_var_name(v, name).unwrap();
        v
    });
    let zero = crate::Expr::from(0.0);
    let sum = x.iter().fold(zero, |s, &x| s + x);
    m.add_constraint(7.0, sum.clone(), f64::INFINITY).unwrap();
    let odd = x[0] * x[1] + 3.0 * (x[2] * x[3]) + sum;
    m.set_objective(crate::ObjectiveSense::Minimize, odd)
        .unwrap();
    let good = "inject a b=0 x=1 = 0 x= 8 y[0, 1] =0";
    let twice = "inject a b=0 a b=1 x=1=0 x=8 y[0, 1]=0";
    let says = [
        good,
        twice,
        "inject c d=1",
        "inject 7",
        "inject x=1",
        "inject x=1=nan",
    ];
    let (out, heard) = talk(&mut m, &says, Debug::steer);
    let told = |command: &str| text(answer(&heard, command));
    assert_eq!(answer(&heard, good)["ok"], true, "{}", told(good));
    assert!(
        told(twice).contains("a b is given twice"),
        "{}",
        told(twice)
    );
    assert!(told("inject c d=1").contains("no variable \"c d\""));
    assert!(told("inject 7").contains("is not NAME=VALUE"));
    assert!(told("inject x=1=nan").contains("x=1 needs a finite value"));
    assert_eq!(out.status, SolveStatus::Optimal);
    assert_eq!(out.objective, Some(7.0));

    // At the end, a point that is no better.
    let worse = "inject a b=9 x=1=0 x=9 y[0, 1]=0";
    let (out, heard) = talk(&mut m, &["continue", worse], Debug::steer);
    let told = text(answer(&heard, worse));
    assert!(told.contains("it changes nothing"), "{told}");
    assert!(out.steered.is_empty(), "{:?}", out.steered);
}

/// A point from a person goes into the search and into the answer.
#[test]
fn an_injected_point_counts() {
    // Many points, none of which the search has at its first node.
    let mut m = load("nvs05");
    m.set_option("max_nodes", 3).unwrap();
    same_path(&mut m);
    let plain_out = m.solve().unwrap();
    let best = plain_out.objective.unwrap();
    // A worse point changes nothing.
    let mut m = load("nvs05");
    m.set_option("max_nodes", 3).unwrap();
    same_path(&mut m);
    let (out, heard) = talk(&mut m, &["inject x2=6 x3=1"], Debug::steer);
    let a = answer(&heard, "inject x2=6 x3=1");
    assert_eq!(a["data"]["accepted"], false, "{a}");
    assert_eq!(out.objective, Some(best));

    // `restart` begins with a better one, and `max 5 - (x - 3)^2` is met at once.
    let mut m = Model::new();
    let x = m.add_var(crate::VarType::Integer, 0.0, 900.0).unwrap();
    let y = m.add_var(crate::VarType::Continuous, 0.0, 9.0).unwrap();
    m.set_var_name(x, "x").unwrap();
    m.set_var_name(y, "y").unwrap();
    m.add_constraint(2.0, x * y, 2.0).unwrap();
    let hills = (3.0 * x).sin() * 5.0 - (y - 0.5) * (y - 0.5);
    m.set_objective(crate::ObjectiveSense::Maximize, hills)
        .unwrap();
    let plain_out = m.solve().unwrap();
    let says = [
        "inject x=4 y=1",
        "inject x=4",
        "inject x=1000",
        "restart",
        "continue",
    ];
    let (out, heard) = talk(&mut m, &says, Debug::steer);
    let refused = text(answer(&heard, "inject x=4 y=1"));
    // The point is 4, 1/2: the one given has to move.
    assert!(
        refused.contains("some of the given values moved"),
        "{refused}"
    );
    assert_eq!(answer(&heard, "inject x=1000")["ok"], false);
    assert_eq!(out.status, SolveStatus::Optimal);
    let (a, b) = (out.objective.unwrap(), plain_out.objective.unwrap());
    assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{a} {b}");
    assert!(out.bound.unwrap() >= b - 1e-6);
}

/// `goto` comes to the same node in another run.
#[test]
fn a_node_is_found_again_by_solving_again() {
    let mut m = load("nvs05");
    m.set_option("max_nodes", 60).unwrap();
    same_path(&mut m);
    let says = [
        "continue",
        "goto 17",
        "print node",
        "resolve max_nodes=25",
        "continue",
    ];
    let (out, heard) = talk(&mut m, &says, plain);
    let pauses: Vec<&Value> = heard.iter().filter(|e| e["event"] == "pause").collect();
    let there = pauses.iter().find(|p| p["node"]["id"] == 17);
    let there = there.unwrap_or_else(|| panic!("{pauses:#?}"));
    let said = there["text"].to_string();
    assert!(
        said.contains("the same node as in the run before"),
        "{said}"
    );
    let ends = heard.iter().filter(|e| e["event"] == "terminated").count();
    assert_eq!((ends, out.nodes), (2, 25));
}

#[test]
fn it_pauses_only_when_it_is_told_to() {
    // At an end without a proof, and not at one with.
    for (name, most, paused) in [("nvs05", 5, true), ("nvs01", 1000, false)] {
        let mut m = load(name);
        m.set_option("max_nodes", most).unwrap();
        let (_, heard) = talk(&mut m, &["info"], Debug::on_error);
        let answered = heard.iter().any(|e| e["event"] == "result");
        assert_eq!(answered, paused, "{name}: {heard:#?}");
        assert!(!heard.iter().any(|e| e["event"] == "pause"));
        assert!(heard.iter().any(|e| e["event"] == "terminated"));
    }
    // When the flag is raised, which is then down again.
    let flag = Arc::new(AtomicBool::new(true));
    let mut m = load("nvs05");
    m.set_option("max_nodes", 9).unwrap();
    let own = flag.clone();
    let (out, heard) = talk(&mut m, &["info"], |d| d.on_interrupt().interrupt(own));
    let pauses: Vec<_> = heard.iter().filter(|e| e["event"] == "pause").collect();
    assert_eq!(pauses.len(), 1);
    assert_eq!(
        (pauses[0]["reason"].as_str(), out.nodes),
        (Some("interrupt"), 9)
    );
    assert!(!flag.load(Ordering::Relaxed));
    // Never, if it is not.
    let mut m = load("nvs05");
    m.set_option("max_nodes", 9).unwrap();
    let (_, heard) = talk(&mut m, &["info"], Debug::on_interrupt);
    assert!(!heard.iter().any(|e| e["event"] == "result"), "{heard:#?}");
}

/// Someone who thinks at a pause takes nothing from the time limit.
#[test]
fn a_pause_takes_no_time_of_the_solve() {
    struct Slow(usize);
    impl Talk for Slow {
        fn next(&mut self) -> Option<String> {
            self.0 = self.0.checked_sub(1)?;
            std::thread::sleep(std::time::Duration::from_millis(400));
            Some("step".into())
        }
        fn say(&mut self, _: &str) -> bool {
            true
        }
    }
    let mut m = load("nvs05");
    m.set_option("max_nodes", 6).unwrap();
    let alone = m.solve().unwrap().time;
    let begun = std::time::Instant::now();
    let report = Arc::<Mutex<Report>>::default();
    let how = Debug::over(Slow(5)).report(report.clone());
    let out = solve(&mut m, None, &[], how).unwrap();
    let wall = begun.elapsed();
    let held = report.lock().unwrap().held;
    assert!(
        (2.0..=wall.as_secs_f64()).contains(&held),
        "{held} of {wall:?}"
    );
    assert_eq!(out.nodes, 6);
    assert!(wall.as_millis() >= 2000, "{wall:?}");
    let own = (out.time.as_secs_f64(), wall.as_secs_f64() - 2.0);
    assert!(own.0 <= own.1 + 0.2, "{own:?}, alone {alone:?}");
}

/// Nor does it show up as time of the solve while it lasts.
#[test]
fn time_stands_still_at_a_pause() {
    struct Slow(VecDeque<&'static str>, Rc<RefCell<Vec<Value>>>);
    impl Talk for Slow {
        fn next(&mut self) -> Option<String> {
            std::thread::sleep(std::time::Duration::from_millis(300));
            self.0.pop_front().map(Into::into)
        }
        fn say(&mut self, line: &str) -> bool {
            (self.1.borrow_mut()).push(serde_json::from_str(line).unwrap());
            true
        }
    }
    let heard = Rc::<RefCell<Vec<Value>>>::default();
    let says = ["step", "info", "print time", "info", "step", "info"];
    let mut m = load("nvs05");
    m.set_option("max_nodes", 6).unwrap();
    let how = Debug::over(Slow(says.into(), heard.clone()));
    let out = solve(&mut m, None, &[], how).unwrap();
    let mut last = 0.0;
    let mut seen = 0;
    for event in heard.borrow().iter() {
        let metrics = &event["data"]["metrics"]["elapsed"];
        let Some(t) = event["elapsed"].as_f64().or(metrics.as_f64()) else {
            continue;
        };
        assert!(t >= last, "{t} after {last}: {event}");
        (last, seen) = (t, seen + 1);
    }
    assert!(seen >= 6, "{seen}: {heard:#?}");
    // Six commands of 0.3 s each are not in it.
    assert!(
        last <= out.time.as_secs_f64() + 0.1,
        "{last} {:?}",
        out.time
    );
}

/// A script that runs itself, or two that run each other, end with an error. One that runs
/// another twice is fine.
#[test]
fn a_script_does_not_run_itself() {
    let (a, b, c) = (file("a.dbg"), file("b.dbg"), file("c.dbg"));
    let source = |p: &PathBuf| format!("source {}", p.display());
    std::fs::write(&a, format!("print gap\n{}\nprint node\n", source(&b))).unwrap();
    std::fs::write(&b, format!("{}\nprint bound\n", source(&a))).unwrap();
    std::fs::write(&c, format!("{0}\nprint gap\n{0}\n", source(&b))).unwrap();
    let mut m = load("nvs05");
    m.set_option("max_nodes", 3).unwrap();
    let (_, heard) = talk(&mut m, &[&source(&a), "info", &source(&a)], plain);
    let bad = heard.iter().filter(|e| e["ok"] == false);
    let bad: Vec<String> = bad.map(text).collect();
    assert_eq!(bad.len(), 2, "{bad:?}");
    assert!(
        bad.iter().all(|b| b.contains("would run itself")),
        "{bad:?}"
    );
    let did = |what: &str| heard.iter().filter(|e| e["command"] == what).count();
    assert_eq!((did("print gap"), did("print bound")), (2, 2));

    std::fs::write(&b, "print bound\n").unwrap();
    let (_, heard) = talk(&mut m, &[&source(&c)], plain);
    assert!(!heard.iter().any(|e| e["ok"] == false), "{heard:#?}");
    let twice = heard.iter().filter(|e| e["command"] == "print bound");
    assert_eq!(twice.count(), 2);
    for f in [a, b, c] {
        std::fs::remove_file(f).unwrap();
    }
}

/// A count too large to add up, or to hold on this platform, is as good as no end.
#[test]
fn a_number_at_the_limit_does_not_wrap() {
    let mut m = load("nvs05");
    m.set_option("max_nodes", 5).unwrap();
    for most in [usize::MAX as u128, u64::MAX as u128, u128::MAX] {
        let run = format!("run +{most}");
        let says = [
            ("step 2".to_string(), true),
            (format!("tbreak {most}"), true),
            (format!("break {most}"), true),
            (format!("break del {most}"), true),
            (format!("print node {most}"), false),
            (run, true),
        ];
        let words: Vec<&str> = says.iter().map(|s| s.0.as_str()).collect();
        let (out, heard) = talk(&mut m, &words, plain);
        for (said, ok) in &says {
            let answer = answer(&heard, said);
            assert_eq!(answer["ok"], *ok, "{answer}");
            assert!(!text(&answer).contains("whole number"), "{answer}");
        }
        assert_eq!(out.nodes, 5);
    }
}

#[test]
fn breakpoints_stop_where_they_say() {
    let mut m = load("nvs05");
    m.set_option("max_nodes", 200).unwrap();
    let says = [
        "break 5",
        "tbreak 9",
        "break if gap<=0.3 and depth>=3",
        "break var x5",
        "break",
        "continue",
        "continue",
        "break del 5",
        "continue",
        "break clear cond",
        "print created",
        "break clear",
        "run 40",
        "continue",
    ];
    let (_, heard) = talk(&mut m, &says, plain);
    let pauses: Vec<&Value> = heard.iter().filter(|e| e["event"] == "pause").collect();
    let reasons: Vec<String> = (pauses.iter())
        .map(|p| format!("{} {}", p["iter"], p["reason"].as_str().unwrap()))
        .collect();
    assert!(reasons.iter().any(|r| r.starts_with("5 ")), "{reasons:?}");
    assert!(reasons.iter().any(|r| r.starts_with("40 ")), "{reasons:?}");
    assert!(
        reasons
            .iter()
            .any(|r| r.contains("condition: ") || r.contains("split of x5")),
        "{reasons:?}"
    );
}

/// What a guide saw at a checkpoint, and the answers it got.
type Told = (Stand, Vec<Value>);

/// Who asks at every checkpoint, and ends the solve at the `ends`-th.
struct Asker {
    stands: Rc<RefCell<Vec<Told>>>,
    asks: &'static [&'static str],
    ends: usize,
}

impl Guide for Asker {
    fn at(&mut self, stand: Stand, run: &mut dyn FnMut(&str) -> String) -> bool {
        let said = self.asks.iter().map(|c| run(c));
        let said = said.map(|a| serde_json::from_str(&a).unwrap()).collect();
        self.stands.borrow_mut().push((stand, said));
        self.stands.borrow().len() < self.ends
    }
}

/// A guide sees every checkpoint with its box and point, and does not change the solve.
#[test]
fn a_guide_is_asked_at_every_checkpoint() {
    let mut m = load("nvs05");
    m.set_option("max_nodes", 12).unwrap();
    same_path(&mut m);
    let alone = m.solve().unwrap();
    let report = Arc::<Mutex<Report>>::default();
    let run = |ends, asks| {
        let mut m = load("nvs05");
        m.set_option("max_nodes", 12).unwrap();
        same_path(&mut m);
        let stands = Rc::<RefCell<Vec<_>>>::default();
        let guide = Asker {
            stands: stands.clone(),
            asks,
            ends,
        };
        let how = Debug::by(guide).report(report.clone());
        let out = solve(&mut m, None, &[], how).unwrap();
        (out, stands.take())
    };
    let (out, stands) = run(usize::MAX, &["print gap", "diagnose", "step", "inject"]);
    assert_eq!(
        (out.nodes, out.objective, out.bound, out.status),
        (alone.nodes, alone.objective, alone.bound, alone.status)
    );
    let left = report.lock().unwrap().clone();
    assert_eq!(left.steps, stands.len(), "each, and the end");
    let events: Vec<Value> = (stands.iter())
        .map(|(s, _)| serde_json::from_str(&s.event).unwrap())
        .collect();
    assert_eq!(events.last().unwrap()["checkpoint"], "terminated");
    let mut names = 0;
    let mut nodes = 0;
    let (mut own, mut born) = (0, BTreeSet::new());
    let mut splits = 0;
    for ((stand, said), event) in stands.iter().zip(&events) {
        names = stand.names.as_ref().map_or(names, Vec::len);
        own = stand.own.as_ref().map_or(own, Vec::len);
        // #3010: a split may be at a column of the search, and a child is known by its
        // parent and side until it has a number.
        for of in ["batch", "created"] {
            let Some(at) = event[of]["branch_var"].as_array() else {
                continue;
            };
            for (k, var) in at.iter().enumerate() {
                let get = |what: &str| &event[of][what][k];
                let key = (get("parent").to_string(), get("branch_side").to_string());
                assert!(var.as_i64().unwrap() < (names + own) as i64);
                match of {
                    "created" => {
                        assert_eq!(get("ids"), -1);
                        assert!(born.insert(key), "born twice");
                    }
                    _ if get("branch_side") != "" => {
                        assert!(born.contains(&key), "{event}");
                        assert_ne!(get("branch"), "root");
                        splits += 1;
                    }
                    _ => assert_eq!(get("branch"), "root"),
                }
            }
        }
        let known: Vec<_> = said.iter().map(|a| a["ok"].clone()).collect();
        // How it goes on is what it returns, and nobody let it steer.
        assert_eq!(known, [true, true, false, false], "{said:#?}");
        if let (Some((lo, hi)), true) = (&stand.domain, event["n_batch"] == 1) {
            assert_eq!((lo.len(), hi.len()), (names, names));
            assert!(lo.iter().zip(hi).all(|(l, u)| l <= u));
            nodes += 1;
        }
    }
    assert!(nodes > 12, "{nodes}");
    assert!(own > 0 && splits > 12, "{own} {splits}");
    assert!(stands[0].0.names.is_some(), "the columns come first");
    // It ends a solve.
    let (out, stands) = run(9, &[]);
    assert_eq!((out.status, stands.len()), (SolveStatus::Interrupted, 9));
    assert_eq!(report.lock().unwrap().last, "quit");
}

/// A prompt on a screen of someone else's, and what it leaves for the next solve.
#[test]
fn a_session_leaves_its_breakpoints_for_the_next_solve() {
    struct Paper(VecDeque<&'static str>, Rc<RefCell<Vec<String>>>);
    impl Screen for Paper {
        fn ask(&mut self, prompt: &str) -> Option<String> {
            assert!(prompt.contains("discopt"), "{prompt}");
            self.0.pop_front().map(str::to_string)
        }
        fn show(&mut self, line: &str) {
            assert!(!line.contains('\n'));
            self.1.borrow_mut().push(line.to_string());
        }
    }
    let shown = Rc::<RefCell<Vec<String>>>::default();
    let report = Arc::<Mutex<Report>>::default();
    let says = ["break 4", "break if gap<0.1", "watch gap", "break var x5"];
    let more = ["tbreak 2", "stop-at after_select", "break on new_incumbent"];
    let paper = Paper(says.into_iter().chain(more).collect(), shown.clone());
    let mut m = load("nvs05");
    m.set_option("max_nodes", 1).unwrap();
    let how = Debug::on(paper, Depth::None).report(report.clone());
    solve(&mut m, None, &[], how).unwrap();
    assert!(shown.borrow().iter().any(|l| l.contains("iter_start")));
    let left = report.lock().unwrap().clone();
    let mut stops = left.stops.clone();
    stops.sort();
    let mut all = [&says[..], &more[..]].concat();
    all.sort_unstable();
    assert_eq!(stops, all);
    assert!(left.steps > 0 && left.unwritten.is_empty());
    // Another one takes them from there, and goes on to the first of them.
    let mut m = load("nvs05");
    m.set_option("max_nodes", 6).unwrap();
    let (_, heard) = talk(&mut m, &["break"], |d| {
        d.first(["break 4".to_string()]).goes_on()
    });
    let pause = heard.iter().find(|e| e["event"] == "pause").unwrap();
    assert_eq!(
        (&pause["iter"], &pause["reason"]),
        (&json!(4), &json!("iteration 4"))
    );
}

/// A file that cannot be written is said to the caller, and the solve stands.
#[test]
fn a_file_that_is_not_written_is_reported() {
    let report = Arc::<Mutex<Report>>::default();
    let mut m = load("nvs01");
    let nowhere = file("no-such-folder").join("trace.jsonl");
    let how = Debug::quiet().trace(&nowhere).page(&nowhere);
    let out = solve(&mut m, None, &[], how.report(report.clone())).unwrap();
    assert_eq!(out.status, SolveStatus::Optimal);
    let left = report.lock().unwrap();
    assert_eq!(left.unwritten.len(), 2, "{left:?}");
    assert!(left.unwritten.iter().all(|w| w.contains("no-such-folder")));
}

/// A term can be the furthest because its function has no value where the relaxation is, as
/// `1/x` at 0. That is an infinite distance, and two of them made the average "nan".
#[test]
fn a_term_without_a_value_leaves_the_average_of_the_others() {
    let gap = |column, truth| super::event::Gap {
        column,
        at: vec![],
        value: 1.0,
        truth,
    };
    let node = |a, b| super::event::Node {
        gaps: vec![gap(4, a), gap(7, b)],
        ..Default::default()
    };
    let mut s = super::record::Search::default();
    s.nodes = vec![
        node(None, None),
        node(Some(3.0), None),
        node(Some(5.0), None),
    ];
    let worst = s.worst();
    assert_eq!((worst[0].column, worst[0].mean), (4, 3.0));
    assert_eq!(worst[0].off(), "3 off on average");
    assert_eq!(worst[0].most, f64::INFINITY);
    assert_eq!((worst[1].column, worst[1].mean), (7, f64::INFINITY));
    assert!(worst[1].off().contains("without a value"));
}
