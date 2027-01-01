//! The `discopt-solver` command, end to end.
#![cfg(not(target_family = "wasm"))] // it starts processes

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const LP: &str = "max\n obj: 2 x + 3 y\nst\n c: x + y <= 4\nbounds\n x <= 3\ngeneral\n y\nend\n";
const MPS: &str = "NAME m\nOBJSENSE\n MAX\nROWS\n N obj\n L c\nCOLUMNS\n x obj 2 c 1\n \
                   M1 'MARKER' 'INTORG'\n y obj 3 c 1\n M2 'MARKER' 'INTEND'\nRHS\n RHS c 4\n\
                   BOUNDS\n UP BND x 3\n UP BND y 9\nENDATA\n";

fn data(name: &str) -> String {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/tests/data");
    format!("{dir}/{name}")
}

/// A folder of its own for each test, removed at its end.
struct Folder(PathBuf);

impl Folder {
    fn new(test: &str) -> Folder {
        let name = format!("discopt_solver_cli_{test}_{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }

    fn write(&self, name: &str, text: &str) -> String {
        std::fs::write(self.0.join(name), text).unwrap();
        self.path(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn command(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_discopt-solver"));
    c.args(args).env_remove("discopt_options");
    c
}

/// The exit code and what came on the screen, both streams.
fn run(args: &[&str]) -> (i32, String) {
    read(command(args).output().unwrap())
}

fn read(out: Output) -> (i32, String) {
    let text = [out.stdout, out.stderr].concat();
    (out.status.code().unwrap(), String::from_utf8(text).unwrap())
}

fn field(text: &str, key: &str) -> Option<String> {
    let line = text.lines().find_map(|l| l.strip_prefix(key))?;
    Some(line.strip_prefix(':')?.trim().to_owned())
}

fn number(text: &str, key: &str) -> f64 {
    field(text, key).expect(text).parse().expect(text)
}

#[test]
fn solves_every_format() {
    let dir = Folder::new("formats");
    let (lp, mps) = (dir.write("m.lp", LP), dir.write("m.mps", MPS));
    let st_miqp5 = "minlplib_nl/st_miqp5.nl"; // in the binary encoding
    assert!(std::fs::read(data(st_miqp5)).unwrap().starts_with(b"b"));
    for (path, optimum, value) in [
        (lp, 12.0, "  y = 4"),
        (mps, 12.0, "  y = 4"),
        (data("minlplib_nl/nvs13.nl"), -585.2, "  x0 = "),
        (data(st_miqp5), -333.8888889, "  x5 = 1"),
    ] {
        for args in [vec![path.as_str()], vec!["-q", "-f", &path]] {
            let (code, text) = run(&args);
            assert_eq!(code, 0, "{text}");
            assert_eq!(field(&text, "status").as_deref(), Some("optimal"));
            for key in ["objective", "bound"] {
                let off = (number(&text, key) - optimum).abs();
                assert!(off <= 1e-4 * f64::abs(optimum), "{text}");
            }
            assert!(text.contains(value), "{text}");
            let quiet = args.len() > 1;
            assert_eq!(text.contains("solving a model"), !quiet, "{text}");
        }
    }
}

/// `-s` below the command line, `-l` with the progress that `-q` keeps off the screen, and
/// all variables in the file of `-w`.
#[test]
fn settings_and_files() {
    let dir = Folder::new("settings");
    let model = data("minlplib_nl/nvs13.nl");
    let set = dir.write("a.set", "# limits\nmax_nodes = 1 # one\n\nlog=0\n");
    let (log, sol) = (dir.path("log"), dir.path("x.sol"));
    let (code, text) = run(&[&model, "-s", &set]);
    assert_eq!(code, 0, "{text}");
    assert_eq!(field(&text, "status").as_deref(), Some("node_limit"));

    let more = ["max_nodes=inf", "nlp.max_iter=200", "-r", "3"];
    let files = ["-s", &set, "-l", &log, "-w", &sol];
    let (code, text) = run(&[&[model.as_str()][..], &more, &files].concat());
    assert_eq!(code, 0, "{text}");
    assert_eq!(field(&text, "status").as_deref(), Some("optimal"));
    assert!(!text.contains("solving a model"), "{text}");
    let log = std::fs::read_to_string(log).unwrap();
    assert!(log.contains("solving a model") && log.contains("status:    optimal"));
    let sol = std::fs::read_to_string(sol).unwrap();
    let lines: Vec<&str> = sol.lines().collect();
    assert_eq!(lines[0], "solution status: optimal");
    assert!(lines[1].starts_with("objective value: -585."), "{sol}");
    assert_eq!(lines.len(), 2 + 5, "{sol}");
}

/// The manual names settings that there are, with a value that they take.
#[test]
fn the_manual_is_true() {
    let dir = Folder::new("manual");
    let model = dir.write("m.lp", LP);
    let (code, help) = run(&["--help"]);
    assert_eq!(code, 0);
    let named: Vec<&str> = help
        .lines()
        .filter_map(|l| l.strip_prefix("  ")?.split_whitespace().next())
        .filter(|w| w.contains('=') && w.starts_with(char::is_lowercase))
        .collect();
    assert!(named.len() >= 13, "{named:?}");
    for setting in named {
        let (code, text) = run(&[&model, setting]);
        assert_eq!(code, 0, "{setting}: {text}");
    }
    let (code, version) = run(&["-v"]);
    let expected = concat!("discopt-solver ", env!("CARGO_PKG_VERSION"), "\n");
    assert_eq!((code, version.as_str()), (0, expected));
}

/// The settings in the manual are the options of `Model::set_option`, which takes them.
#[test]
fn the_manual_has_every_setting() {
    let help = run(&["--help"]).1;
    let table = include_str!("../src/model.rs");
    let table = table.split("/// | name | default | |").nth(1).unwrap();
    let rows = (table.lines().skip(1)).take_while(|l| l.trim_start().starts_with("/// |"));
    let names: Vec<&str> = rows.filter_map(|l| l.split('`').nth(1)).collect();
    assert!(names.len() > 15, "{names:?}");
    for name in names {
        // For a model built in a program: a file has no cases, and is solved once.
        let program = ["keep_search", "disjunctions", "split_parts"].contains(&name);
        let end = if name == "nlp.NAME" { ' ' } else { '=' };
        let listed = help.contains(&format!("\n  {name}{end}"));
        assert_eq!(listed, !program, "{name}");
    }
}

#[test]
fn mistakes_have_an_exit_code_and_a_reason() {
    let dir = Folder::new("mistakes");
    let model = dir.write("m.lp", LP);
    let set = dir.write("bad.set", "log = 0\nmax_nodes 5\n");
    // An SOS2 set without an order.
    let sos = std::fs::read_to_string(data("minlplib_nl/nvs13.nl")).unwrap();
    let sos = dir.write("sos.nl", &format!("{sos}\nS0 2 sosno\n0 -1\n1 -1\n"));
    let m = model.as_str();
    for (args, code, reason) in [
        (vec![], 2, "no model"),
        (vec![m, "-f", m], 2, "more than one model"),
        (vec![m, "--no-such"], 2, "no option --no-such"),
        (vec![m, "-s"], 2, "-s needs a value"),
        (vec![m, "word"], 2, "\"word\" is not NAME=VALUE"),
        (vec![m, "nope=1"], 2, "no option \"nope\""),
        (vec![m, "rel_gap=-1"], 2, "\"rel_gap\" does not take -1"),
        (vec![m, "log=yes"], 2, "it is 0 or 1"),
        (vec![m, "-s", &set], 2, "line 2"),
        (vec!["/no/such.nl"], 1, "/no/such.nl"),
        (vec![&set], 1, "not .mps, .lp or .nl"),
        (vec![&sos], 1, "sos.nl: sos:"),
    ] {
        let (got, text) = run(&args);
        assert!(got == code && text.contains(reason), "{args:?}: {text}");
    }
}

/// `text` in the parts of a `.sol`: the options, the four counts and a tolerance; the
/// values; the last line.
fn parts(path: &Path) -> (Vec<String>, Vec<f64>, String) {
    let text = std::fs::read_to_string(path).unwrap();
    let (message, rest) = text.split_once("\n\nOptions\n").expect(&text);
    assert!(message.starts_with("discopt-solver "), "{text}");
    let mut lines: Vec<String> = rest.lines().map(str::to_owned).collect();
    let last = lines.pop().unwrap();
    let options: usize = lines[0].parse().unwrap();
    let values = lines.split_off(1 + options + 4 - usize::from(options == 5));
    let values = values.iter().map(|v| v.parse().unwrap()).collect();
    (lines, values, last)
}

/// `solver stub -AMPL` reads `stub.nl` and writes `stub.sol`. The number of constraints is
/// the file's, where a range is one.
#[test]
fn is_a_solver_for_ampl() {
    let dir = Folder::new("ampl");
    // min x0 + 2 x1 subject to 1 <= x0 + x1 <= 10 and 0 <= x <= 10.
    let nl = "g3 0 1 0\n 2 1 1 1 0\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
              0 0 0 0 0\nC0\nn0\nO0 0\nn0\nr\n0 1 10\nb\n0 0 10\n0 0 10\nk1\n1\nJ0 2\n0 1\n1 1\n\
              G0 2\n0 1\n1 2\n";
    let sol = dir.0.join("a.b.sol");
    dir.write("a.b.nl", nl);
    for stub in [dir.path("a.b"), dir.path("a.b.nl")] {
        let (code, text) = run(&[&stub, "-AMPL", "log=0"]);
        assert_eq!(code, 0, "{text}");
        let (head, values, last) = parts(&sol);
        assert_eq!(head, ["3", "0", "1", "0", "1", "0", "2", "2"]);
        assert!((values[0] - 1.0).abs() < 1e-6 && values[1].abs() < 1e-6);
        assert_eq!(last, "objno 0 0");
        std::fs::remove_file(&sol).unwrap();
    }

    // A tolerance in the header, which comes back behind the counts.
    dir.write("a.b.nl", &nl.replacen("g3 0 1 0", "g3 0 3 0 1e-9", 1));
    assert_eq!(run(&[&dir.path("a.b"), "-AMPL"]).0, 0);
    let (head, values, _) = parts(&sol);
    assert_eq!(head, ["5", "0", "3", "0", "1", "0", "2", "2", "1e-9"]);
    assert_eq!(values.len(), 2);

    // No point: no values, and a result in AMPL's range for it.
    dir.write("a.b.nl", &nl.replacen("\n0 1 10\n", "\n0 30 40\n", 1));
    assert_eq!(run(&[&dir.path("a.b"), "-AMPL"]).0, 0);
    let (head, values, last) = parts(&sol);
    assert_eq!(
        (&head[4..], values.len()),
        (&["1", "0", "2", "0"].map(String::from)[..], 0)
    );
    assert_eq!(last, "objno 0 200");
}

/// An optimum that could not be checked to the last digit says so on the screen and in the
/// message of `stub.sol`, whose other parts stay where they are.
#[test]
fn an_unchecked_optimum_is_said() {
    let dir = Folder::new("unchecked");
    // As many times `c x1 - 0.1 x0` over `x0 <= 3 x1`, which ties but for the last digit.
    let model = |n: usize| {
        let each = |f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<String>();
        let (rows, cols) = (n, 2 * n);
        let mut nl = format!(
            "g3 0 1 0\n {cols} {rows} 1 0 0\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n {cols} \
             {cols}\n 0 0\n 0 0 0 0 0\n"
        );
        nl += &each(&|i| format!("C{i}\nn0\n"));
        nl += &format!(
            "O0 0\nn0\nr\n{}b\n{}",
            "1 0\n".repeat(rows),
            "2 0\n".repeat(cols)
        );
        nl += &format!("k{}\n", cols - 1);
        nl += &(1..cols).map(|j| format!("{j}\n")).collect::<String>();
        nl += &each(&|i| format!("J{i} 2\n{} 1\n{} -3\n", 2 * i, 2 * i + 1));
        nl += &format!("G0 {cols}\n");
        nl + &each(&|i| format!("{} -0.1\n{} 0.30000000000000004\n", 2 * i, 2 * i + 1))
    };
    for (n, warns) in [(2300, true), (30, false)] {
        dir.write("m.nl", &model(n));
        let (code, text) = run(&[&dir.path("m"), "-AMPL", "log=0"]);
        assert_eq!(code, 0, "{text}");
        assert_eq!(field(&text, "status").as_deref(), Some("optimal"), "{text}");
        assert_eq!(text.contains("warning:"), warns, "{text}");
        let sol = dir.0.join("m.sol");
        let (head, values, last) = parts(&sol);
        assert_eq!((head.len(), values.len()), (8, 2 * n));
        assert_eq!(last, "objno 0 0");
        let all = std::fs::read_to_string(&sol).unwrap();
        assert_eq!(all.contains("\nwarning: optimal up to rounding"), warns);
    }
}

/// `discopt_options` counts with `-AMPL` only, and less than the command line.
#[test]
fn ampl_options_come_from_the_environment() {
    let dir = Folder::new("environment");
    let stub = dir.path("m");
    std::fs::copy(data("minlplib_nl/nvs13.nl"), dir.path("m.nl")).unwrap();
    let model = dir.path("m.nl");
    for (args, options, status, result) in [
        (
            vec![&*stub, "-AMPL"],
            "max_nodes=1 log=0",
            "node_limit",
            "objno 0 4",
        ),
        (
            vec![&*stub, "-AMPL", "max_nodes=inf"],
            "max_nodes=1",
            "optimal",
            "objno 0 0",
        ),
        (vec![&*model], "max_nodes=1", "optimal", ""),
    ] {
        let _ = std::fs::remove_file(dir.path("m.sol"));
        let out = command(&args).env("discopt_options", options).output();
        let (code, text) = read(out.unwrap());
        assert_eq!(code, 0, "{text}");
        assert_eq!(field(&text, "status").as_deref(), Some(status), "{text}");
        let sol = dir.0.join("m.sol");
        assert_eq!(sol.exists(), args.contains(&"-AMPL"));
        if sol.exists() {
            assert!(parts(&sol).2.starts_with(result));
        }
    }
    let out = command(&[&stub, "-AMPL"])
        .env("discopt_options", "nope=1")
        .output();
    assert_eq!(read(out.unwrap()).0, 2);
}

/// `x = 1000 (u - z) + w` with `x, w` in `[0, 1000]` and a cost on both. Without `x` the cost of
/// `u - z` begins at -1000, `objective <= best` says nothing of the box, and the root ends at
/// -7.32 (#3006, MINLPLib oil2). The tightening of the root can hide that, so it is off.
#[test]
fn the_smaller_model_keeps_the_end_of_the_objective_3006() {
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/objective_end.nl");
    let bound = |shrink: &str| {
        let out = command(&[model, "max_nodes=1", "deterministic=1", shrink])
            .env("DISCOPT_SPATIAL_ROOT_TIGHTEN", "0")
            .output();
        let (code, text) = read(out.unwrap());
        assert_eq!(code, 0, "{text}");
        assert_eq!(text.contains("smaller model"), shrink == "shrink=1");
        number(&text, "bound")
    };
    let best = -5.659606628905;
    for shrink in ["shrink=1", "shrink=0"] {
        let bound = bound(shrink);
        assert!(
            (best - 1e-4..=best + 1e-9).contains(&bound),
            "{shrink}: {bound}"
        );
    }
}

/// Ctrl-C ends the search with a status, not the process.
#[cfg(unix)]
#[test]
fn an_interrupt_ends_the_search() {
    // Minutes from a proof.
    let model = data("minlplib_nl/heatexch_gen3.nl");
    let mut solver = command(&[&model, "time_limit=120"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut screen = BufReader::new(solver.stdout.take().unwrap());
    let mut text = String::new();
    while !text.contains("solving a model") {
        assert!(screen.read_line(&mut text).unwrap() > 0, "{text}");
    }
    let id = solver.id().to_string();
    assert!(Command::new("kill")
        .args(["-INT", &id])
        .status()
        .unwrap()
        .success());
    screen.read_to_string(&mut text).unwrap();
    assert_eq!(solver.wait().unwrap().code(), Some(0), "{text}");
    assert_eq!(
        field(&text, "status").as_deref(),
        Some("interrupted"),
        "{text}"
    );
}

/// Run with `input` on standard input. Both streams apart.
fn fed(args: &[&str], input: &str) -> (i32, String, String) {
    let mut solver = command(args);
    let solver = solver
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut solver = solver.spawn().unwrap();
    let mut to = solver.stdin.take().unwrap();
    to.write_all(input.as_bytes()).unwrap();
    drop(to);
    let out = solver.wait_with_output().unwrap();
    let text = |b| String::from_utf8(b).unwrap();
    (
        out.status.code().unwrap(),
        text(out.stdout),
        text(out.stderr),
    )
}

const DEEP: &str = "minlplib_nl/nvs05.nl";

/// The debugger gives the answer of a plain solve, and its script can be read back.
#[test]
fn a_script_runs_in_the_debugger() {
    let dir = Folder::new("script");
    let script = dir.write("s.txt", "# a comment\n\nstep 2\nprint node\nviz tree\n");
    let model = data(DEEP);
    let of = |args: &[&str]| {
        let (code, text) = run(&[&[model.as_str(), "max_nodes=9", "log=0"], args].concat());
        assert_eq!(code, 0, "{text}");
        text
    };
    let plain = of(&[]);
    let text = of(&["--debug-script", &script]);
    for part in [
        "discopt-dbg> step 2\n",
        "discopt-dbg> viz tree\n",
        "@iter_start",
        "open",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
    for key in ["status", "objective", "bound", "nodes"] {
        assert_eq!(field(&plain, key), field(&text, key), "{key}");
    }
    assert!(!text.contains('\x1b'), "no colors where nobody sees them");
    let color = of(&["--debug-script", &script, "--color", "always"]);
    assert!(color.contains("\x1b["), "{color}");
}

/// What a program sees: JSON alone on standard output, and the end of the solve.
#[test]
fn a_program_debugs_over_json() {
    let says = "{\"cmd\": \"info\", \"id\": 7}\n\"step\"\ninject\nquit\n";
    let (code, out, err) = fed(&[&data(DEEP), "--debug-json"], says);
    assert_eq!((code, err.as_str()), (0, ""));
    let events: Vec<&str> = out.lines().collect();
    assert!(events.len() >= 8, "{out}");
    assert!(
        events
            .iter()
            .all(|l| l.starts_with('{') && l.ends_with('}')),
        "{out}"
    );
    assert!(
        events[0].contains("\"protocol\":\"discopt-dbg/1\""),
        "{}",
        events[0]
    );
    assert!(events[2].contains("\"request_id\":7"), "{}", events[2]);
    assert!(out.contains("this session only looks"), "{out}");
    let last = events.last().unwrap();
    assert!(last.contains("\"status\":\"interrupted\""), "{last}");

    // One who may steer is told what may come of it, wherever they look.
    let (_, out, err) = fed(
        &[&data(DEEP), "--debug-json", "--allow-steer", "max_nodes=3"],
        "",
    );
    assert!(err.contains("without a proof of optimality"), "{err}");
    assert!(
        out.lines()
            .next()
            .unwrap()
            .contains("without a proof of optimality"),
        "{out}"
    );
    let help = run(&["--help"]).1;
    assert!(help
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .contains("It can take longer, end at a limit without a proof of optimality"));
}

#[test]
fn a_solve_is_written_down_and_looked_at_later() {
    let dir = Folder::new("trace");
    let (trace, page) = (dir.path("t.jsonl"), dir.path("p.html"));
    let model = data(DEEP);
    let limits = [model.as_str(), "max_nodes=30", "-q"];
    let plain = run(&limits).1;
    let (code, text) = run(&[&limits[..], &["--trace", &trace, "--view", &page]].concat());
    assert_eq!(code, 0, "{text}");
    assert_eq!(field(&plain, "bound"), field(&text, "bound"));
    let lines = std::fs::read_to_string(&trace).unwrap();
    assert_eq!(lines.matches("\"event\":\"node\"").count(), 30);
    assert!(std::fs::read_to_string(&page)
        .unwrap()
        .starts_with("<!doctype html>"));

    let (code, text, _) = fed(&["--replay", &trace], "print searches\nviz branching\n");
    assert!(
        code == 0 && text.contains("30 nodes") && text.contains("splits on"),
        "{text}"
    );
    std::fs::remove_file(&page).unwrap();
    assert_eq!(
        run(&["--replay", &trace, "--view", &page]),
        (0, String::new())
    );
    assert!(std::fs::metadata(&page).unwrap().len() > 10_000);
    // The end of the file is missing, as after a crash.
    let half = dir.write("half.jsonl", &lines[..lines.len() / 2]);
    let (code, text, _) = fed(&["--replay", &half], "print searches\n");
    assert!(
        code == 0 && text.contains("the trace ends in the middle"),
        "{text}"
    );
}

#[test]
fn debugger_options_that_do_not_go_together_are_refused() {
    let model = data(DEEP);
    for (args, why) in [
        (vec![model.as_str(), "--allow-steer"], "is for the debugger"),
        (
            vec![&model, "--debug-on-error", "--debug-on-interrupt"],
            "give one",
        ),
        (vec![&model, "--replay", "t"], "takes a trace and no model"),
        (vec!["--replay", "t", "--trace", "u"], "takes no --trace"),
        (vec![&model, "--color", "red"], "--color is not red"),
        (vec!["--replay", &model], "not a trace"),
    ] {
        let (code, text) = run(&args);
        assert!(code != 0 && text.contains(why), "{args:?}: {code} {text}");
    }
}

/// Ctrl-C pauses a solve that is to pause for it, and the next one too.
#[test]
#[cfg(unix)]
fn ctrl_c_pauses_the_debugger() {
    let mut solver = command(&[
        &data(DEEP),
        "--debug-on-interrupt",
        "--debug-json",
        "rel_gap=0",
    ]);
    let solver = solver
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut solver = solver.spawn().unwrap();
    let mut to = solver.stdin.take().unwrap();
    let mut from = BufReader::new(solver.stdout.take().unwrap());
    let mut hello = String::new();
    from.read_line(&mut hello).unwrap();
    assert!(hello.contains("\"event\":\"hello\""), "{hello}");
    let mut paused = 0;
    for _ in 0..2 {
        let kill = Command::new("kill")
            .args(["-INT", &solver.id().to_string()])
            .status();
        assert!(kill.unwrap().success());
        let mut line = String::new();
        while from.read_line(&mut line).unwrap() > 0 {
            if line.contains("\"event\":\"pause\"") {
                assert!(line.contains("\"reason\":\"interrupt\""), "{line}");
                paused += 1;
                break;
            }
            if line.contains("\"event\":\"terminated\"") {
                break;
            }
            line.clear();
        }
        writeln!(to, "continue").unwrap();
    }
    let _ = writeln!(to, "quit");
    drop(to);
    let mut rest = String::new();
    from.read_to_string(&mut rest).unwrap();
    assert!(solver.wait().unwrap().success());
    assert_eq!(paused, 2, "{rest}");
}
