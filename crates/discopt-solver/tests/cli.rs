//! The `discopt-solver` command, end to end.
#![cfg(not(target_family = "wasm"))] // it starts processes

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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

/// Ctrl-C ends the search with a status, not the process.
#[cfg(unix)]
#[test]
fn an_interrupt_ends_the_search() {
    use std::io::{BufRead, BufReader, Read};
    use std::process::Stdio;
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
