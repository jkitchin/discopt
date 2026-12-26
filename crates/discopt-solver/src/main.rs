//! `discopt-solver`: solve a model file from the command line, with no Python in the
//! process. [`HELP`] is the manual.
//!
//! The options are those of the `scip` command where there is one for it. With `-AMPL` it
//! is a solver for what runs `solver stub -AMPL name=value ...` and then reads `stub.sol`,
//! AMPL's protocol, as Pyomo does.

use discopt_solver::{Log, Model, ModelError, ModelFile, Outcome, SolveStatus};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const VERSION: &str = concat!("discopt-solver ", env!("CARGO_PKG_VERSION"));

const HELP: &str = "\
Solve an LP, MILP, NLP or MINLP to a proven global optimum.

usage: discopt-solver [options] MODEL [NAME=VALUE ...]
       discopt-solver STUB -AMPL [NAME=VALUE ...]

MODEL is a .nl (text or binary), .mps or .lp file.

  -f FILE        the model, as MODEL
  -s FILE        read settings from FILE: one NAME = VALUE per line, # starts a comment
  -q             no progress on the screen, only the result; as log=0
  -l FILE        copy the output to FILE, the progress even with -q
  -w FILE        write the solution to FILE, all variables
  -r SEED        as random_seed=SEED
  -AMPL          solve STUB.nl and write STUB.sol; settings also come from the
                 environment variable discopt_options
  -v, --version  print the version
  -h, --help     print this

Settings, with their defaults. The command line goes before a file of settings, and that
before discopt_options.

  time_limit=inf      seconds for the solve; reading the model is not counted
  rel_gap=1e-4        relative gap at which a solution is optimal
  abs_gap=1e-6        absolute gap that is enough by itself
  max_nodes=inf       nodes of the search
  threads=0           threads for linear and convex models; 0 is one per CPU, at most 4
  random_seed=0       another whole number shuffles variables and constraints
  log=1               0 for no progress on the screen
  relaxation=off      shor, linear or cycles: a relaxation to try before the search
  pattern_bounds=0    1 tightens a nonlinear model by the shape of whole rows first
  curvature=0         1 proves more models convex, by their Hessians
  split_terms=1       0 leaves a function of a sum in one piece in the convex method
  root_cuts=0         1 cuts the relaxation of a nonconvex model before its tree
  log_space=0         1 searches sums of products of powers in the logarithms first
  nlp.NAME            the option NAME of the NLP solver POUNCE, such as nlp.max_iter=500

Ctrl-C ends the search with the best solution and bound so far, a second one the process.

The exit code is 0 when the solve ended, however it did: the status says how. It is 1 for
a file that cannot be read or written, 2 for a mistake on the command line or in a
setting, and 3 for a model that the solver does not cover.
";

/// Why there is no answer, and the exit code for it.
struct Failure(u8, String);

fn io(what: &str, e: std::io::Error) -> Failure {
    Failure(1, format!("{what}: {e}"))
}

fn usage(why: impl std::fmt::Display) -> Failure {
    Failure(2, format!("{why}\nsee discopt-solver --help"))
}

type Setting = (String, String);

#[derive(Default)]
struct Args {
    model: Option<String>,
    settings_files: Vec<String>,
    settings: Vec<Setting>,
    log_file: Option<String>,
    solution_file: Option<String>,
    ampl: bool,
}

/// `NAME=VALUE`, with a space around the `=` or not.
fn setting(text: &str) -> Option<Setting> {
    let (name, value) = text.split_once('=')?;
    let (name, value) = (name.trim(), value.trim());
    (!name.is_empty() && !value.is_empty()).then(|| (name.into(), value.into()))
}

/// The command line, or `None` where all it asks for is printed.
fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Args>, Failure> {
    let mut out = Args::default();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| usage(format!("{arg} needs a value")))
        };
        let mut model = None;
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(None);
            }
            "-v" | "--version" => {
                println!("{VERSION}");
                return Ok(None);
            }
            "-f" => model = Some(value()?),
            "-s" => out.settings_files.push(value()?),
            "-l" => out.log_file = Some(value()?),
            "-w" => out.solution_file = Some(value()?),
            "-r" => out.settings.push(("random_seed".into(), value()?)),
            "-q" => out.settings.push(("log".into(), "0".into())),
            "-AMPL" => out.ampl = true,
            flag if flag.starts_with('-') => return Err(usage(format!("no option {flag}"))),
            // The first word is the model, whatever is in its name.
            _ if out.model.is_none() => model = Some(arg),
            word => match setting(word) {
                Some(s) => out.settings.push(s),
                None => return Err(usage(format!("{word:?} is not NAME=VALUE"))),
            },
        }
        if model.is_some() && std::mem::replace(&mut out.model, model).is_some() {
            return Err(usage("more than one model"));
        }
    }
    match out.model {
        Some(_) => Ok(Some(out)),
        None => Err(usage("no model")),
    }
}

/// All settings, the one that counts last.
fn all_settings(args: &Args) -> Result<Vec<Setting>, Failure> {
    let mut all = Vec::new();
    let mut take = |text: &str, place: &str| match setting(text) {
        Some(s) => {
            all.push(s);
            Ok(())
        }
        None => Err(usage(format!("{place}: {text:?} is not NAME=VALUE"))),
    };
    if args.ampl {
        let given = std::env::var("discopt_options").unwrap_or_default();
        for word in given.split_whitespace() {
            take(word, "discopt_options")?;
        }
    }
    for path in &args.settings_files {
        let text = std::fs::read_to_string(path).map_err(|e| io(path, e))?;
        for (k, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if !line.is_empty() {
                take(line, &format!("{path}, line {}", k + 1))?;
            }
        }
    }
    all.extend(args.settings.iter().cloned());
    Ok(all)
}

/// Give `model` its settings; whether the progress goes to the screen.
fn apply(model: &mut Model, settings: &[Setting]) -> Result<bool, ModelError> {
    // There is one solve: what another could use is not kept.
    model.set_option("keep_search", 0)?;
    let mut log = true;
    for (name, value) in settings {
        match (name.as_str(), value.as_str()) {
            ("log", "0") => log = false,
            ("log", "1") => log = true,
            ("log", _) => {
                return Err(ModelError::BadOption {
                    name: name.clone(),
                    value: value.clone(),
                    why: "it is 0 or 1".into(),
                })
            }
            _ => match value.parse::<f64>() {
                Ok(number) => model.set_option(name, number)?,
                Err(_) => model.set_option(name, value.as_str())?,
            },
        }
    }
    Ok(log)
}

/// Where the output goes: the screen, and the file of `-l`.
#[derive(Clone)]
struct Output(Option<Arc<Mutex<File>>>);

impl Output {
    fn line(&self, screen: bool, text: &str) {
        if screen && writeln!(std::io::stdout(), "{text}").is_err() {
            // Nobody reads on, as with `| head`.
            std::process::exit(1);
        }
        if let Some(file) = &self.0 {
            let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = writeln!(file, "{text}") {
                eprintln!("discopt-solver: the file of -l: {e}");
                std::process::exit(1);
            }
        }
    }
}

static INTERRUPT: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// A flag that Ctrl-C raises, once: the next one ends the process.
fn on_interrupt() -> Arc<AtomicBool> {
    let flag = INTERRUPT.get_or_init(Arc::default).clone();
    #[cfg(any(unix, windows))]
    {
        extern "C" fn raise(_: libc::c_int) {
            if let Some(flag) = INTERRUPT.get() {
                flag.store(true, Ordering::Relaxed);
            }
            // SAFETY: `signal` may be called in a handler.
            unsafe { libc::signal(libc::SIGINT, libc::SIG_DFL) };
        }
        let raise = raise as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler does nothing but an atomic store and `signal`.
        unsafe {
            // Ignored by who started this, as a shell does for a job in the background.
            if libc::signal(libc::SIGINT, raise) == libc::SIG_IGN {
                libc::signal(libc::SIGINT, libc::SIG_IGN);
            }
        }
    }
    flag
}

/// The part of a `.nl` header that its `.sol` repeats.
struct NlHeader {
    /// The numbers after the first letter: how many options there are, and the options.
    options: Vec<String>,
    /// The number after them, where there is one.
    tolerance: Option<String>,
    /// Constraints of the file. The model has another number: a range is two rows there.
    constraints: usize,
}

impl NlHeader {
    /// The header is text in the binary format too.
    fn read(path: &str) -> Result<NlHeader, Failure> {
        let mut lines = BufReader::new(File::open(path).map_err(|e| io(path, e))?).split(b'\n');
        let mut line = || -> Result<String, Failure> {
            let line = lines.next().transpose().map_err(|e| io(path, e))?;
            Ok(String::from_utf8_lossy(&line.unwrap_or_default()).into_owned())
        };
        let (first, second) = (line()?, line()?);
        let bad = || Failure(1, format!("{path}: not the header of a .nl file"));
        let mut words = first.trim().get(1..).ok_or_else(bad)?.split_whitespace();
        let count = words.next().unwrap_or("0");
        let n: usize = count.parse().map_err(|_| bad())?;
        let mut options: Vec<String> = words.by_ref().take(n).map(str::to_owned).collect();
        if options.len() < n {
            return Err(bad());
        }
        // The second option says so. The `.sol` then counts two options more and has the
        // tolerance behind its other counts, as the AMPL library writes it.
        let tolerance = match options.get(1).is_some_and(|o| o == "3") {
            true => Some(words.next().ok_or_else(bad)?.to_owned()),
            false => None,
        };
        let count = if tolerance.is_some() { n + 2 } else { n };
        options.insert(0, count.to_string());
        let constraints = second.split_whitespace().nth(1).ok_or_else(bad)?;
        Ok(NlHeader {
            options,
            tolerance,
            constraints: constraints.parse().map_err(|_| bad())?,
        })
    }
}

/// AMPL's `solve_result_num`: the first number of the range that fits, as in the table of
/// <https://mp.ampl.com/details.html>. The message has the status itself.
fn solve_result(status: SolveStatus, point: bool) -> u16 {
    use SolveStatus::*;
    match (status, point) {
        (Optimal, _) => 0,
        (Infeasible, _) => 200,
        (Unbounded, true) => 300,
        (Unbounded, false) => 350,
        (InfeasibleOrUnbounded, _) => 450,
        (TimeLimit | NodeLimit | Interrupted | Unresolved | Feasible, true) => 400,
        (TimeLimit | NodeLimit | Interrupted, false) => 470,
        (Unresolved | Feasible, false) => 500,
    }
}

/// The text of `stub.sol`.
fn sol_text(header: &NlHeader, s: &Outcome, n: usize, values: Option<&[(&str, f64)]>) -> String {
    let show = |v: Option<f64>| v.map_or("none".into(), |v| v.to_string());
    let mut lines = vec![
        format!("{VERSION}: {}", s.status.name()),
        format!(
            "objective {}, bound {}, {} nodes, {:.3} s",
            show(s.objective),
            show(s.bound),
            s.nodes,
            s.time.as_secs_f64()
        ),
        String::new(),
        "Options".into(),
    ];
    lines.extend(header.options.iter().cloned());
    // Constraints and multipliers, of which there are none; variables and values.
    let known = values.map_or(0, <[_]>::len);
    lines.extend([header.constraints, 0, n, known].map(|k| k.to_string()));
    lines.extend(header.tolerance.clone());
    lines.extend(
        values
            .iter()
            .flat_map(|v| v.iter())
            .map(|v| v.1.to_string()),
    );
    lines.push(format!("objno 0 {}\n", solve_result(s.status, known > 0)));
    lines.join("\n")
}

/// Variables that the screen shows; `-w` writes them all.
const SHOWN: usize = 20;

fn run(args: Args) -> Result<(), Failure> {
    let settings = all_settings(&args)?;
    // A mistake in a setting should not wait for a large model.
    apply(&mut Model::new(), &settings).map_err(usage)?;

    let given = args.model.expect("checked with the command line");
    let stub = given.strip_suffix(".nl").unwrap_or(&given);
    let path = match args.ampl {
        true => format!("{stub}.nl"),
        false => given.clone(),
    };
    let create = |path: &Option<String>| {
        let file = path.as_ref().map(|p| File::create(p).map_err(|e| io(p, e)));
        file.transpose()
    };
    let output = Output(create(&args.log_file)?.map(|f| Arc::new(Mutex::new(f))));
    let solution_file = create(&args.solution_file)?;
    let interrupt = on_interrupt();

    let mut file = ModelFile::read(&path).map_err(|e| match e.to_string() {
        why if why.starts_with(&path) => Failure(1, why),
        why => Failure(1, format!("{path}: {why}")),
    })?;
    let header = args.ampl.then(|| NlHeader::read(&path)).transpose()?;
    let log = apply(&mut file.model, &settings).map_err(usage)?;
    file.model.set_interrupt(Some(interrupt));
    if log || output.0.is_some() {
        let (output, start) = (output.clone(), Instant::now());
        file.model.set_log(Some(Log::new(move |line| {
            let seconds = start.elapsed().as_secs_f64();
            output.line(log, &format!("{seconds:8.2}s  {line}"));
        })));
    }
    output.line(log, &format!("{VERSION}: {path}"));
    let s = file.model.solve().map_err(|e| Failure(3, e.to_string()))?;

    let values: Option<Vec<(&str, f64)>> = s.objective.map(|_| {
        let value = |v| s.value(v).expect("a solution has every variable") + 0.0; // no -0
        (file.vars.iter().map(|(name, v)| (name.as_str(), value(*v)))).collect()
    });
    let say = |text: &str| output.line(true, text);
    say(&format!("status:    {}", s.status.name()));
    if let Some(v) = s.objective {
        say(&format!("objective: {v}"));
    }
    if let Some(b) = s.bound {
        say(&format!("bound:     {b}"));
    }
    if let Some(gap) = s.gap() {
        say(&format!("gap:       {:.4}%", 100.0 * gap));
    }
    say(&format!("nodes:     {}", s.nodes));
    say(&format!("time:      {:.3} s", s.time.as_secs_f64()));
    if let Some(values) = &values {
        say("solution:  (variables not 0)");
        let mut rest = values.iter().filter(|v| v.1 != 0.0);
        for (name, v) in rest.by_ref().take(SHOWN) {
            say(&format!("  {name} = {v}"));
        }
        match rest.count() {
            0 => {}
            more => say(&format!("  and {more} more; -w FILE writes them all")),
        }
    }

    if let (Some(mut to), Some(path)) = (solution_file, &args.solution_file) {
        // The form that SCIP writes and reads.
        let mut text = format!("solution status: {}\n", s.status.name());
        if let Some(v) = s.objective {
            text += &format!("objective value: {v}\n");
        }
        for (name, v) in values.iter().flatten() {
            text += &format!("{name} {v}\n");
        }
        to.write_all(text.as_bytes()).map_err(|e| io(path, e))?;
    }
    if let Some(header) = header {
        let path = format!("{stub}.sol");
        let text = sol_text(&header, &s, file.vars.len(), values.as_deref());
        std::fs::write(&path, text).map_err(|e| io(&path, e))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let done = match parse(std::env::args().skip(1)) {
        Ok(Some(args)) => run(args),
        Ok(None) => Ok(()),
        Err(why) => Err(why),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure(code, why)) => {
            eprintln!("discopt-solver: {why}");
            ExitCode::from(code)
        }
    }
}
