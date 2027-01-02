//! The `discopt-solver` command: solve a model file from the command line, with no Python in
//! the process. [`HELP`] is the manual.
//!
//! The options are those of the `scip` command where there is one for it. With `-AMPL` it
//! is a solver for what runs `solver stub -AMPL name=value ...` and then reads `stub.sol`,
//! AMPL's protocol, as Pyomo does.

mod table;

use crate::debug::paint::{Choice, Depth, Line, Tone};
use crate::debug::{replay, Debug, Lines, STEERING};
use crate::{Model, ModelError, ModelFile, Outcome, SolveStatus};
use std::fs::File;
use std::io::{BufRead, BufReader, IsTerminal, Write};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};

const VERSION: &str = concat!("discopt-solver ", env!("CARGO_PKG_VERSION"));

/// The manual, for `--help`.
pub const HELP: &str = "\
Solve an LP, MILP, NLP or MINLP to a proven global optimum.

usage: discopt-solver [options] MODEL [NAME=VALUE ...]
       discopt-solver STUB -AMPL [NAME=VALUE ...]
       discopt-solver --replay TRACE [debugger options]

MODEL is a .nl (text or binary), .mps or .lp file.

  -f FILE        the model, as MODEL
  -s FILE        read settings from FILE: one NAME = VALUE per line, # starts a comment
  -q             no progress on the screen, only the result; as log=0
  -l FILE        copy the output to FILE, the progress even with -q
  -w FILE        write the solution to FILE, all variables
  -r SEED        as random_seed=SEED
  -AMPL          solve STUB.nl and write STUB.sol; settings also come from the
                 environment variable discopt_options
  --color WHEN   auto (the default: in a terminal), always or never
  -v, --version  print the version
  -h, --help     print this

Debugger. It pauses the solve at a node, shows and draws what the search has, and says what
holds it back; 'help' in it lists its commands. It only looks, so the search is the one of a
plain solve.

  --debug               pause at the first node and read commands from the terminal
  --debug-script FILE   run the commands of FILE first, one per line
  --debug-on-error      pause only at an end that is no proven optimum
  --debug-on-interrupt  pause only when Ctrl-C is pressed
  --debug-json          for a program: commands and answers as JSON, one object per line
  --allow-steer         let the commands inject and hint change the search
  --trace FILE          write the solve to FILE as it goes, one JSON object per node
  --view FILE           write a page to FILE that shows the solve, for a browser
  --replay TRACE        look at the solve that a trace is of: the debugger, or --view alone

With --allow-steer: {STEERING}

Settings, with their defaults. The command line goes before a file of settings, and that
before discopt_options.

  time_limit=inf      seconds for the solve; reading the model is not counted
  rel_gap=1e-4        relative gap at which a solution is optimal
  abs_gap=1e-6        absolute gap that is enough by itself
  max_nodes=inf       nodes of the search
  threads=0           threads for linear and convex models; 0 is one per CPU, at most 4;
                      with 1 the factorizations of any model have one too
  deterministic=0     1 for the same path on any machine: shares of time become counts
  random_seed=0       another whole number shuffles variables and constraints
  log=1               0 for no progress on the screen
  relaxation=off      shor, linear or cycles: a relaxation to try before the search
  pattern_bounds=0    1 tightens a nonlinear model by the shape of whole rows first
  curvature=0         1 proves more models convex, by their Hessians
  split_terms=1       0 leaves a function of a sum in one piece in the convex method
  root_cuts=0         1 cuts the relaxation of a nonconvex model before its tree
  log_space=0         1 searches sums of products of powers in the logarithms first
  shrink=1            0 keeps the fixed and implied variables and constraints in the search
  open_sides=1        0 looks for no bounds of a variable that has none on one side
  lp_dive=1           0 leaves out the dive for a first solution through linear programs
  relaxation_milp=1   0 leaves out the MILP that a nonconvex search solves beside its tree
  faces=1             0 searches the whole box also where the model has no scale of its own
  semidefinite=1      0 leaves out the semidefinite relaxations for power flow and the like
  one_sided=1         0 leaves out the bound from the convex sides of equations
  timestep=1          0 divides out no variable that only scales others, as a time step does
  stages=1            0 bounds no chain of stages with linear states by dynamic programming
  ratios=1            0 gets no ends of variables from the ratios of neighbours in products
  pairs=1             0 tries no proof by one local solve where no product joins a third variable
  running_sums=1      0 makes no table over the sum that weighs the states, as in a hanging chain
  second_order=1      0 tries no proof by one local solve and a matrix of second derivatives
  sphere=1            0 bounds no points on a sphere by polynomials that are positive on it
  tanks=1             0 bounds no network of stirred tanks by the best row of as many
  whole_rows=1        0 bounds no model in few variables with many terms row by row as a whole
  places=1            0 puts no facilities with rectangular distances on a grid
  layers=1            0 splits no inputs of a spline network, or the like, instead of its 0/1 variables
  orders=1            0 bounds no layout in one row by a small matrix for each thing
  strips=1            0 bounds no spins that meet only near ones by strips of their graph
  assignments=1       0 bounds no quadratic assignment by a small assignment problem for each choice
  lists=1             0 lists no points of nonlinear parts in whole numbers, such as cutting patterns
  facilities=1        0 searches no facilities to open without the shares of their customers
  dense_squares=1     0 writes no dense convex square part as a sum of squares
  near_points=1       0 starts no local search from a point that is nearly feasible
  plunge=0            1 goes on with a child of the last node while the gap is wide
  nlp.NAME            the option NAME of the NLP solver POUNCE, such as nlp.max_iter=500

Ctrl-C ends the search with the best solution and bound so far, or pauses it in the
debugger; a second one ends the process.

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

/// Who reads what the debugger says.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reader {
    Person,
    Program,
    /// Nobody: the commands of a script run, and the solve goes on.
    Script,
}

#[derive(Default)]
struct Args {
    model: Option<String>,
    reader: Option<Reader>,
    script: Option<String>,
    on_error: bool,
    on_interrupt: bool,
    steer: bool,
    trace: Option<String>,
    page: Option<String>,
    replay: Option<String>,
    color: Choice,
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
                print!("{}", HELP.replace("{STEERING}", &wrapped(STEERING, 21)));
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
            "--debug" => out.reader = out.reader.or(Some(Reader::Person)),
            "--debug-json" => out.reader = Some(Reader::Program),
            "--debug-script" => out.script = Some(value()?),
            "--debug-on-error" => out.on_error = true,
            "--debug-on-interrupt" => out.on_interrupt = true,
            "--allow-steer" => out.steer = true,
            "--trace" => out.trace = Some(value()?),
            "--view" => out.page = Some(value()?),
            "--replay" => out.replay = Some(value()?),
            "--color" => {
                out.color = match value()?.as_str() {
                    "auto" => Choice::Auto,
                    "always" => Choice::Always,
                    "never" => Choice::Never,
                    other => return Err(usage(format!("--color is not {other}"))),
                }
            }
            flag if flag.starts_with('-') => return Err(usage(format!("no option {flag}"))),
            // The first word is the model, whatever is in its name.
            _ if out.model.is_none() && out.replay.is_none() => model = Some(arg),
            word => match setting(word) {
                Some(s) => out.settings.push(s),
                None => return Err(usage(format!("{word:?} is not NAME=VALUE"))),
            },
        }
        if model.is_some() && std::mem::replace(&mut out.model, model).is_some() {
            return Err(usage("more than one model"));
        }
    }
    if out.on_error && out.on_interrupt {
        return Err(usage(
            "--debug-on-error and --debug-on-interrupt are two times to pause: give one",
        ));
    }
    if out.reader.is_none() && (out.on_error || out.on_interrupt) {
        out.reader = Some(Reader::Person);
    }
    if out.reader.is_none() && out.script.is_some() {
        out.reader = Some(Reader::Script);
    }
    if out.steer && out.reader.is_none() {
        return Err(usage(
            "--allow-steer is for the debugger: --debug or --debug-json",
        ));
    }
    match (&out.model, &out.replay) {
        (Some(_), None) => Ok(Some(out)),
        (None, None) => Err(usage("no model")),
        (Some(_), Some(_)) => Err(usage("--replay takes a trace and no model")),
        (None, Some(_)) if out.trace.is_some() || out.steer || out.ampl => Err(usage(
            "--replay looks at a solve that is over; it takes no --trace, --allow-steer and -AMPL",
        )),
        (None, Some(_)) => {
            // Nothing to write a page of means that someone wants to look.
            if out.reader.is_none() && out.page.is_none() {
                out.reader = Some(Reader::Person);
            }
            Ok(Some(out))
        }
    }
}

/// `text` in lines of the manual's width, the first of which begins at `at`.
fn wrapped(text: &str, at: usize) -> String {
    let (mut out, mut column) = (String::new(), at);
    for word in text.split_whitespace() {
        if column + word.len() > 90 {
            out.pop();
            out += "\n";
            column = 0;
        }
        out += word;
        out += " ";
        column += word.len() + 1;
    }
    out.trim_end().into()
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
    let (logs, own): (Vec<_>, Vec<_>) = settings.iter().cloned().partition(|s| s.0 == "log");
    set_all(model, &own)?;
    let mut log = true;
    for (name, value) in logs {
        log = match value.as_str() {
            "0" => false,
            "1" => true,
            _ => {
                let why = "it is 0 or 1".into();
                return Err(ModelError::BadOption { name, value, why });
            }
        };
    }
    Ok(log)
}

/// [`Model::set_option`] for each `NAME`, `VALUE` of a command line.
pub(crate) fn set_all(model: &mut Model, settings: &[Setting]) -> Result<(), ModelError> {
    for (name, value) in settings {
        match value.parse::<f64>() {
            Ok(number) => model.set_option(name, number)?,
            Err(_) => model.set_option(name, value.as_str())?,
        }
    }
    Ok(())
}

/// Where the output goes: the screen in its colors, and the file of `-l`.
#[derive(Clone)]
struct Output {
    depth: Depth,
    /// Whether the screen gets anything; not where a program reads it.
    screen: bool,
    file: Option<Arc<Mutex<File>>>,
}

impl Output {
    fn line(&self, screen: bool, line: &Line) {
        let text = line.painted(self.depth);
        if screen && self.screen && writeln!(std::io::stdout(), "{text}").is_err() {
            // Nobody reads on, as with `| head`.
            std::process::exit(1);
        }
        if let Some(file) = &self.file {
            let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = writeln!(file, "{}", line.plain()) {
                eprintln!("discopt-solver: the file of -l: {e}");
                std::process::exit(1);
            }
        }
    }
}

static INTERRUPT: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// A flag that Ctrl-C raises. One more while it is up ends the process.
fn on_interrupt() -> Arc<AtomicBool> {
    let flag = INTERRUPT.get_or_init(Arc::default).clone();
    #[cfg(any(unix, windows))]
    {
        extern "C" fn raise(_: libc::c_int) {
            let again = INTERRUPT
                .get()
                .is_some_and(|f| f.swap(true, std::sync::atomic::Ordering::Relaxed));
            let own = raise as extern "C" fn(libc::c_int) as libc::sighandler_t;
            // SAFETY: `signal` and `raise` may be called in a handler.
            unsafe {
                // Windows takes a handler away when it calls it.
                libc::signal(libc::SIGINT, if again { libc::SIG_DFL } else { own });
                if again {
                    libc::raise(libc::SIGINT);
                }
            }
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
    ];
    lines.extend(s.warning.map(|why| format!("warning: {why}")));
    lines.extend([String::new(), "Options".into()]);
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
    let depth = Depth::of(args.color, std::io::stdout().is_terminal());
    if let Some(trace) = &args.replay {
        let how = debugger(&args, depth, None)?;
        return replay(trace, how).map_err(|why| Failure(1, why));
    }
    let settings = all_settings(&args)?;
    // A mistake in a setting should not wait for a large model.
    apply(&mut Model::new(), &settings).map_err(usage)?;

    let given = args.model.clone().expect("checked with the command line");
    let stub = given.strip_suffix(".nl").unwrap_or(&given);
    let path = match args.ampl {
        true => format!("{stub}.nl"),
        false => given.clone(),
    };
    let create = |path: &Option<String>| {
        let file = path.as_ref().map(|p| File::create(p).map_err(|e| io(p, e)));
        file.transpose()
    };
    let output = Output {
        depth,
        screen: args.reader != Some(Reader::Program),
        file: create(&args.log_file)?.map(|f| Arc::new(Mutex::new(f))),
    };
    let solution_file = create(&args.solution_file)?;
    create(&args.trace)?;
    create(&args.page)?;
    let interrupt = on_interrupt();
    let how = debugger(&args, depth, Some(interrupt.clone()))?;

    let mut file = ModelFile::read(&path).map_err(|e| match e.to_string() {
        why if why.starts_with(&path) => Failure(1, why),
        why => Failure(1, format!("{path}: {why}")),
    })?;
    let header = args.ampl.then(|| NlHeader::read(&path)).transpose()?;
    let log = apply(&mut file.model, &settings).map_err(usage)?;
    file.model.set_interrupt(Some(interrupt));
    let title = Line::new().put(Tone::Title, VERSION).dim(": ").text(&path);
    output.line(log, &title);
    if log || output.file.is_some() {
        let to = output.clone();
        let table = table::Table::new(move |line| to.line(log, line));
        file.model.set_log(Some(table.log()));
    }
    let solved = match args.reader.is_some() || args.trace.is_some() || args.page.is_some() {
        true => crate::debug::solve(&mut file.model, Some(&path), &settings, how),
        false => file.model.solve(),
    };
    let s = solved.map_err(|e| Failure(3, e.to_string()))?;

    let values: Option<Vec<(&str, f64)>> = s.objective.map(|_| {
        let value = |v| s.value(v).expect("a solution has every variable") + 0.0; // no -0
        (file.vars.iter().map(|(name, v)| (name.as_str(), value(*v)))).collect()
    });
    let say = |line: Line| output.line(true, &line);
    let label = |name: &str| Line::new().dim(format!("{name:<10} "));
    if log {
        say(Line::new());
    }
    let tone = match s.status {
        SolveStatus::Optimal | SolveStatus::Infeasible | SolveStatus::Unbounded => Tone::Best,
        _ => Tone::Warn,
    };
    say(label("status:").put(tone, s.status.name()));
    if let Some(why) = s.warning {
        say(label("warning:").put(Tone::Warn, why));
    }
    if let Some(v) = s.objective {
        say(label("objective:").text(v.to_string()));
    }
    if let Some(b) = s.bound {
        say(label("bound:").text(b.to_string()));
    }
    if let Some(gap) = s.gap() {
        say(label("gap:").put(Tone::Gap(gap), format!("{:.4}%", 100.0 * gap)));
    }
    say(label("nodes:").text(s.nodes.to_string()));
    say(label("time:").text(format!("{:.3} s", s.time.as_secs_f64())));
    if let [_, ..] = s.steered[..] {
        let text = format!(
            "steered by {}: this is not what a plain solve does",
            s.steered.join("; ")
        );
        say(label("steering:").put(Tone::Warn, text));
    }
    if let Some(values) = &values {
        say(label("solution:").dim("(variables not 0)"));
        let mut rest = values.iter().filter(|v| v.1 != 0.0);
        for (name, v) in rest.by_ref().take(SHOWN) {
            say(Line::from("  ").name(*name).text(format!(" = {v}")));
        }
        match rest.count() {
            0 => {}
            more => {
                say(Line::new().dim(format!("  and {more} more; -w FILE writes them all")));
            }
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

/// The debugger that the options ask for.
fn debugger(
    args: &Args,
    depth: Depth,
    interrupt: Option<Arc<AtomicBool>>,
) -> Result<Debug, Failure> {
    let mut how = match args.reader {
        None => Debug::quiet(),
        Some(Reader::Program) => Debug::over(Lines::new()),
        Some(reader) => Debug::in_color(depth, reader == Reader::Person),
    };
    if let Some(path) = &args.script {
        how = how.script(&std::fs::read_to_string(path).map_err(|e| io(path, e))?);
    }
    if args.on_error {
        how = how.on_error();
    }
    if args.on_interrupt {
        how = how.on_interrupt();
    }
    if args.steer {
        eprintln!("discopt-solver: --allow-steer: {STEERING}");
        how = how.steer();
    }
    if let Some(path) = &args.trace {
        how = how.trace(path);
    }
    if let Some(path) = &args.page {
        how = how.page(path);
    }
    if let Some(flag) = interrupt {
        how = how.interrupt(flag);
    }
    Ok(how)
}

/// Run the command with the arguments `args`, without its own name. The exit code.
pub fn main(args: impl Iterator<Item = String>) -> u8 {
    let done = match parse(args) {
        Ok(Some(args)) => run(args),
        Ok(None) => Ok(()),
        Err(why) => Err(why),
    };
    match done {
        Ok(()) => 0,
        Err(Failure(code, why)) => {
            eprintln!("discopt-solver: {why}");
            code
        }
    }
}
