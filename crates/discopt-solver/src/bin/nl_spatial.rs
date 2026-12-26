//! `.nl` -> global certificate for a nonconvex MINLP, with **no Python in the
//! process** (#2610).
//!
//! Covers models made of products, quotients, powers and the functions of
//! `discopt_core::expr::MathFunc`, complementarity relations and SOS suffixes, and
//! refuses anything else by name (exit code 3). See `discopt_core::bnb::spatial_solve`
//! for what each status promises.
//!
//! ```text
//! cargo run --release -p discopt-solver --bin nl_spatial -- model.nl
//!     [--time-limit S] [--gap G] [--max-nodes N] [--print-x] [--with NAME] [--without NAME]
//! ```
//!
//! `--with` and `--without` turn a method on or off, by its name in
//! [`Extra::NAMES`](discopt_core::bnb::spatial_solve::Extra::NAMES).

use discopt_core::bnb::spatial_solve::Extra;
use discopt_core::clock::Instant;
use discopt_core::nl_parser::parse_nl_file_full;
use discopt_solver::{solve_nl, SolveOptions};
use std::process::ExitCode;
use std::time::Duration;

const USAGE: &str =
    "usage: nl_spatial <model.nl> [--time-limit S] [--gap G] [--max-nodes N] [--print-x] \
     [--with NAME] [--without NAME]";

struct Args {
    path: String,
    opts: SolveOptions,
    print_x: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut path = None;
    let mut opts = SolveOptions::default();
    let mut print_x = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        if arg == "--with" || arg == "--without" {
            let name = it.next().unwrap_or_default();
            *(opts.extra.switch(&name))
                .ok_or_else(|| format!("{arg} takes one of {}", Extra::NAMES.join(", ")))? =
                arg == "--with";
            continue;
        }
        let mut number = || -> Result<f64, String> {
            let v = it.next().ok_or(format!("{arg} needs a value"))?;
            match v.parse::<f64>() {
                Ok(x) if x >= 0.0 && x.is_finite() => Ok(x),
                _ => Err(format!("{arg}: {v:?} is not a non-negative number")),
            }
        };
        match arg.as_str() {
            "--time-limit" => {
                let limit = Duration::try_from_secs_f64(number()?);
                opts.time_limit = Some(limit.map_err(|e| format!("--time-limit: {e}"))?);
            }
            "--gap" => opts.rel_gap = number()?,
            "--max-nodes" => opts.max_nodes = number()? as usize,
            "--print-x" => print_x = true,
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}\n{USAGE}")),
            _ if path.is_none() => path = Some(arg),
            _ => return Err(format!("more than one model given\n{USAGE}")),
        }
    }
    let path = path.ok_or(USAGE)?;
    Ok(Args {
        path,
        opts,
        print_x,
    })
}

fn main() -> ExitCode {
    let start = Instant::now();
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let nl = match parse_nl_file_full(&args.path) {
        Ok(nl) => nl,
        Err(e) => {
            eprintln!("cannot read {}: {e:?}", args.path);
            return ExitCode::from(1);
        }
    };
    let refused = |why: String| {
        println!("status refused\nreason {why}");
        ExitCode::from(3)
    };
    let mut opts = args.opts;
    opts.time_limit = opts.time_limit.map(|t| t.saturating_sub(start.elapsed()));
    let s = match solve_nl(&nl, &opts) {
        Ok(s) => s,
        Err(why) => return refused(why),
    };
    println!("status {}", s.status.name());
    println!("method {}", s.method.name());
    if let Some(v) = s.objective {
        println!("objective {v:?}");
    }
    if let Some(b) = s.bound {
        println!("bound {b:?}");
    }
    println!("nodes {}", s.nodes);
    println!("rejected_points {}", s.rejected_points);
    println!("local_calls {}", s.local_calls);
    println!("local_improvements {}", s.local_improvements);
    println!("time_s {:.3}", start.elapsed().as_secs_f64());
    if args.print_x {
        for v in s.x.iter().flatten() {
            println!("x {v:?}");
        }
    }
    ExitCode::SUCCESS
}
