//! `nl_spatial`, the Python-free global solver for `.nl` files (#2610), end to end.
#![cfg(not(target_family = "wasm"))] // it starts processes; `platform.rs` runs there

use std::path::PathBuf;
use std::process::{Command, Output};

fn corpus(name: &str) -> PathBuf {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/tests/data/minlplib_nl"
    );
    PathBuf::from(dir).join(name)
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nl_spatial"))
        .args(args)
        .output()
        .unwrap()
}

fn field(out: &Output, key: &str) -> Option<String> {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(' ').map(str::to_owned))
}

#[test]
fn certifies_a_known_optimum() {
    let path = corpus("nvs13.nl");
    let out = run(&[path.to_str().unwrap(), "--print-x"]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert_eq!(field(&out, "status").as_deref(), Some("optimal"));
    let number = |k| field(&out, k).unwrap().parse::<f64>().unwrap();
    assert!((number("objective") + 585.2).abs() < 1e-6);
    assert!(number("bound") <= number("objective"));
    let text = String::from_utf8_lossy(&out.stdout);
    assert_eq!(text.lines().filter(|l| l.starts_with("x ")).count(), 5);
}

/// Longer than the clock lasts: no limit, and no panic.
#[test]
fn a_time_limit_past_the_end_of_the_clock_is_none() {
    let path = corpus("nvs13.nl");
    let out = run(&[path.to_str().unwrap(), "--time-limit", "1e19"]);
    assert_eq!(field(&out, "status").as_deref(), Some("optimal"), "{out:?}");
}

/// MINLPLib ex8_1_6 has two free variables under reciprocals: with their range over a
/// half-open box fewer nodes prove it than without (the opt-out). That one took over a
/// thousand while a free variable was split at 5e19.
#[test]
fn half_open_ranges_prove_a_free_box_and_opt_out() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/ex8_1_6.nl");
    let nodes = ["1", "0"].map(|on| {
        let out = Command::new(env!("CARGO_BIN_EXE_nl_spatial"))
            .args([path, "--max-nodes", "1000"])
            .env("DISCOPT_KERNEL_HALF_OPEN_RANGE", on)
            .output()
            .unwrap();
        assert_eq!(field(&out, "status").as_deref(), Some("optimal"), "{on}");
        let number = |k| field(&out, k).unwrap().parse::<f64>().unwrap();
        assert!(number("bound") <= -10.0860014, "{on}: {out:?}");
        assert!(
            (number("objective") + 10.0860015).abs() < 1e-5,
            "{on}: {out:?}"
        );
        number("nodes")
    });
    assert!(nodes[0] < nodes[1] && nodes[1] < 200.0, "{nodes:?}");
}

/// `minlplib.solu` optima of models with roots, functions and quotients.
#[test]
fn certifies_models_with_functions() {
    for (name, optimum) in [
        ("ex1224", -0.94347050),
        ("ex1226", -17.0),
        ("nvs08", 23.44972735),
        ("st_e36", -246.0),
        ("tspn05", 191.25520760),
    ] {
        let path = corpus(&format!("{name}.nl"));
        let out = run(&[path.to_str().unwrap(), "--time-limit", "60"]);
        assert_eq!(field(&out, "status").as_deref(), Some("optimal"), "{name}");
        let number = |k| field(&out, k).unwrap().parse::<f64>().unwrap();
        let tol = 2e-4 * f64::max(1.0, f64::abs(optimum));
        for k in ["objective", "bound"] {
            assert!((number(k) - optimum).abs() <= tol, "{name} {k}");
        }
    }
}

#[test]
fn refuses_what_it_does_not_cover() {
    // An SOS set lives in a suffix, outside the rows. One that cannot be read is
    // refused: solving the rows alone would certify a different problem.
    let text = std::fs::read_to_string(corpus("nvs13.nl")).unwrap();
    let path = std::env::temp_dir().join(format!("nl_spatial_sos_{}.nl", std::process::id()));
    std::fs::write(
        &path,
        format!("{}\nS0 2 sosno\n0 -1\n1 -1\n", text.trim_end()),
    )
    .unwrap();
    let out = run(&[path.to_str().unwrap()]);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(out.status.code(), Some(3), "{out:?}");
    assert_eq!(field(&out, "status").as_deref(), Some("refused"));
    assert!(field(&out, "reason").unwrap().starts_with("sos:"));
}

#[test]
fn bad_input_is_an_error() {
    assert_eq!(run(&[]).status.code(), Some(2));
    let path = corpus("nvs13.nl");
    let path = path.to_str().unwrap();
    assert_eq!(run(&[path, "--time-limit", "-1"]).status.code(), Some(2));
    assert_eq!(run(&[path, "--no-such-flag"]).status.code(), Some(2));
    assert_eq!(run(&["/no/such/file.nl"]).status.code(), Some(1));
}

/// Each model goes to the method made for it.
#[test]
fn a_convex_model_is_solved_by_tangent_cuts() {
    for (name, method, optimum) in [
        ("syn05hfsg", "convex", 837.7324009),
        ("flay03m", "convex", 48.98979486),
        ("nvs13", "spatial", -585.2),
    ] {
        let path = corpus(&format!("{name}.nl"));
        let out = run(&[path.to_str().unwrap(), "--time-limit", "60"]);
        assert_eq!(field(&out, "status").as_deref(), Some("optimal"), "{name}");
        assert_eq!(field(&out, "method").as_deref(), Some(method), "{name}");
        for k in ["objective", "bound"] {
            let v = field(&out, k).unwrap().parse::<f64>().unwrap();
            assert!((v - optimum).abs() <= 1.1e-4 * optimum.abs(), "{name} {k}");
        }
    }
}
