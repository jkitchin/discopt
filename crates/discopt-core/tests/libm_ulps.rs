//! Interval bounds widen a math-library result by a fixed margin (`presolve::directed`,
//! `bnb::spatial_build`). That is a bound only if the library's error is inside the
//! margin, and each platform brings its own library. Every value here is known exactly:
//! `data/libm_reference.txt` holds it rounded down, so the true value lies between the
//! reference and the next double.

use discopt_core::normal;
use discopt_core::presolve::directed::{lib_down, lib_up, next_up};

fn call(name: &str, x: f64, p: f64) -> f64 {
    match name {
        "exp" => x.exp(),
        "exp2" => x.exp2(),
        "exp_m1" => x.exp_m1(),
        "ln" => x.ln(),
        "ln_1p" => x.ln_1p(),
        "log2" => x.log2(),
        "log10" => x.log10(),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "tan" => x.tan(),
        "asin" => x.asin(),
        "acos" => x.acos(),
        "atan" => x.atan(),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "tanh" => x.tanh(),
        "asinh" => x.asinh(),
        "acosh" => libm::acosh(x),
        "atanh" => libm::atanh(x),
        "erf" => libm::erf(x),
        "powf" => x.powf(p),
        "norm_cdf" => normal::norm_cdf(x),
        "norm_density" => normal::norm_density(x),
        "log_norm_cdf" => normal::log_norm_cdf(x),
        "log_norm_cdf_slope" => normal::log_norm_cdf_slope(x),
        _ => panic!("no function {name}"),
    }
}

#[test]
fn library_errors_are_inside_the_margins() {
    let (mut checked, mut bad) = (0, Vec::new());
    let mut worst: Vec<(&str, f64)> = Vec::new();
    for line in include_str!("data/libm_reference.txt").lines() {
        let mut words = line.split(' ');
        let name = words.next().unwrap();
        let v: Vec<f64> = words
            .map(|w| f64::from_bits(u64::from_str_radix(w, 16).unwrap()))
            .collect();
        let (lo, hi) = (v[v.len() - 1], next_up(v[v.len() - 1]));
        let got = call(name, v[0], v[1]);
        // `exp` and `ln` are also widened by a single ulp, which holds the true value
        // exactly when the result is one of its two neighbours.
        let one_ulp = !matches!(name, "exp" | "ln") || got == lo || got == hi;
        if !(lib_down(got) <= lo && hi <= lib_up(got) && one_ulp) {
            bad.push(format!("{line}: {got:e}, not {lo:e}"));
        }
        // Distance from the farther neighbour: at most one ulp above the true error.
        let off = (got - lo).abs().max((got - hi).abs()) / (hi - lo);
        match worst.iter_mut().find(|w| w.0 == name) {
            Some(w) => w.1 = w.1.max(off),
            None => worst.push((name, off)),
        }
        checked += 1;
    }
    println!("{checked} values, error at most (ulps) {worst:?}");
    assert!(bad.is_empty(), "{} of {checked}: {bad:#?}", bad.len());
    assert!(checked >= 950 && worst.len() == 25, "{checked} {worst:?}");
}
