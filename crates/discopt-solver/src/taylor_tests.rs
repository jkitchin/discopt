//! Forms against the functions that they stand for, at many points of many boxes.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use discopt_core::expr::{ObjectiveSense::Minimize, VarType};

/// SplitMix64 (Steele, Lea and Flood 2014).
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
}

/// A random quadratic of `x`.
fn inner(r: &mut Rng, x: &[Var]) -> Expr {
    let mut e = Expr::from(r.between(-1.0, 1.0));
    for &v in x {
        e = e + r.between(-1.0, 1.0) * v;
        if r.unit() < 0.5 {
            let (a, b) = (r.between(-0.5, 0.5), r.between(-1.0, 1.0));
            e = e + a * (v + b) * (v + b);
        }
    }
    let (a, b) = (x[r.below(x.len())], x[r.below(x.len())]);
    e + r.between(-0.5, 0.5) * a * b
}

/// A random function of `e`, whose value is known for every `e`.
fn function(r: &mut Rng, e: Expr) -> Expr {
    let above = e.clone() * e.clone() + r.between(0.05, 1.0);
    match r.below(16) {
        0 => e.exp(),
        1 => above.log(),
        2 => e.tanh(),
        3 => e.atan(),
        4 => e.softplus(),
        5 => e.sin(),
        6 => e.cos(),
        7 => above.sqrt(),
        8 => 1.0 / above,
        9 => above.pow(1.7),
        10 => above.pow(-0.3),
        11 => e.pow(4.0),
        12 => e.pow(5.0),
        13 => e.sigmoid(),
        14 => e.clone() * e.exp(),
        _ => e.clone() * e.clone() * e,
    }
}

fn random(r: &mut Rng, n: usize) -> ModelRepr {
    let mut m = Model::new();
    let x: Vec<Var> = (0..n)
        .map(|_| m.add_var(VarType::Continuous, -3.0, 3.0).unwrap())
        .collect();
    let mut e = Expr::from(0.3);
    for _ in 0..3 {
        let a = inner(r, &x);
        let a = function(r, a);
        let t = match r.below(3) {
            0 => a,
            1 => {
                let b = inner(r, &x);
                a * function(r, b)
            }
            _ => {
                let b = inner(r, &x);
                // A function of a function.
                function(r, 0.3 * a.tanh() + 0.2 * b)
            }
        };
        e = e + r.between(-2.0, 2.0) * t;
    }
    m.set_objective(Minimize, e).unwrap();
    whole(&m)
}

#[test]
fn what_a_form_says_holds_at_every_point_of_its_box() {
    let (mut r, mut seen, mut tight) = (Rng(5), 0, 0);
    for case in 0..400 {
        let n = 1 + case % 4;
        let model = random(&mut r, n);
        let free: Vec<usize> = (0..n).collect();
        let mut w = Writer::new(&model, &free);
        let part = w
            .part(&[(model.objective, 1.0)], 0.0)
            .expect("it can be written");
        let p = w.done();
        let mut forms = p.forms();
        for _ in 0..12 {
            let size = 10f64.powf(r.between(-4.0, 0.3));
            let m: Vec<f64> = (0..n).map(|_| r.between(-1.5, 1.5)).collect();
            let h: Vec<f64> = (0..n).map(|_| size * r.unit()).collect();
            p.needs(part)
                .iter()
                .for_each(|&k| p.fill(k, &m, &h, &mut forms));
            let f = &forms[part];
            assert!(f.rest >= 0.0 && f.c.iter().all(|c| c.is_finite()), "{case}");
            let (low, high) = (f.low(&p.space, 1.0), -f.low(&p.space, -1.0));
            let line = [1.0, -1.0].map(|sign| f.linear(&p.space, sign));
            let mut most = 0.0f64;
            for k in 0..30 {
                let t: Vec<f64> = (0..n)
                    .map(|_| match k % 3 {
                        0 => r.between(-1.0, 1.0),
                        _ => [-1.0, 1.0, 0.0][r.below(3)],
                    })
                    .collect();
                let y: Vec<f64> = (0..n).map(|i| m[i] + h[i] * t[i]).collect();
                let v = model.evaluate_objective(&y);
                let own = p.values(&y)[part];
                assert!(
                    (v - own).abs() <= 1e-11 * (1.0 + v.abs()),
                    "{case}: {v} {own}"
                );
                // The polynomial itself.
                let value: f64 = (f.c.iter().zip(&p.space.of))
                    .map(|(c, of)| of.iter().filter(|&&i| i < n).fold(*c, |a, &i| a * t[i]))
                    .sum();
                let room = 1e-15 * v.abs();
                assert!(
                    (v - value).abs() <= f.rest + room,
                    "{case} {size}: {v} {value} {}",
                    f.rest
                );
                assert!(
                    low <= v + room && v <= high + room,
                    "{case}: {low} {v} {high}"
                );
                for (sign, number) in [1.0, -1.0].into_iter().zip(line) {
                    let of: f64 = (0..n).map(|i| sign * f.c[1 + i] * t[i]).sum();
                    assert!(number + of <= sign * v + room, "{case}: the linear part");
                }
                most = most.max((v - value).abs());
                seen += 1;
            }
            // The rest is not much more than what it has to be, on small boxes.
            tight += usize::from(size < 0.05 && f.rest < 1e-6);
        }
    }
    assert!(seen > 100_000 && tight > 1500, "{seen} {tight}");
}

/// Where a function of one number has its fourth derivative and its range.
#[test]
fn ends_and_fourth_derivatives_are_bounds() {
    let (mut r, mut seen) = (Rng(6), 0);
    let all = [
        Fun::Exp,
        Fun::Log,
        Fun::Tanh,
        Fun::Atan,
        Fun::Softplus,
        Fun::Sin,
        Fun::Cos,
        Fun::Power(2.0),
        Fun::Power(0.5),
        Fun::Power(-1.0),
        Fun::Power(-2.0),
        Fun::Power(1.7),
        Fun::Power(4.5),
        Fun::Power(5.0),
        Fun::Power(6.0),
    ];
    for fun in all {
        for _ in 0..300 {
            let a = r.between(-3.0, 3.0);
            let b = a + 10f64.powf(r.between(-3.0, 0.5));
            let (low, high) = fun.ends(a, b);
            let most = fun.fourth(a, b);
            for _ in 0..20 {
                let x = r.between(a, b);
                let [v, .., third] = fun.at(x);
                if !v.is_finite() {
                    assert!(!(high - low).is_finite() && most.is_infinite());
                    continue;
                }
                assert!(low <= v && v <= high, "{fun:?} {a} {b} {x}");
                // The third derivative moves by no more than that.
                let y = x + (b - x) * 1e-3;
                let moved = (fun.at(y)[3] - third).abs();
                let room = 1e-12 * third.abs();
                assert!(moved <= most * (y - x) + room, "{fun:?} {a} {b} {x}");
                seen += 1;
            }
            // Each derivative is that of the one before.
            let (x, d) = (r.between(0.1, 3.0), 1e-5);
            let (up, down, here) = (fun.at(x + d), fun.at(x - d), fun.at(x));
            for k in 0..3 {
                let slope = (up[k] - down[k]) / (2.0 * d);
                let room = 1e-4 * (1.0 + here[k + 1].abs() + here[k].abs());
                assert!((slope - here[k + 1]).abs() < room, "{fun:?} {k} {x}");
            }
        }
    }
    assert!(seen > 50_000, "{seen}");
}

#[test]
fn what_cannot_be_written_is_refused() {
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
    m.set_objective(Minimize, Expr::from(x).abs()).unwrap();
    let model = whole(&m);
    assert!(Writer::new(&model, &[0])
        .part(&[(model.objective, 1.0)], 0.0)
        .is_none());
}
