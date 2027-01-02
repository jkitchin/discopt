//! Networks of stirred tanks, written in several ways, against what made-up ones give, against a row
//! of tanks that is searched, and models that only look like one.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use std::time::Duration;
use ObjectiveSense::{Maximize, Minimize};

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
}

/// `A -> B` at `k1 A + k2 A^2`, of which `k1 A + b A^2` makes `B`, and `B` goes at `k3 B + k4 B^2`.
#[derive(Clone, Copy, Debug)]
struct Rates {
    k1: f64,
    k2: f64,
    b: f64,
    k3: f64,
    k4: f64,
    feed: f64,
}

impl Rates {
    fn any(r: &mut Rng, squares: bool) -> Rates {
        let k2 = r.between(0.0, 2.0);
        Rates {
            k1: r.between(0.2, 3.0),
            k2,
            b: k2 * r.unit(),
            k3: r.between(0.05, 2.0),
            k4: if squares { r.between(0.05, 1.0) } else { 0.0 },
            feed: r.between(0.3, 3.0),
        }
    }
    fn of(&self, [a, b]: [f64; 2]) -> [f64; 2] {
        [
            -self.k1 * a - self.k2 * a * a,
            self.k1 * a + self.b * a * a - self.k3 * b - self.k4 * b * b,
        ]
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    /// A column for each total, each inlet, each rate and the product, as in a library.
    Long,
    /// The least that says it.
    Short,
    /// As `Short`, the supply is a number and goes to the first tank.
    Fixed,
}

/// What is not as it has to be.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Wrong {
    Nothing,
    /// A tank sends more than it gets.
    Balance,
    /// One flow may be below 0.
    Backwards,
    /// One tank has another rate.
    Rate,
    /// The mixing at one tank leaves a flow out.
    Mixing,
}

/// The most `B` that `tanks` make of 1 unit with `A` alone.
fn network(k: Rates, tanks: usize, form: Form, wrong: Wrong) -> ModelRepr {
    let mut m = Model::new();
    let inf = f64::INFINITY;
    let many = |m: &mut Model, n: usize, up: f64| -> Vec<Var> {
        (0..n)
            .map(|_| m.add_var(VarType::Continuous, 0.0, up).unwrap())
            .collect()
    };
    let volume = many(&mut m, tanks, 1e3);
    let feed = many(&mut m, if form == Form::Fixed { 0 } else { tanks }, 1.0);
    let out = many(&mut m, tanks, 1.0);
    let flow: Vec<Vec<Var>> = (0..tanks).map(|_| many(&mut m, tanks, 50.0)).collect();
    let c: Vec<Vec<Var>> = (0..tanks).map(|_| many(&mut m, 2, 10.0)).collect();
    let product = many(&mut m, 2, 10.0);
    if wrong == Wrong::Backwards {
        m.set_bounds(flow[0][tanks - 1], -1.0, 50.0).unwrap();
    }
    let zero = || Expr::from(0.0);
    if form != Form::Fixed {
        let all = feed.iter().fold(zero(), |s, &v| s + v);
        m.add_constraint(1.0, all, 1.0).unwrap();
    }
    for j in 0..tanks {
        let own = match form {
            Form::Fixed => Expr::from(if j == 0 { 1.0 } else { 0.0 }),
            _ => Expr::from(feed[j]),
        };
        let into = (0..tanks).fold(own.clone(), |s, i| s + flow[i][j]);
        let sent = (0..tanks).fold(Expr::from(out[j]), |s, i| s + flow[j][i]);
        let sent = if wrong == Wrong::Balance && j == 1 {
            0.9 * sent
        } else {
            sent
        };
        let k = if wrong == Wrong::Rate && j == 0 {
            Rates {
                k3: k.k3 * 0.5,
                ..k
            }
        } else {
            k
        };
        let [a, b] = [c[j][0], c[j][1]];
        let rate = [
            -k.k1 * a - k.k2 * a * a,
            k.k1 * a + k.b * a * a - k.k3 * b - k.k4 * b * b,
        ];
        let all = tanks - usize::from(wrong == Wrong::Mixing && j == 0);
        if form == Form::Long {
            let total = many(&mut m, 2, 1e3);
            m.add_constraint(0.0, total[0] - into, 0.0).unwrap();
            m.add_constraint(0.0, total[1] - Expr::from(total[0]), 0.0)
                .unwrap();
            m.add_constraint(0.0, total[1] - sent, 0.0).unwrap();
            let inlet = many(&mut m, 2, 10.0);
            for (q, rate) in rate.into_iter().enumerate() {
                let bring = (0..all).fold(zero(), |s, i| s + flow[i][j] * c[i][q]);
                let bring = if q == 0 {
                    bring + k.feed * own.clone()
                } else {
                    bring
                };
                m.add_constraint(0.0, inlet[q] * total[0] - bring, 0.0)
                    .unwrap();
                let r = m.add_var(VarType::Continuous, -inf, inf).unwrap();
                m.add_constraint(0.0, r - rate, 0.0).unwrap();
                let made = c[j][q] * total[1] - inlet[q] * total[0] - volume[j] * r;
                m.add_constraint(0.0, made, 0.0).unwrap();
            }
        } else {
            m.add_constraint(0.0, into - sent, 0.0).unwrap();
            for (q, rate) in rate.into_iter().enumerate() {
                let supply = if q == 0 { k.feed } else { 0.0 };
                let other = (0..all).filter(|&i| i != j);
                let sum = other.fold(own.clone() * (supply - c[j][q]), |s, i| {
                    s + flow[i][j] * (c[i][q] - c[j][q])
                });
                // Each tank by another number.
                let times = [1.0, -2.0, 0.5][j % 3];
                m.add_constraint(0.0, times * (sum + volume[j] * rate), 0.0)
                    .unwrap();
            }
        }
    }
    for q in 0..2 {
        let all = (0..tanks).fold(zero(), |s, i| s + out[i] * (c[i][q] - product[q]));
        m.add_constraint(0.0, all, 0.0).unwrap();
    }
    if form == Form::Long {
        let z = m.add_var(VarType::Continuous, -inf, inf).unwrap();
        m.add_constraint(1.0, z + 2.0 * product[1], 1.0).unwrap();
        m.set_objective(Minimize, z).unwrap();
    } else {
        m.set_objective(Maximize, product[1]).unwrap();
    }
    whole(&m)
}

/// The most `B` of a made-up network, by its steady state; `None` where that is not found.
fn sample(k: Rates, tanks: usize, r: &mut Rng) -> Option<f64> {
    // Flows with balances: some of what each tank has goes to each other one.
    let share: Vec<Vec<f64>> = (0..tanks)
        .map(|j| {
            let mut w: Vec<f64> = (0..=tanks).map(|_| r.unit().powi(4)).collect();
            if r.unit() < 0.6 {
                // Mostly to the next one.
                w = (0..=tanks)
                    .map(|i| if i == j + 1 { 1.0 } else { 1e-3 * r.unit() })
                    .collect();
            }
            let all: f64 = w.iter().sum();
            w.iter().map(|v| v / all).collect()
        })
        .collect();
    let feed: Vec<f64> = (0..tanks)
        .map(|j| if j == 0 { 1.0 } else { 0.1 * r.unit() })
        .collect();
    let all: f64 = feed.iter().sum();
    let feed: Vec<f64> = feed.iter().map(|v| v / all).collect();
    let mut total = vec![1.0; tanks];
    for _ in 0..3000 {
        let next: Vec<f64> = (0..tanks)
            .map(|j| feed[j] + (0..tanks).map(|i| total[i] * share[i][j]).sum::<f64>())
            .collect();
        if next == total {
            break;
        }
        total = next;
    }
    let volume: Vec<f64> = total
        .iter()
        .map(|n| n * 10f64.powf(r.between(-2.0, 1.0)))
        .collect();
    // Each tank in turn, by halving: the outlet with what comes in at the moment.
    let mut c = vec![[0.0; 2]; tanks];
    for _ in 0..3000 {
        let before = c.clone();
        for j in 0..tanks {
            let out = total[j] * (1.0 - share[j][j]);
            for q in 0..2 {
                let (mut low, mut high) = (0.0, 20.0);
                let own = if q == 0 { feed[j] * k.feed } else { 0.0 };
                let other = (0..tanks).filter(|&i| i != j);
                let come = own + other.map(|i| total[i] * share[i][j] * c[i][q]).sum::<f64>();
                for _ in 0..60 {
                    let v = 0.5 * (low + high);
                    let at = if q == 0 { [v, 0.0] } else { [c[j][0], v] };
                    if come + volume[j] * k.of(at)[q] - out * v > 0.0 {
                        low = v;
                    } else {
                        high = v;
                    }
                }
                c[j][q] = low;
            }
        }
        if c == before {
            break;
        }
    }
    for j in 0..tanks {
        for q in 0..2 {
            let own = if q == 0 { feed[j] * k.feed } else { 0.0 };
            let come = own
                + (0..tanks)
                    .map(|i| total[i] * share[i][j] * c[i][q])
                    .sum::<f64>();
            if (come + volume[j] * k.of(c[j])[q] - total[j] * c[j][q]).abs() > 1e-9 {
                return None;
            }
        }
    }
    (0..tanks).map(|j| c[j][1]).reduce(f64::max)
}

/// The best row of tanks that a search by coordinates finds.
fn row(k: Rates, tanks: usize) -> f64 {
    let made = |t: &[f64]| {
        t.iter().fold([k.feed, 0.0], |[a, b], t| {
            let (qa, qb) = (k.k2 * t, k.k4 * t);
            let a = root(qa, 1.0 + k.k1 * t, a);
            [
                a,
                root(qb, 1.0 + k.k3 * t, b + t * (k.k1 * a + k.b * a * a)),
            ]
        })[1]
    };
    let mut t = vec![0.3; tanks];
    let mut step = 2.0;
    let mut best = made(&t);
    while step > 1.0 + 1e-7 {
        let old = best;
        for j in 0..tanks {
            for by in [step, 1.0 / step] {
                let mut u = t.clone();
                u[j] *= by;
                if made(&u) > best {
                    (best, t) = (made(&u), u);
                }
            }
        }
        if best == old {
            step = step.sqrt();
        }
    }
    best
}

fn bound(m: &ModelRepr) -> Option<f64> {
    let o = SolveOptions {
        rel_gap: 1e-4,
        ..SolveOptions::default()
    };
    solve(m, &o).map(|s| s.bound.unwrap())
}

#[test]
fn no_network_makes_more_than_the_bound() {
    let (mut r, mut made, mut near) = (Rng(3), 0, 0);
    for case in 0..12 {
        let k = Rates::any(&mut r, case % 2 == 1);
        let tanks = 2 + case % 3;
        let form = [Form::Short, Form::Fixed][case % 2];
        let most = bound(&network(k, tanks, form, Wrong::Nothing)).expect("it is a network");
        for _ in 0..25 {
            if let Some(v) = sample(k, tanks, &mut r) {
                assert!(
                    v <= most * (1.0 + 1e-9),
                    "{case} {k:?}: {v} is more than {most}"
                );
                made += 1;
                near += usize::from(v > 0.9 * most);
            }
        }
        let of = row(k, tanks);
        assert!(of <= most, "{case} {k:?}: {of} is more than {most}");
        assert!(
            of >= most * (1.0 - 2e-4),
            "{case} {k:?}: a row makes {of} of {most}"
        );
    }
    assert!(made > 200 && near > 10, "{made} {near}");
}

#[test]
fn each_way_to_write_it_has_the_same_bound() {
    let mut r = Rng(8);
    for case in 0..4 {
        let k = Rates::any(&mut r, case % 2 == 1);
        let [a, b, c] = [Form::Short, Form::Fixed, Form::Long]
            .map(|f| bound(&network(k, 3, f, Wrong::Nothing)).unwrap_or_else(|| panic!("{f:?}")));
        assert!((a - b).abs() <= 1e-9 * a, "{a} {b}");
        // The objective there is `1 - 2 B`.
        assert!((1.0 - 2.0 * a - c).abs() <= 1e-4 * (1.0 + a), "{a} {c}");
    }
}

#[test]
fn what_is_no_such_network_is_left() {
    let k = Rates {
        k1: 1.0,
        k2: 0.5,
        b: 0.3,
        k3: 0.7,
        k4: 0.0,
        feed: 1.0,
    };
    for form in [Form::Short, Form::Long] {
        assert!(bound(&network(k, 3, form, Wrong::Nothing)).is_some());
        for wrong in [Wrong::Balance, Wrong::Backwards, Wrong::Rate, Wrong::Mixing] {
            assert!(
                bound(&network(k, 3, form, wrong)).is_none(),
                "{form:?} {wrong:?}"
            );
        }
    }
    // `B` makes more of itself without a limit but that of its column.
    let most = bound(&network(
        Rates { k3: -1.0, ..k },
        2,
        Form::Short,
        Wrong::Nothing,
    ));
    assert!(most.is_none_or(|v| v >= 10.0), "{most:?}");
    let m = network(k, 3, Form::Short, Wrong::Nothing);
    let mut off = SolveOptions::default();
    off.extra.tanks = false;
    assert!(solve(&m, &off).is_none());
}

/// The whole solver on two tanks.
#[test]
fn a_network_is_proved() {
    let k = Rates {
        k1: 1.0,
        k2: 0.5,
        b: 0.0,
        k3: 0.7,
        k4: 0.0,
        feed: 1.0,
    };
    let m = network(k, 2, Form::Short, Wrong::Nothing);
    let o = SolveOptions {
        rel_gap: 1e-4,
        time_limit: Some(Duration::from_secs(60)),
        ..SolveOptions::default()
    };
    let s = crate::solve(&m, &o).unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    let of = row(k, 2);
    assert!(
        (s.objective.unwrap() - of).abs() <= 2e-4 * of,
        "{:?} {of}",
        s.objective
    );
}

/// The line over a part of the range is above what a tank makes anywhere on it.
#[test]
fn a_part_of_the_curve_is_below_its_line() {
    let (mut r, mut seen, mut close) = (Rng(21), 0, 0);
    for case in 0..40 {
        let mut any = |n: usize| Line1((0..n).map(|_| r.between(0.0, 2.0)).collect());
        let w = if case % 2 == 0 {
            Line1(vec![0.0])
        } else {
            any(2)
        };
        let mut rates = [any(3), any(3), any(2), w];
        if case % 3 == 0 {
            rates[0].0[0] = 0.0;
        }
        let k = Kinetics::new(rates);
        let n = 30;
        let x: Vec<f64> = (0..=n)
            .map(|i| 2.0 * (i as f64 / n as f64).powf(1.5))
            .collect();
        let y: Vec<f64> = x.iter().map(|_| r.between(0.0, 3.0)).collect();
        let cells = k.cells(&x).unwrap();
        let c = Curve { x, y };
        for (at, cell) in cells.iter().enumerate() {
            for i in at + 1..=n {
                let (a, b) = (c.x[at], c.x[at + 1]);
                let (left, right) = c.cell(i, (a, b), cell);
                for _ in 0..4 {
                    let t = r.unit();
                    let v = a + t * (b - a);
                    let [rho, p, q, w] = k.all().map(|f| f.at(v));
                    let d = c.x[i] - v;
                    let made = root(w * d, rho + q * d, rho * c.y[i] + p * d);
                    let line = left + t * (right - left);
                    assert!(
                        made <= line + 1e-12 * (1.0 + line),
                        "{case} {at} {i}: {made} {line}"
                    );
                    seen += 1;
                    close += usize::from(line - made < 1e-2);
                }
            }
        }
    }
    assert!(seen > 50_000 && 2 * close > seen, "{seen} {close}");
}
