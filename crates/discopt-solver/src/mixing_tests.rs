//! [`Mixed`](crate::mixing::Mixed) on made-up tanks over time, whose points come from a
//! simulation, and on ones that lack a condition it needs.

use crate::mixing::Mixed;
use crate::nodes_tests::whole;
use crate::{Expr, Model, SolveOptions, SolveStatus, Var};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::expr::{ModelRepr, ObjectiveSense::Maximize, VarType};
use VarType::{Binary, Continuous};

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.below(1 << 20) as f64 / f64::from(1 << 20)
    }
}

/// What a model may lack.
#[derive(Clone, Copy, PartialEq)]
enum Flaw {
    None,
    /// A tank may be filled and emptied at the same time.
    Both,
    /// The bounds of the concentrations are not as wide as the supplies.
    Narrow,
    /// The objective reads a concentration.
    Paid,
    /// One quality has another loss.
    Unequal,
    /// A delivery may be open and have no flow.
    Idle,
}

const CAP: f64 = 10.0;
const MOST: f64 = 6.0;
const LEAST: f64 = 1.0;

/// Tanks over time: supplies fill each of them, tanks fill later ones, and a customer with limits
/// is served from any.
struct Tanks {
    model: Model,
    times: usize,
    tanks: usize,
    /// The concentrations of the supplies, and what is in the tanks first, of supply 0.
    supplies: Vec<Vec<f64>>,
    first: f64,
    limits: Vec<f64>,
    stock: Vec<Vec<Var>>,
    content: Vec<Vec<Vec<Var>>>,
    /// By time: the kind, what is opened and the flow.
    moves: Vec<Vec<(Move, Var, Var)>>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Move {
    In(usize, usize),
    Over(usize, usize),
    Out(usize),
}

impl Move {
    fn to(self) -> Option<usize> {
        match self {
            Move::In(_, b) | Move::Over(_, b) => Some(b),
            Move::Out(_) => None,
        }
    }
    fn from(self) -> Option<usize> {
        match self {
            Move::Over(b, _) | Move::Out(b) => Some(b),
            Move::In(..) => None,
        }
    }
}

impl Tanks {
    fn of(
        r: &mut Rng,
        (times, tanks): (usize, usize),
        supplies: Vec<Vec<f64>>,
        first: f64,
        flaw: Flaw,
    ) -> Tanks {
        let mut m = Model::new();
        let qualities = supplies[0].len();
        let ends = |q: usize| {
            let of = supplies.iter().map(|s| s[q]);
            of.fold((f64::INFINITY, f64::NEG_INFINITY), |e, v| {
                (e.0.min(v), e.1.max(v))
            })
        };
        let limits: Vec<f64> = (0..qualities)
            .map(|q| {
                let (lo, hi) = ends(q);
                lo + (hi - lo) * r.between(0.3, 0.8)
            })
            .collect();
        let mut goal = Expr::from(0.0);
        let (mut stock, mut content) = (Vec::new(), Vec::new());
        let mut moves: Vec<Vec<(Move, Var, Var)>> = Vec::new();
        for t in 0..times {
            let own: Vec<Var> = (0..tanks)
                .map(|_| m.add_var(Continuous, 0.0, CAP).unwrap())
                .collect();
            let of: Vec<Vec<Var>> = (0..tanks)
                .map(|_| {
                    (0..qualities)
                        .map(|q| {
                            let (lo, hi) = ends(q);
                            let top = if flaw == Flaw::Narrow {
                                (lo + hi) / 2.0
                            } else {
                                hi + 1.0
                            };
                            m.add_var(Continuous, lo - 1.0, top).unwrap()
                        })
                        .collect()
                })
                .collect();
            let into = (0..supplies.len()).flat_map(|s| (0..tanks).map(move |b| Move::In(s, b)));
            let over = (0..tanks).flat_map(|a| (0..tanks).map(move |b| Move::Over(a, b)));
            let over = over.filter(|k| k.from() != k.to());
            let kinds = into.chain(over).chain((0..tanks).map(Move::Out));
            let now: Vec<(Move, Var, Var)> = kinds
                .map(|k| {
                    let z = m.add_var(Binary, 0.0, 1.0).unwrap();
                    let f = m.add_var(Continuous, 0.0, MOST).unwrap();
                    m.add_constraint(-f64::INFINITY, f - MOST * z, 0.0).unwrap();
                    let least = if flaw == Flaw::Idle { 0.0 } else { LEAST };
                    m.add_constraint(-f64::INFINITY, least * z - f, 0.0)
                        .unwrap();
                    let gain = match k {
                        Move::In(s, _) => -r.between(0.5, 1.5) - 0.3 * s as f64,
                        Move::Over(..) => -0.1,
                        Move::Out(_) => r.between(3.0, 5.0),
                    };
                    goal += gain * f - 0.2 * z;
                    (k, z, f)
                })
                .collect();
            for a in &now {
                for b in now
                    .iter()
                    .filter(|b| flaw != Flaw::Both && a.0.to().is_some() && a.0.to() == b.0.from())
                {
                    m.add_constraint(-f64::INFINITY, a.1 + b.1, 1.0).unwrap();
                }
            }
            for b in 0..tanks {
                let before = |q: Option<usize>| -> Expr {
                    match (t, q) {
                        (0, None) => Expr::from(first),
                        (0, Some(q)) => Expr::from(first * supplies[0][q]),
                        (_, None) => 1.0 * stock_of(&stock, t, b),
                        (_, Some(q)) => stock_of(&stock, t, b) * content_of(&content, t, b, q),
                    }
                };
                // What is there at the start of the period.
                let there = |a: usize, q: usize| -> Option<Var> {
                    (t > 0).then(|| content_of(&content, t, a, q))
                };
                let sum = |q: Option<usize>| -> Expr {
                    let mut all = Expr::from(0.0);
                    for &(k, _, f) in &now {
                        let sign = match (k.to() == Some(b), k.from() == Some(b)) {
                            (true, _) => 1.0,
                            (_, true) => -1.0,
                            _ => continue,
                        };
                        all += match (k, q) {
                            (_, None) => sign * f,
                            (Move::In(s, _), Some(q)) => sign * supplies[s][q] * f,
                            (Move::Over(a, _) | Move::Out(a), Some(q)) => match there(a, q) {
                                Some(c) => sign * f * c,
                                None => sign * supplies[0][q] * f,
                            },
                        };
                    }
                    all
                };
                m.add_constraint(0.0, own[b] - before(None) - sum(None), 0.0)
                    .unwrap();
                for q in 0..qualities {
                    let lost = if flaw == Flaw::Unequal && q == 1 {
                        0.9
                    } else {
                        1.0
                    };
                    let body = own[b] * of[b][q] - before(Some(q)) - lost * sum(Some(q));
                    m.add_constraint(0.0, body, 0.0).unwrap();
                    if let (Some(c), Some(z)) =
                        (there(b, q), now.iter().find(|n| n.0 == Move::Out(b)))
                    {
                        let big = ends(q).1 + 2.0;
                        let body = c + (big - limits[q]) * z.1;
                        m.add_constraint(-f64::INFINITY, body, big).unwrap();
                    }
                }
            }
            stock.push(own);
            content.push(of);
            moves.push(now);
        }
        if flaw == Flaw::Paid {
            goal += 0.01 * content[times - 1][0][0];
        }
        m.set_objective(Maximize, goal).unwrap();
        Tanks {
            model: m,
            times,
            tanks,
            supplies,
            first,
            limits,
            stock,
            content,
            moves,
        }
    }

    /// A schedule by chance: each tank is filled, emptied or left alone.
    fn point(&self, r: &mut Rng, n: usize) -> Vec<f64> {
        let mut x = vec![0.0; n];
        let qualities = self.limits.len();
        let (mut have, mut is) = (
            vec![self.first; self.tanks],
            vec![self.supplies[0].clone(); self.tanks],
        );
        for t in 0..self.times {
            let fills: Vec<bool> = (0..self.tanks).map(|_| r.below(2) == 0).collect();
            let (mut next, mut mass): (Vec<f64>, Vec<Vec<f64>>) = (
                have.clone(),
                (0..self.tanks)
                    .map(|b| is[b].iter().map(|c| c * have[b]).collect())
                    .collect(),
            );
            let (mut left, mut room): (Vec<f64>, Vec<f64>) =
                (have.clone(), have.iter().map(|h| CAP - h).collect());
            for &(k, z, f) in &self.moves[t] {
                let fits = k.to().is_none_or(|b| fills[b]) && k.from().is_none_or(|b| !fills[b]);
                let good = match k {
                    Move::Out(b) => t > 0 && (0..qualities).all(|q| is[b][q] <= self.limits[q]),
                    _ => true,
                };
                let most = MOST
                    .min(k.from().map_or(MOST, |b| left[b]))
                    .min(k.to().map_or(MOST, |b| room[b]));
                if !fits || !good || most < LEAST || r.below(3) == 0 {
                    continue;
                }
                // All of it, now and then, so that the tank is empty.
                let v = if r.below(2) == 0 {
                    most
                } else {
                    r.between(LEAST, most)
                };
                (x[z.slot], x[f.slot]) = (1.0, v);
                let of = match k {
                    Move::In(s, _) => self.supplies[s].clone(),
                    Move::Over(a, _) | Move::Out(a) => is[a].clone(),
                };
                if let Some(b) = k.to() {
                    (next[b], room[b]) = (next[b] + v, room[b] - v);
                    (0..qualities).for_each(|q| mass[b][q] += v * of[q]);
                }
                if let Some(b) = k.from() {
                    (next[b], left[b]) = (next[b] - v, left[b] - v);
                    (0..qualities).for_each(|q| mass[b][q] -= v * of[q]);
                }
            }
            for b in 0..self.tanks {
                let empty = next[b] < 1e-9;
                have[b] = if empty { 0.0 } else { next[b] };
                x[self.stock[t][b].slot] = have[b];
                for q in 0..qualities {
                    let v = self.supplies.iter().map(|s| s[q]);
                    let (lo, hi) = v.fold((f64::INFINITY, f64::NEG_INFINITY), |e, v| {
                        (e.0.min(v), e.1.max(v))
                    });
                    // Nothing says what nothing is made of: not even a mixture of the supplies.
                    is[b][q] = if empty {
                        r.between(lo - 1.0, hi + 1.0)
                    } else {
                        mass[b][q] / next[b]
                    };
                    x[self.content[t][b][q].slot] = is[b][q];
                }
            }
        }
        x
    }
}

fn stock_of(stock: &[Vec<Var>], t: usize, b: usize) -> Var {
    stock[t - 1][b]
}

fn content_of(content: &[Vec<Vec<Var>>], t: usize, b: usize, q: usize) -> Var {
    content[t - 1][b][q]
}

fn supplies(r: &mut Rng, count: usize, qualities: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|_| {
            (0..qualities)
                .map(|_| r.between(0.0, 10.0).round() / 2.0)
                .collect()
        })
        .collect()
}

#[test]
fn every_schedule_is_one_of_the_shares_and_back() {
    let mut r = Rng(5);
    let (mut met, mut empty) = (0, 0);
    for case in 0..24 {
        let of = supplies(&mut r, 2 + case % 3, 1 + case % 4);
        let first = if case % 2 == 0 { 4.0 } else { 0.0 };
        let t = Tanks::of(&mut r, (4, 3), of, first, Flaw::None);
        let given = whole(&t.model);
        let mixed = Mixed::of(&given, None).unwrap_or_else(|| panic!("{case} is not taken"));
        let mut before = PointCheck::new(&given).unwrap();
        let mut after = PointCheck::new(&mixed.model).unwrap();
        for _ in 0..40 {
            let x = t.point(&mut r, given.n_vars);
            let a = before.check(&x).expect("a schedule");
            let y = mixed.part(&a.x);
            let b = after.check(&y).unwrap_or_else(|e| panic!("{case}: {e}"));
            assert!((a.objective - b.objective).abs() < 1e-9);
            let back = before
                .check(&mixed.whole(&b.x))
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            assert!((a.objective - back.objective).abs() < 1e-9);
            met += 1;
            empty += usize::from(t.stock[1].iter().any(|s| a.x[s.slot] == 0.0));
        }
    }
    assert_eq!(met, 960);
    assert!(empty > 100, "{empty} with an empty tank");
}

#[test]
fn what_it_needs_is_shown_or_it_is_not_taken() {
    let mut r = Rng(9);
    for flaw in [
        Flaw::None,
        Flaw::Both,
        Flaw::Narrow,
        Flaw::Paid,
        Flaw::Unequal,
        Flaw::Idle,
    ] {
        for case in 0..6 {
            let of = supplies(&mut r, 2 + case % 2, 2);
            let t = Tanks::of(&mut r, (3, 2), of, 4.0, flaw);
            let taken = Mixed::of(&whole(&t.model), None).is_some();
            // An open delivery without a flow asks the limit of a tank that may be empty.
            assert_eq!(taken, flaw == Flaw::None, "{}", flaw as u8);
        }
    }
}

fn solved(m: &ModelRepr, mixing: bool) -> (SolveStatus, f64, f64) {
    let mut o = SolveOptions {
        max_nodes: 20_000,
        ..SolveOptions::default()
    };
    o.extra.mixing = mixing;
    let s = crate::solve(m, &o).unwrap();
    (
        s.status,
        s.objective.unwrap_or(f64::NAN),
        s.bound.unwrap_or(f64::NAN),
    )
}

#[test]
fn the_optimum_is_the_same() {
    let mut r = Rng(21);
    let mut worth = 0;
    for case in 0..6 {
        let of = supplies(&mut r, 2 + case % 2, 1 + case % 3);
        let first = if case % 2 == 0 { 4.0 } else { 0.0 };
        let t = Tanks::of(&mut r, (3, 1 + case % 2), of, first, Flaw::None);
        let m = whole(&t.model);
        let (on, off) = (solved(&m, true), solved(&m, false));
        assert_eq!(
            (on.0, off.0),
            (SolveStatus::Optimal, SolveStatus::Optimal),
            "{case}"
        );
        let room = 2e-4 * off.1.abs().max(1.0);
        assert!((on.1 - off.1).abs() <= room, "{case}: {on:?} {off:?}");
        worth += usize::from(off.1 > 1.0);
    }
    assert!(worth >= 3, "{worth} with a delivery");
}
