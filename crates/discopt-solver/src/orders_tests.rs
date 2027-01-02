//! Made-up orders against all orders, one by one, and models that only look like one.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use std::time::Duration;
use VarType::{Binary, Continuous};

const INF: f64 = f64::INFINITY;

/// What a model is given that is not in the plain one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Odd {
    Nothing,
    /// A row is missing, or there twice in the place of another.
    Missing,
    Twice,
    /// One of the rows allows more.
    Loose,
    /// A product of two pairs that share nothing.
    Apart,
    /// The cost is the wrong way held by its row.
    Below,
}

/// Costs of "r between p and q" and of "a before b".
struct Made {
    n: usize,
    weight: HashMap<(usize, usize, usize), f64>,
    side: HashMap<(usize, usize), f64>,
}

impl Made {
    /// Lengths and flows, as in a layout.
    fn layout(dice: &mut Dice, n: usize, filled: usize) -> Made {
        let long: Vec<f64> = (0..n).map(|_| 1.0 + dice.below(15) as f64).collect();
        let mut weight = HashMap::new();
        for p in 0..n {
            for q in p + 1..n {
                if dice.below(100) >= filled {
                    continue;
                }
                let flow = 1.0 + dice.below(9) as f64;
                for r in (0..n).filter(|&r| r != p && r != q) {
                    weight.insert((r, p, q), flow * long[r]);
                }
            }
        }
        Made {
            n,
            weight,
            side: HashMap::new(),
        }
    }

    /// Any costs of both kinds, with both signs.
    fn any(dice: &mut Dice, n: usize, sides: bool) -> Made {
        let mut out = Made::layout(dice, n, 100);
        for w in out.weight.values_mut() {
            *w = 0.0;
        }
        let mut keys: Vec<_> = out.weight.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            out.weight.insert(k, dice.below(41) as f64 * 0.5 - 8.0);
        }
        for a in 0..n {
            for b in (0..n).filter(|&b| sides && b != a) {
                out.side.insert((a, b), dice.below(61) as f64 * 0.25 - 7.0);
            }
        }
        out
    }

    fn value(&self, order: &[usize]) -> f64 {
        let mut place = vec![0; self.n];
        (order.iter().enumerate()).for_each(|(k, &a)| place[a] = k);
        let between = |r: usize, p: usize, q: usize| {
            (place[p] < place[r] && place[r] < place[q])
                || (place[q] < place[r] && place[r] < place[p])
        };
        let of = (self.weight.iter()).filter(|(k, _)| between(k.0, k.1, k.2));
        let sides = (self.side.iter()).filter(|(k, _)| place[k.0] < place[k.1]);
        of.map(|t| t.1).sum::<f64>() + sides.map(|t| t.1).sum::<f64>()
    }

    /// The least of all orders.
    fn least(&self) -> f64 {
        let (mut order, mut best) = ((0..self.n).collect::<Vec<_>>(), INF);
        let mut count = vec![0; self.n];
        best = best.min(self.value(&order));
        let mut i = 1;
        while i < self.n {
            if count[i] < i {
                order.swap(if i % 2 == 0 { 0 } else { count[i] }, i);
                best = best.min(self.value(&order));
                count[i] += 1;
                i = 1;
            } else {
                count[i] = 0;
                i += 1;
            }
        }
        best
    }

    /// The model, its columns shuffled and each in one of both directions.
    fn model(&self, dice: &mut Dice, column: bool, sign: f64, odd: Odd) -> ModelRepr {
        let (n, mut m) = (self.n, Model::new());
        let mut pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .collect();
        for i in (1..pairs.len()).rev() {
            pairs.swap(i, dice.below(i + 1));
        }
        let mut of: HashMap<(usize, usize), (Var, bool)> = HashMap::new();
        let top = column.then(|| m.add_var(Continuous, -INF, INF).unwrap());
        for &(a, b) in &pairs {
            let v = m.add_var(Binary, 0.0, 1.0).unwrap();
            of.insert((a, b), (v, dice.below(2) == 0));
        }
        let first = |a: usize, b: usize| -> Expr {
            let (v, before) = of[&(a.min(b), a.max(b))];
            match before == (a < b) {
                true => v.into(),
                false => 1.0 - v,
            }
        };
        let mut rows = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                for c in b + 1..n {
                    // Neither a < b < c < a nor the other way round.
                    for (p, q, r) in [(a, b, c), (c, b, a)] {
                        rows.push(first(p, q) + first(q, r) + first(r, p));
                    }
                }
            }
        }
        let many = rows.len();
        for (k, row) in rows.iter().enumerate() {
            let row = match odd {
                Odd::Missing if k == many / 2 => continue,
                Odd::Twice if k == many / 2 => rows[0].clone(),
                _ => row.clone(),
            };
            let side = if odd == Odd::Loose && k == 3 {
                3.0
            } else {
                2.0
            };
            match k % 3 {
                0 => m.add_constraint(-INF, 2.0 * row, 2.0 * side).unwrap(),
                1 => m.add_constraint(-side, -row, INF).unwrap(),
                _ => m.add_constraint(-INF, row, side).unwrap(),
            };
        }
        let mut cost = Expr::from(3.5);
        let mut keys: Vec<_> = self.weight.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            let (r, p, q) = k;
            // r between p and q: p before r and r before q, or the other way round
            let w = self.weight[&k];
            cost += w * (first(p, r) * first(r, q) + first(q, r) * first(r, p));
        }
        let mut keys: Vec<_> = self.side.keys().copied().collect();
        keys.sort_unstable();
        for (a, b) in keys {
            cost += self.side[&(a, b)] * first(a, b);
        }
        if odd == Odd::Apart {
            cost += first(0, 1) * first(2, 3);
        }
        let sense = [ObjectiveSense::Maximize, ObjectiveSense::Minimize][usize::from(sign > 0.0)];
        match top {
            None => m.set_objective(sense, sign * cost).unwrap(),
            Some(t) => {
                // The objective is `2 sign t - 1`
                let t_is = (cost + 1.0) * 0.5;
                match odd == Odd::Below {
                    true => m.add_constraint(-INF, t - t_is, 0.0).unwrap(),
                    false => m.add_constraint(0.0, 2.0 * t - 2.0 * t_is, INF).unwrap(),
                };
                m.set_objective(sense, 2.0 * sign * t - sign).unwrap();
            }
        }
        whole(&m)
    }
}

fn run(model: &ModelRepr, seconds: u64) -> Option<Solution> {
    let mut opts = SolveOptions::default();
    opts.time_limit = Some(Duration::from_secs(seconds));
    solve(model, &opts)
}

/// The bound is below the least of all orders, and the point has its cost.
#[test]
fn the_least_of_all_orders() {
    let mut dice = Dice(77);
    let (mut checks, mut proved) = (0, 0);
    for k in 0..24 {
        let n = 5 + k % 3;
        let made = match k % 4 {
            0 => Made::layout(&mut dice, n, 60),
            1 => Made::any(&mut dice, n, false),
            _ => Made::any(&mut dice, n, true),
        };
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let model = made.model(&mut dice, k % 3 == 0, sign, Odd::Nothing);
        let out = run(&model, 50).expect("read");
        let least = made.least() + 3.5;
        let (v, b) = (sign * out.objective.unwrap(), sign * out.bound.unwrap());
        assert!(b <= least + 1e-9, "{k}: bound {b} above {least}");
        assert!(
            (v - least).abs() <= 1e-7 * least.abs().max(1.0),
            "{k}: {v} not {least}"
        );
        proved += usize::from(out.status == SolveStatus::Optimal);
        checks += 2;
    }
    assert_eq!(checks, 48);
    assert!(proved >= 18, "{proved} of 24");
}

/// Layouts that are too large for that, against a search that is not told the structure. Their bounds
/// close the gap without a split.
#[test]
fn layouts_are_proved() {
    let mut dice = Dice(5);
    for (n, filled) in [(9, 40), (12, 100), (14, 60)] {
        let made = Made::layout(&mut dice, n, filled);
        let model = made.model(&mut dice, true, 1.0, Odd::Nothing);
        let out = run(&model, 100).expect("read");
        assert_eq!(out.status, SolveStatus::Optimal, "{n}");
        let (v, b) = (out.objective.unwrap(), out.bound.unwrap());
        assert!(b <= v && v - b <= 1e-4 * v, "{b} {v}");
    }
}

/// Models that are no such order are left alone, and so is any with the switch off.
#[test]
fn others_are_left() {
    let mut dice = Dice(9);
    let made = Made::any(&mut dice, 6, true);
    for odd in [Odd::Missing, Odd::Twice, Odd::Loose, Odd::Apart, Odd::Below] {
        let model = made.model(&mut dice, true, 1.0, odd);
        assert!(run(&model, 50).is_none(), "{odd:?}");
    }
    let model = made.model(&mut dice, true, 1.0, Odd::Nothing);
    let mut opts = SolveOptions::default();
    opts.extra.orders = false;
    assert!(solve(&model, &opts).is_none());
    assert!(run(&model, 50).is_some());
}

/// The eigenvectors give the matrix back, also where parts of it are 0 or eigenvalues are equal.
#[test]
fn eigenvectors_of_any_matrix() {
    let mut dice = Dice(3);
    let mut checks = 0;
    for k in 0..300 {
        let n = 1 + k % 17;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = match k % 3 {
                    0 => dice.below(1000) as f64 / 500.0 - 1.0,
                    1 if dice.below(4) == 0 => dice.below(3) as f64 - 1.0,
                    2 => f64::from(u8::from(i == j)) + 1.0,
                    _ => 0.0,
                };
                (a[i * n + j], a[j * n + i]) = (v, v);
            }
        }
        let (mut v, mut d) = (a.clone(), Vec::new());
        eigen(&mut v, n, &mut d);
        for i in 0..n {
            for j in 0..n {
                let back: f64 = (0..n).map(|k| d[k] * v[k * n + i] * v[k * n + j]).sum();
                let unit: f64 = (0..n).map(|k| v[i * n + k] * v[j * n + k]).sum();
                assert!(
                    (back - a[i * n + j]).abs() < 1e-12 * n as f64,
                    "{k} {i} {j}"
                );
                assert!((unit - f64::from(u8::from(i == j))).abs() < 1e-12);
                checks += 1;
            }
        }
    }
    assert!(checks > 20_000, "{checks}");
}
