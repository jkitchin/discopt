//! Models in few variables against all points of a grid, in several ways of writing, with planted
//! points, and with the whole solver.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use ObjectiveSense::{Maximize, Minimize};

/// A sum of bells `w exp(-sum_i a_i (x_i - c_i)^2)`.
struct Bells {
    weights: Vec<f64>,
    widths: Vec<f64>,
    centres: Vec<Vec<f64>>,
}

impl Bells {
    fn any(r: &mut Rng, n: usize, many: usize) -> Bells {
        let mut between = |a: f64, b: f64| a + (b - a) * r.unit();
        Bells {
            weights: (0..many).map(|_| between(-3.0, 3.0)).collect(),
            widths: (0..n).map(|_| between(1.0, 8.0)).collect(),
            centres: (0..many)
                .map(|_| (0..n).map(|_| between(0.0, 1.0)).collect())
                .collect(),
        }
    }
    fn at(&self, x: &[f64]) -> f64 {
        let bell = |(w, c): (&f64, &Vec<f64>)| {
            let of = self.widths.iter().zip(c).zip(x);
            w * (-of.map(|((a, c), x)| a * (x - c) * (x - c)).sum::<f64>()).exp()
        };
        self.weights.iter().zip(&self.centres).map(bell).sum()
    }
    /// `exps`: a factor for each variable, or one for all.
    fn expr(&self, x: &[Expr], exps: bool) -> Expr {
        let mut out = Expr::from(0.0);
        for (w, c) in self.weights.iter().zip(&self.centres) {
            let part = |i: usize| {
                let d = x[i].clone() - c[i];
                -self.widths[i] * d.clone() * d
            };
            let all = 0..x.len();
            let bell = if exps {
                all.fold(Expr::from(1.0), |e, i| e * part(i).exp())
            } else {
                all.fold(Expr::from(0.0), |e, i| e + part(i)).exp()
            };
            out = out + *w * bell;
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    Plain,
    /// The objective is a column above two rows, and the sense is turned.
    Above,
    /// Inputs, distances and bells are columns, by equations.
    Columns,
}

/// The least of `f + 0.3 g`, or of the larger of `f` and `g`, where `side <= 0`, for `x` in the
/// unit box; `x_0` is a tenth of a whole number if `whole`.
fn model([f, g, side]: [&Bells; 3], n: usize, whole_x: bool, form: Form) -> ModelRepr {
    let mut m = Model::new();
    let mut x: Vec<Expr> = (0..n)
        .map(|i| {
            let v = if i == 0 && whole_x {
                0.1 * m.add_var(VarType::Integer, 0.0, 10.0).unwrap()
            } else {
                Expr::from(m.add_var(VarType::Continuous, 0.0, 1.0).unwrap())
            };
            v
        })
        .collect();
    let inf = f64::INFINITY;
    if form == Form::Columns {
        x = (x.into_iter())
            .map(|v| {
                let c = m.add_var(VarType::Continuous, -inf, inf).unwrap();
                m.add_constraint(0.0, 2.0 * v - 1.0 - c, 0.0).unwrap();
                0.5 * c + 0.5
            })
            .collect();
    }
    let value = |b: &Bells| b.expr(&x, form == Form::Above);
    if form == Form::Above {
        let z = m.add_var(VarType::Continuous, -50.0, 50.0).unwrap();
        // `z = -2 max(f, g)` at the best point.
        m.add_constraint(-inf, z + 2.0 * value(f), 0.0).unwrap();
        m.add_constraint(0.0, -0.5 * z - value(g), inf).unwrap();
        m.set_objective(Maximize, 3.0 * z + 1.0).unwrap();
    } else if form == Form::Columns {
        let of = |m: &mut Model, e: Expr| -> Var {
            let v = m.add_var(VarType::Continuous, -40.0, 40.0).unwrap();
            m.add_constraint(0.0, e - v, 0.0).unwrap();
            v
        };
        let (a, b) = (value(f), value(g));
        let (a, b) = (of(&mut m, a), of(&mut m, b));
        m.set_objective(Minimize, a + 0.3 * b).unwrap();
    } else {
        m.set_objective(Minimize, value(f) + 0.3 * value(g))
            .unwrap();
    }
    m.add_constraint(-inf, value(side), 0.0).unwrap();
    whole(&m)
}

fn on() -> SolveOptions {
    SolveOptions::default()
}

/// The best point of a grid, moved by steps that get smaller.
fn by_hand([f, g, side]: [&Bells; 3], n: usize, whole_x: bool, form: Form) -> f64 {
    let worth = |x: &[f64]| {
        if side.at(x) > 0.0 {
            return f64::INFINITY;
        }
        match form {
            Form::Above => f.at(x).max(g.at(x)),
            _ => f.at(x) + 0.3 * g.at(x),
        }
    };
    let steps = if n == 2 { 60usize } else { 24 };
    let mut from: Vec<(f64, Vec<f64>)> = Vec::new();
    for k in 0..(steps + 1).pow(n as u32) {
        let mut x: Vec<f64> = (0..n)
            .map(|i| (k / (steps + 1).pow(i as u32) % (steps + 1)) as f64 / steps as f64)
            .collect();
        if whole_x {
            x[0] = (x[0] * 10.0).round() / 10.0;
        }
        from.push((worth(&x), x));
    }
    from.sort_by(|a, b| a.0.total_cmp(&b.0));
    from.truncate(60);
    let mut r = Rng(4);
    let mut best = f64::INFINITY;
    for (mut v, mut x) in from {
        let mut size = 1.0 / steps as f64;
        while size > 1e-7 {
            let mut better = false;
            for _ in 0..40 {
                let y: Vec<f64> = (0..n)
                    .map(|i| match i == 0 && whole_x {
                        true => x[i],
                        false => (x[i] + size * (2.0 * r.unit() - 1.0)).clamp(0.0, 1.0),
                    })
                    .collect();
                let w = worth(&y);
                if w < v {
                    (v, x, better) = (w, y, true);
                }
            }
            if !better {
                size *= 0.5;
            }
        }
        best = best.min(v);
    }
    best
}

#[test]
fn it_ends_at_the_best_point_of_a_grid() {
    let (mut r, mut seen) = (Rng(7), 0);
    for case in 0..18 {
        let n = 2 + usize::from(case % 6 == 5);
        let [f, g, side] = [0; 3].map(|_| Bells::any(&mut r, n, 12));
        let form = [Form::Plain, Form::Above, Form::Columns][case % 3];
        let whole_x = case % 4 == 1;
        let best = by_hand([&f, &g, &side], n, whole_x, form);
        let m = model([&f, &g, &side], n, whole_x, form);
        let Some(s) = solve(&m, &on()) else {
            panic!("{case} {form:?} is not read")
        };
        if best.is_infinite() {
            assert!(s.objective.is_none(), "{case}");
            continue;
        }
        assert_eq!(s.status, SolveStatus::Optimal, "{case} {form:?}");
        // `1 - 6 max(f, g)` there.
        let back = |v: f64| {
            if form == Form::Above {
                (1.0 - v) / 6.0
            } else {
                v
            }
        };
        let (value, bound) = (back(s.objective.unwrap()), back(s.bound.unwrap()));
        let room = 1e-5 * (1.0 + best.abs());
        assert!(
            bound <= best + 1e-9,
            "{case} {form:?}: {bound} is above {best}"
        );
        assert!(value <= best + room, "{case} {form:?}: {value} {best}");
        assert!(
            value >= best - room,
            "{case} {form:?}: {value} {best}, a better point"
        );
        seen += 1;
    }
    assert!(seen >= 15, "{seen}");
}

/// Columns that equations define are no variables, and their bounds are rows.
#[test]
fn columns_are_written_out() {
    let mut r = Rng(9);
    let [f, g, side] = [0; 3].map(|_| Bells::any(&mut r, 3, 12));
    let m = model([&f, &g, &side], 3, false, Form::Columns);
    let few = Few::of(&m).unwrap();
    assert_eq!((few.columns.len(), few.defined.len()), (3, 5));
    let m = model([&f, &g, &side], 3, false, Form::Above);
    let few = Few::of(&m).unwrap();
    assert_eq!((few.columns.len(), few.top), (3, Some(3)));
}

#[test]
fn what_it_is_not_for_is_left() {
    let mut r = Rng(9);
    let [f, g, side] = [0; 3].map(|_| Bells::any(&mut r, 2, 12));
    let m = model([&f, &g, &side], 2, false, Form::Plain);
    let mut off = on();
    off.extra.whole_rows = false;
    assert!(solve(&m, &off).is_none());
    // Few terms, and a variable without an end.
    let few = Bells::any(&mut r, 2, 1);
    assert!(solve(&model([&few, &few, &few], 2, false, Form::Plain), &on()).is_none());
    let mut free = m.clone();
    free.variables[1].ub[0] = f64::INFINITY;
    assert!(solve(&free, &on()).is_none());
}

/// With a limit on the boxes, the bound is still one, and the rest is for the search.
#[test]
fn a_tree_that_is_cut_short_has_a_bound() {
    let mut r = Rng(12);
    let [f, g, side] = [0; 3].map(|_| Bells::any(&mut r, 3, 40));
    let m = model([&f, &g, &side], 3, false, Form::Plain);
    let best = solve(&m, &on()).unwrap();
    assert_eq!(best.status, SolveStatus::Optimal);
    let mut least = f64::NEG_INFINITY;
    for boxes in [1, 30, 300] {
        let s = solve(
            &m,
            &SolveOptions {
                max_nodes: boxes,
                ..on()
            },
        )
        .unwrap();
        let bound = s.bound.unwrap();
        assert!(bound <= best.objective.unwrap() + 1e-9, "{boxes}: {bound}");
        assert!(s.status != SolveStatus::Optimal || boxes == 300, "{boxes}");
        least = least.max(bound);
    }
    assert!(least.is_finite());
}
