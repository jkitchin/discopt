//! Complementarity without bounds: against a solve of every case, and against the points of
//! the product form that are no points of the model.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::Continuous;
use discopt_solver::{Expr, Model, ModelFile, SolveStatus, Var};

const INF: f64 = f64::INFINITY;

fn dice(state: &mut u64, n: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state % n
}

/// `body` against `x` in `[lower, upper]`.
struct Relation {
    x: usize,
    lower: f64,
    upper: f64,
    body: Vec<f64>,
    shift: f64,
}

/// `min sum (x_j - to_j)^2 - fall_j x_j` and the relations over free columns.
struct Case {
    to: Vec<f64>,
    fall: Vec<f64>,
    relations: Vec<Relation>,
}

impl Case {
    fn random(state: &mut u64) -> Case {
        let n = 2 + dice(state, 3) as usize;
        let mut whole = |span: u64| dice(state, 2 * span + 1) as f64 - span as f64;
        let to = (0..n).map(|_| whole(4)).collect();
        let fall = (0..n).map(|_| whole(3)).collect();
        let relations = (0..n - 1)
            .map(|x| {
                let (a, b) = (whole(3), whole(3));
                let (lower, upper) = match whole(4) as i32 {
                    -4 | -3 => (-INF, a),
                    -2..=1 => (a, INF),
                    2 => (a, a),
                    _ => (a.min(b), a.max(b)),
                };
                let body = (0..n).map(|_| whole(2)).collect();
                let shift = whole(3);
                Relation {
                    x,
                    lower,
                    upper,
                    body,
                    shift,
                }
            })
            .collect();
        Case {
            to,
            fall,
            relations,
        }
    }

    /// The objective over columns in `[-far, far]`.
    fn model(&self, far: f64) -> (Model, Vec<Var>) {
        let mut m = Model::new();
        m.set_option("time_limit", 5.0).unwrap(); // each takes milliseconds
        let v: Vec<Var> = (self.to.iter())
            .map(|_| m.add_var(Continuous, -far, far).unwrap())
            .collect();
        let cost = v.iter().zip(&self.to).zip(&self.fall);
        let cost: Expr = cost
            .map(|((&x, &to), &fall)| (x - to).pow(2.0) - fall * x)
            .sum();
        m.set_objective(Minimize, cost).unwrap();
        (m, v)
    }

    fn body(r: &Relation, v: &[Var]) -> Expr {
        let terms = v.iter().zip(&r.body).map(|(&x, &c)| c * x);
        terms.sum::<Expr>() + r.shift
    }

    /// The best value over the cases of the relations, each a model of rows. Its columns have
    /// bounds, far from any optimum here: rows that contradict each other can move those of a
    /// free column past the infinity of the LP layer, which is refused.
    fn best_of_all(&self) -> Option<f64> {
        let cases = 3usize.pow(self.relations.len() as u32);
        let mut best: Option<f64> = None;
        'cases: for case in 0..cases {
            let (mut m, v) = self.model(1e3);
            let mut rest = case;
            for r in &self.relations {
                let ((x, body), which) = ((v[r.x], Case::body(r, &v)), rest % 3);
                rest /= 3;
                // At the lower end, at the upper one, or between them.
                let (x_ends, body_ends) = match which {
                    0 => ((r.lower, r.lower), (0.0, INF)),
                    1 => ((r.upper, r.upper), (-INF, 0.0)),
                    _ => ((r.lower, r.upper), (0.0, 0.0)),
                };
                if x_ends.0 == x_ends.1 && !x_ends.0.is_finite() {
                    continue 'cases; // there is no such end
                }
                m.add_constraint(x_ends.0, x, x_ends.1).unwrap();
                m.add_constraint(body_ends.0, body, body_ends.1).unwrap();
            }
            let s = m.solve().unwrap();
            match s.status {
                SolveStatus::Optimal => {
                    let value = s.objective.unwrap();
                    best = Some(best.map_or(value, |b| b.min(value)));
                }
                SolveStatus::Infeasible => {}
                other => panic!(
                    "case {case} ends as {other:?} {:?} {:?}",
                    s.objective, s.bound
                ),
            }
        }
        best
    }
}

/// Boxes with two ends, one or an empty inside, over columns without a bound.
#[test]
fn a_solve_agrees_with_all_its_cases() {
    let state = &mut 20_271u64;
    let (mut optimal, mut infeasible) = (0, 0);
    for k in 0..40 {
        let case = Case::random(state);
        let (mut m, v) = case.model(INF);
        for r in &case.relations {
            m.add_complementarity(r.lower, v[r.x], r.upper, Case::body(r, &v))
                .unwrap();
        }
        let s = m.solve().unwrap();
        match case.best_of_all() {
            Some(best) => {
                assert_eq!(s.status, SolveStatus::Optimal, "case {k}");
                let (value, bound) = (s.objective.unwrap(), s.bound.unwrap());
                let room = 1e-4 * best.abs().max(1.0);
                assert!(
                    (value - best).abs() <= room,
                    "case {k}: {value}, not {best}"
                );
                assert!(bound <= best + room, "case {k}: bound {bound} over {best}");
                optimal += 1;
            }
            None => {
                assert_eq!(s.status, SolveStatus::Infeasible, "case {k}");
                infeasible += 1;
            }
        }
    }
    assert!(
        optimal >= 25 && optimal + infeasible == 40,
        "{optimal} {infeasible}"
    );
}

/// `scholtes4` of MacMPEC, `min a + b - c` with `4 a >= c`, `4 b >= c` and one of `a, b` 0. Its
/// optimum is 0; `a b <= 1e-6` holds at `a = b = 1e-3`, `c = 4e-3` of value -2e-3.
#[test]
fn a_small_product_is_no_complementarity() {
    let mut m = Model::new();
    let [a, b] = [0; 2].map(|_| m.add_var(Continuous, 0.0, INF).unwrap());
    let c = m.add_var(Continuous, -INF, INF).unwrap();
    m.add_constraint(0.0, 4.0 * a - c, INF).unwrap();
    m.add_constraint(0.0, 4.0 * b - c, INF).unwrap();
    m.add_complementarity(0.0, a, INF, b).unwrap();
    m.set_objective(Minimize, a + b - c).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!(s.objective.unwrap().abs() <= 5e-6, "{:?}", s.objective);
    let sides = [a, b].map(|v| s.value(v).unwrap());
    assert!(sides[0].min(sides[1]) <= 1e-6, "{sides:?}");
}

/// `bard1` of MacMPEC, whose sides are expressions over columns without upper bounds.
#[test]
fn sides_may_be_expressions_without_a_bound() {
    let mut m = Model::new();
    let v: Vec<Var> = (0..5)
        .map(|_| m.add_var(Continuous, 0.0, INF).unwrap())
        .collect();
    let (x, y, l) = (v[0], v[1], &v[2..]);
    m.set_objective(Minimize, (x - 5.0).pow(2.0) + (2.0 * y + 1.0).pow(2.0))
        .unwrap();
    m.add_constraint(
        0.0,
        2.0 * (y - 1.0) - 1.5 * x + l[0] - 0.5 * l[1] + l[2],
        0.0,
    )
    .unwrap();
    m.add_complementarity(0.0, l[0], INF, 3.0 * x - y - 3.0)
        .unwrap();
    m.add_complementarity(0.0, l[1], INF, 4.0 - x + 0.5 * y)
        .unwrap();
    m.add_complementarity(0.0, l[2], INF, 7.0 - x - y).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() - 17.0).abs() < 1e-3);
}

/// The sides of `min(f, g) = 0`, `max(f, g) = 0` with curved ones, and a pair that cannot be.
#[test]
fn other_forms_of_the_row() {
    let square = |x: Var| Expr::from(x).pow(2.0) - 4.0;
    for sign in [1.0, -1.0] {
        // x^2 >= 4 and y >= 1 with one of them tight; x^2 <= 4 and y <= 1 the same way.
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, INF).unwrap();
        let y = m.add_var(Continuous, -INF, INF).unwrap();
        let (f, g) = (square(x), y - 1.0);
        let row = if sign > 0.0 { f.min(g) } else { f.max(g) };
        m.add_constraint(0.0, row, 0.0).unwrap();
        // The nearest to (0, 3): (+-2, 3), and (+-0, 1).
        m.set_objective(Minimize, Expr::from(x).pow(2.0) + (y - 3.0).pow(2.0))
            .unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!(
            (s.objective.unwrap() - 4.0).abs() < 1e-3,
            "{:?}",
            s.objective
        );
    }

    let mut m = Model::new();
    let x = m.add_var(Continuous, 1.0, INF).unwrap();
    let y = m.add_var(Continuous, 2.0, INF).unwrap();
    m.add_complementarity(0.0, x, INF, y).unwrap();
    m.set_objective(Maximize, -(x + y)).unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
}

/// Three equations and three rows over free columns that no point meets, under a convex
/// objective: the proof has to cancel each free column exactly. Every time limit passed.
#[test]
fn contradictory_rows_over_free_columns() {
    let mut m = Model::new();
    m.set_option("time_limit", 20.0).unwrap();
    let x: Vec<Var> = (0..4)
        .map(|_| m.add_var(Continuous, -INF, INF).unwrap())
        .collect();
    m.add_constraint(1.0, x[0], INF).unwrap();
    m.add_constraint(-INF, x[1], 2.0).unwrap();
    m.add_constraint(-2.0, x[2], INF).unwrap();
    m.add_constraint(-3.0, x[1] - 2.0 * x[2] + x[3], -3.0)
        .unwrap();
    m.add_constraint(-1.0, x[2] + x[3] - x[0], -1.0).unwrap();
    m.add_constraint(-2.0, 2.0 * x[0] - x[3], -2.0).unwrap();
    m.set_objective(
        Minimize,
        x.iter().map(|&v| (v - 1.0).pow(2.0)).sum::<Expr>(),
    )
    .unwrap();
    assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
}

/// `membrane.nl` is a membrane on a mesh of 6 by 6, pressed onto a flat obstacle, that has to
/// touch it in the middle, and the least thickness for that: at each of 36 places the gap or
/// the force is 0. The least thickness that the bounds allow does it. A local solve on
/// `gap * force <= 0` ended at 0.559, and a tree of one node with it (performance-plan §287).
/// `data/membrane.py` writes the file.
#[test]
fn a_local_solve_finds_the_optimum_of_a_contact_problem() {
    let text = include_str!("data/membrane.nl");
    let mut m = ModelFile::from_nl(text).unwrap().model;
    m.set_option("max_nodes", 1.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    let value = s.objective.unwrap();
    assert!((value - 0.5).abs() < 1e-4, "{value}");
}

/// `min sum (x_j - to_j)^2` for a sum of `x` that is `n d` more than that of `to`: `n d^2`, here
/// 7e-6. So many squares, each allowed to miss by 1e-6, hid it, and the bound stayed below 1e-7.
#[test]
fn a_small_objective_is_solved() {
    let (n, d) = (30, 5e-4);
    let mut m = Model::new();
    let x: Vec<Var> = (0..n)
        .map(|_| m.add_var(Continuous, 0.0, 1.0).unwrap())
        .collect();
    // The first two are a pair, and one is to be 0.
    let to = |j: usize| {
        if j == 0 {
            0.0
        } else {
            (1 + j % 7) as f64 / (4 * n) as f64
        }
    };
    m.add_complementarity(0.0, x[0], INF, 1.0 * x[1]).unwrap();
    let sum = (x.iter().skip(1)).fold(Expr::from(0.0), |s, &x| s + x);
    let total = (1..n).map(|j| to(j) + d).sum::<f64>();
    m.add_constraint(total, sum, total).unwrap();
    let off = (x.iter().enumerate()).fold(Expr::from(0.0), |s, (j, &x)| s + (x - to(j)).pow(2.0));
    m.set_objective(Minimize, off).unwrap();
    m.set_option("max_nodes", 100.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
}
