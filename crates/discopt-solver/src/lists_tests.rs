//! Made-up parts against a list of all points of the model, and cutting stock in the two ways it is written.

use super::*;
use crate::nodes_tests::whole as plain;
use crate::{Expr, Model, ObjectiveSense as Sense, Var};
use discopt_core::expr::VarType::{Binary, Continuous, Integer};

const INF: f64 = f64::INFINITY;

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }

    fn from(&mut self, low: i32, high: i32) -> f64 {
        f64::from(low + self.below((high - low + 1) as usize) as i32)
    }
}

fn options() -> SolveOptions {
    SolveOptions {
        time_limit: Some(std::time::Duration::from_secs(120)),
        rel_gap: 0.0,
        abs_gap: 1e-6,
        threads: 1,
        ..Default::default()
    }
}

/// A function of a part as an expression and as numbers.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Product,
    Root,
    Square,
    Line,
}

impl Shape {
    fn of(self, x: Var, y: Var) -> Expr {
        match self {
            Shape::Product => x * y,
            Shape::Root => ((x + 1.0) * (y + 1.0)).sqrt(),
            Shape::Square => (x - 1.0 * y).pow(2.0),
            Shape::Line => 1.0 * x - 2.0 * y,
        }
    }

    fn at(self, x: f64, y: f64) -> f64 {
        match self {
            Shape::Product => x * y,
            Shape::Root => ((x + 1.0) * (y + 1.0)).sqrt(),
            Shape::Square => (x - y).powi(2),
            Shape::Line => x - 2.0 * y,
        }
    }
}

/// A part: ends of its two columns, its factors in every row and the cost, and a cost of not being idle.
#[derive(Clone, Debug)]
struct Made {
    ends: [f64; 2],
    rows: Vec<(f64, f64)>,
    cost: (f64, f64),
    fixed: f64,
}

/// `f x y + g (x, y)` is what a part adds to a row. With `fixed`, a column `u` is at least `x / most`.
fn compare(case: usize, dice: &mut Dice) -> (bool, bool, usize) {
    let shapes = [Shape::Product, Shape::Root, Shape::Square, Shape::Line];
    let shape = shapes[dice.below(4)];
    let (count, rows) = (2 + dice.below(2), 1 + dice.below(3));
    let mut parts: Vec<Made> = Vec::new();
    for k in 0..count {
        // Half of the parts are like the one before, but for the fixed cost or the ends.
        let mut part = match k > 0 && dice.below(3) > 0 {
            true => parts[k - 1].clone(),
            false => Made {
                ends: [dice.from(1, 3), dice.from(1, 3)],
                rows: (0..rows)
                    .map(|_| (dice.from(-1, 2), dice.from(-1, 2)))
                    .collect(),
                cost: (dice.from(-1, 3), dice.from(-2, 2)),
                fixed: 0.0,
            },
        };
        match dice.below(4) {
            0 => part.ends = part.ends.map(|e| (e - 1.0).max(1.0)),
            1 | 2 => part.fixed = dice.from(0, 4) * 0.5,
            _ => {}
        }
        parts.push(part);
    }
    let sense = [Sense::Minimize, Sense::Maximize][dice.below(2)];
    let sides: Vec<(usize, f64, f64)> = (0..rows)
        .map(|_| (dice.below(5), dice.from(-2, 9), dice.from(-1, 1)))
        .collect();

    let mut m = Model::new();
    let z = m.add_var(Integer, 0.0, 2.0).unwrap();
    let columns: Vec<[Var; 3]> = (parts.iter())
        .map(|p| {
            let x = m.add_var(Integer, 0.0, p.ends[0]).unwrap();
            let y = m.add_var(Integer, 0.0, p.ends[1]).unwrap();
            let u = m.add_var(Binary, 0.0, 1.0).unwrap();
            // Nothing is made without `u`.
            m.add_constraint(-INF, x - p.ends[0] * u, 0.0).unwrap();
            m.add_constraint(-INF, y - p.ends[1] * u, 0.0).unwrap();
            [x, y, u]
        })
        .collect();
    let goal = (parts.iter().zip(&columns)).fold(1.5 * z, |s, (p, &[x, y, u])| {
        s + p.cost.0 * (shape.of(x, y) + x * y) + p.cost.1 * x + p.fixed * u
    });
    m.set_objective(sense, goal).unwrap();
    for (r, &(way, side, of)) in sides.iter().enumerate() {
        let row = (parts.iter().zip(&columns)).fold(of * z, |s, (p, &[x, y, _])| {
            s + p.rows[r].0 * shape.of(x, y) + p.rows[r].1 * y
        });
        let (low, high) = match way {
            0 => (side, side),
            1 | 2 => (side, INF),
            _ => (-INF, side),
        };
        m.add_constraint(low, row, high).unwrap();
    }

    let sign = if sense == Sense::Minimize { 1.0 } else { -1.0 };
    let mut best = INF;
    let mut open: Vec<(usize, f64, Vec<f64>)> = (0..3)
        .map(f64::from)
        .map(|z| (0, 1.5 * z, sides.iter().map(|s| s.2 * z).collect()))
        .collect();
    while let Some((k, cost, sums)) = open.pop() {
        let Some(p) = parts.get(k) else {
            let met = sums
                .iter()
                .zip(&sides)
                .all(|(s, &(way, side, _))| match way {
                    0 => (s - side).abs() < 1e-7,
                    1 | 2 => *s > side - 1e-7,
                    _ => *s < side + 1e-7,
                });
            if met {
                best = best.min(sign * cost);
            }
            continue;
        };
        for x in 0..=p.ends[0] as usize {
            for y in 0..=p.ends[1] as usize {
                for u in usize::from(x + y > 0)..2 {
                    let (x, y, u) = (x as f64, y as f64, u as f64);
                    let more = p.cost.0 * (shape.at(x, y) + x * y) + p.cost.1 * x + p.fixed * u;
                    let sums = (sums.iter().zip(&p.rows))
                        .map(|(s, (f, g))| s + f * shape.at(x, y) + g * y)
                        .collect();
                    open.push((k + 1, cost + more, sums));
                }
            }
        }
    }

    let model = plain(&m);
    // One whose factors are 0 may have no part.
    let Some(of) = read(&model, None) else {
        return (false, false, 0);
    };
    let alike = of.lists.len() - of.kinds.len();
    let found = of.solve(&model, &options(), Instant::now()).unwrap();
    assert!(alike > 0 || solve(&model, &options()).is_none());
    let text = || format!("{case} {shape:?} {parts:?} {sides:?} {sense:?}: {best} {found:?}");
    if best == INF {
        // Parts that take points of others may leave a bound alone.
        assert!(found.objective.is_none(), "{}", text());
        return (false, found.status == SolveStatus::Infeasible, alike);
    }
    let size = 1e-6 * (1.0 + best.abs());
    let bound = sign * found.bound.unwrap_or_else(|| panic!("{}", text()));
    assert!(bound <= best + size, "bound {bound} {}", text());
    if let Some(v) = found.objective {
        assert!(sign * v >= best - size, "{}", text());
    }
    let solved = found.status == SolveStatus::Optimal;
    if solved {
        assert!(
            (sign * found.objective.unwrap() - best).abs() <= size,
            "{}",
            text()
        );
    }
    (solved, false, alike)
}

#[test]
fn the_best_of_all_points_is_found_and_no_bound_is_past_it() {
    let mut dice = Dice(2718);
    let (mut solved, mut none, mut alike) = (0, 0, 0);
    for case in 0..1500 {
        let (one, two, three) = compare(case, &mut dice);
        solved += usize::from(one);
        none += usize::from(two);
        alike += three;
    }
    assert!(
        solved > 750 && none > 600 && alike > 300,
        "{solved} {none} {alike}"
    );
}

/// Widths, how many of each are ordered, and the most of them on a roll.
struct Stock {
    wide: Vec<f64>,
    order: Vec<f64>,
    roll: f64,
    knives: f64,
    cutters: usize,
    most: f64,
}

/// As products of how often a pattern is run and what is on it, or with the two in units and a root.
fn cutting(s: &Stock, roots: bool) -> Model {
    let mut m = Model::new();
    let mut goal = Expr::from(0.0);
    let n = s.wide.len();
    let mut made = vec![Expr::from(0.0); n];
    for k in 0..s.cutters {
        let b = m.add_var(Binary, 0.0, 1.0).unwrap();
        let (mut wide, mut all) = (Expr::from(0.0), Expr::from(0.0));
        // A whole number below `most`, by itself or in units, and with one added and squared.
        let number = |m: &mut Model, most: f64| -> (Expr, Expr) {
            if !roots {
                let v = 1.0 * m.add_var(Integer, 0.0, most).unwrap();
                return (v.clone(), v);
            }
            let units: Vec<Var> = (0..most as usize)
                .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
                .collect();
            let sum = |of: &dyn Fn(f64) -> f64| {
                let each = units.iter().enumerate();
                each.fold(Expr::from(0.0), |s, (t, &u)| s + of(t as f64 + 1.0) * u)
            };
            m.add_constraint(-INF, sum(&|_| 1.0), 1.0).unwrap();
            let square = m.add_var(Continuous, 0.0, 1e4).unwrap();
            let says = square - sum(&|t| t * t + 2.0 * t);
            m.add_constraint(1.0, says, 1.0).unwrap();
            (sum(&|t| t), 1.0 * square)
        };
        let (often, often_square) = number(&mut m, s.most);
        goal = goal + often.clone() + (0.1 * (k + 1) as f64) * b;
        m.add_constraint(-INF, often.clone() - s.most * b, 0.0)
            .unwrap();
        for i in 0..n {
            let (here, here_square) = number(&mut m, (s.roll / s.wide[i]).floor().min(s.knives));
            wide += s.wide[i] * here.clone();
            all += here.clone();
            let adds = match roots {
                false => often.clone() * here,
                true => {
                    (often_square.clone() * here_square).sqrt() - 1.0 * here - 1.0 * often.clone()
                }
            };
            made[i] = made[i].clone() + adds;
        }
        m.add_constraint(-INF, wide, s.roll).unwrap();
        m.add_constraint(-INF, all, s.knives).unwrap();
    }
    for (made, order) in made.into_iter().zip(&s.order) {
        let more = if roots { s.cutters as f64 } else { 0.0 };
        m.add_constraint(order + more, made, INF).unwrap();
    }
    m.set_objective(Sense::Minimize, goal).unwrap();
    m
}

#[test]
fn cutting_stock_is_the_same_in_both_ways_it_is_written() {
    let mut dice = Dice(31);
    let mut solved = 0;
    for _ in 0..8 {
        let n = 2 + dice.below(2);
        let stock = Stock {
            wide: (0..n).map(|_| dice.from(30, 60) * 10.0).collect(),
            order: (0..n).map(|_| dice.from(2, 9)).collect(),
            roll: 1900.0,
            knives: 5.0,
            cutters: n,
            most: 7.0,
        };
        let both = [false, true].map(|roots| {
            let model = plain(&cutting(&stock, roots));
            let found = solve(&model, &options()).unwrap();
            (found.status, found.objective.map(|v| (v * 1e6).round()))
        });
        assert_eq!(both[0], both[1]);
        // The same by the search without this step.
        let mut own = options();
        own.extra.lists = false;
        own.rel_gap = 1e-6;
        let other = crate::search_methods(&plain(&cutting(&stock, false)), &own).unwrap();
        assert_eq!(other.status, both[0].0);
        assert_eq!(other.objective.map(|v| (v * 1e6).round()), both[0].1);
        solved += usize::from(both[0].0 == SolveStatus::Optimal);
    }
    assert!(solved > 5, "{solved}");
}

/// A line of points becomes two columns, and the point has every part inside its own list.
#[test]
fn a_pattern_that_is_run_more_often_is_no_new_column() {
    let stock = Stock {
        wide: vec![500.0, 620.0],
        order: vec![40.0, 25.0],
        roll: 1900.0,
        knives: 5.0,
        cutters: 3,
        most: 30.0,
    };
    let model = plain(&cutting(&stock, false));
    let Lists {
        split,
        lists,
        kinds,
    } = read(&model, None).unwrap();
    assert_eq!((split.parts.len(), kinds.len()), (3, 1));
    let points = lists.iter().map(BTreeMap::len).max().unwrap();
    let linear = written(&model, &split, &kinds);
    assert!(
        points > 100 && linear.model.n_vars < 20,
        "{points} {}",
        linear.model.n_vars
    );
    let found = solve(&model, &options()).unwrap();
    assert_eq!(found.status, SolveStatus::Optimal);
    let x = found.x.unwrap();
    assert!(PointCheck::new(&model).unwrap().check(&x).is_ok());
}

#[test]
fn a_model_without_such_parts_is_left_alone() {
    let mut m = Model::new();
    let x = m.add_var(Integer, 0.0, 9.0).unwrap();
    let y = m.add_var(Continuous, 0.0, 9.0).unwrap();
    let [a, b] = [(); 2].map(|_| m.add_var(Integer, 0.0, 9.0).unwrap());
    m.add_constraint(3.0, x * y + a * b, INF).unwrap();
    m.set_objective(Sense::Minimize, x + y + a + b).unwrap();
    assert!(solve(&plain(&m), &options()).is_none());
}

/// Two parts that add at least 9 to a row of 9.5, which is met whatever they do. Were all that a part adds
/// past what the row can use of it the same, both might be replaced by less, and then it is not met.
#[test]
fn a_row_that_is_always_met_stays_so_when_parts_change() {
    let mut m = Model::new();
    let x: Vec<Var> = [0.0, 3.0, 3.0]
        .map(|low| m.add_var(Integer, low, 4.0).unwrap())
        .to_vec();
    let sum = |of: &dyn Fn(Var) -> Expr| x.iter().fold(Expr::from(0.0), |s, &x| s + of(x));
    m.add_constraint(9.5, sum(&|x| x.pow(2.0)), INF).unwrap();
    m.add_constraint(-5.0, sum(&|x| (4.0 - 1.0 * x).pow(2.0)), INF)
        .unwrap();
    m.set_objective(Sense::Minimize, sum(&|x| x.pow(2.0)))
        .unwrap();
    let model = plain(&m);
    assert_eq!(read(&model, None).unwrap().kinds.len(), 1);
    // One list for all three, so that there is a bound and no point.
    let found = solve(&model, &options()).unwrap();
    assert_eq!(found.status, SolveStatus::Unresolved);
    assert!((found.bound.unwrap() - 10.0).abs() < 1e-6, "{found:?}");
    let found = crate::search_methods(&model, &options()).unwrap();
    assert_eq!(
        (found.status, found.objective),
        (SolveStatus::Optimal, Some(18.0))
    );
}
