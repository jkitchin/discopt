//! Made-up facilities in five ways of writing against every set of open ones, bounds against samples, and
//! look-alikes.

use super::*;
use crate::nodes_tests::whole as plain;
use crate::{Expr, Model, ObjectiveSense as Sense, Var};
use discopt_core::expr::VarType::{Binary, Continuous};

const INF: f64 = f64::INFINITY;

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) % n as u64) as usize
    }

    fn from(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.below(1 << 20) as f64 / f64::from(1 << 20)
    }
}

fn options(threads: usize) -> SolveOptions {
    SolveOptions {
        time_limit: Some(std::time::Duration::from_secs(120)),
        rel_gap: 1e-7,
        abs_gap: 1e-7,
        threads,
        ..Default::default()
    }
}

/// Where the squares stand.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Goal,
    /// A column above the square.
    Above,
    /// The same, times the facility.
    Cone,
}

#[derive(Clone, Copy, Debug)]
struct Form {
    facilities: usize,
    customers: usize,
    way: Way,
    large: bool,
    /// A cost for each unit as well, and factors in the rows of the customers.
    lines: bool,
    /// Each facility gives at most so much to one customer.
    most: f64,
    /// An offer that needs no facility.
    other: bool,
    /// At most so many facilities.
    count: Option<usize>,
    /// "at least" in the place of "equal".
    least: bool,
}

/// The cheapest way for one customer to get `wants`, by the price, without the code under test: the sorted
/// points where a share starts or ends.
fn served(wants: f64, of: &[(f64, f64, f64)]) -> f64 {
    let take = |m: f64| {
        of.iter()
            .map(move |&(q, p, u)| ((m - p) / (2.0 * q)).clamp(0.0, u))
    };
    let mut ends: Vec<f64> = of
        .iter()
        .flat_map(|&(q, p, u)| [p, p + 2.0 * q * u])
        .collect();
    ends.sort_by(f64::total_cmp);
    let Some(k) = ends
        .iter()
        .position(|&m| take(m).sum::<f64>() >= wants - 1e-12)
    else {
        return INF;
    };
    let (a, b) = (ends[k.max(1) - 1], ends[k]);
    let (low, high) = (take(a).sum::<f64>(), take(b).sum::<f64>());
    let m = if high > low {
        a + (b - a) * (wants - low) / (high - low)
    } else {
        b
    };
    take(m)
        .zip(of)
        .map(|(r, &(q, p, _))| q * r * r + p * r)
        .sum()
}

/// The model, and its best value by every set of open facilities.
fn made(form: Form, dice: &mut Dice) -> (Model, f64) {
    let (m, n) = (form.facilities, form.customers);
    let sign = if form.large { -1.0 } else { 1.0 };
    let fixed: Vec<f64> = (0..m).map(|_| dice.from(0.5, 9.0)).collect();
    let mut model = Model::new();
    let y: Vec<Var> = (0..m)
        .map(|_| model.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let mut goal = Expr::from(2.5 * sign);
    for (&f, &y) in fixed.iter().zip(&y) {
        goal += sign * f * y;
    }
    let mut all: Vec<(f64, Vec<(f64, f64, f64)>)> = Vec::new();
    for _ in 0..n {
        let wants = if form.lines { dice.from(0.5, 2.0) } else { 1.0 };
        let (mut row, mut of) = (Expr::from(0.0), Vec::new());
        for i in 0..m + usize::from(form.other) {
            let (q, p) = (
                dice.from(0.5, 30.0),
                if form.lines { dice.from(0.0, 5.0) } else { 0.0 },
            );
            let weight = if form.lines { dice.from(0.5, 2.0) } else { 1.0 };
            let x = model
                .add_var(Continuous, 0.0, if i == m { 0.3 } else { INF })
                .unwrap();
            row += weight * x;
            if i < m {
                model
                    .add_constraint(-INF, x - form.most * y[i], 0.0)
                    .unwrap();
            }
            goal += sign * p * x;
            match form.way {
                Way::Goal => goal += sign * q * x.pow(2.0),
                Way::Above | Way::Cone => {
                    let t = model.add_var(Continuous, 0.0, INF).unwrap();
                    let side = if form.way == Way::Cone && i < m {
                        t * y[i]
                    } else {
                        1.0 * t
                    };
                    model
                        .add_constraint(-INF, 2.0 * x * x - 2.0 * side, 0.0)
                        .unwrap();
                    goal += sign * q * t;
                }
            }
            // By what the customer gets, not by the column.
            let most = if i == m { 0.3 } else { form.most };
            of.push((q / (weight * weight), p / weight, most * weight));
        }
        model
            .add_constraint(wants, row, if form.least { INF } else { wants })
            .unwrap();
        all.push((wants, of));
    }
    if let Some(count) = form.count {
        let sum = y.iter().fold(Expr::from(0.0), |s, &y| s + y);
        model.add_constraint(-INF, sum, count as f64).unwrap();
    }
    let sense = if form.large {
        Sense::Maximize
    } else {
        Sense::Minimize
    };
    model.set_objective(sense, goal).unwrap();
    let mut best = INF;
    for set in 0..1usize << m {
        if form.count.is_some_and(|c| set.count_ones() as usize > c) {
            continue;
        }
        let open = |i: usize| i == m || set >> i & 1 == 1;
        let cost: f64 = (0..m).filter(|&i| open(i)).map(|i| fixed[i]).sum();
        let each = all.iter().map(|(wants, of)| {
            let of: Vec<_> = (0..of.len()).filter(|&i| open(i)).map(|i| of[i]).collect();
            served(*wants, &of)
        });
        best = best.min(cost + each.sum::<f64>());
    }
    (model, sign * (best + 2.5))
}

fn form(dice: &mut Dice) -> Form {
    let facilities = 2 + dice.below(7);
    Form {
        facilities,
        customers: 1 + dice.below(8),
        way: [Way::Goal, Way::Above, Way::Cone][dice.below(3)],
        large: dice.below(2) == 0,
        lines: dice.below(2) == 0,
        most: [1.0, 1.0, 0.4, 3.0][dice.below(4)],
        other: dice.below(3) == 0,
        count: (dice.below(3) == 0).then(|| 1 + dice.below(facilities)),
        least: dice.below(3) == 0,
    }
}

#[test]
fn the_best_of_every_set_of_open_facilities_is_found_and_proved() {
    let mut dice = Dice(41);
    let (mut solved, mut none, mut split) = (0, 0, 0);
    for case in 0..400 {
        let form = form(&mut dice);
        let (m, best) = made(form, &mut dice);
        let model = plain(&m);
        let found = solve(&model, &options(1)).unwrap_or_else(|| panic!("{case} {form:?}"));
        if best.is_infinite() {
            assert_eq!(found.status, SolveStatus::Infeasible, "{case} {form:?}");
            none += 1;
            continue;
        }
        let (v, b) = (
            found.objective.unwrap_or(f64::NAN),
            found.bound.unwrap_or(f64::NAN),
        );
        let size = 1e-6 * (1.0 + best.abs());
        assert_eq!(
            found.status,
            SolveStatus::Optimal,
            "{case} {form:?} {v} {b} {best}"
        );
        assert!(
            (v - best).abs() <= size && (b - best).abs() <= size,
            "{case} {form:?} {v} {b} {best}"
        );
        solved += 1;
        split += usize::from(found.nodes > 3);
    }
    assert!(
        solved > 250 && none > 20 && split > 60,
        "{solved} {none} {split}"
    );
}

/// The bound of a box is below what every set of open facilities in it costs, for any prices.
#[test]
fn a_bound_holds_for_all_sets_of_its_box() {
    let mut dice = Dice(77);
    let mut seen = 0;
    for _ in 0..60 {
        let form = Form {
            large: false,
            ..form(&mut dice)
        };
        let (m, _) = made(form, &mut dice);
        let of = Problem::of(&plain(&m)).unwrap();
        let n = of.facilities.len();
        let ends: Vec<Ends> = (of.facilities.iter())
            .map(|f| match f {
                None => Ends::Open,
                Some(_) => [Ends::Closed, Ends::Open, Ends::Free, Ends::Free][dice.below(4)],
            })
            .collect();
        let price: Vec<f64> = (0..of.customers.len())
            .map(|_| dice.from(-5.0, 40.0))
            .collect();
        let held: Vec<f64> = (of.rules.iter())
            .map(|r| {
                let p = dice.from(-9.0, 9.0);
                // Only a side that is there has a price.
                match if p > 0.0 { r.high } else { r.low } {
                    side if side.is_finite() => p,
                    _ => 0.0,
                }
            })
            .collect();
        let (any, by) = of.bound(&price, &held, &ends);
        let mut node = Node {
            ends: ends.clone(),
            bound: f64::NEG_INFINITY,
            y: vec![0.5; n],
            by: Vec::new(),
            price,
        };
        of.relax(&mut node, NEVER, 10.0);
        for set in 0..1usize << n {
            let open: Vec<f64> = (0..n).map(|i| (set >> i & 1) as f64).collect();
            if !open
                .iter()
                .zip(&ends)
                .all(|(&y, e)| y >= e.low() && y <= e.high())
            {
                continue;
            }
            let cost = of.cost(&open, &mut vec![0.0; of.customers.len()]);
            assert!(any <= cost && node.bound <= cost, "{form:?}");
            for i in (0..n).filter(|&i| ends[i] == Ends::Free) {
                // At the end that costs more by the prices.
                if (open[i] > 0.5) == (by[i] > 0.0) {
                    assert!(
                        any + by[i].abs() <= cost + 1e-9 * (1.0 + cost.abs()),
                        "{form:?}"
                    );
                }
                if !node.by.is_empty() && (open[i] > 0.5) == (node.by[i] > 0.0) {
                    let least = node.bound + node.by[i].abs();
                    assert!(least <= cost + 1e-9 * (1.0 + cost.abs()), "{form:?}");
                }
            }
            seen += 1;
        }
    }
    assert!(seen > 500, "{seen}");
}

#[test]
fn the_search_is_the_same_for_any_number_of_threads() {
    let mut dice = Dice(5);
    let form = Form {
        facilities: 14,
        customers: 20,
        way: Way::Goal,
        large: false,
        lines: false,
        most: 1.0,
        other: false,
        count: Some(3),
        least: false,
    };
    let model = plain(&made(form, &mut dice).0);
    let all = [1, 2, 3].map(|threads| {
        let found = solve(&model, &options(threads)).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        (found.objective, found.bound, found.nodes, found.x)
    });
    assert!(all[0].2 > 20, "{}", all[0].2);
    assert!(all[0] == all[1] && all[0] == all[2]);
    // A search that is cut short leaves a bound that holds.
    for nodes in [1, 3, 9] {
        let short = SolveOptions {
            max_nodes: nodes,
            ..options(1)
        };
        let found = solve(&model, &short).unwrap();
        assert!(found.bound.unwrap() <= all[0].0.unwrap() && found.status != SolveStatus::Optimal);
    }
}

#[test]
fn other_models_are_left_alone() {
    let build = |kind: usize| {
        let mut m = Model::new();
        let y = [(); 3].map(|_| m.add_var(Binary, 0.0, 1.0).unwrap());
        let mut goal = 1.0 * y[0] + 2.0 * y[1] + 3.0 * y[2];
        for j in 0..2 {
            let x = [(); 3].map(|_| m.add_var(Continuous, 0.0, 1.0).unwrap());
            for i in 0..3 {
                m.add_constraint(-INF, x[i] - y[i], 0.0).unwrap();
                goal += (1.0 + (i + j) as f64) * x[i] * x[i];
            }
            m.add_constraint(1.0, x[0] + x[1] + x[2], 1.0).unwrap();
            match kind {
                // Customers that share something, a cost of two together, and none that is a square.
                1 if j == 1 => {
                    m.add_constraint(-INF, x[0] + 1.0 * x[1], 0.9).unwrap();
                }
                2 => goal += 0.1 * x[0] * x[1],
                3 if j == 1 => goal += -2.0 * x[0] * x[0],
                _ => {}
            }
        }
        m.set_objective(Sense::Minimize, goal).unwrap();
        solve(&plain(&m), &options(1)).is_some()
    };
    assert_eq!([0, 1, 2, 3].map(build), [true, false, false, false]);
}
