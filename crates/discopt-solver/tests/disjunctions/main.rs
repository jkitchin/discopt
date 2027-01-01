//! The methods for disjunctions, each against a solve per way to choose the cases, on random
//! small models.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Continuous, Integer};
use discopt_solver::{Case, Constr, Expr, Model, ModelError, Outcome, SolveStatus, Var};

mod named;

const INF: f64 = f64::INFINITY;

/// `lower <= a x + b y + c z + curve <= upper`
#[derive(Clone, Copy)]
struct Row {
    lower: f64,
    by: [f64; 3],
    curve: usize,
    upper: f64,
}

/// A case: its rows, and disjunctions with it.
#[derive(Clone)]
struct Node(Vec<Row>, Vec<Vec<Node>>);

struct Random(u64);

impl Random {
    fn int(&mut self, lo: i64, hi: i64) -> f64 {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((self.0 >> 33) as i64) % (hi - lo + 1)) as f64
    }

    fn one_in(&mut self, n: i64) -> bool {
        self.int(1, n) == 1.0
    }

    /// Curved rows are of the first `curves` kinds.
    fn row(&mut self, curves: usize) -> Row {
        let by = [self.int(-2, 2), self.int(-2, 2), self.int(-1, 1)];
        if curves > 0 && self.one_in(2) {
            let curve = self.int(1, curves as i64) as usize;
            let upper = self.int(-1, 6);
            let lower = if self.one_in(5) { upper - 3.0 } else { -INF };
            return Row {
                lower,
                by,
                curve,
                upper,
            };
        }
        let lower = self.int(-7, 7);
        let upper = [INF, lower, lower + 2.0][self.int(0, 2) as usize];
        Row {
            lower,
            by,
            curve: 0,
            upper,
        }
    }

    fn node(&mut self, depth: usize, curves: usize) -> Node {
        let rows = (0..self.int(1, 2) as usize)
            .map(|_| self.row(curves))
            .collect();
        let deeper = depth > 0 && self.one_in(2);
        let within = (0..usize::from(deeper)).map(|_| self.cases(depth - 1, curves));
        Node(rows, within.collect())
    }

    fn cases(&mut self, depth: usize, curves: usize) -> Vec<Node> {
        let count = self.int(2, 3) as usize;
        (0..count).map(|_| self.node(depth, curves)).collect()
    }
}

fn body(r: &Row, v: &[Var; 3]) -> Expr {
    let [x, y, z] = *v;
    let linear = r.by[0] * x + r.by[1] * y + r.by[2] * z;
    match r.curve {
        0 => linear,
        1 => linear + 0.5 * x.pow(2.0) + y.pow(2.0),
        2 => linear + (0.5 * x).exp(),
        3 => linear + 0.5 * x * y,
        _ => linear + 2.0 * (x + z).sin(),
    }
}

fn case(node: &Node, v: &[Var; 3]) -> Case {
    let rows = (node.0.iter()).fold(Case::new(), |c, r| c.row(r.lower, body(r, v), r.upper));
    (node.1.iter()).fold(rows, |c, within| {
        c.either(within.iter().map(|n| case(n, v)).collect())
    })
}

/// The rows of every way to choose.
fn ways(all: &[Vec<Node>]) -> Vec<Vec<Row>> {
    let mut out = vec![Vec::new()];
    for cases in all {
        let mut own = Vec::new();
        for node in cases {
            for more in ways(&node.1) {
                own.push([node.0.clone(), more].concat());
            }
        }
        out = (out.iter())
            .flat_map(|a| own.iter().map(move |b| [a.clone(), b.clone()].concat()))
            .collect();
    }
    out
}

/// A random model: bounds, rows and an objective that are always there, and disjunctions.
struct Sample {
    all: Vec<Vec<Node>>,
    always: Row,
    goal: Row,
    most: bool,
}

impl Sample {
    fn new(seed: u64, disjunctions: usize, depth: usize, curves: usize) -> Self {
        let mut r = Random(seed);
        Sample {
            all: (0..disjunctions).map(|_| r.cases(depth, curves)).collect(),
            always: Row {
                lower: -INF,
                upper: r.int(2, 9),
                ..r.row(curves)
            },
            goal: r.row(curves.min(2)),
            most: curves == 0 && r.one_in(2),
        }
    }

    /// The model without the disjunctions, and its variables.
    fn bare(&self) -> (Model, [Var; 3]) {
        let mut m = Model::new();
        let v = [
            m.add_var(Continuous, -4.0, 4.0).unwrap(),
            m.add_var(Continuous, -3.0, 4.0).unwrap(),
            m.add_var(Integer, -2.0, 3.0).unwrap(),
        ];
        let sense = if self.most { Maximize } else { Minimize };
        m.set_objective(sense, body(&self.goal, &v) + 1.5).unwrap();
        let r = &self.always;
        m.add_constraint(r.lower, body(r, &v), r.upper).unwrap();
        (m, v)
    }

    fn model(&self, rows: Option<&[Row]>) -> (Model, Vec<Constr>) {
        let ((mut m, v), mut disjunctions) = (self.bare(), Vec::new());
        match rows {
            Some(rows) => {
                for r in rows {
                    m.add_constraint(r.lower, body(r, &v), r.upper).unwrap();
                }
            }
            None => {
                for cases in &self.all {
                    let cases = cases.iter().map(|n| case(n, &v)).collect();
                    disjunctions.push(m.add_disjunction(cases).unwrap());
                }
            }
        }
        (m, disjunctions)
    }

    /// The best objective over all ways to choose; `None` if there is none.
    fn best(&self) -> Option<f64> {
        let sign = if self.most { -1.0 } else { 1.0 };
        let mut best = INF;
        for rows in ways(&self.all) {
            let s = self.model(Some(&rows)).0.solve().unwrap();
            match s.objective {
                Some(v) => {
                    assert_eq!(s.status, SolveStatus::Optimal);
                    best = best.min(sign * v);
                }
                None => assert_eq!(s.status, SolveStatus::Infeasible),
            }
        }
        (best < INF).then_some(sign * best)
    }
}

/// Solve samples by `by` and compare; at least two and not all must be infeasible.
fn agree(
    samples: impl Iterator<Item = Sample>,
    by: impl Fn(&mut Model, &[Constr]) -> Outcome,
    exact: bool,
) -> [usize; 3] {
    let (mut all, mut infeasible, mut hit) = (0, 0, 0);
    for (k, sample) in samples.enumerate() {
        let best = sample.best();
        let (mut m, disjunctions) = sample.model(None);
        let s = by(&mut m, &disjunctions);
        let sign = if sample.most { -1.0 } else { 1.0 };
        all += 1;
        match (best, s.objective) {
            (None, found) => {
                infeasible += 1;
                assert_eq!(found, None, "sample {k}");
                let said = if exact {
                    SolveStatus::Infeasible
                } else {
                    SolveStatus::Unresolved
                };
                assert_eq!(s.status, said, "sample {k}");
            }
            (Some(best), Some(v)) => {
                let tol = 3e-4 * best.abs().max(1.0);
                assert!(
                    sign * v >= sign * best - tol,
                    "sample {k}: {v}, but {best} is best"
                );
                hit += usize::from((v - best).abs() <= tol);
                if exact {
                    assert!((v - best).abs() <= tol, "sample {k}: {v} is not {best}");
                    assert_eq!(s.status, SolveStatus::Optimal, "sample {k}");
                    let bound = s.bound.unwrap();
                    assert!(
                        (bound - best).abs() <= tol,
                        "sample {k}: bound {bound}, {best}"
                    );
                } else {
                    assert_eq!((s.status, s.bound), (SolveStatus::Feasible, None));
                }
            }
            (Some(best), None) => assert!(!exact, "sample {k}: no point, but {best}"),
        }
    }
    [all, infeasible, hit]
}

#[test]
fn logic_oa_agrees_with_every_choice() {
    let linear = (0..9).map(|k| Sample::new(100 + k, 2, 1, 0));
    let curved = (0..9).map(|k| Sample::new(200 + k, 1 + k as usize % 2, 1, 4));
    let hull = std::cell::Cell::new(false);
    let [all, infeasible, _] = agree(
        linear.chain(curved),
        |m, _| {
            hull.set(!hull.get());
            m.set_option("disjunctions", if hull.get() { "hull" } else { "big_m" })
                .unwrap();
            m.solve_logic_oa().unwrap()
        },
        true,
    );
    assert!(
        all == 18 && (2..10).contains(&infeasible),
        "{infeasible} of {all}"
    );
}

/// Rows without a bound, an objective without an end, and models with an odd shape.
#[test]
fn logic_oa_at_the_edges() {
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, 0.0, INF).unwrap();
    m.set_objective(Minimize, x + y).unwrap();
    assert_eq!(m.solve_logic_oa().unwrap().status, SolveStatus::Unbounded);
    m.add_disjunction(vec![
        Case::new().row(3.0, x, INF),
        Case::new().row(-INF, (-x).exp(), 2.0).row(-INF, -y, -1.0),
    ])
    .unwrap();
    let s = m.solve_logic_oa().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!((s.objective.unwrap() - 1.0 + 2f64.ln()).abs() < 1e-3);
    // The better case has no end.
    m.add_disjunction(vec![
        Case::new().row(0.0, x, INF),
        Case::new().either(vec![]),
    ])
    .unwrap();
    assert!((m.solve_logic_oa().unwrap().objective.unwrap() - 1.0).abs() < 1e-3);
    m.add_disjunction(vec![Case::new().row(-INF, x, -5.0)])
        .unwrap();
    assert_eq!(m.solve_logic_oa().unwrap().status, SolveStatus::Infeasible);
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    m.set_objective(Minimize, x).unwrap();
    m.add_disjunction(vec![
        Case::new().row(3.0, x, INF),
        Case::new().row(-INF, x, 0.0),
    ])
    .unwrap();
    assert_eq!(m.solve_logic_oa().unwrap().status, SolveStatus::Unbounded);
}

/// Without its disjunctions each of these goes down for ever, from a point that is in a case of
/// each, and the first two end at the lower sides of the cases. They were called unbounded.
#[test]
fn a_direction_without_an_end_may_leave_a_case() {
    for (least, best) in [(-5.0, Some(-11.0)), (1.0, Some(1.0)), (-INF, None)] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -INF, 10.0).unwrap();
        let y = m.add_var(Continuous, -INF, INF).unwrap();
        m.add_constraint(-1.0, x - y, 1.0).unwrap();
        m.add_either(vec![
            vec![(least, x.into(), INF)],
            vec![(least + 2.0, x.into(), 7.0)],
        ])
        .unwrap();
        m.set_objective(Minimize, x + y).unwrap();
        let s = m.solve_logic_oa().unwrap();
        let Some(best) = best else {
            assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
            continue;
        };
        assert_eq!(s.status, SolveStatus::Optimal, "{best}: {s:?}");
        assert!((s.objective.unwrap() - best).abs() < 1e-6, "{best}: {s:?}");
        assert!(s.bound.unwrap() <= best, "{best}: {s:?}");
    }
}

#[test]
fn a_case_search_finds_points_and_claims_nothing_more() {
    let mut hits = 0;
    for together in [false, true] {
        let samples = (0..8).map(|k| Sample::new(300 + k, 2, k as usize % 2, 4 * (k as usize % 2)));
        let [all, infeasible, hit] = agree(
            samples,
            |m, _| m.solve_case_search(together).unwrap(),
            false,
        );
        assert!(all == 8 && infeasible < 6, "{infeasible}");
        hits += hit;
    }
    assert!(hits >= 7, "{hits}");
}

/// Sizes in order: the search walks to the best one, from the start it is given.
#[test]
fn a_case_search_walks_along_the_cases() {
    let mut m = Model::new();
    let size = m.add_var(Continuous, 0.0, 30.0).unwrap();
    let place = m.add_var(Continuous, 0.0, 30.0).unwrap();
    for v in [size, place] {
        let at = |k: i32| Case::new().row(k as f64, v, k as f64);
        m.add_disjunction((0..30).map(at).collect()).unwrap();
    }
    // One long valley along `size = place`: a single step up is worse, both are better.
    m.set_objective(Minimize, 9.0 * (size - place).pow(2.0) - size - place)
        .unwrap();
    m.set_start(&[(size, 3.0), (place, 3.0)]).unwrap();
    let single = m.solve_case_search(false).unwrap();
    assert_eq!(
        (single.value(size), single.objective),
        (Ok(3.0), Some(-6.0))
    );
    let both = m.solve_case_search(true).unwrap();
    assert_eq!((both.value(size), both.objective), (Ok(29.0), Some(-58.0)));
    assert_eq!((both.status, both.bound), (SolveStatus::Feasible, None));
}

/// One or two disjunctions, with others inside or not, with no, convex or any curves.
fn small(seed: u64, k: u64) -> Sample {
    let (count, depth) = (1 + k as usize % 2, k as usize / 2 % 2);
    Sample::new(seed + k, count, depth, [0, 2, 4][k as usize % 3])
}

/// Every way to write disjunctions as rows, on models whose curves are convex and on any.
fn written(how: &str, seed: u64) {
    let samples = (0..9).map(|k| small(seed, k));
    let solve = |m: &mut Model, _: &[Constr]| {
        m.set_option("disjunctions", how).unwrap();
        m.solve().unwrap()
    };
    let [_, infeasible, _] = agree(samples, solve, true);
    assert!(infeasible < 7, "{infeasible}");
}

#[test]
fn hull_rows_agree_with_every_choice() {
    written("hull", 400);
}

#[test]
fn split_rows_agree_with_every_choice() {
    written("split", 500);
}

#[test]
fn a_big_m_per_case_agrees_with_every_choice() {
    written("multiple_big_m", 600);
}

#[test]
fn combined_disjunctions_have_the_same_solutions() {
    let combined = std::cell::Cell::new(0);
    let samples =
        (0..6).map(|k| Sample::new(700 + k, 2, k as usize % 2, [0, 2, 4][k as usize % 3]));
    let solve = |m: &mut Model, all: &[Constr]| {
        let whole = m.combine_disjunctions(all, 100).unwrap();
        assert!(matches!(
            m.combine_disjunctions(&[whole, whole], 100),
            Err(ModelError::NotCombined(_))
        ));
        combined.set(combined.get() + 1);
        m.set_option("disjunctions", ["big_m", "hull"][combined.get() % 2])
            .unwrap();
        m.solve().unwrap()
    };
    agree(samples, solve, true);
    assert_eq!(combined.get(), 6);
}
