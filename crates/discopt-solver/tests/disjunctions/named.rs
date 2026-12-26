//! Named cases with logic over them, and the other ways to write and search disjunctions.

use super::*;
use discopt_solver::{ChoiceOptions, Formula};

/// A formula over the places of a list of 0/1 variables, with its own idea of when it is true.
#[derive(Clone, Debug)]
enum Said {
    Is(usize),
    Not(Box<Said>),
    Two(usize, Box<Said>, Box<Said>),
    Count(usize, usize, Vec<Said>),
}

impl Said {
    fn new(r: &mut Random, n: usize, depth: usize) -> Said {
        let kind = if depth == 0 { 0 } else { r.int(0, 5) as usize };
        let inner = |r: &mut Random| Box::new(Said::new(r, n, depth - 1));
        match kind {
            0 => Said::Is(r.int(0, n as i64 - 1) as usize),
            1 => Said::Not(inner(r)),
            2..=4 => {
                let which = r.int(0, 4) as usize;
                Said::Two(which, inner(r), inner(r))
            }
            _ => {
                let of: Vec<Said> = (0..3).map(|_| *inner(r)).collect();
                Said::Count(r.int(0, 2) as usize, r.int(1, 2) as usize, of)
            }
        }
    }

    fn formula(&self, z: &[Var]) -> Formula {
        match self {
            Said::Is(k) => z[*k].into(),
            Said::Not(a) => !a.formula(z),
            Said::Two(which, a, b) => {
                let (a, b) = (a.formula(z), b.formula(z));
                match which {
                    0 => a & b,
                    1 => a | b,
                    2 => a ^ b,
                    3 => a.implies(b),
                    _ => a.equivalent(b),
                }
            }
            Said::Count(which, k, of) => {
                let of = of.iter().map(|a| a.formula(z));
                match which {
                    0 => Formula::at_least(*k, of),
                    1 => Formula::at_most(*k, of),
                    _ => Formula::exactly(*k, of),
                }
            }
        }
    }

    fn holds(&self, z: &[bool]) -> bool {
        match self {
            Said::Is(k) => z[*k],
            Said::Not(a) => !a.holds(z),
            Said::Two(which, a, b) => {
                let (a, b) = (a.holds(z), b.holds(z));
                [a && b, a || b, a != b, !a || b, a == b][*which]
            }
            Said::Count(which, k, of) => {
                let n = of.iter().filter(|a| a.holds(z)).count();
                [n >= *k, n <= *k, n == *k][*which]
            }
        }
    }
}

/// A sample whose cases have names, by the order of [`numbered`], some of them left out.
struct Named {
    sample: Sample,
    /// Whether the case with this number has its name.
    has: Vec<bool>,
    said: Vec<Said>,
    cost: Vec<f64>,
}

fn count(cases: &[Node]) -> usize {
    let inner = |n: &Node| n.1.iter().map(|c| count(c)).sum::<usize>();
    cases.iter().map(|n| 1 + inner(n)).sum::<usize>()
}

/// The cases as [`Case`]s; `next` is the number of the first one.
fn cases(all: &[Node], v: &[Var; 3], names: &[Option<Var>], next: &mut usize) -> Vec<Case> {
    let one = |node: &Node| {
        let own = names[*next];
        *next += 1;
        let c = (node.0.iter()).fold(Case::new(), |c, r| c.row(r.lower, body(r, v), r.upper));
        let c = own.into_iter().fold(c, |c, z| c.named(z));
        node.1
            .iter()
            .fold(c, |c, inner| c.either(cases(inner, v, names, next)))
    };
    all.iter().map(one).collect()
}

/// Every way to choose one case per group: the rows, and the numbers of the chosen cases.
fn choices(all: &[Node], next: &mut usize) -> Vec<(Vec<Row>, Vec<usize>)> {
    let mut out = Vec::new();
    for node in all {
        let mut own = vec![(node.0.clone(), vec![*next])];
        *next += 1;
        for inner in &node.1 {
            own = both(&own, &choices(inner, next));
        }
        out.extend(own);
    }
    out
}

type Way = (Vec<Row>, Vec<usize>);

fn both(a: &[Way], b: &[Way]) -> Vec<Way> {
    let with = |a: &Way| {
        let one = |b: &Way| ([&a.0[..], &b.0].concat(), [&a.1[..], &b.1].concat());
        b.iter().map(one).collect::<Vec<Way>>()
    };
    a.iter().flat_map(with).collect()
}

impl Named {
    fn new(seed: u64, k: u64, depth: usize, curves: usize) -> Self {
        let sample = Sample::new(seed + k, 2, depth, curves);
        let mut r = Random(seed + 977 * k);
        let n = sample.all.iter().map(|c| count(c)).sum::<usize>();
        // All cases with a name, or most.
        let has: Vec<bool> = (0..n).map(|_| k % 3 != 2 || !r.one_in(4)).collect();
        Named {
            said: (0..2).map(|_| Said::new(&mut r, n + 1, 2)).collect(),
            cost: (0..=n).map(|_| r.int(-2, 2) / 2.0).collect(),
            has,
            sample,
        }
    }

    /// The model, its variables, the names of the cases per disjunction that are not in
    /// another one, and whether each of these has one. With `combined` the disjunctions are one.
    fn model(&self, combined: bool) -> (Model, Vec<Var>, Vec<Vec<Var>>, bool) {
        let (mut m, v) = self.sample.bare();
        let mut disjunctions = Vec::new();
        let z: Vec<Var> = (self.cost.iter())
            .map(|_| m.add_var(Integer, 0.0, 1.0).unwrap())
            .collect();
        // A name that no case has is held at 0; the last variable is free.
        let names: Vec<Option<Var>> = (self.has.iter().zip(&z))
            .map(|(has, z)| has.then_some(*z))
            .collect();
        for (has, &z) in self.has.iter().zip(&z) {
            if !has {
                m.add_constraint(0.0, z, 0.0).unwrap();
            }
        }
        let mut next = 0;
        let (mut top, mut whole) = (Vec::new(), true);
        for all in &self.sample.all {
            let mut own = Vec::new();
            let mut at = next;
            for node in all {
                own.extend(names[at]);
                at += count(std::slice::from_ref(node));
            }
            whole &= own.len() == all.len();
            top.push(own);
            let own = cases(all, &v, &names, &mut next);
            disjunctions.push(m.add_disjunction(own).unwrap());
        }
        if combined {
            m.combine_disjunctions(&disjunctions, 1000).unwrap();
        }
        for said in &self.said {
            m.add_logic(said.formula(&z)).unwrap();
        }
        let cost = z.iter().zip(&self.cost).map(|(&z, &c)| c * z).sum::<Expr>();
        let sense = if self.sample.most { Maximize } else { Minimize };
        m.set_objective(sense, body(&self.sample.goal, &v) + cost)
            .unwrap();
        (m, [&v[..], &z].concat(), top, whole)
    }

    fn best(&self) -> Option<f64> {
        let sign = if self.sample.most { -1.0 } else { 1.0 };
        let mut next = 0;
        let mut all: Vec<Way> = vec![Default::default()];
        for cases in &self.sample.all {
            all = both(&all, &choices(cases, &mut next));
        }
        let mut best = INF;
        for (rows, chosen) in all {
            let mut cheapest = INF;
            for free in [false, true] {
                let mut z: Vec<bool> = (0..self.has.len())
                    .map(|k| self.has[k] && chosen.contains(&k))
                    .collect();
                z.push(free);
                if self.said.iter().all(|s| s.holds(&z)) {
                    let cost = z.iter().zip(&self.cost).filter(|t| *t.0).map(|t| t.1);
                    cheapest = cheapest.min(sign * cost.sum::<f64>());
                }
            }
            if cheapest < INF {
                let s = self.sample.model(Some(&rows)).0.solve().unwrap();
                // `Sample::model` has 1.5 in the objective.
                let value = s.objective.map_or(INF, |v| sign * (v - 1.5));
                best = best.min(value + cheapest);
            }
        }
        (best < INF).then_some(sign * best)
    }

    /// Whether the values of the names in `s` are those of a choice whose rows hold.
    fn keeps(&self, vars: &[Var], s: &Outcome) -> bool {
        let value = |k: usize| s.value(vars[k]).unwrap();
        let x = [value(0), value(1), value(2)];
        let z: Vec<bool> = (3..)
            .take(self.cost.len())
            .map(|k| value(k) > 0.5)
            .collect();
        let mut next = 0;
        let mut all: Vec<Way> = vec![Default::default()];
        for cases in &self.sample.all {
            all = both(&all, &choices(cases, &mut next));
        }
        let holds = |r: &Row| {
            let [a, b, c] = x;
            let curve = [
                0.0,
                0.5 * a * a + b * b,
                (0.5 * a).exp(),
                0.5 * a * b,
                2.0 * (a + c).sin(),
            ];
            let v = r.by[0] * a + r.by[1] * b + r.by[2] * c + curve[r.curve];
            v >= r.lower - 1e-4 && v <= r.upper + 1e-4
        };
        self.said.iter().all(|s| s.holds(&z))
            && all.iter().any(|(rows, chosen)| {
                rows.iter().all(holds)
                    && (0..self.has.len()).all(|k| z[k] == (self.has[k] && chosen.contains(&k)))
            })
    }
}

/// Every method that proves, on the same models with names and logic.
fn honoured(seed: u64, count: u64, curves: usize, ways: &[&str]) -> u64 {
    let (mut infeasible, mut compared, mut plain) = (0, 0, 0);
    for k in 0..count {
        let named = Named::new(seed, k, k as usize / 2 % 2, curves);
        let best = named.best();
        infeasible += u64::from(best.is_none());
        for &way in ways {
            let (mut m, vars, top, whole) = named.model(way == "combined");
            let s = match way {
                "cases" => m.solve_cases().unwrap(),
                "logic_oa" => m.solve_logic_oa().unwrap(),
                "search" => m.solve_case_search(true).unwrap(),
                "choices" | "local choices" => {
                    if !whole {
                        continue;
                    }
                    plain += 1;
                    let how = ChoiceOptions {
                        together: true,
                        local: way == "local choices",
                    };
                    m.solve_choice_search(&top, &how).unwrap()
                }
                "combined" => m.solve().unwrap(),
                how => {
                    m.set_option("disjunctions", how).unwrap();
                    m.solve().unwrap()
                }
            };
            let proves = !["search", "choices", "local choices"].contains(&way);
            let what = format!("sample {k} by {way}: {:?} {:?}", s.status, s.objective);
            compared += 1;
            if s.objective.is_some() {
                assert!(named.keeps(&vars, &s), "{what}");
            }
            let sign = if named.sample.most { -1.0 } else { 1.0 };
            match (best, s.objective) {
                (None, v) => {
                    assert_eq!(v, None, "{what}");
                    assert!(!proves || s.status == SolveStatus::Infeasible, "{what}");
                }
                (Some(best), Some(v)) => {
                    let tol = 3e-4 * best.abs().max(1.0);
                    assert!(sign * (v - best) >= -tol, "{what}, but {best}");
                    if proves {
                        assert_eq!(s.status, SolveStatus::Optimal, "{what}, {best}");
                        assert!((v - best).abs() <= tol, "{what}, {best}");
                        assert!(sign * s.bound.unwrap() <= sign * best + tol, "{what}");
                    } else {
                        assert_eq!(s.bound, None, "{what}");
                    }
                }
                (Some(best), None) => assert!(!proves, "{what}, but {best}"),
            }
        }
    }
    assert!(
        compared as u64 > count * (ways.len() as u64 - 1),
        "{compared}"
    );
    assert!(plain > 0 || !ways.contains(&"choices"));
    infeasible
}

#[test]
fn names_and_logic_hold_however_a_disjunction_is_written() {
    let ways = [
        "big_m",
        "multiple_big_m",
        "hull",
        "whole_hull",
        "split",
        "combined",
    ];
    let none = honoured(1000, 6, 0, &ways) + honoured(1110, 2, 4, &ways);
    assert!((1..8).contains(&none), "{none}");
}

#[test]
fn names_and_logic_hold_in_the_searches() {
    let ways = ["cases", "logic_oa", "search", "choices", "local choices"];
    let none = honoured(1200, 8, 0, &ways) + honoured(1300, 5, 4, &ways);
    assert!((1..8).contains(&none), "{none}");
}

#[test]
fn a_whole_hull_agrees_with_every_choice() {
    written("whole_hull", 800);
    // All curves there are, with nested cases.
    let samples = (0..4).map(|k| Sample::new(830 + k, 1, k as usize % 2, 4));
    let solve = |m: &mut Model, _: &[Constr]| {
        m.set_option("disjunctions", "whole_hull").unwrap();
        m.solve().unwrap()
    };
    agree(samples, solve, true);
}

#[test]
fn rows_without_bounds_agree_with_every_choice() {
    let mut none = 0;
    for (how, seed) in [("products", 900), ("weights", 930)] {
        // The weights get slow with the number of ways to take a row from each case.
        let (curved, depth, n) = if how == "products" {
            (3, 1, 8)
        } else {
            (2, 0, 4)
        };
        let linear = (0..n).map(|k| Sample::new(140 + k, 2, depth, 0));
        let samples = (0..curved).map(|k| small(seed, k)).chain(linear);
        let solve = |m: &mut Model, _: &[Constr]| {
            m.set_option("disjunctions", how).unwrap();
            m.solve().unwrap()
        };
        none += agree(samples, solve, true)[1];
    }
    assert!((1..8).contains(&none), "{none}");
}

/// The same function in every encoding, at points and as something to optimise over.
#[test]
fn every_encoding_is_the_same_piecewise_function() {
    use discopt_solver::Piecewise::{Disaggregated, Incremental, Log, Sos2};
    let mut r = Random(77);
    let (mut compared, mut refused) = (0, 0);
    for k in 0..9usize {
        // Far from 0 too.
        let (n, far) = (2 + k % 6, [0.0, 1e6][k % 2]);
        let mut at = far - 3.0;
        let points: Vec<(f64, f64)> = (0..n)
            .map(|_| {
                at += r.int(1, 6) / 2.0;
                (at, 100.0 * far + r.int(-9, 9))
            })
            .collect();
        let value = |x: f64| {
            let s = points.windows(2).position(|p| x <= p[1].0).unwrap();
            let [a, b] = [points[s], points[s + 1]];
            a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
        };
        let (first, last) = (points[0].0, points[n - 1].0);
        let slope = r.int(-3, 3) / 2.0;
        // The best of `f(x) + slope x` is at a point; of its square to a target not always.
        let ends = points.iter().map(|p| p.1 + slope * (p.0 - far));
        let best = ends.fold(-INF, f64::max);
        for how in [Sos2, Log, Disaggregated, Incremental] {
            let mut m = Model::new();
            let x = m.add_var(Continuous, far - 9.0, far + 40.0).unwrap();
            let y = m.add_piecewise(2.0 * x - x, &points, how).unwrap();
            m.set_objective(Maximize, y + slope * (x - far)).unwrap();
            let s = m.solve().unwrap();
            let near = |a: f64, b: f64| (a - b).abs() <= 2e-6 * b.abs().max(1.0);
            assert!(near(s.objective.unwrap(), best), "{k} {how:?}: {best}");
            for part in 0..4 {
                let at = first + (last - first) * f64::from(part) / 3.0;
                m.set_bounds(x, at, at).unwrap();
                let s = m.solve().unwrap();
                let v = s.value(y).unwrap();
                assert!((v - value(at)).abs() < 1e-4, "{k} {how:?} at {at}: {v}");
                compared += 1;
            }
            m.set_bounds(x, last + 0.5, last + 1.0).unwrap();
            assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
        }
    }
    let mut m = Model::new();
    let x = m.add_var(Continuous, 0.0, 1.0).unwrap();
    for points in [
        &[(0.0, 1.0)][..],
        &[(0.0, 1.0), (0.0, 2.0)],
        &[(0.0, 1.0), (1.0, f64::NAN)],
    ] {
        refused += usize::from(m.add_piecewise(x, points, Log).is_err());
    }
    assert_eq!((compared, refused), (144, 3));
}

#[test]
fn pieces_agree_with_every_choice() {
    use discopt_solver::PieceOptions;
    let samples = (0..4).map(|k| Sample::new(1500 + k, 2, 0, 4));
    let solve = |m: &mut Model, _: &[Constr]| {
        // Few pieces a round and few rounds have a valid bound too.
        let few = PieceOptions { rounds: 2, cuts: 1 };
        let early = m.solve_by_pieces(&few).unwrap();
        let s = m.solve_by_pieces(&PieceOptions::default()).unwrap();
        if let (Some(v), Some(b)) = (s.objective, early.bound) {
            assert!(b <= v + 1e-6 * v.abs().max(1.0), "{b} {v}");
        }
        s
    };
    let [all, infeasible, _] = agree(samples, solve, true);
    assert_eq!((all, infeasible), (4, 0));

    // Without a solution, by a product of continuous and of whole variables.
    for (kind, side) in [(Continuous, 6.5), (Integer, 5.0)] {
        let mut m = Model::new();
        let x = m.add_var(kind, 0.0, 4.0).unwrap();
        let y = m.add_var(kind, 1.0, 4.0).unwrap();
        m.add_constraint(side, x * y, side).unwrap();
        m.set_objective(Minimize, x + y).unwrap();
        m.add_constraint(-INF, x + y, 5.0).unwrap();
        let s = m.solve_by_pieces(&PieceOptions::default()).unwrap();
        assert_eq!((s.status, s.objective), (SolveStatus::Infeasible, None));
    }
    // An argument without an end is not cut, and nothing is claimed.
    let mut m = Model::new();
    let x = m.add_var(Continuous, -INF, INF).unwrap();
    let y = m.add_var(Continuous, -INF, INF).unwrap();
    m.add_constraint(1.0, x * y, 1.0).unwrap();
    m.set_objective(Minimize, x.pow(2.0) + y.pow(2.0)).unwrap();
    let s = m.solve_by_pieces(&PieceOptions::default()).unwrap();
    assert_eq!(s.status, SolveStatus::Unresolved);
    assert!(s.bound.is_none_or(|b| b <= 2.0));
}
