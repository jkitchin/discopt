//! What a decomposition can be told, and what it finds by itself: the coupling, `.dec`
//! files, and the options of branch and price, against whole solves and known answers.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{
    BlockPricer, Constr, DantzigWolfeOptions, Expr, Model, ModelError, ModelFile, Outcome,
    PricingAnswer, PricingBlock, PricingOracle, PricingProblem, RefusalKind, Restriction,
    RouteOracle, SolveStatus, Stabilization, Var,
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

const INF: f64 = f64::INFINITY;

/// A linear congruential generator, numbers in `0..1`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = (self.0)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }

    fn int(&mut self, lo: i32, hi: i32) -> f64 {
        (lo as f64 + self.next() * (hi - lo + 1) as f64).floor()
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for k in (1..v.len()).rev() {
            v.swap(k, self.int(0, k as i32) as usize);
        }
    }
}

fn agree(part: &Outcome, whole: &Outcome) {
    assert_eq!(part.status, whole.status, "{part:?} {whole:?}");
    if let (Some(a), Some(b)) = (part.objective, whole.objective) {
        let tol = 3e-4 * b.abs().max(1.0);
        assert!((a - b).abs() <= tol, "{a} is not {b}");
        assert!((part.bound.unwrap() - b).abs() <= tol, "{part:?} {b}");
    }
}

/// A linear row by variable number.
type Row = (f64, Vec<(usize, f64)>, f64);

/// Four blocks of knapsack rows over 0/1 variables and `links` rows over all of them, the
/// rows and variables in any order. The model, its rows, and which of them link.
fn hidden(seed: u64, links: usize) -> (Model, Vec<Constr>, Vec<Row>, Vec<bool>) {
    let mut r = Random(seed);
    let mut order: Vec<usize> = (0..24).collect();
    r.shuffle(&mut order);
    let mut rows: Vec<(Row, bool)> = Vec::new();
    for k in 0..4 {
        let own = &order[6 * k..6 * k + 6];
        for _ in 0..2 {
            let row = own.iter().map(|&j| (j, r.int(2, 9))).collect();
            rows.push(((-INF, row, r.int(12, 20)), false));
        }
    }
    for _ in 0..links {
        let some = (0..24).filter(|_| r.next() < 0.6);
        let some: Vec<usize> = some.collect();
        let row = some.iter().map(|&j| (j, r.int(1, 5))).collect();
        rows.push(((-INF, row, r.int(12, 18)), true));
    }
    r.shuffle(&mut rows);
    let mut m = Model::new();
    let x: Vec<Var> = (0..24)
        .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
        .collect();
    let mut handles = Vec::new();
    for ((lo, row, hi), _) in &rows {
        let body: Expr = row.iter().map(|&(j, a)| a * x[j]).sum();
        handles.push(m.add_constraint(*lo, body, *hi).unwrap());
    }
    let gain: Expr = x.iter().map(|&x| r.int(3, 20) * x).sum();
    m.set_objective(Maximize, gain).unwrap();
    let (rows, link) = rows.into_iter().unzip();
    (m, handles, rows, link)
}

/// The groups of 0..n that `sets` connect, counted by those with two members or more.
fn groups<'a>(n: usize, sets: impl Iterator<Item = Vec<usize>> + 'a) -> usize {
    let mut of: Vec<usize> = (0..n).collect();
    for s in sets {
        for &j in &s {
            let (a, b) = (of[s[0]], of[j]);
            of.iter_mut().filter(|v| **v == b).for_each(|v| *v = a);
        }
    }
    (0..n)
        .filter(|g| of.iter().filter(|v| *v == g).count() > 1)
        .count()
}

/// Every proposal leaves the blocks it says, the links that were put in are among them,
/// and branch and price on the best gives the optimum.
#[test]
fn coupling_rows_are_found() {
    let mut found_all = 0;
    for seed in 1..=6 {
        let (m, handles, rows, link) = hidden(seed, 1 + seed as usize % 2);
        let found = m.find_coupling().unwrap();
        assert!(!found.is_empty(), "seed {seed}");
        for s in &found {
            let on = |r: &Row| r.1.iter().map(|t| t.0).collect::<Vec<usize>>();
            let kept = (rows.iter().zip(&handles)).filter(|r| !s.linking.contains(r.1));
            assert_eq!(groups(24, kept.map(|r| on(r.0))), s.blocks.len());
            assert!(s.blocks.len() > 1 && (0.0..=1.0).contains(&s.score));
        }
        let best = &found[0].linking;
        found_all += usize::from((handles.iter().zip(&link)).all(|(c, l)| best.contains(c) == *l));
        if seed <= 3 {
            agree(&m.solve_dantzig_wolfe(best).unwrap(), &m.solve().unwrap());
        }
    }
    assert!(found_all >= 5, "{found_all} of 6");
}

/// A model of one dense row has no blocks to find, two models side by side need no
/// coupling, and a chain of stages is cut between them.
#[test]
fn coupling_of_none_all_and_stages() {
    let mut m = Model::new();
    let x: Vec<Var> = (0..6)
        .map(|_| m.add_var(Continuous, 0.0, 1.0).unwrap())
        .collect();
    let all: Expr = x.iter().map(|&x| 1.0 * x).sum();
    m.add_constraint(-INF, all.pow(2.0), 3.0).unwrap();
    assert!(m.find_coupling().unwrap().is_empty());
    assert!(Model::new().find_coupling().unwrap().is_empty());
    assert!(Model::new().find_first_stage().unwrap().is_empty());

    let mut m = Model::new();
    let mut stage: Vec<Vec<Var>> = Vec::new();
    let mut links = Vec::new();
    for t in 0..5 {
        let x: Vec<Var> = (0..3)
            .map(|_| m.add_var(Integer, 0.0, 9.0).unwrap())
            .collect();
        m.add_constraint(3.0, 2.0 * x[0] + 3.0 * x[1] + x[2], 11.0)
            .unwrap();
        m.add_constraint(-INF, x[0] - 2.0 * x[1] + 3.0 * x[2], 5.0)
            .unwrap();
        if t > 0 {
            // Curved, and a sum of one term per stage.
            let link = stage[t - 1][2].pow(2.0) - 1.0 * x[0];
            links.push(m.add_constraint(-INF, link, 4.0).unwrap());
        }
        stage.push(x);
    }
    let found = m.find_coupling().unwrap();
    let few = found
        .iter()
        .find(|s| s.linking.iter().all(|c| links.contains(c)));
    assert!(few.is_some_and(|s| s.blocks.len() > 1), "{found:?}");
    for c in links {
        m.delete_constraint(c).unwrap();
    }
    let found = m.find_coupling().unwrap();
    assert!(found[0].linking.is_empty() && found[0].blocks.len() == 5);
}

/// Sites, and customers that only share them.
#[test]
fn first_stages_are_found() {
    for (seed, kind) in [(1, Binary), (2, Continuous), (3, Continuous)] {
        let mut r = Random(seed);
        let mut m = Model::new();
        let open: Vec<Var> = (0..3).map(|_| m.add_var(kind, 0.0, 1.0).unwrap()).collect();
        let mut cost: Expr = open.iter().map(|&y| r.int(5, 20) * y).sum();
        for _ in 0..4 {
            let x: Vec<Var> = (0..3)
                .map(|_| m.add_var(Continuous, 0.0, 6.0).unwrap())
                .collect();
            for (&x, &y) in x.iter().zip(&open) {
                cost += r.int(1, 9) * x;
                m.add_constraint(-INF, x - r.int(3, 6) * y, 0.0).unwrap();
            }
            m.add_constraint(r.int(3, 8), x[0] + x[1] + x[2], INF)
                .unwrap();
        }
        m.set_objective(Minimize, cost).unwrap();
        let found = m.find_first_stage().unwrap();
        let mut first = found[0].linking.clone();
        first.sort_by_key(|v| open.iter().position(|o| o == v));
        assert_eq!((&first, found[0].blocks.len()), (&open, 4), "{kind:?}");
        agree(&m.solve_benders(&first).unwrap(), &m.solve().unwrap());
    }
}

#[test]
fn dec_files_come_back_and_wrong_ones_do_not() {
    let text = "min\n obj: a + 2 b + 3 c + d\nst\n one: a + b >= 1\n two: c + d >= 1\n \
                both: a + c >= 1\n free: b + d <= 2\nbounds\nbinary\n a b c d\nend\n";
    let file = ModelFile::from_lp(text).unwrap();
    let of = |name: &str| file.constraint(name).unwrap();
    let coupling = vec![of("both"), of("free")];
    let dec = file.to_dec(&coupling).unwrap();
    assert!(dec.contains("NBLOCKS\n2\n"), "{dec}");
    let mut back = file.from_dec(&dec).unwrap();
    back.sort_by_key(|c| coupling.iter().position(|o| o == c));
    assert_eq!(back, coupling);
    assert_eq!(file.from_dec("MASTERCONSS\nboth\n").unwrap(), [of("both")]);
    let wrong = [
        "MASTERCONSS\nbooth\n",
        "both\n",
        "NBLOCKS\n1\nBLOCK 1\none\ntwo\nfree\n",
        "NBLOCKS\n3\nBLOCK 1\none\nBLOCK 2\ntwo\nMASTERCONSS\nboth\nfree\n",
        "NBLOCKS\n2\nBLOCK 1\none\nBLOCK 2\ntwo\nboth\nMASTERCONSS\nfree\n",
        "BLOCK 1\none\nboth\nBLOCK 2\ntwo\nMASTERCONSS\nboth\nfree\n",
        "PRESOLVED\n1\nMASTERCONSS\nboth\n",
    ];
    for text in wrong {
        assert!(file.from_dec(text).is_err(), "{text}");
    }
    let mut same = ModelFile::from_lp(text).unwrap();
    same.constraints[0].0 = "two".into();
    assert!(same.to_dec(&[]).is_err());

    // Names of a family are one way to find it.
    let found = file.find_coupling().unwrap();
    assert!(found.iter().any(|s| s.linking.len() == 2));
    let best = file.model.solve_dantzig_wolfe(&found[0].linking).unwrap();
    assert_eq!(best.status, SolveStatus::Optimal);
    assert_eq!(best.objective, file.model.solve().unwrap().objective);
}

/// Jobs to machines, two of which are the same if `alike`, with a limit over all of them.
/// Infeasible if there is `much` to do.
fn jobs(seed: u64, alike: bool, much: bool) -> (Model, Vec<Constr>) {
    let mut r = Random(seed);
    let mut m = Model::new();
    let mut taken = vec![Expr::from(0.0); 5];
    let (mut cost, mut all) = (Expr::from(0.0), Expr::from(0.0));
    let mut row: Vec<[f64; 3]> = Vec::new();
    for k in 0..3 {
        if k != 1 || !alike {
            row = (0..5)
                .map(|_| [r.int(10, 30), r.int(5, 15), r.int(1, 6)])
                .collect();
        }
        let mut load = Expr::from(0.0);
        for (taken, [c, w, d]) in taken.iter_mut().zip(&row) {
            let x = m.add_var(Binary, 0.0, 1.0).unwrap();
            cost += *c * x;
            load += *w * x;
            all += *d * x;
            *taken += 1.0 * x;
        }
        m.add_constraint(-INF, load, if much { 14.0 } else { 23.0 })
            .unwrap();
    }
    m.set_objective(Minimize, cost).unwrap();
    let mut coupling: Vec<Constr> = (taken.into_iter())
        .map(|t| m.add_constraint(1.0, t, 1.0).unwrap())
        .collect();
    coupling.push(m.add_constraint(-INF, all, 17.0).unwrap());
    (m, coupling)
}

/// Counts of blocks that are the same: general integers, so that only sets of bounds or
/// boxes can split them.
fn counts(seed: u64) -> (Model, Vec<Constr>) {
    let mut r = Random(seed);
    let mut m = Model::new();
    let mut made = vec![Expr::from(0.0); 3];
    let mut cost = Expr::from(0.0);
    let width = [r.int(3, 5), r.int(4, 7), r.int(6, 9)];
    for _ in 0..3 {
        let used = m.add_var(Binary, 0.0, 1.0).unwrap();
        let x = [0; 3].map(|_| m.add_var(Integer, 0.0, 3.0).unwrap());
        cost += 10.0 * used;
        let load: Expr = x.iter().zip(width).map(|(&x, w)| w * x).sum();
        m.add_constraint(-INF, load - 14.0 * used, 0.0).unwrap();
        for (made, x) in made.iter_mut().zip(x) {
            *made += 1.0 * x;
            cost += 0.5 * x;
        }
    }
    m.set_objective(Minimize, cost).unwrap();
    let coupling = made
        .into_iter()
        .map(|t| m.add_constraint(r.int(1, 3), t, INF).unwrap())
        .collect();
    (m, coupling)
}

/// Items made with setups under one capacity per period.
fn lots(seed: u64) -> (Model, Vec<Constr>) {
    let mut r = Random(seed);
    let mut m = Model::new();
    let mut used = vec![Expr::from(0.0); 4];
    let mut cost = Expr::from(0.0);
    for _ in 0..3 {
        let mut stock = Expr::from(0.0);
        for (t, used) in used.iter_mut().enumerate() {
            let y = m.add_var(Binary, 0.0, 1.0).unwrap();
            let x = m.add_var(Continuous, 0.0, 30.0).unwrap();
            let s = m
                .add_var(Continuous, 0.0, if t == 3 { 0.0 } else { 30.0 })
                .unwrap();
            cost += r.int(10, 40) * y + r.int(1, 3) * s;
            m.add_constraint(-INF, x - 30.0 * y, 0.0).unwrap();
            let need = r.int(0, 9);
            m.add_constraint(need, stock + x - s, need).unwrap();
            stock = 1.0 * s;
            *used += 1.0 * x + 2.0 * y;
        }
    }
    m.set_objective(Minimize, cost).unwrap();
    let coupling = used
        .into_iter()
        .map(|u| m.add_constraint(-INF, u, 22.0).unwrap())
        .collect();
    (m, coupling)
}

fn all_options<'a>() -> Vec<DantzigWolfeOptions<'a>> {
    use Stabilization::*;
    let base = DantzigWolfeOptions::default;
    let mut out: Vec<DantzigWolfeOptions> = [None, InOut, BoxStep, Level, Subgradient]
        .map(|stabilization| DantzigWolfeOptions {
            stabilization,
            ..base()
        })
        .to_vec();
    out.push(DantzigWolfeOptions {
        cuts: true,
        ..base()
    });
    out.push(DantzigWolfeOptions {
        probing: true,
        ..base()
    });
    out.push(DantzigWolfeOptions {
        diving: true,
        ..base()
    });
    out.push(DantzigWolfeOptions {
        bound_sets: true,
        ..base()
    });
    out.push(DantzigWolfeOptions {
        hand_over: 1000,
        ..base()
    });
    out.push(DantzigWolfeOptions {
        cuts: true,
        probing: true,
        diving: true,
        bound_sets: true,
        stabilization: BoxStep,
        ..base()
    });
    out
}

/// No option changes an answer, on models of four kinds, some without a solution.
#[test]
fn options_do_not_change_answers() {
    let (mut infeasible, mut runs) = (0, 0);
    for (m, coupling) in [
        jobs(1, true, false),
        jobs(2, false, false),
        jobs(3, true, true),
        counts(4),
        counts(5),
        lots(6),
        lots(7),
    ] {
        let whole = m.solve().unwrap();
        infeasible += usize::from(whole.status == SolveStatus::Infeasible);
        for how in all_options() {
            let part = m.solve_dantzig_wolfe_with(&coupling, &how).unwrap();
            agree(&part, &whole);
            runs += 1;
        }
        // The Lagrangian bound is the same whichever way it is found.
        if let Some(value) = whole.objective {
            let plain = m.solve_lagrangian(&coupling).unwrap().bound.unwrap();
            for how in all_options().iter().take(5) {
                let bound = m
                    .solve_lagrangian_with(&coupling, how)
                    .unwrap()
                    .bound
                    .unwrap();
                assert!(bound <= value + 1e-6 && (bound - plain).abs() < 1e-2 * value.abs());
            }
        }
    }
    assert!(
        infeasible > 0 && infeasible < 4 && runs == 77,
        "{infeasible} {runs}"
    );
}

/// Every point of a block of a few integer variables, one by one. Claims `lie` more than it
/// found, and gives points that are none.
struct Every {
    lie: f64,
    calls: Mutex<usize>,
}

impl Every {
    fn new(lie: f64) -> Self {
        let calls = Mutex::new(0);
        Every { lie, calls }
    }
}

struct Points {
    all: Vec<Vec<f64>>,
    lie: f64,
}

impl PricingOracle for Every {
    fn read(&self, b: &PricingBlock) -> Option<Box<dyn BlockPricer>> {
        assert!(b.integer.iter().all(|i| *i) && b.nonlinear == 0);
        *self.calls.lock().unwrap() += 1;
        let mut all = vec![vec![]];
        for (lo, hi) in b.lower.iter().zip(&b.upper) {
            all = (all.iter())
                .flat_map(|x: &Vec<f64>| {
                    (*lo as i32..=*hi as i32).map(move |v| [&x[..], &[f64::from(v)]].concat())
                })
                .collect();
        }
        let sum = |x: &[f64], r: &[(usize, f64)]| r.iter().map(|&(t, a)| a * x[t]).sum::<f64>();
        all.retain(|x| (b.rows.iter()).all(|(lo, r, hi)| (*lo..=*hi).contains(&sum(x, r))));
        let lie = self.lie;
        Some(Box::new(Points { all, lie }))
    }
}

impl Points {
    fn open(&self, p: &PricingProblem) -> Vec<(f64, Vec<f64>)> {
        let sum = |x: &[f64], of: &[usize]| of.iter().map(|&t| x[t]).sum::<f64>();
        let value = |x: &Vec<f64>| {
            let ends = p.lower.iter().zip(p.upper);
            if !x.iter().zip(ends).all(|(x, (lo, hi))| lo <= x && x <= hi) {
                return None;
            }
            let mut cost: f64 = x.iter().zip(p.cost).map(|(x, c)| x * c).sum();
            for r in p.restrictions {
                match r {
                    Restriction::Apart(a, b) if sum(x, a) + sum(x, b) > 1.0 => return None,
                    Restriction::Together(a, b) if sum(x, a) != sum(x, b) => return None,
                    Restriction::TwoOfThree(of, price) => {
                        let all: f64 = of.iter().map(|o| sum(x, o)).sum();
                        cost += if all >= 2.0 { *price } else { 0.0 };
                    }
                    Restriction::Within(of, price) => {
                        let on = |&(t, up, v): &(usize, bool, f64)| (x[t] >= v) == up || x[t] == v;
                        cost += if of.iter().all(on) { *price } else { 0.0 };
                    }
                    _ => {}
                }
            }
            Some(cost)
        };
        let mut out: Vec<(f64, Vec<f64>)> = self
            .all
            .iter()
            .filter_map(|x| Some((value(x)?, x.clone())))
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }
}

impl BlockPricer for Points {
    fn price(&mut self, p: &PricingProblem) -> Option<PricingAnswer> {
        let open = self.open(p);
        let best = open.first().map_or(INF, |o| o.0);
        let mut points: Vec<Vec<f64>> = open.into_iter().take(2).map(|o| o.1).collect();
        if self.lie > 0.0 {
            points.remove(0); // what gives it away
        }
        points.push(vec![7.0; p.cost.len()]);
        Some(PricingAnswer {
            points,
            bound: Some(best + self.lie),
        })
    }

    fn list(&mut self, p: &PricingProblem, limit: f64, most: usize) -> Option<Vec<Vec<f64>>> {
        let open = self.open(p).into_iter().filter(|o| o.0 <= limit);
        let open: Vec<Vec<f64>> = open.map(|o| o.1).collect();
        (open.len() <= most).then_some(open)
    }
}

/// An oracle that is right gives the right answer, whatever else is on; one that claims too
/// much is found out.
#[test]
fn oracles_are_asked_and_checked() {
    let models = [
        jobs(1, true, false),
        jobs(3, true, true),
        jobs(8, false, false),
        counts(4),
        counts(9),
    ];
    let mut found_out = 0;
    for (m, coupling) in &models {
        let whole = m.solve().unwrap();
        let every = Every::new(0.0);
        let mut ways = all_options();
        ways.push(DantzigWolfeOptions::default());
        ways.push(DantzigWolfeOptions {
            audit: true,
            ..Default::default()
        });
        ways.push(DantzigWolfeOptions {
            enumerate: 2000,
            ..Default::default()
        });
        for mut how in ways {
            how.oracles.push(&every);
            agree(&m.solve_dantzig_wolfe_with(coupling, &how).unwrap(), &whole);
        }
        assert!(*every.calls.lock().unwrap() >= 14);
        if whole.status == SolveStatus::Infeasible {
            continue;
        }
        let liar = Every::new(3.0);
        let mut how = DantzigWolfeOptions {
            audit: true,
            ..Default::default()
        };
        how.oracles.push(&liar);
        for audit in [true, false] {
            how.audit = audit;
            match m.solve_dantzig_wolfe_with(coupling, &how) {
                Err(ModelError::Refused(why)) => {
                    assert_eq!(why.kind, RefusalKind::Operator);
                    found_out += 1;
                }
                other => assert!(!audit, "{other:?}"),
            }
        }
    }
    // Without the audit a claim is seen only if a point is known that it leaves out.
    assert!(found_out >= 5, "{found_out}");
}

/// Tours of `cars` vehicles past `n - 1` customers with times and loads. `how`: 0 with rows
/// of flow, 1 with variables for the visits and the vehicle, 2 without anything that rules
/// out tours past the depot. The model, the arcs, the visits, and the best value.
#[allow(clippy::type_complexity)]
fn tours(
    seed: u64,
    n: usize,
    cars: usize,
    how: usize,
) -> (Model, Vec<Vec<Vec<Option<Var>>>>, Vec<Constr>, Option<f64>) {
    let mut r = Random(seed);
    let at: Vec<[f64; 2]> = (0..n).map(|_| [r.int(0, 20), r.int(0, 20)]).collect();
    let far = |i: usize, j: usize| {
        let d = [at[i][0] - at[j][0], at[i][1] - at[j][1]];
        (d[0] * d[0] + d[1] * d[1]).sqrt().floor() + 1.0
    };
    let load: Vec<f64> = (0..n).map(|_| 0.5 * r.int(2, 8)).collect();
    let open: Vec<f64> = (0..n).map(|_| r.int(0, 40)).collect();
    let close: Vec<f64> = open.iter().map(|o| o + r.int(10, 40)).collect();
    let (carries, fee) = (7.5, 5.0);
    let mut m = Model::new();
    let (mut arcs, mut cost) = (Vec::new(), Expr::from(0.0));
    let mut visits = vec![Expr::from(0.0); n];
    for _ in 0..cars {
        let mut x = vec![vec![None; n]; n];
        let time: Vec<Var> = (0..n)
            .map(|v| m.add_var(Continuous, open[v], close[v]).unwrap())
            .collect();
        let (mut out, mut into) = (vec![Expr::from(0.0); n], vec![Expr::from(0.0); n]);
        let mut full = Expr::from(0.0);
        for (i, j) in (0..n * n).map(|a| (a / n, a % n)).filter(|(i, j)| i != j) {
            let y = m.add_var(Binary, 0.0, 1.0).unwrap();
            x[i][j] = Some(y);
            cost += far(i, j) * y;
            out[i] += 1.0 * y;
            into[j] += 1.0 * y;
            if j > 0 {
                full += load[j] * y;
                visits[j] += 1.0 * y;
            }
            if i > 0 && j > 0 && how != 2 {
                let big = close[i] + far(i, j) - open[j];
                m.add_constraint(-INF, time[i] - time[j] + (far(i, j) + big) * y, big)
                    .unwrap();
            }
        }
        m.add_constraint(-INF, full, carries).unwrap();
        cost += fee * out[0].clone();
        if how == 1 {
            for v in 0..n {
                let on = m.add_var(Binary, 0.0, 1.0).unwrap();
                m.add_constraint(0.0, out[v].clone() - on, 0.0).unwrap();
                m.add_constraint(0.0, on - into[v].clone(), 0.0).unwrap();
            }
        } else {
            for v in 1..n {
                m.add_constraint(0.0, out[v].clone() - into[v].clone(), 0.0)
                    .unwrap();
            }
            m.add_constraint(0.0, out[0].clone() - into[0].clone(), 0.0)
                .unwrap();
            m.add_constraint(-INF, out[0].clone(), 1.0).unwrap();
        }
        arcs.push(x);
    }
    m.set_objective(Minimize, cost).unwrap();
    let visits = visits.into_iter().skip(1);
    let visits = visits
        .map(|v| m.add_constraint(1.0, v, 1.0).unwrap())
        .collect();

    // Every order of every set of customers, then every way to share them out.
    let all = 1usize << (n - 1);
    let mut one = vec![INF; all];
    let mut stack: Vec<(usize, usize, f64, f64, f64)> = (1..n)
        .map(|v| (1 << (v - 1), v, open[v], load[v], fee + far(0, v)))
        .collect();
    while let Some((set, v, time, full, cost)) = stack.pop() {
        if time > close[v] || full > carries {
            continue;
        }
        one[set] = one[set].min(cost + far(v, 0));
        for w in (1..n).filter(|w| set >> (w - 1) & 1 == 0) {
            let next = (time + far(v, w)).max(open[w]);
            stack.push((
                set | 1 << (w - 1),
                w,
                next,
                full + load[w],
                cost + far(v, w),
            ));
        }
    }
    let mut best = vec![INF; all];
    best[0] = 0.0;
    for _ in 0..cars {
        let last = best.clone();
        for set in 0..all {
            for own in 1..all {
                if own & !set == 0 {
                    best[set] = best[set].min(last[set & !own] + one[own]);
                }
            }
        }
    }
    let value = best[all - 1];
    (m, arcs, visits, value.is_finite().then_some(value))
}

/// Counts the blocks that `routes` takes and the lists it gives.
struct Watched {
    routes: RouteOracle,
    read: AtomicUsize,
    listed: Arc<AtomicUsize>,
}

struct Lists(Box<dyn BlockPricer>, Arc<AtomicUsize>);

impl PricingOracle for Watched {
    fn read(&self, b: &PricingBlock) -> Option<Box<dyn BlockPricer>> {
        let found = self.routes.read(b)?;
        self.read.fetch_add(1, Relaxed);
        Some(Box::new(Lists(found, self.listed.clone())))
    }
}

impl BlockPricer for Lists {
    fn price(&mut self, p: &PricingProblem) -> Option<PricingAnswer> {
        self.0.price(p)
    }

    fn list(&mut self, p: &PricingProblem, limit: f64, most: usize) -> Option<Vec<Vec<f64>>> {
        let found = self.0.list(p, limit, most)?;
        self.1.fetch_add(1, Relaxed);
        Some(found)
    }
}

/// Vehicle routes against every order of the customers.
#[test]
fn routes_are_priced_as_paths() {
    let (mut infeasible, mut solved, mut read, mut listed) = (0, 0, 0, 0);
    for (seed, cars) in [(2, 3), (3, 3), (5, 3), (6, 3), (7, 1), (8, 1)] {
        let shape = seed as usize % 2;
        let (m, arcs, visits, best) = tours(seed, 7, cars, shape);
        let routes = Watched {
            routes: RouteOracle::new(arcs).unwrap(),
            read: AtomicUsize::new(0),
            listed: Arc::new(AtomicUsize::new(0)),
        };
        for enumerate in [0, 1000] {
            let how = DantzigWolfeOptions {
                oracles: vec![&routes],
                enumerate,
                audit: false,
                ..Default::default()
            };
            let s = m.solve_dantzig_wolfe_with(&visits, &how).unwrap();
            match best {
                None => {
                    assert_eq!(s.status, SolveStatus::Infeasible, "{seed}");
                    infeasible += 1;
                }
                Some(best) => {
                    assert_eq!(s.status, SolveStatus::Optimal, "{seed} {s:?}");
                    assert!((s.objective.unwrap() - best).abs() < 1e-3 * best);
                    assert!((s.bound.unwrap() - best).abs() < 1e-3 * best);
                    solved += 1;
                }
            }
        }
        read += routes.read.load(Relaxed);
        listed += routes.listed.load(Relaxed);
    }
    assert!(infeasible > 0 && solved > 6, "{infeasible} {solved}");
    assert!(read >= 12 && listed > 0, "{read} {listed}");
}

/// Rows that allow a tour past the depot, and arcs that are not all in one block, are left
/// to the crate: the answer is that of the model, not that of the routes.
#[test]
fn routes_of_other_blocks_are_declined() {
    let mut below = 0;
    for seed in 1..=3 {
        let (m, arcs, visits, best) = tours(seed, 4, 2, 2);
        let whole = m.solve().unwrap();
        let routes = RouteOracle::new(arcs).unwrap();
        let how = DantzigWolfeOptions {
            oracles: vec![&routes],
            ..Default::default()
        };
        agree(&m.solve_dantzig_wolfe_with(&visits, &how).unwrap(), &whole);
        let value = whole.objective.unwrap();
        below += usize::from(best.is_none_or(|b| value < b - 1e-6));
    }
    assert!(below > 0);
    assert!(RouteOracle::new(vec![vec![vec![None; 2]]]).is_err());
}
