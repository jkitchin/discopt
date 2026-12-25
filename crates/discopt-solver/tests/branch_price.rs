//! What a decomposition can be told, and what it finds by itself: the coupling, `.dec`
//! files, and the options of branch and price, against whole solves and known answers.

use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::{Constr, Expr, Model, ModelFile, Outcome, SolveStatus, Var};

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
