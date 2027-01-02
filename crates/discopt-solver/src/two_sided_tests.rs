//! The search by linear programs on made-up pooling models, and on ones that it is not for.

use super::*;
use crate::nodes_tests::whole;
use crate::{Expr, Model, Var};
use discopt_core::expr::ObjectiveSense::Maximize;
use VarType::{Continuous, Integer};

fn between(r: &mut Rng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * r.unit()
}

/// Sources go through pools, or directly, to terminals with limits on the qualities. With
/// `columns` each product has a column of its own. `kind` is that of the shares.
fn pooling(
    r: &mut Rng,
    [sources, pools, terminals, qualities]: [usize; 4],
    columns: bool,
    kind: VarType,
) -> ModelRepr {
    let mut m = Model::new();
    let quality: Vec<Vec<f64>> = (0..sources)
        .map(|_| (0..qualities).map(|_| between(r, 1.0, 9.0)).collect())
        .collect();
    let cost: Vec<f64> = (0..sources).map(|_| between(r, 2.0, 8.0)).collect();
    let many = |m: &mut Model, n: usize, up: f64, kind: VarType| -> Vec<Var> {
        (0..n).map(|_| m.add_var(kind, 0.0, up).unwrap()).collect()
    };
    let share: Vec<Vec<Var>> = (0..pools)
        .map(|_| many(&mut m, sources, 1.0, kind))
        .collect();
    let flow: Vec<Vec<Var>> = (0..pools)
        .map(|_| many(&mut m, terminals, 50.0, Continuous))
        .collect();
    let direct: Vec<Vec<Var>> = (0..sources)
        .map(|_| {
            many(
                &mut m,
                terminals,
                if r.unit() < 0.3 { 5.0 } else { 0.0 },
                Continuous,
            )
        })
        .collect();
    for of in &share {
        let sum = of.iter().fold(Expr::from(0.0), |s, &v| s + v);
        m.add_constraint(1.0, sum, 1.0).unwrap();
    }
    // What goes from a source through a pool to a terminal.
    let mut through = vec![vec![Vec::new(); terminals]; sources];
    for (share, flow) in share.iter().zip(&flow) {
        for (s, &v) in share.iter().enumerate() {
            for (t, &f) in flow.iter().enumerate() {
                let way = if columns {
                    let w = m.add_var(Continuous, 0.0, 30.0).unwrap();
                    m.add_constraint(0.0, w - v * f, 0.0).unwrap();
                    Expr::from(w)
                } else {
                    v * f
                };
                through[s][t].push(way);
            }
        }
    }
    let mut goal = Expr::from(0.0);
    for s in 0..sources {
        let mut all = Expr::from(0.0);
        for (ways, &z) in through[s].iter().zip(&direct[s]) {
            all = ways.iter().fold(all + z, |a, w| a + w.clone());
        }
        goal = goal - cost[s] * all.clone();
        m.add_constraint(0.0, all, between(r, 20.0, 60.0)).unwrap();
    }
    for t in 0..terminals {
        let sum = |weight: &dyn Fn(usize) -> f64| {
            (0..sources).fold(Expr::from(0.0), |a, s| {
                let of = through[s][t].iter().cloned();
                a + weight(s) * of.fold(Expr::from(direct[s][t]), |a, w| a + w)
            })
        };
        let all = sum(&|_| 1.0);
        goal = goal + between(r, 7.0, 14.0) * all.clone();
        m.add_constraint(0.0, all, between(r, 10.0, 40.0)).unwrap();
        for q in 0..qualities {
            let most = between(r, 3.0, 6.0);
            let over = sum(&|s| quality[s][q] - most);
            m.add_constraint(-f64::INFINITY, over, 0.0).unwrap();
        }
    }
    m.set_objective(Maximize, goal).unwrap();
    whole(&m)
}

fn options(seconds: f64) -> SolveOptions {
    let mut o = SolveOptions {
        time_limit: Some(Duration::from_secs_f64(seconds)),
        ..SolveOptions::default()
    };
    o.extra.two_sided = true;
    o
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(1.0)
}

/// The sizes of the models by case: products in the rows or in columns, and 24 to 36 of them.
fn case(r: &mut Rng, k: usize) -> ModelRepr {
    let size = [[4, 2, 3, 1], [4, 3, 3, 2], [3, 3, 3, 1], [5, 2, 3, 2]][k % 4];
    pooling(r, size, k % 2 == 1, Continuous)
}

#[test]
fn its_linear_programs_are_the_model() {
    let (mut r, mut held, mut stepped) = (Rng(5), 0, 0);
    for k in 0..12 {
        let m = case(&mut r, k);
        let form = Form::of(&m, None).expect("a pooling model");
        assert_eq!(
            form.groups.len(),
            [2, 3, 3, 2][k % 4],
            "{k}: a group a pool"
        );
        assert_eq!(form.defined.is_empty(), k % 2 == 0, "{k}");
        let mut check = PointCheck::new(&m).unwrap();
        let sign = crate::benders::sign(&m);
        let mut lps = Lps::of(&form, None);
        lps.small = 0.0;
        for _ in 0..4 {
            let mut x = vec![0.0; m.n_vars];
            (form.groups.iter()).for_each(|g| form.kick(&mut r, Kick::New, g, &mut x));
            form.tidy(&mut x);
            let at = lps.hold(&x, None).expect("no flow is a point");
            let p = check.check(&form.whole(&at.0.x)).expect("a point");
            assert!(
                near(sign * p.objective, at.0.value),
                "{k}: {} {}",
                p.objective,
                at.0.value
            );
            held += 1;
            // The linearised model has that point too, and with a small radius it is as good.
            for radius in [0.3, 1e-7] {
                let step = lps.step(&at, radius).expect("that point is one");
                let gain = at.0.value - step.0.value;
                assert!(gain >= -1e-6 * at.0.value.abs().max(1.0), "{k}: {gain}");
                assert!(radius > 0.1 || gain < 1e-2, "{k}: {gain}");
                stepped += usize::from(gain > 1e-3);
            }
        }
    }
    assert!(held == 48 && stepped >= 20, "{held} {stepped}");
}

#[test]
fn it_finds_the_best_point_from_none() {
    let (mut r, mut found) = (Rng(11), 0);
    for k in 0..8 {
        let m = case(&mut r, k);
        let mut off = options(20.0);
        off.extra.two_sided = false;
        let best = crate::solve(&m, &off).unwrap();
        assert_eq!(best.status, SolveStatus::Optimal, "{k}");
        let best = best.objective.unwrap();
        let o = options(1.0);
        let none =
            |m: &ModelRepr, o: &SolveOptions, _: &mut PounceLocal| Some(crate::unstarted(m, o));
        let of = solve(&m, &o, &mut PounceLocal::new(&m).unwrap(), none).expect("it is for these");
        let value = of.objective.expect("a point");
        let room = 2e-4 * best.abs().max(1.0);
        assert!(value <= best + room, "{k}: {value} above {best}");
        assert!(
            PointCheck::new(&m).unwrap().check(&of.x.unwrap()).is_ok(),
            "{k}"
        );
        assert!(of.status != SolveStatus::Optimal, "{k}: no bound was given");
        found += usize::from(value >= best - room);
    }
    assert!(found >= 7, "{found} of 8");
}

#[test]
fn what_it_is_not_for_is_left() {
    let mut r = Rng(3);
    let size = [4, 2, 3, 1];
    assert!(Form::of(&pooling(&mut r, size, false, Continuous), None).is_some());
    // Shares that are whole numbers, and too few products.
    assert!(Form::of(&pooling(&mut r, size, false, Integer), None).is_none());
    assert!(Form::of(&pooling(&mut r, [2, 1, 1, 1], false, Continuous), None).is_none());
    // Products in a ring of three, a square, and neither side with ends.
    for (kind, up) in [
        ("ring", 1.0),
        ("square", 1.0),
        ("pairs", 1.0),
        ("pairs", f64::INFINITY),
    ] {
        let mut m = Model::new();
        let x: Vec<Var> = (0..30)
            .map(|_| m.add_var(Continuous, 0.0, up).unwrap())
            .collect();
        let mut sum = Expr::from(0.0);
        for k in 0..29 {
            sum = sum + x[k] * x[k + 1];
        }
        match kind {
            "ring" => sum = sum + x[0] * x[2],
            "square" => sum = sum + x[0] * x[0],
            _ => {}
        }
        m.add_constraint(-f64::INFINITY, sum, 1.0).unwrap();
        m.set_objective(Maximize, Expr::from(x[0])).unwrap();
        let taken = Form::of(&whole(&m), None).is_some();
        // The one row gives no column an end of its own.
        assert_eq!(taken, kind == "pairs" && up == 1.0, "{kind} {up}");
    }
}
