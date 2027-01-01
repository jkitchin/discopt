//! Every way to solve, on every kind of condition, against a plain solve of the same model.
//!
//! A run takes each operation on each kind of condition once, with the curves and the kinds of
//! variables in turn. `DISCOPT_SWEEP=all` takes all of them (minutes), and
//! `DISCOPT_SWEEP_ONLY=convex/max/sos1` the models whose name has that in it.
use discopt_solver::ObjectiveSense::{Maximize, Minimize};
use discopt_solver::VarType::{Binary, Continuous, Integer};
use discopt_solver::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex,
};
use std::time::Instant;
const INF: f64 = f64::INFINITY;
const COST: [f64; 4] = [1.5, -2.0, 0.5, 1.0];
fn free(m: &mut Model) -> Var {
    m.add_var(Continuous, -INF, INF).unwrap()
}
fn binary(m: &mut Model) -> Var {
    m.add_var(Binary, 0.0, 1.0).unwrap()
}
type Extra = (&'static str, fn(&mut Model, &[Var]));
const EXTRAS: [Extra; 15] = [
    ("indicator", |m, x| {
        let b = binary(m);
        m.add_indicator(b, true, -INF, x[0] + x[1], -1.0).unwrap();
        m.add_indicator(b, false, 1.0, x[0] - x[1], INF).unwrap();
    }),
    ("open indicator", |m, x| {
        let (b, y) = (binary(m), free(m));
        m.add_indicator(b, true, -INF, x[0] + y, -1.0).unwrap();
        m.add_indicator(b, false, 1.0, x[0] - y, INF).unwrap();
    }),
    ("sos1", |m, x| assert!(m.add_sos1(&x[..3]).is_ok())),
    ("sos2", |m, x| assert!(m.add_sos2(x).is_ok())),
    ("open sos1", |m, x| {
        let y = [free(m), free(m)];
        m.add_constraint(1.0, x[0] + y[0] - y[1], 1.0).unwrap();
        m.add_sos1(&[y[0], y[1], x[1]]).unwrap();
    }),
    ("open sos2", |m, x| {
        let y = [free(m), free(m)];
        m.add_constraint(1.0, x[0] + y[0] - y[1], 1.0).unwrap();
        m.add_sos2(&[y[0], x[1], y[1]]).unwrap();
    }),
    ("semicontinuous", |m, x| {
        m.add_semicontinuous(x[1], 0.7, 2.0).unwrap();
    }),
    ("either", |m, x| {
        let cases = [(-2.0, -1.0), (1.0, 3.0)];
        let cases = cases.map(|(lo, hi)| vec![(lo, x[0].into(), hi)]);
        m.add_either(cases.to_vec()).unwrap();
    }),
    ("open either", |m, x| {
        let y = free(m);
        let cases = vec![
            vec![(1.0, x[0] + y, INF), (-INF, y.into(), 0.5)],
            vec![(-INF, x[0] - y, -1.0)],
        ];
        m.add_either(cases).unwrap();
    }),
    ("open disjunction", |m, x| {
        let (a, b, y) = (binary(m), binary(m), free(m));
        let inner = vec![
            Case::new().row(-INF, x[1] + y, 0.0),
            Case::new().row(0.5, x[1] - y, INF),
        ];
        let cases = vec![
            Case::new().row(1.0, x[0] + y, INF).named(a),
            Case::new().row(-INF, y, -1.0).named(b).either(inner),
        ];
        m.add_disjunction(cases).unwrap();
    }),
    ("open logic", |m, x| {
        let (a, b, c, y) = (binary(m), binary(m), binary(m), free(m));
        m.add_logic(Formula::from(a) | (b & !c)).unwrap();
        m.add_logic(Formula::at_least(2, [a, b, c])).unwrap();
        m.add_indicator(a, true, -INF, x[0] + y, -1.0).unwrap();
        m.add_indicator(b, true, 1.0, x[1] - y, INF).unwrap();
    }),
    ("open curve", |m, x| {
        let (b, y) = (binary(m), free(m));
        let curve = || (0.5 * x[0]).exp() + x[1].pow(2.0);
        m.add_indicator(b, true, -INF, curve() - y, 1.0).unwrap();
        m.add_indicator(b, false, 2.0, curve() + y, INF).unwrap();
        m.add_constraint(-4.0, y + x[2], 0.0).unwrap();
    }),
    ("complementarity", |m, x| {
        m.add_complementarity(-2.0, x[0], INF, x[1] + 1.0).unwrap();
    }),
    ("norm", |m, x| {
        assert!(m.add_norm(x[..3].to_vec(), 2.5).is_ok())
    }),
    ("open, no point", |m, x| {
        let (b, y) = (binary(m), free(m));
        m.add_indicator(b, true, 9.0, x[0] + x[1] + 0.0 * y, INF)
            .unwrap();
        m.add_indicator(b, false, 1.0, x[0] - y, INF).unwrap();
        m.add_indicator(b, false, 7.0, x[1] + y, INF).unwrap();
        m.add_constraint(-INF, x[0] + x[1], 1.0).unwrap();
        m.set_bounds(y, -INF, 0.0).unwrap();
    }),
];

struct Built {
    m: Model,
    x: Vec<Var>,
    cost: Expr,
    row: Constr,
    sense: ObjectiveSense,
}
const CURVES: [&str; 3] = ["linear", "convex", "nonconvex"];
const WHOLE: [&str; 4] = ["plain", "int", "openint", "max"];
fn build(curve: &str, whole: &str, extra: Option<usize>) -> Built {
    let mut m = Model::new();
    let kind = |j: usize| {
        if whole == "int" && j % 2 == 0 {
            Integer
        } else {
            Continuous
        }
    };
    let mut x: Vec<Var> = (0..4)
        .map(|j| m.add_var(kind(j), -2.0, 3.0).unwrap())
        .collect();
    let mut cost = Expr::from(0.0);
    for i in 0..4 {
        cost += COST[i] * x[i];
        match curve {
            "nonconvex" => {
                for j in i + 1..4 {
                    cost += (((i * 7 + j * 5) % 11) as f64 - 5.0) * 0.5 * x[i] * x[j];
                }
            }
            "convex" => cost += (x[i] - 0.3).pow(2.0) + (0.3 * x[i]).exp(),
            _ => {}
        }
    }
    let sum = x
        .iter()
        .enumerate()
        .map(|(j, &v)| (1.0 + 0.3 * j as f64) * v);
    let row = m.add_constraint(-1.3, sum.sum::<Expr>(), 4.0).unwrap();
    if whole == "openint" {
        let n = m.add_var(Integer, -INF, INF).unwrap();
        m.add_constraint(0.5, n - x[0], INF).unwrap();
        cost += 0.7 * n;
        x.push(n);
    }
    let mut sense = Minimize;
    if whole == "max" {
        cost = -1.0 * cost;
        sense = Maximize;
    }
    m.set_objective(sense, cost.clone()).unwrap();
    if let Some(e) = extra {
        EXTRAS[e].1(&mut m, &x[..4]);
    }
    m.set_option("time_limit", 20.0).unwrap();
    Built {
        m,
        x,
        cost,
        row,
        sense,
    }
}
struct None_;
impl Separator for None_ {
    fn separate(&self, _: &Point) -> Rows {
        Rows::new()
    }
}
struct One(Var);
impl Separator for One {
    fn separate(&self, p: &Point) -> Rows {
        if p.value(self.0).unwrap() > 50.0 {
            vec![(-INF, self.0.into(), 50.0)]
        } else {
            Rows::new()
        }
    }
}

/// What an operation gave: outcomes, whether it claims to be global, or text.
enum Got {
    Full(Outcome),
    Point(Outcome),
    Fine,
    Bad(String),
}
type R = Result<Got, ModelError>;
type Op = (&'static str, fn(&mut Built, &Outcome) -> R);
fn same(a: &Outcome, b: &Outcome) -> bool {
    a.status == b.status
        && match (a.objective, b.objective) {
            (Some(a), Some(b)) => (a - b).abs() <= 1e-3 * a.abs().max(1.0),
            (None, None) => true,
            _ => false,
        }
}
fn start_at(b: &mut Built, best: &Outcome) -> Result<(), ModelError> {
    if best.objective.is_none() {
        return Ok(());
    }
    let s: Vec<_> = b.x.iter().map(|&v| (v, best.value(v).unwrap())).collect();
    b.m.set_start(&s)
}
const OPS: &[Op] = &[
    ("solve+start", |b, best| {
        start_at(b, best)?;
        b.m.solve().map(Got::Full)
    }),
    ("limit then solve", |b, _| {
        b.m.set_option("max_nodes", 1.0)?;
        b.m.solve()?;
        b.m.set_option("max_nodes", 1e6)?;
        b.m.solve().map(Got::Full)
    }),
    ("cutoff edit and undo", |b, best| {
        let first = b.m.solve()?;
        let v = first.value(b.x[1]).unwrap_or(0.0);
        let c = b.m.add_constraint(v + 0.5, b.x[1], INF)?;
        b.m.solve()?;
        b.m.delete_constraint(c)?;
        let s = b.m.solve()?;
        let _ = best;
        Ok(Got::Full(s))
    }),
    ("objective there and back", |b, _| {
        b.m.solve()?;
        b.m.set_objective(b.sense, b.x[2])?;
        b.m.solve()?;
        b.m.set_objective(b.sense, b.cost.clone())?;
        b.m.solve().map(Got::Full)
    }),
    ("bounds there and back", |b, _| {
        b.m.solve()?;
        b.m.set_bounds(b.x[0], -1.0, 0.0)?;
        b.m.solve()?;
        b.m.set_bounds(b.x[0], -2.0, 3.0)?;
        b.m.solve().map(Got::Full)
    }),
    ("pool", |b, best| {
        let p = b.m.solve_pool(3)?;
        if p.is_empty() || !same(&p[0], best) {
            return Ok(Got::Bad(format!(
                "first {:?} {:?}",
                p[0].status, p[0].objective
            )));
        }
        let sign = if b.sense == Minimize { 1.0 } else { -1.0 };
        let v: Vec<f64> = p
            .iter()
            .filter_map(|o| o.objective)
            .map(|v| sign * v)
            .collect();
        if v.windows(2).any(|w| w[1] < w[0] - 1e-3) {
            return Ok(Got::Bad(format!("order {v:?}")));
        }
        let end = p.last().unwrap().status;
        if !matches!(end, SolveStatus::Optimal | SolveStatus::Infeasible) {
            return Ok(Got::Bad(format!("ends {end:?} after {}", p.len())));
        }
        let again = b.m.solve()?;
        if !same(&again, best) {
            return Ok(Got::Bad("solve after pool differs".into()));
        }
        Ok(Got::Fine)
    }),
    ("objectives", |b, _| {
        let o = [
            Objective::new(b.cost.clone()).priority(2),
            Objective::new(b.x[2]).priority(1),
        ];
        let p = b.m.solve_objectives(b.sense, &o)?;
        let n = p.len();
        let end = p.last().unwrap();
        if end.objective.is_some() && n == 2 {
            let (at, want) = (end.evaluate(&b.cost)?, p[0].objective.unwrap());
            if (at - want).abs() > 2e-3 * want.abs().max(1.0) {
                return Ok(Got::Bad(format!("second loses first: {at} {want}")));
            }
        }
        if !matches!(end.status, SolveStatus::Optimal | SolveStatus::Infeasible)
            || (n == 2) != (p[0].status == SolveStatus::Optimal)
            || (n == 2 && end.status == SolveStatus::Infeasible)
        {
            return Ok(Got::Bad(format!("ends {:?} after {n}", end.status)));
        }
        Ok(Got::Full(p[0].clone()))
    }),
    ("separated", |b, _| {
        b.m.solve_separated(&None_).map(Got::Full)
    }),
    ("separated one", |b, _| {
        let v = b.x[0];
        b.m.solve_separated(&One(v)).map(Got::Full)
    }),
    ("solve_with", |b, _| {
        b.m.solve_with(|_| Vec::new()).map(Got::Full)
    }),
    ("local", |b, _| b.m.solve_local().map(Got::Point)),
    ("local+start", |b, best| {
        start_at(b, best)?;
        b.m.solve_local().map(Got::Point)
    }),
    ("direct", |b, _| {
        b.m.solve_direct(&DirectOptions {
            max_evaluations: 300,
            ..Default::default()
        })
        .map(Got::Point)
    }),
    ("surrogate", |b, _| {
        b.m.solve_surrogate(&SurrogateOptions {
            max_evaluations: 25,
            ..Default::default()
        })
        .map(Got::Point)
    }),
    ("cases", |b, _| b.m.solve_cases().map(Got::Full)),
    ("case search", |b, _| {
        b.m.solve_case_search(false).map(Got::Point)
    }),
    ("case search together", |b, best| {
        start_at(b, best)?;
        b.m.solve_case_search(true).map(Got::Point)
    }),
    ("logic oa", |b, _| b.m.solve_logic_oa().map(Got::Full)),
    ("outer approximation", |b, _| {
        b.m.solve_outer_approximation(&OaOptions::default())
            .map(Got::Full)
    }),
    ("outer point", |b, _| {
        b.m.solve_outer_point(&OaPointOptions::default())
            .map(Got::Point)
    }),
    ("pieces", |b, _| {
        b.m.set_option("time_limit", 3.0)?;
        b.m.solve_by_pieces(&PieceOptions::default()).map(Got::Full)
    }),
    ("relaxation", |b, _| {
        b.m.solve_relaxation(&RelaxationOptions {
            semidefinite: false,
            products: true,
            ..Default::default()
        })
        .map(Got::Point)
    }),
    ("relaxation sdp", |b, _| {
        b.m.solve_relaxation(&RelaxationOptions::default())
            .map(Got::Point)
    }),
    ("benders", |b, _| {
        let v = b.x[0];
        b.m.solve_benders(&[v]).map(Got::Point)
    }),
    ("dantzig-wolfe", |b, _| {
        let c = b.row;
        b.m.solve_dantzig_wolfe(&[c]).map(Got::Point)
    }),
    ("lagrangian", |b, _| {
        let c = b.row;
        b.m.solve_lagrangian(&[c]).map(Got::Point)
    }),
    ("multipliers", |b, best| {
        if best.objective.is_none() {
            return Ok(Got::Fine);
        }
        let s = b.m.solve()?;
        let d = b.m.multipliers(&s)?.dual(b.row)?;
        Ok(if d.is_finite() {
            Got::Fine
        } else {
            Got::Bad(format!("dual {d}"))
        })
    }),
    ("sensitivity", |b, best| {
        if best.objective.is_none() {
            return Ok(Got::Fine);
        }
        let s = b.m.solve()?;
        let r = b.m.sensitivity(&s, Moved::Side(b.row))?;
        Ok(match r {
            Some(r) if !r.value(b.x[0])?.is_finite() => Got::Bad("rate".into()),
            _ => Got::Fine,
        })
    }),
    ("infeasible subsystem", |b, best| {
        let r = b.m.infeasible_subsystem()?;
        Ok(if r.is_some() == (best.status == SolveStatus::Infeasible) {
            Got::Fine
        } else {
            Got::Bad(format!("some {}", r.is_some()))
        })
    }),
    ("solve_lp", |b, _| {
        b.m.solve_lp().map(|a| Got::Full(a.outcome))
    }),
    ("presolve", |b, best| {
        let Some(p) = b.m.presolve()? else {
            return Ok(if best.objective.is_none() {
                Got::Fine
            } else {
                Got::Bad("None for a model with an optimum".into())
            });
        };
        let (small, y, _) = Model::from_arrays(&p.arrays())?;
        let s = small.solve()?;
        if s.objective.is_none() && best.objective.is_none() {
            return Ok(Got::Fine);
        }
        let y: Vec<f64> = y.iter().map(|&v| s.value(v)).collect::<Result<_, _>>()?;
        let all = p.solution(&y)?;
        b.m.set_start(&all)?;
        let at = s.objective.unwrap();
        Ok(
            if (at - best.objective.unwrap()).abs() < 1e-3 * at.abs().max(1.0) {
                b.m.solve().map(Got::Full)?
            } else {
                Got::Bad(format!("maps to {at}"))
            },
        )
    }),
];

/// What is wrong with `o`, next to `best` of a plain solve.
fn wrong(o: &Outcome, best: &Outcome, full: bool, sign: f64) -> Option<String> {
    use SolveStatus::*;
    let opt = best.objective.map(|v| sign * v);
    let (v, bd) = (o.objective.map(|v| sign * v), o.bound.map(|v| sign * v));
    let tol = |a: f64| 1e-3 * a.abs().max(1.0);
    let base = || {
        Some(format!(
            "{:?} obj {v:?} bound {bd:?} nodes {}; plain {:?} {opt:?}",
            o.status, o.nodes, best.status
        ))
    };
    match (opt, v) {
        (Some(p), Some(v)) if v < p - tol(p) => return Some("BETTER ".to_string() + &base()?),
        (None, Some(_)) => return Some("POINT ".to_string() + &base()?),
        (Some(p), Some(v)) if o.status == Optimal && v > p + tol(p) => {
            return Some("WORSE OPTIMAL ".to_string() + &base()?)
        }
        _ => {}
    }
    if let (Some(p), Some(b)) = (opt, bd) {
        if b > p + tol(p) {
            return Some("BOUND ".to_string() + &base()?);
        }
    }
    if o.status == Infeasible && opt.is_some() {
        return Some("FALSE INFEASIBLE ".to_string() + &base()?);
    }
    if full && o.status != best.status {
        return Some("open ".to_string() + &base()?);
    }
    if !full && opt.is_some() && v.is_none() {
        return Some(format!("nopoint {:?}", o.status));
    }
    None
}
/// Whether `said` of `op` is a fault. A limit that ends a solve is none, and neither is an
/// operation that says it does not take such a model.
fn fault(op: &str, said: &str) -> bool {
    let first = said.split(' ').next().unwrap();
    match first {
        "ok" | "open" | "nopoint" => false,
        "refused" => !matches!(
            (op, said.split(' ').nth(1).unwrap()),
            ("direct" | "surrogate", "bad_box")
                | ("outer approximation", "not_convex")
                | ("solve_lp" | "presolve", "not_linear")
        ),
        _ => true,
    }
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "no threads")]
fn every_way_to_solve_agrees_with_a_plain_solve() {
    let all = std::env::var("DISCOPT_SWEEP").is_ok_and(|v| v == "all");
    let only = std::env::var("DISCOPT_SWEEP_ONLY").unwrap_or_default();
    let kinds = CURVES.len() * WHOLE.len();
    let mut jobs = Vec::new();
    for e in 0..=EXTRAS.len() {
        for k in 0..kinds {
            let ops = (0..OPS.len()).filter(|o| all || (o + 5 * e) % kinds == k);
            let (curve, whole) = (CURVES[k % CURVES.len()], WHOLE[k % WHOLE.len()]);
            let name = format!(
                "{curve}/{whole}/{}",
                if e == 0 { "-" } else { EXTRAS[e - 1].0 }
            );
            if name.contains(&only) {
                jobs.push((
                    name,
                    curve,
                    whole,
                    e.checked_sub(1),
                    ops.collect::<Vec<_>>(),
                ));
            }
        }
    }
    let (next, calls) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let faults: Mutex<Vec<String>> = Mutex::default();
    let work = || {
        while let Some((name, curve, whole, e, ops)) =
            jobs.get(next.fetch_add(1, Ordering::Relaxed))
        {
            for &o in ops {
                let (op, run) = OPS[o];
                let mut b = build(curve, whole, *e);
                let sign = if b.sense == Minimize { 1.0 } else { -1.0 };
                let begun = Instant::now();
                // An outcome is of its own model, so that it is this one that is solved.
                let best = b.m.solve().unwrap();
                assert!(
                    matches!(best.status, SolveStatus::Optimal | SolveStatus::Infeasible),
                    "{name}: {:?}",
                    best.status
                );
                b.m.forget();
                let said = match catch_unwind(AssertUnwindSafe(|| run(&mut b, &best))) {
                    Err(_) => "PANIC".to_string(),
                    Ok(Err(why)) => format!("refused {} {why}", why.code()),
                    Ok(Ok(Got::Bad(what))) => format!("BAD {what}"),
                    Ok(Ok(Got::Fine)) => "ok".into(),
                    Ok(Ok(Got::Full(s))) => wrong(&s, &best, true, sign).unwrap_or("ok".into()),
                    Ok(Ok(Got::Point(s))) => wrong(&s, &best, false, sign).unwrap_or("ok".into()),
                };
                calls.fetch_add(1, Ordering::Relaxed);
                println!("{op}|{name}|{said}|{:.1}s", begun.elapsed().as_secs_f64());
                if fault(op, &said) {
                    faults
                        .lock()
                        .unwrap()
                        .push(format!("{op} on {name}: {said}"));
                }
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(work);
        }
    });
    let calls = calls.into_inner();
    println!("{calls} calls");
    assert_eq!(calls, jobs.iter().map(|j| j.4.len()).sum::<usize>());
    assert!(calls > 0);
    let faults = faults.into_inner().unwrap();
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn a_second_objective_is_proven_where_the_first_leaves_no_room() {
    let e = EXTRAS.iter().position(|e| e.0 == "complementarity");
    for whole in ["plain", "max"] {
        let mut b = build("convex", whole, e);
        let both = [
            Objective::new(b.cost.clone()).priority(2),
            Objective::new(b.x[2]).priority(1),
        ];
        let found = b.m.solve_objectives(b.sense, &both).unwrap();
        let ends: Vec<_> = found.iter().map(|s| s.status).collect();
        assert_eq!(ends, [SolveStatus::Optimal; 2], "{whole}");
    }
}
