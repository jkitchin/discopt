//! What a `Model` keeps from one solve to the next, for every way a model can be solved: an
//! answer that still holds is used, and one that does not is not.

use discopt_solver::{
    Case, Constr, Expr, Formula, Log, Model, ModelFile,
    ObjectiveSense::Minimize,
    Outcome, SolveStatus, Var,
    VarType::{Binary, Continuous, Integer},
};
use std::sync::{Arc, Mutex};

const INF: f64 = f64::INFINITY;

type Built = (Model, Vec<Var>);

const COST: [f64; 4] = [1.5, -2.0, 0.5, 1.0];

/// Four variables, one row, and a linear, convex or indefinite objective.
fn base(curve: &str, whole: bool) -> Built {
    let mut m = Model::new();
    let kind = |j: usize| {
        if whole && j % 2 == 0 {
            Integer
        } else {
            Continuous
        }
    };
    let x: Vec<Var> = (0..4)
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
    let sum = (x.iter().enumerate()).map(|(j, &v)| (1.0 + 0.3 * j as f64) * v);
    m.add_constraint(-1.3, sum.sum::<Expr>(), 4.0).unwrap();
    m.set_objective(Minimize, cost).unwrap();
    (m, x)
}

fn free(m: &mut Model) -> Var {
    m.add_var(Continuous, -INF, INF).unwrap()
}

fn binary(m: &mut Model) -> Var {
    m.add_var(Binary, 0.0, 1.0).unwrap()
}

type Extra = (&'static str, fn(&mut Model, &[Var]));

/// The kinds of conditions; "open" ones have no bounds to be written as rows with.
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

/// `max x0 + x1` with `x0 + 2 x1 < 1` strictly where `x0 > 0`, as a file says it.
fn strict() -> Built {
    let text = "g3 1 1 0\n 2 0 1 0 0 1\n 0 1\n 0 0\n 0 2 0\n 0 0 0 1\n 0 0 0 0 0\n 0 2\n 0 0\n \
                0 0 0 0 0\nL0\no20\no23\nv0\nn0\no22\no0\nv0\no2\nn2\nv1\nn1\nO0 0\nn0\nb\n\
                0 -2 3\n0 -2 -1\nk1\n0\nG0 2\n0 -1\n1 1\n";
    let file = ModelFile::from_nl(text).unwrap();
    let x = file.vars.iter().map(|v| v.1).collect();
    (file.model, x)
}

fn kinds() -> Vec<(String, Box<dyn Fn() -> Built>)> {
    let mut out: Vec<(String, Box<dyn Fn() -> Built>)> = vec![("strict".into(), Box::new(strict))];
    for curve in ["linear", "convex", "nonconvex"] {
        out.push((curve.into(), Box::new(move || base(curve, false))));
        out.push((
            format!("{curve}, integer"),
            Box::new(move || base(curve, true)),
        ));
        for (name, add) in EXTRAS {
            let build = move || {
                let (mut m, x) = base(curve, false);
                add(&mut m, &x);
                (m, x)
            };
            out.push((format!("{curve}, {name}"), Box::new(build)));
        }
    }
    out
}

/// The lines that `m` logs from now on.
fn listen(m: &mut Model) -> Arc<Mutex<Vec<String>>> {
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = lines.clone();
    m.set_log(Some(Log::new(move |line: &str| {
        sink.lock().unwrap().push(line.into())
    })));
    lines
}

fn held(lines: &Mutex<Vec<String>>) -> bool {
    let mut lines = lines.lock().unwrap();
    let held = lines.iter().any(|l| l.contains("still holds"));
    lines.clear();
    held
}

fn close(a: &Outcome, b: &Outcome) -> bool {
    a.status == b.status
        && match (a.objective, b.objective) {
            (Some(a), Some(b)) => (a - b).abs() <= 3e-4 * a.abs().max(1.0),
            (None, None) => true,
            _ => false,
        }
}

#[test]
fn an_answer_that_still_holds_is_used_for_every_kind_of_model() {
    let edits = [
        "again",
        "option",
        "named",
        "tighter",
        "more",
        "objective",
        "start",
    ];
    let (mut done, mut lost) = (0, Vec::new());
    for (name, build) in kinds() {
        let (mut m, x) = build();
        let lines = listen(&mut m);
        let first = m.solve().unwrap();
        let settled = matches!(first.status, SolveStatus::Optimal | SolveStatus::Infeasible);
        assert!(settled, "{name}: {:?}", first.status);
        assert!(!held(&lines), "{name}");
        // One after the other: each is to leave the answer for the next.
        for edit in edits {
            let at = |v: Var| first.value(v).unwrap_or(0.0);
            match edit {
                "option" => m.set_option("time_limit", 500.0).unwrap(),
                "named" => m.set_var_name(x[0], "first").unwrap(),
                "tighter" if name == "strict" => m.set_bounds(x[1], -2.0, -1.5).unwrap(),
                "tighter" if at(x[1]) < 0.0 => m.set_bounds(x[1], -2.0, 0.5).unwrap(),
                "tighter" => m.set_bounds(x[1], -1.5, 3.0).unwrap(),
                "more" => {
                    let v = at(x[0]);
                    m.add_constraint(v - 1.0, x[0], v + 1.0).unwrap();
                }
                "objective" if name != "strict" => {
                    m.set_objective_coefficient(x[3], 9.0).unwrap();
                    m.set_objective_coefficient(x[3], COST[3]).unwrap();
                }
                "start" => m.set_start(&[(x[0], at(x[0]))]).unwrap(),
                _ => {}
            }
            let next = m.solve().unwrap();
            let used = held(&lines);
            if !used || next.nodes > 0 {
                lost.push(format!("{name}: {edit}, {} nodes", next.nodes));
            }
            assert!(close(&first, &next), "{name}: {edit}, {first:?} {next:?}");
            done += 1;
        }
        m.forget();
        assert!(close(&first, &m.solve().unwrap()), "{name}");
        assert!(!held(&lines), "{name}: forgotten");
        m.set_option("keep_search", 0).unwrap();
        for _ in 0..2 {
            assert!(close(&first, &m.solve().unwrap()), "{name}");
            assert!(!held(&lines), "{name}: kept against the option");
        }
    }
    assert!(lost.is_empty(), "{} of {done}: {lost:#?}", lost.len());
    assert_eq!(done, 7 * (1 + 3 * (2 + EXTRAS.len())));
}

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn half(&mut self, lo: i64, hi: i64) -> f64 {
        (lo + self.below((hi - lo + 1) as u64) as i64) as f64 / 2.0
    }
}

#[derive(Clone, Debug)]
enum Edit {
    Bounds(usize, f64, f64),
    Cost(usize, f64),
    Start(f64),
    Indicator(bool, usize, f64, f64),
    Either(usize, f64, f64),
    Sos(usize),
    Row(usize, usize, f64),
    Sides(usize, f64),
    Coefficient(usize, usize, f64),
    Delete(usize),
}

impl Edit {
    fn random(d: &mut Dice) -> Edit {
        let (i, j) = (d.below(4) as usize, d.below(4) as usize);
        match d.below(12) {
            0 | 1 => Edit::Bounds(i, d.half(-5, -1), d.half(0, 6)),
            2 => Edit::Cost(i, d.half(-4, 4)),
            3 => Edit::Start(d.half(-2, 2)),
            4 => Edit::Indicator(d.below(2) == 0, i, d.half(-3, 3), d.half(-2, 2)),
            5 => Edit::Either(i, d.half(-4, 0), d.half(0, 4)),
            6 => Edit::Sos(i),
            7 => Edit::Row(i, j, d.half(-9, 6)),
            8 | 9 => Edit::Sides(d.below(20) as usize, d.half(-2, 3)),
            10 => Edit::Coefficient(d.below(20) as usize, i, d.half(-3, 3)),
            _ => Edit::Delete(d.below(20) as usize),
        }
    }
}

/// A model with conditions over the free `y`, and those that were added to it.
struct Live {
    m: Model,
    x: Vec<Var>,
    y: Var,
    b: Var,
    added: Vec<(Constr, bool)>,
}

impl Live {
    fn new(curve: &str) -> Live {
        let (mut m, x) = base(curve, false);
        let (b, y) = (binary(&mut m), free(&mut m));
        let c = m.add_indicator(b, true, -INF, x[0] + y, -1.0).unwrap();
        m.add_constraint(-4.0, x[1] + y, 6.0).unwrap();
        let added = vec![(c, true)];
        Live { m, x, y, b, added }
    }

    fn apply(&mut self, edit: &Edit) {
        let (m, x, y) = (&mut self.m, &self.x, self.y);
        let n = self.added.len();
        match *edit {
            Edit::Bounds(i, lo, hi) => m.set_bounds(x[i], lo, hi).unwrap(),
            Edit::Cost(i, a) => m.set_objective_coefficient(x[i], a).unwrap(),
            Edit::Start(v) => {
                let start: Vec<(Var, f64)> = x.iter().map(|&x| (x, v)).collect();
                m.set_start(&[&start[..], &[(y, -v), (self.b, 1.0)]].concat())
                    .unwrap();
            }
            Edit::Indicator(when, i, a, hi) => {
                let c = m.add_indicator(self.b, when, -INF, a * x[i] + y, hi);
                self.added.push((c.unwrap(), true));
            }
            Edit::Either(i, lo, hi) => {
                let cases = vec![vec![(-INF, x[i] + y, lo)], vec![(hi, x[i] - y, INF)]];
                self.added.push((m.add_either(cases).unwrap(), false));
            }
            Edit::Sos(i) => {
                let c = m.add_sos1(&[y, x[i]]).unwrap();
                self.added.push((c, false));
            }
            Edit::Row(i, j, hi) => {
                let c = m.add_constraint(-INF, x[i] - 0.5 * x[j], hi).unwrap();
                self.added.push((c, true));
            }
            Edit::Sides(k, hi) if n > 0 && self.added[k % n].1 => {
                m.set_sides(self.added[k % n].0, -INF, hi).unwrap();
            }
            Edit::Coefficient(k, i, a) if n > 0 && self.added[k % n].1 => {
                m.set_coefficient(self.added[k % n].0, x[i], a).unwrap();
            }
            Edit::Delete(k) if n > 1 => {
                m.delete_constraint(self.added.swap_remove(k % n).0)
                    .unwrap();
            }
            _ => {}
        }
    }
}

/// A model that is edited and solved again and again has the answer of a new one.
#[test]
fn edits_under_open_conditions_give_the_answer_of_a_new_model() {
    let mut d = Dice(0x5eed_3045);
    let (mut done, mut kept, mut without) = (0, 0, 0);
    for case in 0..24 {
        let curve = ["linear", "convex", "nonconvex"][case % 3];
        let mut live = Live::new(curve);
        let lines = listen(&mut live.m);
        let mut edits = Vec::new();
        for _ in 0..8 {
            let edit = Edit::random(&mut d);
            live.apply(&edit);
            edits.push(edit);
            let again = live.m.solve().unwrap();
            kept += usize::from(held(&lines));
            let mut new = Live::new(curve);
            edits.iter().for_each(|e| new.apply(e));
            let new = new.m.solve().unwrap();
            let about = || format!("case {case} {curve} {edits:?}\n{again:?}\n{new:?}");
            assert!(close(&again, &new), "{}", about());
            if let (Some(v), Some(b)) = (new.objective, again.bound) {
                assert!(b <= v + 1e-4 * v.abs().max(1.0), "{}", about());
            }
            without += usize::from(new.status == SolveStatus::Infeasible);
            done += 1;
        }
    }
    println!("{done} solves, {kept} with the last answer, {without} without a point");
    assert!(done == 24 * 8 && kept > 20 && without > 5);
}

/// Multipliers need the choices at the point, which a kept answer has to have as well.
#[test]
fn a_kept_answer_has_the_multipliers_of_the_first() {
    // min x + 2 y with x + y >= 3, and x - y <= 4 or >= 5: x = 3, y = 0, and a unit more costs 1.
    for top in [10.0, INF] {
        let mut m = Model::new();
        let x = m.add_var(Continuous, 0.0, top).unwrap();
        let y = m.add_var(Continuous, 0.0, top).unwrap();
        let side = m.add_constraint(3.0, x + y, INF).unwrap();
        let cases = vec![vec![(-INF, x - y, 4.0)], vec![(5.0, x - y, INF)]];
        m.add_either(cases).unwrap();
        m.set_objective(Minimize, x + 2.0 * y).unwrap();
        let lines = listen(&mut m);
        for again in [false, true] {
            let s = m.solve().unwrap();
            assert_eq!(held(&lines), again);
            let rate = m.multipliers(&s).unwrap().dual(side).unwrap();
            assert!((rate.abs() - 1.0).abs() < 1e-5, "{top} {again}: {rate}");
        }
    }
}
