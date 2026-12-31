//! What [`watch_nodes`](crate::watch_nodes) tells is true of the model as given, whatever form
//! of it is searched.

use crate::debug_tests::load;
use crate::{
    solve, solve_if_convex, watch_nodes, Expr, Model, NodeDone, SolveOptions, SolveStatus, Var,
};
use discopt_core::bnb::spatial_solve::Solution;
use discopt_core::debug::{listen_too, Listener, Search};
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// How the searches came about, and whether they are told of.
type Forms = BTreeMap<Vec<&'static str>, (usize, usize)>;

struct Paths(Rc<RefCell<Forms>>);

impl Listener for Paths {
    fn looks(&self) -> bool {
        false
    }

    fn begins(&mut self, search: &Search<'_>) {
        let mut all = self.0.borrow_mut();
        let seen = all.entry(search.path.clone()).or_default();
        *(if search.back.is_some() {
            &mut seen.0
        } else {
            &mut seen.1
        }) += 1;
    }
}

/// `by` on `m` with one who watches the nodes: what it was told, and the forms searched.
fn watched(
    m: &ModelRepr,
    opts: &SolveOptions,
    by: impl Fn(&ModelRepr, &SolveOptions) -> Option<Solution>,
) -> (Option<Solution>, Vec<NodeDone>, Forms) {
    let (all, forms) = (Rc::new(RefCell::new(Vec::new())), Rc::default());
    let to = Rc::clone(&all);
    let watching = watch_nodes(m, opts, move |n| to.borrow_mut().push(n.clone()));
    let paths = listen_too(Box::new(Paths(Rc::clone(&forms))));
    let found = by(m, opts);
    drop(paths);
    drop(watching);
    let told = all.take();
    (found, told, forms.take())
}

/// All of an answer but its times.
fn answer(s: &Solution) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {} {:?}",
        s.method, s.status, s.objective, s.bound, s.root_bound, s.nodes, s.x
    )
}

/// Check what is told of the solve of `m` against its answer without one who watches, and
/// `known`, its optimal value.
fn check(name: &str, m: &ModelRepr, opts: &SolveOptions, known: Option<f64>) -> (usize, Forms) {
    let plain = solve(m, opts).ok();
    let (found, told, forms) = watched(m, opts, |m, o| solve(m, o).ok());
    assert_eq!(
        plain.as_ref().map(answer),
        found.as_ref().map(answer),
        "{name}"
    );
    let Some(found) = found else {
        return (0, forms);
    };
    let sign = match m.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let proven = found.status == SolveStatus::Optimal;
    let known = known.or(found.objective.filter(|_| proven));
    let ends: Vec<(f64, f64)> = (m.variables.iter())
        .flat_map(|v| v.lb.iter().copied().zip(v.ub.iter().copied()))
        .collect();
    let (mut nodes, mut bound, mut best) = (0, f64::NEG_INFINITY, f64::INFINITY);
    for n in &told {
        assert!(n.nodes >= nodes, "{name}: {n:?} after {nodes}");
        nodes = n.nodes;
        assert_eq!(n.x.len(), m.n_vars, "{name}");
        for (j, (x, (l, u))) in n.x.iter().zip(&ends).enumerate() {
            let room = 1e-5 * x.abs().max(1.0);
            assert!(
                *x >= l - room && *x <= u + room,
                "{name}: column {j} at {x}, not in [{l}, {u}]"
            );
        }
        if let Some(b) = n.bound {
            assert!(sign * b >= bound, "{name}: {b} after {}", sign * bound);
            bound = sign * b;
            if let Some(v) = known {
                let room = 1e-6 * v.abs().max(1.0);
                assert!(sign * b <= sign * v + room, "{name}: {b} for {v}");
            }
        }
        if let Some(v) = n.best {
            assert!(sign * v <= best, "{name}: {v} after {}", sign * best);
            best = sign * v;
            if let Some(o) = found.objective {
                assert!(
                    sign * v >= sign * o - 1e-9 * o.abs().max(1.0),
                    "{name}: {v}"
                );
            }
        }
    }
    if bound.is_finite() {
        let last = found.bound.expect("a bound was told of");
        let room = 1e-9 * last.abs().max(1.0);
        assert!(sign * last >= bound - room, "{name}: {last} after {bound}");
    }
    (told.len(), forms)
}

/// Whether a search on this path only helps to find a point.
fn is_help(path: &[&str]) -> bool {
    path.iter().any(|p| crate::debug::HELPERS.contains(p))
}

/// Deterministic, as [`check`] compares two solves to the last bit: by default the convex
/// search looks for points by the clock, and a machine that stalls finds another one.
fn few_nodes() -> SolveOptions {
    SolveOptions {
        max_nodes: 120,
        deterministic: true,
        ..SolveOptions::default()
    }
}

pub(crate) fn whole(m: &Model) -> ModelRepr {
    crate::kept::Kept::of(m, None).split().0
}

fn vars<const N: usize>(m: &mut Model, kind: VarType, low: f64, high: f64) -> [Var; N] {
    std::array::from_fn(|_| m.add_var(kind, low, high).unwrap())
}

#[test]
fn every_form_of_a_model_is_told_of_as_the_model() {
    let (mut told, mut all) = (0, Forms::new());
    for (name, best) in [
        ("alan", None),
        ("ex1224", None),
        ("ex4_1_5", None),
        ("ex8_5_3", None),
        ("flay03m", None),
        ("gkocis", None),
        ("haverly", None),
        ("m3", None),
        ("nvs04", Some(0.72)),
        ("nvs06", Some(1.770_312_5)),
        ("nvs09", Some(-43.134_336_92)),
        ("nvs13", Some(-585.2)),
        ("st_e29", None),
        ("st_e36", None),
        ("st_miqp1", Some(281.0)),
        ("st_testgr3", Some(-20.59)),
        ("syn05hfsg", None),
        ("tls2", None),
    ] {
        let (n, forms) = check(name, &load(name), &few_nodes(), best);
        told += n;
        for (path, (yes, no)) in forms {
            assert!(no == 0 || is_help(&path), "{name}: {path:?}");
            assert!(yes == 0 || !is_help(&path), "{name}: {path:?}");
            *all.entry(path).or_default() = (yes, no);
        }
    }
    let reached = |part| all.iter().any(|(p, n)| p.contains(&part) && n.0 > 0);
    for part in [
        "without fixed and equal columns",
        "smaller model",
        "as a MILP",
        "a try",
        crate::IN_LOGS,
    ] {
        assert!(reached(part), "{part}: {all:?}");
    }
    assert!(told > 300, "{told}");
}

/// Each of these is searched in the form named, if any: with nodes to tell of, and in the units
/// of the model as given.
#[test]
fn a_form_no_listed_model_has_is_told_of_too() {
    use VarType::{Binary, Continuous, Integer};
    let inf = f64::INFINITY;
    let mut built: Vec<(&str, ModelRepr, SolveOptions, Option<f64>)> = Vec::new();

    let blocks = crate::interchange::tests::clusters(false, &crate::interchange::tests::plain);
    let part = "interchangeable blocks in one order";
    built.push((part, whole(&blocks), few_nodes(), None));

    // `(1e16 + 1) x^2 - (1e16 + 2) y^2 = -1` holds at (1, 1), and rounded at no point.
    let mut m = Model::new();
    let [x, y] = vars(&mut m, Binary, 0.0, 1.0);
    let [z] = vars(&mut m, Continuous, 0.0, 3.0);
    let row = 1e16 * (x * x) + x * x - 1e16 * (y * y) - 2.0 * (y * y);
    m.add_constraint(-1.0, row, -1.0).unwrap();
    m.set_objective(ObjectiveSense::Maximize, y + z * y - 0.5 * z.pow(3.0) * y)
        .unwrap();
    let best = 1.0 + (2.0f64 / 3.0).sqrt() * 2.0 / 3.0;
    built.push(("", whole(&m), few_nodes(), Some(best)));

    // The exponential is 15.97 above the number that is taken from it.
    let mut m = Model::new();
    let [x, y] = vars(&mut m, Integer, -4.0, 4.0);
    let left = Expr::from(39.65625).exp() - 166913147968807584.0;
    m.add_constraint(-inf, x * y + x.pow(3.0) + left, 25.5)
        .unwrap();
    m.set_objective(ObjectiveSense::Minimize, y.pow(3.0) - x * y - 2.0 * x)
        .unwrap();
    built.push(("rounded numbers as columns", whole(&m), few_nodes(), None));

    let mut m = Model::new();
    let x: [Var; 2] = vars(&mut m, Continuous, -3.0, 3.0);
    m.add_constraint(1.0, x[0] * x[1], inf).unwrap();
    let goal = x[0] * x[0] + 4.0 * (x[1] * x[1]) - 0.1 * (x[0] * x[0] * x[1] * x[1]);
    m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
    let part = "half of the box, the rest is its mirror image";
    built.push((part, whole(&m), few_nodes(), Some(3.9)));

    // The delay at servers, `f <= r (c - f) / c` with the flow `f`, that must take the demand
    // `d`, and some of them a half more where that gains something.
    let mut m = Model::new();
    let [d] = vars(&mut m, Continuous, 0.0, 1.0);
    let more: [Var; 6] = vars(&mut m, Binary, 0.0, 1.0);
    let (mut cost, mut size) = (-15.0 * d, Expr::from(0.0));
    for (y, k) in more.into_iter().zip([3.0, 5.0, 4.0, 7.0, 6.0, 5.0]) {
        let [f, c, r] = vars(&mut m, Continuous, 0.0, 9.0);
        m.add_constraint(-inf, f * c + f * r - c * r, 0.0).unwrap();
        m.add_constraint(0.0, f - d - 0.5 * y, inf).unwrap();
        m.add_constraint(0.0, c - d - 0.5 * y, inf).unwrap();
        cost = cost + c + r - (2.0 + 0.31 * k) * y;
        size = size + k * y;
    }
    m.add_constraint(-inf, size, 14.0).unwrap();
    m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
    built.push(("with cones", whole(&m), few_nodes(), None));

    // A queue of length `s` for a load of `s / (1 + s)`, at one of its servers or more.
    let mut m = Model::new();
    let (mut cost, mut all) = (Expr::from(0.0), Expr::from(0.0));
    for k in [3.0, 4.0, 4.5, 5.0] {
        let [open] = vars(&mut m, Binary, 0.0, 1.0);
        let [load] = vars(&mut m, Continuous, 0.0, 1.0);
        let [s] = vars(&mut m, Continuous, 0.0, 50.0);
        m.add_constraint(-inf, load - s / (1.0 + s), 0.0).unwrap();
        m.add_constraint(-inf, load - open, 0.0).unwrap();
        cost = cost + k * open + (6.0 - k) * s;
        all += load;
    }
    m.add_constraint(1.7, all, inf).unwrap();
    m.set_objective(ObjectiveSense::Maximize, -1.0 * cost)
        .unwrap();
    built.push(("rewritten", whole(&m), few_nodes(), None));

    // The objective is its logarithm there, and is read back.
    for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
        let mut m = Model::new();
        let [n, k] = vars(&mut m, Integer, 1.0, 9.0);
        let [x] = vars(&mut m, Continuous, 0.5, 7.0);
        m.add_constraint(-inf, 3.0 * n * x.pow(-1.0) + 2.0 * k.pow(-1.0) * x, 5.0)
            .unwrap();
        m.add_constraint(-inf, n * k, 17.0).unwrap();
        let goal = match sense {
            ObjectiveSense::Minimize => 7.0 * n.pow(-1.3) * k.pow(0.7) * x.pow(0.4),
            ObjectiveSense::Maximize => 7.0 * n.pow(1.3) * k.pow(-0.7) * x.pow(-0.4),
        };
        m.set_objective(sense, goal).unwrap();
        built.push((crate::IN_LOGS, whole(&m), few_nodes(), None));
    }

    for (part, m, opts, best) in built {
        let (n, forms) = check(part, &m, &opts, best);
        let told =
            |(p, n): (&Vec<_>, &(usize, _))| (part.is_empty() || p.contains(&part)) && n.0 > 0;
        let told = forms.iter().any(told);
        assert!(told && n > 0, "{part}: {n} nodes, {forms:?}");
        assert!(
            forms.iter().all(|(p, n)| n.1 == 0 || is_help(p)),
            "{forms:?}"
        );
    }
}

/// A box or a sum that is written anew before the search has no name in the path.
#[test]
fn a_form_without_a_name_is_told_of_too() {
    let mut m = Model::new();
    let [z] = vars(&mut m, VarType::Continuous, 0.15, f64::INFINITY);
    let [a, b] = vars(&mut m, VarType::Continuous, 0.1, 2.0);
    let row = z.pow(3.0) - (1.0 + b) * z.pow(2.0) + (1.0 + a) * z - a * b;
    m.add_constraint(0.0, row, 0.0).unwrap();
    m.add_constraint(1.0, a + b, 1.5).unwrap();
    m.set_objective(ObjectiveSense::Maximize, z * a - b.pow(2.0) * z)
        .unwrap();
    let open = whole(&m);
    let mut opts = few_nodes();
    let (n, _) = check("an open side", &open, &opts, None);
    assert!(n > 0);
    opts.extra.pattern_bounds = true;
    let (n, _) = check("bounds from whole rows", &open, &opts, None);
    assert!(n > 0);

    // A sum too deep to be read as it is, over integers with a knapsack row.
    let mut m = Model::new();
    let x: [Var; 30] = vars(&mut m, VarType::Binary, 0.0, 1.0);
    let (mut worth, mut size) = (Expr::from(0.0), Expr::from(0.0));
    for k in 0..6000 {
        let (j, w) = (k % 30, 1.0 + ((k * 37) % 11) as f64);
        worth = worth + (w + 0.1 * (j % 7) as f64) * x[j];
        size = size + (w + 0.1 * (j % 5) as f64) * x[j];
    }
    m.add_constraint(f64::NEG_INFINITY, size, 9000.0).unwrap();
    m.set_objective(ObjectiveSense::Maximize, worth - x[0].pow(4.0))
        .unwrap();
    check("a deep sum", &whole(&m), &few_nodes(), None);
}

/// The convex method alone tells of its nodes as the whole solver does, and of nothing for a
/// model it leaves to others.
#[test]
fn the_convex_method_alone_tells_too() {
    let mut told = 0;
    for name in ["flay03m", "m3", "gkocis", "ex1224", "nvs13", "st_e36"] {
        let m = load(name);
        let by = |m: &ModelRepr, o: &SolveOptions| solve_if_convex(m, o, None).unwrap();
        let plain = by(&m, &few_nodes());
        let (found, nodes, _) = watched(&m, &few_nodes(), by);
        assert_eq!(plain.as_ref().map(answer), found.as_ref().map(answer));
        assert!(found.is_some() || nodes.is_empty(), "{name}");
        told += nodes.len();
        for (n, v) in nodes
            .iter()
            .filter_map(|n| Some((n.bound?, found.as_ref()?.objective?)))
        {
            assert!(n <= v + 1e-6 * v.abs().max(1.0), "{name}: {n} for {v}");
        }
    }
    assert!(told > 50, "{told}");
}
