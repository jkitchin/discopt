//! The caller's own operators, against the same functions built in.

use discopt_solver::{
    check_operator, Expr, Function, Model, ObjectiveSense, Operator, SolveStatus, Var, VarType,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const OPEN: f64 = f64::INFINITY;

/// `e^t`, with or without its tangents and chords, counting how often each is asked.
struct Exp {
    lines: bool,
    asked: Arc<AtomicUsize>,
}

impl Operator for Exp {
    fn value(&self, t: f64) -> f64 {
        t.exp()
    }
    fn derivative(&self, t: f64) -> f64 {
        t.exp()
    }
    fn second_derivative(&self, t: f64) -> f64 {
        t.exp()
    }
    fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
        (lower.exp(), upper.exp())
    }
    fn underestimator(&self, _: f64, _: f64, at: f64) -> Option<(f64, f64)> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        self.lines.then(|| (at.exp(), at.exp() * (1.0 - at)))
    }
    fn overestimator(&self, lower: f64, upper: f64, _: f64) -> Option<(f64, f64)> {
        let slope = (upper.exp() - lower.exp()) / (upper - lower);
        self.lines.then(|| (slope, lower.exp() - slope * lower))
    }
}

/// `sin t`, which only has a range.
struct Sin;

impl Operator for Sin {
    fn value(&self, t: f64) -> f64 {
        t.sin()
    }
    fn derivative(&self, t: f64) -> f64 {
        t.cos()
    }
    fn second_derivative(&self, t: f64) -> f64 {
        -t.sin()
    }
    fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
        use std::f64::consts::{FRAC_PI_2, TAU};
        let (a, b) = (lower.sin(), upper.sin());
        let meets = |at: f64| ((lower - at) / TAU).ceil() * TAU + at <= upper;
        if !(upper - lower).is_finite() {
            return (-1.0, 1.0);
        }
        (
            if meets(-FRAC_PI_2) { -1.0 } else { a.min(b) },
            if meets(FRAC_PI_2) { 1.0 } else { a.max(b) },
        )
    }
}

/// Solve the model `build` makes with the two given functions.
fn best(exp: &dyn Fn(Expr) -> Expr, sin: &dyn Fn(Expr) -> Expr, case: usize) -> (f64, f64, usize) {
    let mut m = Model::new();
    let mut var = |kind, l, u| m.add_var(kind, l, u).unwrap();
    let x = var(VarType::Continuous, -2.0, 2.0);
    let y = var(VarType::Continuous, -1.0, 3.0);
    let n = var(VarType::Integer, 0.0, 4.0);
    let (sense, f) = match case {
        0 => (ObjectiveSense::Minimize, exp(x + y) - 3.0 * x - 2.0 * y),
        1 => {
            // One inside the other, and one read twice.
            let s = sin(2.0 * x + y);
            (ObjectiveSense::Maximize, exp(s.clone()) - s * y)
        }
        2 => {
            m.add_constraint(1.0, exp(x - 0.5 * n) + sin(y * n), OPEN)
                .unwrap();
            m.add_constraint(0.5, sin(x.into()), 0.5).unwrap();
            (ObjectiveSense::Minimize, y + 0.3 * n + x)
        }
        _ => (
            ObjectiveSense::Minimize,
            sin(3.0 * x) * exp(-1.0 * y) + 0.1 * (n - 2.0 * x).pow(2.0),
        ),
    };
    m.set_objective(sense, f).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal, "case {case}: {s:?}");
    assert!(s.nlp_iterations > 0 && s.solutions > 0, "{s:?}");
    (s.objective.unwrap(), s.bound.unwrap(), s.nodes)
}

#[test]
fn they_give_the_answers_of_the_functions_they_stand_for() {
    for case in 0..4 {
        let own = best(&|e| e.exp(), &|e| e.sin(), case);
        for lines in [true, false] {
            let asked = Arc::new(AtomicUsize::new(0));
            let exp = Exp {
                lines,
                asked: Arc::clone(&asked),
            };
            check_operator(&exp, -3.0, 3.0, 65).unwrap();
            check_operator(&Sin, -9.0, 9.0, 129).unwrap();
            asked.store(0, Ordering::Relaxed);
            let (exp, sin) = (Function::new(exp), Function::new(Sin));
            let s = best(&|e| exp.of(e), &|e| sin.of(e), case);
            let gap = 3e-4 * own.0.abs().max(1.0);
            assert!((s.0 - own.0).abs() <= gap, "case {case}: {s:?} {own:?}");
            assert!((s.1 - own.0).abs() <= gap, "case {case}: {s:?} {own:?}");
            assert!(asked.load(Ordering::Relaxed) > 0, "case {case}");
        }
    }
}

#[test]
fn estimators_save_nodes() {
    let run = |lines| {
        let asked = Arc::default();
        let (exp, sin) = (Function::new(Exp { lines, asked }), Function::new(Sin));
        best(&|e| exp.of(e), &|e| sin.of(e), 0).2
    };
    let (with, without) = (run(true), run(false));
    assert!(2 * with < without, "{with} {without}");
}

#[test]
fn a_function_lives_as_long_as_a_model_that_reads_it() {
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, 1.0, 2.0).unwrap();
    let c = {
        let f = Function::new(Sin);
        m.add_constraint(-OPEN, f.of(x), 0.95).unwrap();
        m.set_objective(ObjectiveSense::Maximize, f.of(0.0) + x)
            .unwrap();
        m.add_constraint(1.2, f.of(0.5 * x) + x, OPEN).unwrap()
    };
    let is = |m: &Model, v: f64| {
        let s = m.solve().unwrap();
        assert!((s.objective.unwrap() - v).abs() < 1e-3, "{s:?}");
    };
    is(&m, 2.0);
    // Now only the part before the top of the sine is left.
    m.set_bounds(x, 1.0, 1.8).unwrap();
    is(&m, 0.95f64.asin());
    m.delete_constraint(c).unwrap();
    is(&m, 0.95f64.asin());
}

/// Undefined below 0: such a point is none of the model's.
#[test]
fn a_point_without_a_value_is_not_feasible() {
    struct Root;
    impl Operator for Root {
        fn value(&self, t: f64) -> f64 {
            t.sqrt()
        }
        fn derivative(&self, t: f64) -> f64 {
            0.5 / t.sqrt()
        }
        fn second_derivative(&self, t: f64) -> f64 {
            -0.25 / (t * t.sqrt())
        }
        fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
            (lower.max(0.0).sqrt(), upper.max(0.0).sqrt())
        }
    }
    let root = Function::new(Root);
    let mut m = Model::new();
    let x: Var = m.add_var(VarType::Continuous, -2.0, 4.0).unwrap();
    m.set_objective(ObjectiveSense::Minimize, root.of(x) + 0.5 * x)
        .unwrap();
    m.set_option("max_nodes", 300).unwrap();
    let s = m.solve().unwrap();
    // The least value is 0, at 0. The solver cannot tell that there is none below 0, so
    // the search does not end by itself, and says nothing wrong.
    assert!(s.objective.is_none_or(|v| v >= 0.0), "{s:?}");
    assert!(s.bound.unwrap() <= 1e-9, "{s:?}");
    assert_eq!(s.status, SolveStatus::NodeLimit);
    // With the domain as a bound it does.
    m.set_bounds(x, 0.0, 4.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
    assert!(s.objective.unwrap().abs() <= 1e-4);
}

/// `t^2`, right and with one answer that is wrong.
#[test]
fn a_contradiction_is_refused() {
    struct Square(&'static str);
    impl Operator for Square {
        fn value(&self, t: f64) -> f64 {
            t * t
        }
        fn derivative(&self, t: f64) -> f64 {
            2.0 * t
        }
        fn second_derivative(&self, _: f64) -> f64 {
            2.0
        }
        fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
            let (a, b) = (lower * lower, upper * upper);
            let low = if lower <= 0.0 && 0.0 <= upper {
                0.0
            } else {
                a.min(b)
            };
            let off = if self.0 == "range" { 0.5 } else { 0.0 };
            (low + off, a.max(b))
        }
        fn underestimator(&self, _: f64, _: f64, at: f64) -> Option<(f64, f64)> {
            let off = if self.0 == "underestimator" { 0.5 } else { 0.0 };
            Some((2.0 * at, off - at * at))
        }
        fn overestimator(&self, lower: f64, upper: f64, _: f64) -> Option<(f64, f64)> {
            let off = if self.0 == "overestimator" { 0.5 } else { 0.0 };
            Some((lower + upper, -lower * upper - off))
        }
    }
    for wrong in ["", "range", "underestimator", "overestimator"] {
        let square = Function::new(Square(wrong));
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -1.0, 2.0).unwrap();
        let y = m.add_var(VarType::Continuous, -1.0, 2.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, square.of(x) - x + x * y)
            .unwrap();
        match m.solve() {
            Ok(s) => assert!(
                wrong.is_empty() && s.status == SolveStatus::Optimal,
                "{wrong}: {s:?}"
            ),
            Err(why) => {
                assert_eq!(why.code(), "operator", "{wrong}: {why}");
                assert!(
                    !wrong.is_empty() && why.to_string().contains(wrong),
                    "{why}"
                );
            }
        }
    }
}

/// `t^3 - t`, whose range is read off the ends and the middle: `(0, 0)` on `[-1, 1]`, where
/// the function reaches 0.385.
#[test]
fn a_range_that_misses_a_peak_is_refused() {
    struct Cubic;
    impl Operator for Cubic {
        fn value(&self, t: f64) -> f64 {
            t * t * t - t
        }
        fn derivative(&self, t: f64) -> f64 {
            3.0 * t * t - 1.0
        }
        fn second_derivative(&self, t: f64) -> f64 {
            6.0 * t
        }
        fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
            let all = [lower, 0.5 * (lower + upper), upper].map(|t| self.value(t));
            all.iter()
                .fold((OPEN, -OPEN), |(l, u), &v| (l.min(v), u.max(v)))
        }
    }
    let cubic = Function::new(Cubic);
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
    let y = m.add_var(VarType::Continuous, -9.0, 9.0).unwrap();
    let row = m.add_constraint(0.0, cubic.of(x) - y, 0.0).unwrap();
    m.set_objective(ObjectiveSense::Maximize, y).unwrap();
    let wrong = m.solve();
    assert!(
        matches!(&wrong, Err(why) if why.code() == "operator"),
        "{wrong:?}"
    );
    // With the row that reads it goes the refusal.
    m.delete_constraint(row).unwrap();
    m.add_constraint(0.0, x.pow(3.0) - x - y, 0.0).unwrap();
    let s = m.solve().unwrap();
    assert!((s.objective.unwrap() - 0.3849).abs() < 1e-3, "{s:?}");
}
