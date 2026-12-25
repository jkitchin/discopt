//! Functions of one argument that the caller supplies (#2610).
//!
//! An expression names such a function by an [`OperatorId`], which is `Copy` like every
//! other function name, so the relaxation code needs no second path for it. The function
//! itself is held by its [`Registration`]; dropping that ends the name.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use crate::expr::{ExprId, ExprNode, MathFunc, ModelRepr};

/// A function of one argument, known to the solver only through these answers.
///
/// **A certificate is only as good as `range` and the two estimators.** The bound of a
/// solve rests on them and the solver cannot prove them right: one that is wrong can cut
/// off the optimum and still end as `Optimal`, or as `Infeasible` where there is a point.
/// Each answer is compared with `value` at the ends and the middle of its interval, and a
/// solve that finds a contradiction is refused. That catches some mistakes, not all;
/// [`check`] tests more places. The answers are for exact arithmetic; the solver adds its
/// own room for rounding.
///
/// Once a contradiction is found, every solve in the process that reads the operator is
/// refused, one that is running too; register a corrected operator instead. The refusal
/// is made by `discopt_solver::solve`: a program that calls the searches of this crate
/// itself must ask [`fault`] after each.
///
/// A solve may call these from several threads.
pub trait Operator: Send + Sync {
    /// The value at `t`, NaN where there is none. Such a `t` is not feasible, but the
    /// solver has no way to prove that of a whole interval: where the function has a
    /// domain, add it to the model as bounds or as a constraint on the argument.
    fn value(&self, t: f64) -> f64;
    /// The first derivative at `t`. Only the search for feasible points reads it.
    fn derivative(&self, t: f64) -> f64;
    /// The second derivative at `t`. Only the search for feasible points reads it.
    fn second_derivative(&self, t: f64) -> f64;
    /// An interval that holds the value at every `t` in `[lower, upper]` that has one.
    /// Ends may be infinite, in the question and in the answer. The narrower the answer
    /// on a narrow interval, the sooner a solve ends; one that does not shrink to a point
    /// with its interval never lets it end.
    fn range(&self, lower: f64, upper: f64) -> (f64, f64);
    /// A line `(slope, constant)` with `slope * t + constant <= value(t)` for every `t`
    /// in `[lower, upper]`, best near `at`. `None` where there is none to give: the
    /// solver then splits the argument's interval.
    fn underestimator(&self, _lower: f64, _upper: f64, _at: f64) -> Option<(f64, f64)> {
        None
    }
    /// The same from above: `slope * t + constant >= value(t)`.
    fn overestimator(&self, _lower: f64, _upper: f64, _at: f64) -> Option<(f64, f64)> {
        None
    }
}

/// Relative room for the rounding in a range.
const ROOM: f64 = 1e-12;

/// An operator and the first contradiction found in its answers.
struct Entry {
    operator: Box<dyn Operator>,
    fault: OnceLock<String>,
}

static OPERATORS: RwLock<BTreeMap<u64, Arc<Entry>>> = RwLock::new(BTreeMap::new());

/// The name of a registered [`Operator`], never used twice in one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperatorId(u64);

/// Keeps an [`Operator`] registered. Every solve of a model that names the operator
/// must end before this is dropped.
pub struct Registration(OperatorId);

impl Registration {
    /// Register `operator`.
    pub fn new(operator: impl Operator + 'static) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut all = OPERATORS.write().unwrap_or_else(PoisonError::into_inner);
        let entry = Entry {
            operator: Box::new(operator),
            fault: OnceLock::new(),
        };
        all.insert(id, Arc::new(entry));
        Registration(OperatorId(id))
    }

    /// The operator's name.
    pub fn id(&self) -> OperatorId {
        self.0
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut all = OPERATORS.write().unwrap_or_else(PoisonError::into_inner);
        let held = all.remove(&self.0 .0);
        // The caller's own `drop` may use operators, so the lock goes first.
        drop(all);
        drop(held);
    }
}

impl std::fmt::Debug for Registration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// The operator is called through this, with no lock held.
#[derive(Clone)]
pub struct Held(Arc<Entry>);

impl std::ops::Deref for Held {
    type Target = dyn Operator;
    fn deref(&self) -> &Self::Target {
        &*self.0.operator
    }
}

impl Held {
    /// Compare an answer for `[lower, upper]` with the value at up to three places.
    fn compare(&self, (lower, upper): (f64, f64), wrong: impl Fn(f64, f64) -> Option<String>) {
        if self.0.fault.get().is_some() {
            return;
        }
        let middle = match (lower.is_finite(), upper.is_finite()) {
            (true, true) => 0.5 * lower + 0.5 * upper,
            (true, false) => lower + lower.abs().max(1.0),
            (false, true) => upper - upper.abs().max(1.0),
            (false, false) => 0.0,
        };
        for t in [lower, middle, upper] {
            if t.is_finite() && lower <= t && t <= upper {
                let v = self.value(t);
                if let Some(what) = v.is_finite().then(|| wrong(t, v)).flatten() {
                    let _ = self.0.fault.set(what);
                }
            }
        }
    }

    /// The estimator on `[lower, upper]` near `at`: from below, or from above.
    pub fn line(&self, below: bool, lower: f64, upper: f64, at: f64) -> Option<(f64, f64)> {
        let line = if below {
            self.underestimator(lower, upper, at)?
        } else {
            self.overestimator(lower, upper, at)?
        };
        self.compare((lower, upper), |t, v| {
            wrong_line(line, below, (lower, upper), t, v)
        });
        Some(line)
    }
}

/// Room for the rounding in a value.
fn value_room(v: f64) -> f64 {
    1e-9 * v.abs().max(1.0)
}

/// What is wrong with `range(l, u)` if the value at `t` is `v`.
fn wrong_range((low, high): (f64, f64), (l, u): (f64, f64), t: f64, v: f64) -> Option<String> {
    let within = low - value_room(v) <= v && v <= high + value_room(v);
    (!within).then(|| format!("value({t}) = {v} is outside range({l}, {u}) = ({low}, {high})"))
}

/// What is wrong with an estimator on `[l, u]` if the value at `t` is `v`.
fn wrong_line(line: (f64, f64), below: bool, (l, u): (f64, f64), t: f64, v: f64) -> Option<String> {
    let (slope, constant) = line;
    let above = v - (slope * t + constant);
    let gap = if below { above } else { -above };
    let wrong = gap.is_nan() || gap < -value_room(v) - 1e-9 * (slope * t).abs();
    let (name, side) = if below {
        ("underestimator", "above")
    } else {
        ("overestimator", "below")
    };
    wrong.then(|| format!("the {name} {line:?} on [{l}, {u}] is {side} value({t}) = {v}"))
}

/// The first contradiction found so far in the answers of an operator that `model`
/// names. Whatever a solve of the model says is then worth nothing.
pub fn fault(model: &ModelRepr) -> Option<String> {
    (0..model.arena.len()).find_map(|i| match model.arena.get(ExprId(i)) {
        ExprNode::FunctionCall {
            func: MathFunc::Custom(id),
            ..
        } => id.get().0.fault.get().cloned(),
        _ => None,
    })
}

impl OperatorId {
    /// The operator.
    ///
    /// # Panics
    /// When its [`Registration`] is gone.
    pub fn get(self) -> Held {
        let all = OPERATORS.read().unwrap_or_else(PoisonError::into_inner);
        Held(Arc::clone(
            all.get(&self.0).expect("an operator that is registered"),
        ))
    }

    /// [`Operator::range`] with room for rounding, an end at 0 left alone; everything
    /// where the answer is no interval.
    pub fn range(self, (lower, upper): (f64, f64)) -> (f64, f64) {
        let op = self.get();
        let (l, u) = op.range(lower, upper);
        if l <= u {
            op.compare((lower, upper), |t, v| {
                wrong_range((l, u), (lower, upper), t, v)
            });
            (l - ROOM * l.abs(), u + ROOM * u.abs())
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        }
    }
}

/// Compare the answers of `operator` with each other at `points` places in
/// `[lower, upper]`: its values with its range and its estimators, there and on parts of
/// the interval, and its derivatives with difference quotients. `Err` says what
/// disagrees. It is a test, not a proof.
pub fn check(operator: &dyn Operator, lower: f64, upper: f64, points: usize) -> Result<(), String> {
    let finite = lower.is_finite() && upper.is_finite();
    if !finite || lower >= upper || points < 2 {
        return Err("a check needs a finite interval and two points".into());
    }
    let width = upper - lower;
    let at = |k: usize| (lower + width * (k as f64 / (points - 1) as f64)).min(upper);
    let ts: Vec<f64> = (0..points).map(at).collect();
    let mut valued = 0;
    // The whole interval, then ever smaller parts of it.
    let mut size = points;
    while size >= 2 {
        for part in ts.chunks(size).filter(|p| p.len() > 1) {
            let (l, u) = (part[0], part[part.len() - 1]);
            let range = operator.range(l, u);
            let lines = [l, 0.5 * l + 0.5 * u, u].map(|t| {
                (
                    operator.underestimator(l, u, t),
                    operator.overestimator(l, u, t),
                )
            });
            for &t in part {
                let v = operator.value(t);
                if !v.is_finite() {
                    continue;
                }
                valued += 1;
                if let Some(what) = wrong_range(range, (l, u), t, v) {
                    return Err(what);
                }
                for (under, over) in lines {
                    for (line, below) in [(under, true), (over, false)] {
                        let wrong = |line| wrong_line(line, below, (l, u), t, v);
                        if let Some(what) = line.and_then(wrong) {
                            return Err(what);
                        }
                    }
                }
            }
        }
        size /= 2;
    }
    if valued == 0 {
        return Err(format!("there is no value on [{lower}, {upper}]"));
    }
    for &t in &ts[1..points - 1] {
        let h = 1e-6 * width.min(t.abs().max(1.0));
        let pairs: [(&str, f64, f64, f64); 2] = [
            (
                "derivative",
                operator.derivative(t),
                operator.value(t - h),
                operator.value(t + h),
            ),
            (
                "second_derivative",
                operator.second_derivative(t),
                operator.derivative(t - h),
                operator.derivative(t + h),
            ),
        ];
        for (name, given, below, above) in pairs {
            let quotient = (above - below) / (2.0 * h);
            let room = 1e-4 * given.abs().max(1.0) + 1e-14 * (above.abs() + below.abs()) / h;
            let off = (given - quotient).abs();
            if quotient.is_finite() && (off.is_nan() || off > room) {
                return Err(format!(
                    "{name}({t}) = {given}, but the values around it give {quotient}"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `t^2`, with one answer that can be made wrong.
    struct Square(&'static str);
    impl Operator for Square {
        fn value(&self, t: f64) -> f64 {
            t * t
        }
        fn derivative(&self, t: f64) -> f64 {
            2.0 * t + f64::from(self.0 == "derivative")
        }
        fn second_derivative(&self, _: f64) -> f64 {
            2.0 + f64::from(self.0 == "second_derivative")
        }
        fn range(&self, l: f64, u: f64) -> (f64, f64) {
            let low = if l <= 0.0 && 0.0 <= u && self.0 != "range" {
                0.0
            } else {
                (l * l).min(u * u)
            };
            (low, (l * l).max(u * u))
        }
        fn underestimator(&self, _: f64, _: f64, at: f64) -> Option<(f64, f64)> {
            Some((2.0 * at, f64::from(self.0 == "underestimator") - at * at))
        }
        fn overestimator(&self, l: f64, u: f64, _: f64) -> Option<(f64, f64)> {
            let slope = if self.0 == "overestimator" { l } else { l + u };
            Some((slope, -l * u))
        }
    }

    #[test]
    fn a_check_finds_each_wrong_answer() {
        assert_eq!(check(&Square(""), -1.0, 3.0, 101), Ok(()));
        for wrong in [
            "derivative",
            "second_derivative",
            "range",
            "underestimator",
            "overestimator",
        ] {
            let why = check(&Square(wrong), -1.0, 3.0, 101).unwrap_err();
            assert!(why.contains(wrong), "{wrong}: {why}");
        }
        assert!(check(&Square(""), 0.0, f64::INFINITY, 101).is_err());
    }

    #[test]
    fn an_operator_lives_as_long_as_its_registration() {
        struct Dropped(Arc<AtomicU64>);
        impl Operator for Dropped {
            fn value(&self, t: f64) -> f64 {
                t
            }
            fn derivative(&self, _: f64) -> f64 {
                1.0
            }
            fn second_derivative(&self, _: f64) -> f64 {
                0.0
            }
            fn range(&self, _: f64, _: f64) -> (f64, f64) {
                (f64::NAN, 1.0)
            }
        }
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let drops = Arc::new(AtomicU64::new(0));
        let (a, b) = (
            Registration::new(Dropped(Arc::clone(&drops))),
            Registration::new(Square("")),
        );
        assert_ne!(a.id(), b.id());
        assert_eq!(a.id().get().value(3.0), 3.0);
        assert_eq!(a.id().range((0.0, 1.0)), (f64::NEG_INFINITY, f64::INFINITY));
        drop(a);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        assert_eq!(b.id().get().value(3.0), 9.0);
    }
}
