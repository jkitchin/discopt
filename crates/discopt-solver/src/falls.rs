//! A nonlinear model whose objective has no end along a direction that only its linear part
//! changes along.
//!
//! Let `d` be one that leaves what every product, power and function takes as it is ([`Moves`]),
//! such as one of columns that occur in none. The objective gains `c'd` at each step and a row
//! `a'd`, from wherever. If `c'd < 0` and no row and no bound stops it, it leads from any point
//! of the model to points as good as one likes. So the model has no end if it has a point.
//!
//! Such a `d` is what an LP has none of, or is unbounded: `min c'd` over the rows `a'd` with 0
//! for their sides and for each bound that is there. Its engine proves the direction in exact
//! arithmetic ([`crate::linear`]). A search over boxes never does: with `y` free it has no bound
//! in any box, and `min sin(3 x) + 2 y` ended at its time limit.

use crate::curves::may_fall;
use crate::moves::Moves;
use crate::{no_integer_point, poly, remaining, search_nonlinear, solve, unstarted};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ExprNode, ModelRepr};
use std::cell::Cell;
use std::time::Duration;

thread_local! {
    static JUDGED: Cell<bool> = const { Cell::new(false) };
}

/// Ends what [`asks_on_the_way`] began.
pub(crate) struct Asking(bool);

impl Drop for Asking {
    fn drop(&mut self) {
        JUDGED.set(self.0);
    }
}

/// From here on a caller is asked about the points of the searches ([`crate::solve_judged`]). He
/// may refuse those far along a direction, and the rows he writes then may end it: a search
/// has to go there and ask him.
pub(crate) fn asks_on_the_way() -> Asking {
    Asking(JUDGED.replace(true))
}

/// Whether [`asks_on_the_way`] holds.
pub(crate) fn is_judged() -> bool {
    JUDGED.get()
}

/// The time for the linear program: a share of what is left, and at most this.
const SHARE: u32 = 20;
const MOST: Duration = Duration::from_secs(1);

/// The answer for a model that has such a direction: a point of it, or that it has none. `None`
/// where no direction is found, or no point that the model accepts, and while someone judges the
/// points ([`asks_on_the_way`]).
pub(crate) fn no_end(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let started = Instant::now();
    if opts.judge.is_some() || JUDGED.get() {
        return None;
    }
    let time = clock::budget(opts.time_limit.map_or(MOST, |t| MOST.min(t / SHARE)));
    // Which takes far less time to see than it takes to read all of the rows.
    if !may_fall(model) {
        return None;
    }
    let directions = {
        let _reading = poly::until(started.checked_add(time));
        Moves::of(model)?.down()?
    };
    let part = within(crate::NO_END);
    let own = SolveOptions {
        time_limit: Some(time.saturating_sub(started.elapsed())),
        interrupt: opts.interrupt.clone(),
        ..SolveOptions::default()
    };
    let found = solve(&directions, &own).ok()?;
    drop(part);
    if found.status != SolveStatus::Unbounded {
        return None;
    }
    if let Some(log) = &opts.log {
        log.line("the objective has no end if the model has a point: looking for one");
    }
    if let Some(none) = no_integer_point(model, opts) {
        return Some(none);
    }
    let mut answer = unstarted(model, opts);
    if answer.x.is_none() {
        // Any point will do, and the objective leads away from all of them.
        let mut rows = model.clone();
        rows.objective = rows.arena.add(ExprNode::Constant(0.0));
        let _part = within(crate::FIRST_POINT);
        let own = SolveOptions {
            memory: None, // that of a search for the objective
            ..remaining(opts, started)
        };
        answer = search_nonlinear(&rows, &own).ok()?;
        answer.bound = None;
        answer.root_bound = None;
        if let Some(x) = answer.x.take() {
            // The objective may have no value there.
            let p = PointCheck::new(model).ok()?.check(&x).ok()?;
            (answer.x, answer.objective) = (Some(p.x), Some(p.objective));
        }
    }
    if answer.x.is_some() {
        answer.status = SolveStatus::Unbounded;
    } else if answer.status == SolveStatus::Unresolved {
        answer.status = SolveStatus::InfeasibleOrUnbounded;
    }
    Some(answer)
}

#[cfg(test)]
mod tests {
    use crate::{
        solve, solve_convex_once, solve_if_convex, solve_judged, Caller, Expr, Model,
        ObjectiveSense, Row, SolveOptions, SolveStatus, Var, VarType, Verdict,
    };
    use discopt_core::expr::ModelRepr;
    use std::time::Duration;

    const INF: f64 = f64::INFINITY;

    /// `min f(x) + 2 y` with `-2 <= x <= 2`, a whole number or not, and `y` at most 5.
    fn model(f: impl Fn(Var) -> Expr, whole: bool) -> Model {
        let mut m = Model::new();
        let kind = [VarType::Continuous, VarType::Integer][usize::from(whole)];
        let x = m.add_var(kind, -2.0, 2.0).unwrap();
        let y = m.add_var(VarType::Continuous, -INF, 5.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, f(x) + 2.0 * y)
            .unwrap();
        m
    }

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    fn opts() -> SolveOptions {
        SolveOptions {
            time_limit: Some(Duration::from_secs(20)),
            ..SolveOptions::default()
        }
    }

    /// The entries for convex models, which are not asked by way of `solve`. The local solve of
    /// the one ran off to -1e23, and the other searched to the end of its time.
    #[test]
    fn the_convex_methods_say_it_too() {
        for whole in [false, true] {
            let convex = model(|x| x.exp() + x.pow(2.0), whole);
            let given = repr(&convex);
            let s = solve_if_convex(&given, &opts(), None).unwrap().unwrap();
            assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
            assert!(s.x.is_some() && s.bound.is_none());
            let one = solve_convex_once(&given, &opts(), None, None).unwrap();
            assert_eq!(one.is_some(), !whole);
            if let Some(one) = one {
                assert_eq!(one.solution.status, SolveStatus::Unbounded);
                assert!(one.run.is_none());
            }
            // It takes no proof of convexity, which for the first of these needs the Hessian.
            for f in [|x: Var| x.pow(2.0) + x.sin(), |x: Var| (3.0 * x).sin()] {
                let other = repr(&model(f, whole));
                let s = solve_if_convex(&other, &opts(), None).unwrap();
                assert_eq!(s.unwrap().status, SolveStatus::Unbounded);
                let one = solve_convex_once(&other, &opts(), None, None).unwrap();
                assert_eq!(one.is_some(), !whole);
            }
        }
    }

    /// A caller may refuse all the points on the way, or write the row that ends it.
    #[test]
    fn who_judges_the_points_is_asked() {
        let m = repr(&model(|x| (3.0 * x).sin(), false));
        let caller = Caller {
            judge: Box::new(|_, x| match x[1] < -7.0 {
                true => Verdict::Rows(vec![Row {
                    terms: vec![(1, 1.0)],
                    lower: -7.0,
                    upper: INF,
                }]),
                false => Verdict::Keep,
            }),
            writes_rows: true,
            on_node: None,
        };
        let found = solve_judged(&m, &opts(), caller, |m, o| solve(m, o).map(Some));
        let s = found.unwrap().unwrap().solution;
        assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
        assert!((s.objective.unwrap() + 15.0).abs() < 1e-3, "{s:?}");
        // And no longer after the solve.
        let s = solve(&m, &opts()).unwrap();
        assert_eq!(s.status, SolveStatus::Unbounded);
    }
}
