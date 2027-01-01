//! A nonlinear model whose objective has no end along columns that occur only linearly.
//!
//! Let `y` be the columns that no product, power or function holds. Every row is
//! `a'y + g(x)`, and the objective is `c'y + f(x)`. A direction `d` of `y` with `c'd < 0` that
//! no row `a'd` and no bound of `y` stops leads from any point of the model to points as good
//! as one likes, whatever `g` and `f` are. So the model has no end if it has a point.
//!
//! Such a `d` is what an LP has none of, or is unbounded: `min c'y` over the rows `a'y` with 0
//! for their sides and for each bound that is there. Its engine proves the direction in exact
//! arithmetic ([`crate::linear`]). A search over boxes never does: with `y` free it has no bound in any
//! box, and `min sin(3 x) + 2 y` ended at its time limit.

use crate::linear::INF;
use crate::{no_integer_point, remaining, search_nonlinear, solve, unstarted};
use discopt_core::bnb::point_check::{operands, PointCheck};
use discopt_core::bnb::spatial_solve::{check_nesting, Solution, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ExprArena, ExprId, ExprNode, ModelRepr, UnOp, VarType,
};
use std::cell::Cell;
use std::iter::once;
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

/// The time for the linear program: a share of what is left, and at most this.
const SHARE: u32 = 20;
const MOST: Duration = Duration::from_secs(1);

/// The answer for a model that has such a direction: a point of it, or that it has none. `None`
/// where no direction is found, or no point that the model accepts, and while someone judges
/// the points ([`asks_on_the_way`]).
pub(crate) fn no_end(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let started = Instant::now();
    if opts.judge.is_some() || JUDGED.get() {
        return None;
    }
    let directions = directions(model)?;
    let part = within(crate::NO_END);
    let time = clock::budget(opts.time_limit.map_or(MOST, |t| MOST.min(t / SHARE)));
    let own = SolveOptions {
        time_limit: Some(time),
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

/// The linear program of the directions. `None` where there can be none: the objective has to
/// hold a column with an open side that occurs only linearly.
fn directions(model: &ModelRepr) -> Option<ModelRepr> {
    if model.variables.iter().any(|v| v.size != 1) || check_nesting(model).is_err() {
        return None;
    }
    let roots = || once(model.objective).chain(model.constraints.iter().map(|row| row.body));
    let curved = curved(&model.arena, roots(), model.n_vars)?;
    let open: Vec<(bool, bool)> = (model.variables.iter().zip(&curved))
        .map(|(v, curved)| (!curved && v.lb[0] <= -INF, !curved && v.ub[0] >= INF))
        .collect();
    let mut out = ExprArena::new();
    let mut linear_part = |root: ExprId| {
        let mut terms = Vec::new();
        for (leaf, factors) in summands(&model.arena, root) {
            let ExprNode::Variable { index, .. } = model.arena.get(leaf) else {
                continue;
            };
            if !(open[*index].0 || open[*index].1) {
                continue; // it stays where it is
            }
            // The numbers stand as they are written: what adds them up has to do it exactly.
            let column = out.add(model.arena.get(leaf).clone());
            terms.push(factors.into_iter().fold(column, |right, (op, v)| {
                let left = out.add(ExprNode::Constant(v));
                let (left, right) = match op {
                    BinOp::Div => (right, left),
                    _ => (left, right),
                };
                out.add(ExprNode::BinaryOp { op, left, right })
            }));
        }
        let none = terms.is_empty();
        (out.add(ExprNode::SumOver { terms }), none)
    };
    let (objective, none) = linear_part(model.objective);
    if none {
        return None;
    }
    let mut constraints = Vec::new();
    for row in &model.constraints {
        let (body, none) = linear_part(row.body);
        if !none {
            constraints.push(ConstraintRepr {
                body,
                rhs: 0.0,
                ..row.clone()
            });
        }
    }
    let mut variables = model.variables.clone();
    for (v, (down, up)) in variables.iter_mut().zip(open) {
        // A direction of rational numbers has a multiple of whole ones.
        v.var_type = VarType::Continuous;
        v.lb[0] = if down { f64::NEG_INFINITY } else { 0.0 };
        v.ub[0] = if up { f64::INFINITY } else { 0.0 };
    }
    Some(ModelRepr {
        arena: out,
        objective,
        objective_sense: model.objective_sense,
        constraints,
        variables,
        n_vars: model.n_vars,
    })
}

/// The operations with a number that a summand is under, the innermost first: `2 x / 3` is
/// `(Mul, 2), (Div, 3)` of `x`.
type Factors = Vec<(BinOp, f64)>;

/// What `root` is a sum of, each with the numbers it is multiplied by: columns, numbers, and
/// whatever is no sum.
fn summands(arena: &ExprArena, root: ExprId) -> Vec<(ExprId, Factors)> {
    let number = |id: ExprId| match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::Parameter { value, .. } if value.len() == 1 => Some(value[0]),
        _ => None,
    };
    let times = |mut factors: Factors, op, v| {
        factors.push((op, v));
        factors
    };
    let mut left = vec![(root, Factors::new())];
    let mut found = Vec::new();
    while let Some((id, factors)) = left.pop() {
        match arena.get(id) {
            ExprNode::BinaryOp {
                op: op @ (BinOp::Add | BinOp::Sub),
                left: a,
                right: b,
            } => {
                let second = match op {
                    BinOp::Sub => times(factors.clone(), BinOp::Mul, -1.0),
                    _ => factors.clone(),
                };
                left.extend([(*b, second), (*a, factors)]);
            }
            ExprNode::BinaryOp {
                op: op @ (BinOp::Mul | BinOp::Div),
                left: a,
                right: b,
            } => match (number(*a), number(*b)) {
                (_, Some(v)) => left.push((*a, times(factors, *op, v))),
                (Some(v), _) if *op == BinOp::Mul => left.push((*b, times(factors, *op, v))),
                _ => found.push((id, factors)),
            },
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => left.push((*operand, times(factors, BinOp::Mul, -1.0))),
            ExprNode::SumOver { terms } => {
                left.extend(terms.iter().rev().map(|&t| (t, factors.clone())));
            }
            _ => found.push((id, factors)),
        }
    }
    // The innermost number is the one next to its summand.
    found.iter_mut().for_each(|(_, f)| f.reverse());
    found
}

/// The columns below a summand that is more than a column. `None` for a node without operands
/// that are known.
fn curved(
    arena: &ExprArena,
    roots: impl Iterator<Item = ExprId>,
    columns: usize,
) -> Option<Vec<bool>> {
    let mut curved = vec![false; columns];
    let mut seen = vec![false; arena.len()];
    let mut left = Vec::new();
    for root in roots {
        let whole = |id: &ExprId| !matches!(arena.get(*id), ExprNode::Variable { .. });
        left.extend((summands(arena, root).into_iter().map(|s| s.0)).filter(whole));
        while let Some(id) = left.pop() {
            if std::mem::replace(&mut seen[id.0], true) {
                continue;
            }
            match arena.get(id) {
                ExprNode::Variable { index, .. } => curved[*index] = true,
                node => left.extend(operands(node).ok()?),
            }
        }
    }
    Some(curved)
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
