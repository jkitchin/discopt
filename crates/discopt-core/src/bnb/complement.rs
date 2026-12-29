//! Complementarity rows: `min(x_i, x_j) = 0` over two variables that cannot be negative.
//!
//! Such a row says that one of the two is 0. Read as the function it is, its relaxation is that
//! of `(x_i + x_j - |x_i - x_j|) / 2`, and a split of a variable at a point inside its box
//! leaves the same row on both sides: `bard1` of MacMPEC, with three such rows and
//! five variables, ended a 5 s search with a bound of 2 where the optimum is 17.
//!
//! So where the form is seen
//!
//! - the relaxation has `w = x_i x_j` with `w <= 0`, which says the same and has the
//!   products other rows share ([`super::spatial_build::build_spatial_spec`]);
//! - the tree splits a row that its point misses into `x_i <= 0` and `x_j <= 0`
//!   ([`super::spatial_tree`]): there are finitely many of these splits, no bound on
//!   a variable is needed, and at the end of a branch the row is exact;
//! - a local solver gets the product, which has a slope at `x_i = x_j`
//!   ([`as_products`]), first with room beside it, `x_i x_j <= t`, and at the end with the
//!   smaller of the two at 0 ([`super::spatial_solve::LocalSolver::solve_with_room`]).
//!
//! **A point is still judged on the row itself.** `x_i x_j <= 1e-6` holds at
//! `x_i = x_j = 1e-3`, a thousand tolerances from the row, and an objective found there is
//! better than the best one of the model: a solver that is given the product proved
//! -2.0e-4 for `scholtes4` of MacMPEC, whose optimum is 0. The residual of
//! `min(x_i, x_j) = 0` is the distance to the nearer of the two sides.
//!
//! `DISCOPT_PAIR_BRANCHING=0` reads the row as the function it is ([`enabled`]).

use crate::bnb::spatial_build::{not_zero, var_leaf};
use crate::expr::{BinOp, ConstraintSense, ExprNode, MathFunc, ModelRepr};

/// The row `row` of a model says that column `i` or column `j` is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    /// Its place among the model's constraints.
    pub row: usize,
    /// One column, whose lower bound is 0 or more.
    pub i: usize,
    /// The other.
    pub j: usize,
}

/// A [`Pair`] in the columns of a relaxation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Complement {
    /// One column.
    pub i: usize,
    /// The other.
    pub j: usize,
    /// The column of their product, if it has one.
    pub w: Option<usize>,
}

impl Complement {
    /// How far `x` is from the nearer side.
    pub fn miss(&self, x: &[f64]) -> f64 {
        x[self.i].min(x[self.j]).max(0.0)
    }

    /// Whether the box with the upper ends `hi` leaves both columns room above 0.
    pub fn open(&self, hi: &[f64]) -> bool {
        hi[self.i] > 0.0 && hi[self.j] > 0.0
    }
}

/// `DISCOPT_PAIR_BRANCHING`: complementarity rows are read as this module says. Default ON,
/// `0` opts out; `docs/dev/performance-plan.md`, section 284, has the measurement.
pub fn enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_PAIR_BRANCHING") {
        Err(_) => true,
        Ok(v) => not_zero("DISCOPT_PAIR_BRANCHING", &v),
    })
}

/// The complementarity rows of `model`, in their order: none where [`enabled`] is off.
pub fn pairs(model: &ModelRepr) -> Vec<Pair> {
    if !enabled() {
        return Vec::new();
    }
    let declared = |j: usize| {
        let at = (model.variables).partition_point(|v| v.offset + v.size <= j);
        let v = &model.variables[at];
        v.lb[j - v.offset]
    };
    let mut out = Vec::new();
    for (row, c) in model.constraints.iter().enumerate() {
        let ExprNode::FunctionCall {
            func: MathFunc::Min,
            args,
        } = model.arena.get(c.body)
        else {
            continue;
        };
        // `min(x, y) >= 0` is two bounds.
        if c.rhs != 0.0 || c.sense == ConstraintSense::Ge {
            continue;
        }
        let [a, b] = args[..] else { continue };
        let column = |id| var_leaf(model, model.arena.get(id));
        let (Some(i), Some(j)) = (column(a), column(b)) else {
            continue;
        };
        if i != j && declared(i) >= 0.0 && declared(j) >= 0.0 {
            out.push(Pair { row, i, j });
        }
    }
    out
}

/// `model` with `x_i x_j <= 0` for each of its [`pairs`], in the same places. `None` where
/// there are none.
pub fn as_products(model: &ModelRepr) -> Option<ModelRepr> {
    let found = pairs(model);
    if found.is_empty() {
        return None;
    }
    let mut out = model.clone();
    for p in found {
        let ExprNode::FunctionCall { args, .. } = model.arena.get(model.constraints[p.row].body)
        else {
            unreachable!("a pair is a row of this form");
        };
        let (op, left, right) = (BinOp::Mul, args[0], args[1]);
        let c = &mut out.constraints[p.row];
        c.body = out.arena.add(ExprNode::BinaryOp { op, left, right });
        c.sense = ConstraintSense::Le;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintRepr, ExprArena, ExprId, ObjectiveSense, VarInfo, VarType};

    /// `x, y >= lb` and one row over them.
    fn model(lb: [f64; 2], func: MathFunc, sense: ConstraintSense, rhs: f64) -> ModelRepr {
        let mut arena = ExprArena::new();
        let mut variables = Vec::new();
        let args: Vec<ExprId> = (0..2)
            .map(|k| {
                let name = format!("x{k}");
                variables.push(VarInfo {
                    name: name.clone(),
                    var_type: VarType::Continuous,
                    offset: k,
                    size: 1,
                    shape: vec![],
                    lb: vec![lb[k]],
                    ub: vec![f64::INFINITY],
                });
                arena.add(ExprNode::Variable {
                    name,
                    index: k,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let objective = args[0];
        let body = arena.add(ExprNode::FunctionCall { func, args });
        ModelRepr {
            arena,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            }],
            variables,
            n_vars: 2,
        }
    }

    #[test]
    fn only_the_exact_form_is_a_pair() {
        use ConstraintSense::{Eq, Ge, Le};
        use MathFunc::{Max, Min};
        let pair = Pair { row: 0, i: 0, j: 1 };
        for sense in [Eq, Le] {
            let m = model([0.0, 0.5], Min, sense, 0.0);
            assert_eq!(pairs(&m), vec![pair]);
            let p = as_products(&m).unwrap();
            assert_eq!(p.constraints[0].sense, Le);
            // The product where the row is met, and where it is missed.
            for (x, want) in [([0.0, 7.0], 0.0), ([2.0, 3.0], 6.0)] {
                assert_eq!(p.evaluate_expr(p.constraints[0].body, &x), want);
            }
        }
        // A column that may be negative, a row that says other things.
        for (lb, func, sense, rhs) in [
            ([-1.0, 0.0], Min, Eq, 0.0),
            ([0.0, -1e-9], Min, Eq, 0.0),
            ([0.0, 0.0], Min, Ge, 0.0),
            ([0.0, 0.0], Min, Eq, 1.0),
            ([0.0, 0.0], Max, Eq, 0.0),
        ] {
            let m = model(lb, func, sense, rhs);
            assert!(pairs(&m).is_empty() && as_products(&m).is_none());
        }
    }

    #[test]
    fn a_miss_is_the_distance_to_the_nearer_side() {
        let p = Complement {
            i: 0,
            j: 1,
            w: None,
        };
        // Its product is 1e-6: within a tolerance that it is a thousand times outside of.
        assert_eq!(p.miss(&[1e-3, 1e-3]), 1e-3);
        assert_eq!(p.miss(&[0.0, 5.0]), 0.0);
        assert_eq!(p.miss(&[-1e-9, 5.0]), 0.0);
        assert!(p.open(&[1.0, f64::INFINITY]) && !p.open(&[1.0, 0.0]));
    }
}
