//! An end for an open column from a row that no number beyond it keeps, whatever the other columns
//! are in their box.
//!
//! Propagation has one only where it can solve the row for the column. In `ln(y^2 + 1) - y >= -1`
//! and `max(y, -6) + y >= -10` the column is there twice, and each term alone leaves it open. But
//! a row is a [`Growth`] of a column that goes off, and from some power of 2 on that has one sign:
//! `ln(y^2 + 1) - y + 1` is negative for every `y` from 16 on. The side is closed there, and the
//! search does the rest in a box with an end (#3055).

use crate::growth::{from_power, Growth, Q};
use crate::moves::summands;
use crate::poly::exact;
use discopt_core::bnb::point_check::operands;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr};
use num_traits::One;
use std::cell::Cell;
use std::collections::BTreeSet;

/// The powers of 2 that an end is looked for at. The first is well inside the LP layer's infinity.
const POWERS: std::ops::RangeInclusive<i32> = 4..=60;
/// Most nodes read for all rows, and most columns of a row.
const WORK: usize = 200_000;
const COLUMNS: usize = 50;
/// What a point may miss a row by, relative to its side.
const TOLERANCE: f64 = 1e-6;
/// An end that one row has may be what another one needs.
const ROUNDS: usize = 3;

/// The columns of `root` in a term that is no multiple of one, if there are at most [`COLUMNS`].
/// Propagation has the ends of the others.
fn columns(model: &ModelRepr, root: ExprId) -> Option<BTreeSet<usize>> {
    let (mut all, mut seen) = (BTreeSet::new(), BTreeSet::new());
    let terms = summands(&model.arena, root)?;
    let mut left: Vec<ExprId> = (terms.into_iter().map(|(id, _)| id))
        .filter(|id| !matches!(model.arena.get(*id), ExprNode::Variable { .. }))
        .collect();
    while let Some(id) = left.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let node = model.arena.get(id);
        if let ExprNode::Variable { index, .. } = node {
            all.insert(*index);
        }
        left.extend(operands(node).into_iter().flatten());
        if all.len() > COLUMNS {
            return None;
        }
    }
    Some(all)
}

/// Closes open sides of the box `lo`, `hi` of `model`, but for those of the columns `loose`, and
/// says how many.
pub(crate) fn close(
    model: &ModelRepr,
    loose: &[usize],
    lo: &mut [f64],
    hi: &mut [f64],
    until: Option<Instant>,
) -> usize {
    let open = |v: f64| v.abs() >= crate::linear::INF;
    let end = |v: f64| {
        if open(v) {
            v.signum() * f64::INFINITY
        } else {
            v
        }
    };
    let work = Cell::new(WORK);
    let rows: Vec<_> = (model.constraints.iter())
        .filter_map(|row| Some((row, columns(model, row.body)?)))
        .collect();
    let mut closed = 0;
    for _ in 0..ROUNDS {
        let before = closed;
        for (row, columns) in &rows {
            for &j in columns.iter().filter(|j| !loose.contains(j)) {
                for up in [false, true] {
                    if !open(if up { hi[j] } else { lo[j] }) {
                        continue;
                    }
                    if until.is_some_and(|t| Instant::now() >= t) {
                        return closed;
                    }
                    let by = if up { Q::one() } else { -Q::one() };
                    let column = |k: usize| match k == j {
                        true => Growth::power(by.clone(), 1),
                        false => Growth::between(end(lo[k]), end(hi[k])).unwrap_or_default(),
                    };
                    // Whether no number from `2^k` on keeps the row.
                    let breaks = |k: i32| {
                        from_power(k, || {
                            let own = Growth::of(model, row.body, &column, &work)?;
                            let slack = TOLERANCE * row.rhs.abs().max(1.0);
                            let past = |side: f64| {
                                Some(own.clone().plus(&Growth::constant(-exact(side)?)))
                            };
                            let above = || Some(!past(row.rhs + slack)?.signs().0);
                            let below = || Some(!past(row.rhs - slack)?.signs().1);
                            match row.sense {
                                ConstraintSense::Le => above(),
                                ConstraintSense::Ge => below(),
                                ConstraintSense::Eq => Some(above()? || below()?),
                            }
                        }) == Some(true)
                    };
                    let (mut none, mut some) = (*POWERS.start() - 1, *POWERS.end());
                    if !breaks(some) {
                        continue;
                    }
                    while some - none > 1 {
                        let k = (none + some) / 2;
                        *(if breaks(k) { &mut some } else { &mut none }) = k;
                    }
                    let at = 2.0f64.powi(some);
                    if up {
                        hi[j] = at.max(lo[j]);
                    } else {
                        lo[j] = (-at).min(hi[j]);
                    }
                    closed += 1;
                }
            }
        }
        if closed == before {
            break;
        }
    }
    closed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole as repr;
    use crate::{solve, Expr, Model, ObjectiveSense, SolveOptions, SolveStatus, Var, VarType};
    use std::time::Duration;

    const OPEN: f64 = f64::INFINITY;

    /// `lo <= body <= hi` over columns in `boxes`, with `goal` to minimize.
    fn model(
        boxes: &[(f64, f64)],
        goal: impl Fn(&[Var]) -> Expr,
        (lo, body, hi): (f64, impl Fn(&[Var]) -> Expr, f64),
    ) -> ModelRepr {
        let mut m = Model::new();
        let v: Vec<Var> = (boxes.iter())
            .map(|&(lo, hi)| m.add_var(VarType::Continuous, lo, hi).unwrap())
            .collect();
        m.add_constraint(lo, body(&v), hi).unwrap();
        m.set_objective(ObjectiveSense::Minimize, goal(&v)).unwrap();
        repr(&m)
    }

    fn ends(m: &ModelRepr) -> Vec<(f64, f64)> {
        let (mut lo, mut hi): (Vec<_>, Vec<_>) =
            (m.variables.iter().map(|v| (v.lb[0], v.ub[0]))).unzip();
        close(m, &[], &mut lo, &mut hi, None);
        lo.into_iter().zip(hi).collect()
    }

    /// Rows that hold a column back with another term of it. All but the last two had no bound.
    #[test]
    fn a_row_that_no_far_number_keeps_has_an_end() {
        let free = (-OPEN, OPEN);
        let y = |v: &[Var]| v[0].into();
        type Body = fn(&[Var]) -> Expr;
        let cases: [(&str, f64, Body, f64, (f64, f64)); 8] = [
            (
                "max",
                -10.0,
                |v| Expr::from(v[0]).max(-6.0) + v[0],
                OPEN,
                (-16.0, OPEN),
            ),
            (
                "ln",
                -1.0,
                |v| (v[0].pow(2.0) + 1.0).log() - v[0],
                OPEN,
                (-OPEN, 16.0),
            ),
            (
                "exp",
                -OPEN,
                |v| v[0].exp() - 1e6 * v[0],
                5.0,
                (-16.0, 32.0),
            ),
            (
                "root",
                -OPEN,
                |v| v[0] - 1e3 * v[0].abs().sqrt(),
                0.0,
                (-OPEN, 1048576.0),
            ),
            (
                "tanh",
                -OPEN,
                |v| v[0] * (1e-3 * v[0]).tanh(),
                1e3,
                (-2048.0, 2048.0),
            ),
            (
                "wave",
                -OPEN,
                |v| v[0].abs() + 9.0 * v[0].sin(),
                50.0,
                (-64.0, 64.0),
            ),
            ("even", -OPEN, |v| v[0] * v[0].sin(), 1.0, (-OPEN, OPEN)),
            ("no end", -OPEN, |v| v[0].log() - v[0], 1.0, (-OPEN, OPEN)),
        ];
        for (name, lo, body, hi, end) in cases {
            assert_eq!(ends(&model(&[free], y, (lo, body, hi))), [end], "{name}");
        }
    }

    /// The models of #3055 that ended at the time limit without a bound.
    #[test]
    fn models_with_such_a_row_are_proved() {
        let free = (-OPEN, OPEN);
        let max = model(
            &[free],
            |v| v[0].into(),
            (-10.0, |v: &[Var]| Expr::from(v[0]).max(-6.0) + v[0], OPEN),
        );
        let ln = model(
            &[free; 2],
            |v| 2.0 * v[0].pow(2.0) - 2.0 * v[1],
            (-1.0, |v: &[Var]| (v[1].pow(2.0) + 1.0).log() - v[1], OPEN),
        );
        let opts = SolveOptions {
            time_limit: Some(Duration::from_secs(60)),
            ..SolveOptions::default()
        };
        for (m, value) in [(max, -5.0), (ln, -7.348_12)] {
            let s = solve(&m, &opts).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!(
                (s.objective.unwrap() - value).abs() < 1e-3,
                "{:?}",
                s.objective
            );
        }
    }

    /// Random rows of two columns, one of them in a box: no point past an end keeps the row.
    #[test]
    fn no_point_past_an_end_keeps_the_row() {
        let mut state = 7u64;
        let mut unit = move || {
            state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut closed, mut looked) = (0, 0);
        for _ in 0..3_000 {
            let n: Vec<f64> = (0..8).map(|_| unit()).collect();
            let by =
                |k: usize| ((n[k] * 9.0).floor() - 4.0) * 10f64.powi((n[k + 1] * 5.0) as i32 - 2);
            let term = |x: Var, kind: f64| -> Expr {
                match (kind * 12.0) as i32 {
                    0 => x.pow(2.0),
                    1 => x.pow(3.0),
                    2 => (x.pow(2.0) + 1.0).log(),
                    3 => x.abs().sqrt(),
                    4 => (0.1 * x).exp(),
                    5 => x.sin(),
                    6 => x.tanh(),
                    7 => x.atan(),
                    8 => 1.0 / (x.pow(2.0) + 1.0),
                    9 => Expr::from(x).max(3.0),
                    10 => x * x.cos(),
                    _ => x.abs(),
                }
            };
            let body = |v: &[Var]| {
                by(0) * v[0]
                    + by(2) * term(v[0], n[4])
                    + by(1) * term(v[0], n[5]) * v[1]
                    + by(3) * term(v[1], n[6])
            };
            let m = model(
                &[(-OPEN, OPEN), (-1.0, 2.0)],
                |v| v[0].into(),
                (-OPEN, body, 5.0),
            );
            let (lo, hi) = ends(&m)[0];
            for (end, sign) in [(hi, 1.0), (-lo, -1.0)] {
                if end == OPEN {
                    continue;
                }
                closed += 1;
                for k in 0..40 {
                    let x = [
                        sign * end * 2f64.powf(k as f64 * 0.2 + unit() * 0.2),
                        3.0 * unit() - 1.0,
                    ];
                    let own = m.evaluate_expr(m.constraints[0].body, &x);
                    looked += 1;
                    assert!(
                        own.is_nan() || own > m.constraints[0].rhs,
                        "{x:?} keeps it: {own}"
                    );
                }
            }
        }
        assert!(closed > 500 && looked > 10_000, "{closed} {looked}");
    }
}
