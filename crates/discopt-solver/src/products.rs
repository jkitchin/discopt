//! Products with 0/1 variables written as linear rows (#2610).
//!
//! `w = x1 x2 ... xk` of 0/1 variables is `w <= xi`, `w >= sum xi - k + 1`, `0 <= w <= 1`
//! (Fortet 1960; Glover & Woolsey 1974), and `v = w z` with `z` in `[l, u]` is
//! `l w <= v <= u w`, `z - u (1 - w) <= v <= z - l (1 - w)` (Glover 1975). Both are exact
//! where the `xi` are 0 or 1, so a model with no other nonlinear terms is a MILP.

use crate::boolean::flattened;
use crate::linear::is_linear;
use crate::logic::{implied_bounds, Lowered, Writer};
use crate::poly::{Monomial, Poly};
use discopt_core::expr::{ExprId, ModelRepr, VarType};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::collections::HashMap;
use std::time::Instant;

/// Most products written out. A MILP of more is slower than the spatial search.
const MAX_PRODUCTS: usize = 20_000;
/// The solver's infinity.
const INF: f64 = 1e20;

/// `model` as a linear one with more variables, if its nonlinear terms are such products.
pub(crate) fn linearized(model: &ModelRepr, deadline: Option<Instant>) -> Option<Lowered> {
    if model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let binary: Vec<bool> = (model.variables.iter())
        .map(|v| match v.var_type {
            VarType::Binary => true,
            VarType::Integer => v.lb[0] >= 0.0 && v.ub[0] <= 1.0,
            VarType::Continuous => false,
        })
        .collect();
    if !binary.contains(&true) {
        return None;
    }
    let plain = |j: usize| Poly::line(j, BigRational::one(), BigRational::zero());
    let roots = std::iter::once(model.objective).chain(model.constraints.iter().map(|c| c.body));
    let mut bodies: Vec<Option<Poly>> = Vec::new();
    let mut products = 0;
    for root in roots {
        if model.arena.is_linear(root) {
            bodies.push(None);
            continue;
        }
        let body = flattened(Poly::of(model, root, &plain)?, &|j| binary[j]);
        for m in body
            .0
            .keys()
            .filter(|m| m.len() > 1 || m.iter().any(|t| t.1 > 1))
        {
            let mut others = m.iter().filter(|t| !binary[t.0]);
            if others.next().is_some_and(|t| t.1 > 1) || others.next().is_some() {
                return None;
            }
            products += 1;
        }
        if products > MAX_PRODUCTS {
            return None;
        }
        bodies.push(Some(body));
    }

    let bounds = implied_bounds(model, deadline);
    let mut w = Writer::new(model.clone());
    let mut made: HashMap<Monomial, usize> = HashMap::new();
    let mut written: Vec<Option<ExprId>> = Vec::with_capacity(bodies.len());
    for body in bodies {
        let Some(body) = body else {
            written.push(None);
            continue;
        };
        let mut terms = Vec::with_capacity(body.0.len());
        let mut constant = 0.0;
        // In a fixed order: a hash map's changes from run to run.
        let mut sorted: Vec<(Monomial, f64)> = Vec::with_capacity(body.0.len());
        for (m, c) in body.0 {
            sorted.push((m, c.to_f64()?));
        }
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        for (m, c) in sorted {
            match m.len() {
                0 => constant = c,
                1 => terms.push((m[0].0, c)),
                _ => terms.push((product(&mut w, &mut made, m, &binary, &bounds)?, c)),
            }
        }
        written.push(Some(w.sum(&terms, constant)));
    }
    let mut written = written.into_iter();
    if let Some(id) = written.next().flatten() {
        w.model.objective = id;
    }
    for (c, id) in w.model.constraints.iter_mut().zip(written) {
        c.body = id.unwrap_or(c.body);
    }
    is_linear(&w.model).then(|| Lowered::rewritten(model.clone(), w.model))
}

/// The column of a product, written if it is new.
fn product(
    w: &mut Writer,
    made: &mut HashMap<Monomial, usize>,
    m: Monomial,
    binary: &[bool],
    bounds: &[(f64, f64)],
) -> Option<usize> {
    if let Some(&j) = made.get(&m) {
        return Some(j);
    }
    let other = m.iter().map(|t| t.0).find(|&j| !binary[j]);
    let column = match other {
        None => {
            let j = w.column("product", VarType::Continuous, 0.0, 1.0);
            for &(x, _) in &m {
                w.row(&[(j, 1.0), (x, -1.0)], f64::NEG_INFINITY, 0.0, "product");
            }
            let mut all: Vec<(usize, f64)> = m.iter().map(|t| (t.0, -1.0)).collect();
            all.push((j, 1.0));
            w.row(&all, 1.0 - m.len() as f64, f64::INFINITY, "product");
            j
        }
        Some(z) => {
            let switches: Monomial = m.iter().copied().filter(|t| t.0 != z).collect();
            let s = match switches.len() {
                1 => switches[0].0,
                _ => product(w, made, switches, binary, bounds)?,
            };
            let (l, u) = bounds[z];
            if l <= -INF || u >= INF {
                return None;
            }
            let kind = VarType::Continuous;
            let j = w.column("product", kind, l.min(0.0), u.max(0.0));
            let below = f64::NEG_INFINITY;
            w.row(&[(j, 1.0), (s, -u)], below, 0.0, "product");
            w.row(&[(j, 1.0), (s, -l)], 0.0, f64::INFINITY, "product");
            w.row(&[(j, 1.0), (z, -1.0), (s, -l)], below, -l, "product");
            w.row(
                &[(j, 1.0), (z, -1.0), (s, -u)],
                -u,
                f64::INFINITY,
                "product",
            );
            j
        }
    };
    made.insert(m, column);
    Some(column)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, SolveOptions, SolveStatus, Var};
    use discopt_core::expr::ObjectiveSense;

    #[test]
    fn without_time_a_corner_is_a_point() {
        let mut m = Model::new();
        let x: Vec<Var> = (0..4)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        let z = m.add_var(VarType::Integer, -2.0, 3.0).unwrap();
        let goal = x[0] * x[1] * z - 5.0 * (x[2] * x[3]);
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        let opts = SolveOptions {
            time_limit: Some(std::time::Duration::ZERO),
            ..SolveOptions::default()
        };
        let repr = crate::kept::Kept::of(&m, None).split().0;
        let s = crate::solve(&repr, &opts).unwrap();
        assert_eq!(s.status, SolveStatus::TimeLimit);
        assert_eq!(s.objective, Some(-2.0)); // everything at its upper end
    }

    /// Random models of such products: the rewritten one has the same value at every
    /// point of a grid, and the same optimum as the points show.
    #[test]
    fn agrees_with_every_point() {
        let mut state = 0x1235u64;
        let mut below = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut taken = 0;
        for case in 0..60 {
            let mut m = Model::new();
            let x: Vec<Var> = (0..3)
                .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
                .collect();
            let z = m.add_var(VarType::Integer, -2.0, 3.0).unwrap();
            let mut poly = |count: usize| -> Vec<(f64, u64, bool)> {
                (0..count)
                    .map(|_| (below(9) as f64 - 4.0, below(8), below(2) == 0))
                    .collect()
            };
            let write = |p: &[(f64, u64, bool)]| -> Expr {
                p.iter()
                    .map(|&(c, some, with)| {
                        let start = if with { c * z } else { Expr::from(c) };
                        let of = (0..3).filter(|k| some >> k & 1 == 1);
                        of.fold(start, |e, k| e * (x[k] + 0.0).pow(2.0))
                    })
                    .sum()
            };
            let value = |p: &[(f64, u64, bool)], bits: u64, z: f64| -> f64 {
                let on = p.iter().filter(|t| bits & t.1 == t.1);
                on.map(|t| if t.2 { t.0 * z } else { t.0 }).sum()
            };
            let (goal, row) = (poly(7), poly(5));
            m.set_objective(ObjectiveSense::Minimize, write(&goal))
                .unwrap();
            m.add_constraint(-3.0, write(&row), 2.0).unwrap();
            let mut best = f64::INFINITY;
            for bits in 0..8 {
                for z in -2..=3 {
                    let z = f64::from(z);
                    if (-3.0..=2.0).contains(&value(&row, bits, z)) {
                        best = best.min(value(&goal, bits, z));
                    }
                }
            }
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            if is_linear(&repr) {
                continue;
            }
            let lowered = linearized(&repr, None).expect("only such products");
            let s = crate::solve(lowered.model(), &SolveOptions::default()).unwrap();
            let s = lowered.judge(s, &SolveOptions::default(), None);
            if best == f64::INFINITY {
                assert_eq!(s.status, SolveStatus::Infeasible, "{case}");
            } else {
                assert_eq!(s.status, SolveStatus::Optimal, "{case}");
                assert!((s.objective.unwrap() - best).abs() < 1e-6, "{case}");
                assert_eq!(s.x.unwrap().len(), 4);
            }
            taken += 1;
        }
        assert!(taken > 40, "{taken}");
    }
}
