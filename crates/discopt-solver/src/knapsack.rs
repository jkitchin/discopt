//! Pricing of a 0/1 or integer knapsack block by dynamic programming (#2610): one row of
//! nonnegative weights, whose side a 0/1 variable may switch, with the pairs of items that
//! exclude each other and the subset-row cuts that [`crate::columns`] adds. Whole variables
//! count as so many items of the same kind. As in [`crate::lots`], each row must be
//! understood. The recursion is `discopt_core::knapsack_cuts`.
//!
//! After the knapsack oracles in `discopt/decomposition/dantzig_wolfe/pricing.py`.

use crate::lots::{factors, scale};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::expr::{ConstraintSense, ModelRepr, VarType};
use discopt_core::knapsack_cuts::{price as cheapest, KnapsackProblem, Penalty, MAX_ITEMS};
use std::collections::BTreeSet;

/// Limits of the recursion.
const LABELS: usize = 100_000;
const WORK: usize = 5_000_000;

/// The weights of the items, the capacity, and the variable that switches it.
type Load = (Vec<(usize, f64)>, f64, Option<usize>);

/// The minimum of `part` and where it is, if `part` is a knapsack; `Some(None)` when it is
/// one without a solution.
pub(crate) fn price(part: &ModelRepr) -> Option<Option<(f64, Vec<f64>)>> {
    let whole = |v: &discopt_core::expr::VarInfo| {
        let copies = v.ub[0] - v.lb[0].min(0.0);
        v.var_type != VarType::Continuous && v.lb[0] >= 0.0 && copies <= MAX_ITEMS as f64
    };
    if !part.variables.iter().all(whole) {
        return None;
    }
    let (goal, _) = factors(&part.arena, part.objective)?;
    let mut load: Option<Load> = None;
    let mut apart: Vec<Vec<usize>> = Vec::new();
    // The rows of a cut and the variable that pays for it.
    let mut cuts: Vec<(Vec<usize>, usize)> = Vec::new();
    for c in &part.constraints {
        let (row, exact) = factors(&part.arena, c.body)?;
        let sign = match c.sense {
            ConstraintSense::Le => 1.0,
            ConstraintSense::Ge => -1.0,
            ConstraintSense::Eq => return None,
        };
        let side = sign * c.rhs;
        let (up, down): (Vec<(usize, f64)>, Vec<_>) = (row.iter())
            .map(|(&j, f)| (j, sign * f.0))
            .partition(|t| t.1 >= 0.0);
        let ones = up.iter().all(|t| t.1 == 1.0);
        let on = || up.iter().map(|t| t.0).collect::<Vec<usize>>();
        let binary = |j: usize| part.variables[j].ub[0] <= 1.0;
        match down[..] {
            [] if exact && ones && side == 1.0 => apart.push(on()),
            [(z, -2.0)] if exact && ones && side == 1.0 && binary(z) => cuts.push((on(), z)),
            [] if exact && load.is_none() => load = Some((up, side, None)),
            [(y, f)] if exact && load.is_none() && side == 0.0 && binary(y) => {
                load = Some((up, -f, Some(y)));
            }
            _ => return None,
        }
    }
    let (weights, capacity, switch) = load?;
    // The switch and the variables that pay belong to one row each, and a cut costs.
    let special: BTreeSet<usize> = cuts.iter().map(|c| c.1).chain(switch).collect();
    let rows = cuts.iter().map(|c| &c.0).chain(&apart).flatten();
    let known = rows.chain(weights.iter().map(|w| &w.0));
    let cost = |j: usize| goal.get(&j).map_or(0.0, |f| f.0);
    let pays = |z: usize| cost(z) >= 0.0 && part.variables[z].lb[0] == 0.0;
    if special.len() != cuts.len() + usize::from(switch.is_some())
        || known.into_iter().any(|j| special.contains(j))
        || !cuts
            .iter()
            .all(|c| pays(c.1) && part.variables[c.1].ub[0] == 1.0)
    {
        return None;
    }
    let numbers: Vec<f64> = weights.iter().map(|w| w.1).chain([capacity]).collect();
    let scale = scale(&numbers)?;
    let mut weight = vec![0usize; part.n_vars];
    for &(j, w) in &weights {
        weight[j] = (w * scale).round() as usize;
    }
    // Items in the order of their variables, the copies of one next to each other.
    let mut problem = KnapsackProblem::default();
    let mut of: Vec<usize> = Vec::new();
    for (j, v) in part.variables.iter().enumerate() {
        if special.contains(&j) {
            continue;
        }
        let (least, most) = (v.lb[0].ceil() as usize, v.ub[0].floor() as usize);
        if least > most {
            return Some(None);
        }
        for copy in 0..most {
            of.push(j);
            problem.weight.push(weight[j]);
            problem.cost.push(cost(j));
            problem.must.push(copy < least);
        }
        if of.len() > MAX_ITEMS {
            return None;
        }
    }
    for row in &apart {
        let on: Vec<usize> = (0..of.len()).filter(|&i| row.contains(&of[i])).collect();
        for (k, &a) in on.iter().enumerate() {
            problem.apart.extend(on[k + 1..].iter().map(|&b| (a, b)));
        }
    }
    for (row, z) in &cuts {
        let on = (0..of.len()).filter(|&i| row.contains(&of[i]));
        problem.cuts.push(Penalty {
            items: on.map(|i| (i, 1)).collect(),
            den: 2,
            sigma: cost(*z),
        });
    }
    let mut best: Option<(f64, Vec<usize>, bool)> = None;
    for on in [false, true] {
        let allowed = switch.map_or(on, |y| {
            let v = &part.variables[y];
            v.lb[0] <= f64::from(u8::from(on)) && f64::from(u8::from(on)) <= v.ub[0]
        });
        let room = if on { (capacity * scale).round() } else { 0.0 };
        if !allowed || room < 0.0 {
            continue;
        }
        problem.capacity = room as usize;
        let found = cheapest(&problem, 1, LABELS, WORK).ok()?;
        if let Some((value, items)) = found.into_iter().next() {
            let value = value + switch.filter(|_| on).map_or(0.0, cost);
            if best.as_ref().is_none_or(|b| value < b.0) {
                best = Some((value, items, on));
            }
        }
    }
    let Some((value, items, on)) = best else {
        return Some(None);
    };
    let mut x = vec![0.0; part.n_vars];
    items.iter().for_each(|&i| x[of[i]] += 1.0);
    for (row, z) in &cuts {
        x[*z] = (row.iter().map(|&j| x[j]).sum::<f64>() / 2.0).floor();
    }
    if let Some(y) = switch {
        x[y] = f64::from(u8::from(on));
    }
    // Rounding: of the costs, and what the recursion leaves open.
    let (mut size, mut off) = (1.0f64, 0.0f64);
    for (&j, &(_, sum, count)) in &goal {
        let range = part.variables[j].ub[0];
        size += sum * range;
        off += (count + 8) as f64 * f64::EPSILON * sum * range;
    }
    let loss = 1e-11 * size + off;
    // As in `lots`: a point of the block at that value, or something was misread.
    let at = PointCheck::new(part).ok()?.check(&x).ok()?.objective;
    ((at - value).abs() <= 1e-9 * size).then_some(Some((value - loss, x)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, ObjectiveSense, SolveStatus, Var};

    /// Random knapsacks with switches, forced items, copies, pairs and cuts, against
    /// ordinary solves.
    #[test]
    fn the_recursion_finds_what_a_solve_does() {
        let mut state = 3u64;
        let mut int = |lo: i32, hi: i32| {
            state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            let unit = (state >> 33) as f64 / (1u64 << 31) as f64;
            f64::from(lo) + (unit * f64::from(hi - lo + 1)).floor()
        };
        let (mut empty, mut solved) = (0, 0);
        let end = f64::NEG_INFINITY;
        for round in 0..60 {
            let unit = if round % 3 == 2 { 0.1 } else { 1.0 };
            let mut m = Model::new();
            let (mut cost, mut load) = (Expr::from(0.0), Expr::from(0.0));
            let mut x: Vec<Var> = Vec::new();
            for j in 0..6 {
                let most = if j < 4 { 1.0 } else { int(1, 3) };
                let least = f64::from(u8::from(int(0, 5) == 0.0));
                x.push(m.add_var(VarType::Integer, least, most).unwrap());
                cost += int(-9, 3) * x[j];
                load += int(0, 6) * unit * x[j];
            }
            if round % 2 == 0 {
                let y = m
                    .add_var(VarType::Binary, int(-3, 1).max(0.0), 1.0)
                    .unwrap();
                cost += int(-2, 12) * y;
                m.add_constraint(end, load - int(3, 12) * unit * y, 0.0)
                    .unwrap();
            } else {
                m.add_constraint(end, load, int(2, 12) * unit).unwrap();
            }
            if round % 4 > 1 {
                m.add_constraint(end, x[0] + x[1], 1.0).unwrap();
            }
            if round % 5 > 2 {
                let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
                m.add_constraint(end, x[1] + x[2] + x[3] - 2.0 * z, 1.0)
                    .unwrap();
                cost += int(0, 8) * z;
            }
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let part = crate::kept::Kept::of(&m, None).split().0;
            let whole = m.solve().unwrap();
            match price(&part).expect("a knapsack") {
                None => {
                    assert_eq!(whole.status, SolveStatus::Infeasible, "{round}");
                    empty += 1;
                }
                Some((least, _)) => {
                    let best = whole.objective.expect("a point");
                    assert!((least - best).abs() <= 1e-3, "{round}: {least} {best}");
                    solved += 1;
                }
            }
        }
        assert!(empty > 3 && solved > 30, "{empty} {solved}");
    }

    /// Something more than a knapsack is not priced as one.
    #[test]
    fn nothing_else_passes_for_a_knapsack() {
        for change in 0..7 {
            let mut m = Model::new();
            let kind = if change == 1 {
                VarType::Continuous
            } else {
                VarType::Integer
            };
            let x = m.add_var(kind, 0.0, 1.0).unwrap();
            let y = m.add_var(VarType::Integer, 0.0, 2.0).unwrap();
            let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            let end = f64::NEG_INFINITY;
            let weight = if change == 2 { -3.0 } else { 3.0 };
            m.add_constraint(end, weight * x + 2.0 * y, 5.0).unwrap();
            m.add_constraint(end, x + y - 2.0 * z, 1.0).unwrap();
            match change {
                3 => m.add_constraint(end, 2.0 * x + 3.0 * y, 5.0).unwrap(),
                4 => m.add_constraint(0.0, 1.0 * x - y, 0.0).unwrap(),
                5 => m.add_constraint(end, x + z, 1.0).unwrap(),
                _ => m.add_constraint(end, 1.0 * x, 1.0).unwrap(),
            };
            let pays = if change == 6 { -1.0 } else { 1.0 };
            m.set_objective(ObjectiveSense::Minimize, pays * z - x - y)
                .unwrap();
            let part = crate::kept::Kept::of(&m, None).split().0;
            assert_eq!(price(&part).is_some(), change == 0, "{change}");
        }
    }
}
