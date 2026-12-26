//! Pricing of a single-item lot-sizing block by dynamic programming (#2610).
//!
//! The block is a chain of periods, `stock before + made = demand + stock after`, with
//! `made <= M * setup` for a 0/1 setup or without one, and any costs and bounds. For fixed
//! setups it is a flow in a network, whose vertices are whole where the data are, so one
//! state per whole stock level is exact (Florian, Lenstra and Rinnooy Kan 1980). The block
//! is recognised by its rows, each of which must be understood: what comes out counts as a
//! proof. The recursion is `discopt_core::lot_sizing`.
//!
//! After `discopt/decomposition/dantzig_wolfe/lotsizing.py`.

use discopt_core::bnb::point_check::PointCheck;
use discopt_core::expr::{BinOp, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr};
use discopt_core::expr::{UnOp, VarType};
use discopt_core::lot_sizing::{cheapest, Period};
use std::collections::BTreeMap;

/// Most stock levels over all periods.
const LEVELS: f64 = 2e7;
/// The LP layer's infinity.
const INF: f64 = 1e20;

/// Factor of a column in a sum, the size of what was added up to it, and of how many.
pub(crate) type Factors = BTreeMap<usize, (f64, f64, usize)>;

/// `root` as a sum over columns, and whether no factor is rounded; `None` if it is not
/// linear or has a constant.
pub(crate) fn factors(arena: &ExprArena, root: ExprId) -> Option<(Factors, bool)> {
    let (mut out, mut exact, mut stack) = (Factors::new(), true, vec![(1.0f64, root)]);
    let number = |id: ExprId| match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        _ => None,
    };
    while let Some((s, id)) = stack.pop() {
        match arena.get(id) {
            ExprNode::Variable { index, size: 1, .. } => {
                let at = out.entry(*index).or_insert((0.0, 0.0, 0));
                *at = (at.0 + s, at.1 + s.abs(), at.2 + 1);
                exact &= at.2 == 1;
            }
            ExprNode::Constant(0.0) => {}
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((-s, *operand)),
            ExprNode::SumOver { terms } => stack.extend(terms.iter().map(|&t| (s, t))),
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add => stack.extend([(s, *left), (s, *right)]),
                BinOp::Sub => stack.extend([(s, *left), (-s, *right)]),
                BinOp::Mul => {
                    let (v, x) = match (number(*left), number(*right)) {
                        (Some(v), _) => (v, *right),
                        (_, Some(v)) => (v, *left),
                        _ => return None,
                    };
                    exact &= s.abs() == 1.0 || v.abs() == 1.0;
                    stack.push((s * v, x));
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    (out.values().all(|f| f.0.is_finite())).then_some((out, exact))
}

/// One period: its demand and columns, and the most a setup allows.
struct Step {
    demand: f64,
    stock: Option<usize>,
    make: Option<usize>,
    setup: Option<usize>,
    most: f64,
}

/// A balance row: the sign of each column, and the side.
type Balance = (BTreeMap<usize, f64>, f64);

/// The periods of `part` in order, or `None` when it is anything else.
fn steps(part: &ModelRepr) -> Option<Vec<Step>> {
    let mut flow: Vec<Balance> = Vec::new();
    let mut setups: BTreeMap<usize, (usize, f64)> = BTreeMap::new();
    for c in &part.constraints {
        let (row, exact) = factors(&part.arena, c.body)?;
        if !exact || row.is_empty() {
            return None;
        }
        if c.sense == ConstraintSense::Eq {
            if row.values().any(|f| f.0.abs() != 1.0) {
                return None;
            }
            flow.push((row.into_iter().map(|(j, f)| (j, f.0)).collect(), c.rhs));
            continue;
        }
        let sign = if c.sense == ConstraintSense::Le {
            1.0
        } else {
            -1.0
        };
        let ends: Vec<(usize, f64)> = row.into_iter().map(|(j, f)| (j, sign * f.0)).collect();
        let (make, on, most) = match ends[..] {
            [(q, a), (y, b)] | [(y, b), (q, a)] if a == 1.0 && b < 0.0 => (q, y, -b),
            _ => return None,
        };
        let v = &part.variables[on];
        let binary = v.var_type != VarType::Continuous && v.lb[0] >= 0.0 && v.ub[0] <= 1.0;
        if c.rhs != 0.0 || !binary || setups.insert(make, (on, most)).is_some() {
            return None;
        }
    }
    let mut on: Vec<usize> = setups.values().map(|s| s.0).collect();
    on.sort_unstable();
    on.dedup();
    if flow.len() < 2 || on.len() != setups.len() {
        return None;
    }
    // Stock links two rows, everything else is in one.
    let mut rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, (row, _)) in flow.iter().enumerate() {
        row.keys().for_each(|&j| rows.entry(j).or_default().push(i));
    }
    let mut near: Vec<Vec<(usize, usize)>> = vec![Vec::new(); flow.len()];
    for (&j, on) in &rows {
        match on[..] {
            [_] => {}
            [a, b] => {
                near[a].push((b, j));
                near[b].push((a, j));
            }
            _ => return None,
        }
    }
    let ends: Vec<usize> = (0..flow.len()).filter(|&i| near[i].len() == 1).collect();
    if ends.len() != 2 || near.iter().any(|n| n.len() > 2) {
        return None;
    }
    let out = ends
        .into_iter()
        .find_map(|start| chain(&flow, &near, &rows, &setups, start))?;
    // Every column in one place, each: one that is in no row has a cost of its own, and one
    // that is read twice (a setup that is also in a balance row) would hide it in a count.
    let mut read: Vec<usize> = (out.iter())
        .flat_map(|s| [s.stock, s.make, s.setup])
        .flatten()
        .collect();
    read.sort_unstable();
    read.into_iter().eq(0..part.n_vars).then_some(out)
}

/// The periods from row `start` on; `None` when the stock runs the other way.
fn chain(
    flow: &[Balance],
    near: &[Vec<(usize, usize)>],
    rows: &BTreeMap<usize, Vec<usize>>,
    setups: &BTreeMap<usize, (usize, f64)>,
    start: usize,
) -> Option<Vec<Step>> {
    let (mut out, mut at, mut came) = (Vec::new(), start, None);
    loop {
        let (row, side) = &flow[at];
        let onward = near[at].iter().copied().find(|n| Some(n.1) != came);
        // Stock that comes in counts 1, what leaves -1.
        let turn = match came {
            Some(j) => row[&j],
            None => -row[&onward?.1],
        };
        let mut step = Step {
            demand: side * turn,
            stock: onward.map(|n| n.1),
            make: None,
            setup: None,
            most: f64::INFINITY,
        };
        if onward.is_some_and(|n| row[&n.1] * turn != -1.0) {
            return None;
        }
        for (&j, v) in row.iter().filter(|r| rows[r.0].len() == 1) {
            if v * turn > 0.0 {
                if step.make.replace(j).is_some() {
                    return None;
                }
                if let Some(&(on, most)) = setups.get(&j) {
                    (step.setup, step.most) = (Some(on), most);
                }
            } else if step.stock.is_some() || setups.contains_key(&j) {
                return None;
            } else {
                step.stock = Some(j);
            }
        }
        out.push(step);
        match onward {
            Some((next, j)) => (at, came) = (next, Some(j)),
            None => break,
        }
    }
    // Setups belong to production, not to stock.
    let on = out.iter().filter(|s| s.setup.is_some()).count();
    (out.len() == flow.len() && on == setups.len()).then_some(out)
}

/// The smallest power of ten that makes the finite ones of `values` whole, up to their own
/// rounding. Where that rounds, a demand differs from the row's by less than its last bits,
/// far below what the rows are allowed to miss, and [`price`] takes the cost of it off.
pub(crate) fn scale(values: &[f64]) -> Option<f64> {
    [1.0, 10.0, 100.0, 1000.0, 10_000.0].into_iter().find(|s| {
        (values.iter().filter(|v| v.is_finite())).all(|v| {
            let w = v * s;
            let off = (w - w.round()).abs();
            w.abs() < 1e12
                && off
                    <= if *s == 1.0 {
                        0.0
                    } else {
                        4.0 * f64::EPSILON * w.abs()
                    }
        })
    })
}

/// The minimum of `part` and where it is, if `part` is one item's lot sizing with whole or
/// short decimal data; `Some(None)` when it is one without a solution.
pub(crate) fn price(part: &ModelRepr) -> Option<Option<(f64, Vec<f64>)>> {
    let steps = steps(part)?;
    let (goal, _) = factors(&part.arena, part.objective)?;
    let cost = |j: Option<usize>| j.and_then(|j| goal.get(&j)).map_or(0.0, |f| f.0);
    let bound = |j: Option<usize>, upper: bool| -> f64 {
        let Some(v) = j.map(|j| &part.variables[j]) else {
            return 0.0;
        };
        match if upper { v.ub[0] } else { v.lb[0] } {
            b if b >= INF => f64::INFINITY,
            b if b <= -INF => f64::NEG_INFINITY,
            b => b,
        }
    };
    let of = |f: &dyn Fn(&Step) -> f64| -> Vec<f64> { steps.iter().map(f).collect() };
    let mut demand = of(&|s| s.demand);
    let (mut lo, mut hi) = (
        of(&|s| bound(s.stock, false)),
        of(&|s| bound(s.stock, true)),
    );
    let mut least = of(&|s| bound(s.make, false));
    let mut most = of(&|s| s.most.min(bound(s.make, true)));
    let all = [&demand, &lo, &hi, &least, &most]
        .map(|v| v.as_slice())
        .concat();
    let scale = scale(&all)?;
    let whole =
        |j: Option<usize>| j.is_some_and(|j| part.variables[j].var_type != VarType::Continuous);
    if least.iter().any(|l| *l < 0.0)
        || scale != 1.0 && steps.iter().any(|s| whole(s.stock) || whole(s.make))
    {
        return None;
    }
    for v in [&mut demand, &mut lo, &mut hi, &mut least, &mut most] {
        v.iter_mut().for_each(|v| *v = (*v * scale).round());
    }
    // What the chain itself says about the levels, forwards and then backwards.
    let free = |t: usize| {
        if steps[t].setup.is_some() {
            0.0
        } else {
            least[t]
        }
    };
    for t in 0..steps.len() {
        let (l, h) = if t > 0 {
            (lo[t - 1], hi[t - 1])
        } else {
            (0.0, 0.0)
        };
        lo[t] = lo[t].max(l + free(t) - demand[t]);
        hi[t] = hi[t].min(h + most[t] - demand[t]);
    }
    for t in (1..steps.len()).rev() {
        hi[t - 1] = hi[t - 1].min(hi[t] + demand[t] - free(t));
        lo[t - 1] = lo[t - 1].max(lo[t] + demand[t] - most[t]);
    }
    let levels: f64 = lo
        .iter()
        .zip(&hi)
        .map(|(l, h)| (h - l + 1.0).max(0.0))
        .sum();
    if !levels.is_finite() || levels > LEVELS || lo.iter().chain(&hi).any(|v| v.abs() > 1e12) {
        return None;
    }
    let unit = 1.0 / scale;
    let periods: Vec<Period> = (steps.iter().enumerate())
        .map(|(t, s)| {
            let before = if t > 0 { lo[t - 1] } else { 0.0 };
            let ends = s
                .setup
                .map(|j| (part.variables[j].lb[0], part.variables[j].ub[0]));
            Period {
                demand: demand[t] as i64,
                lo: lo[t] as i64,
                hi: hi[t] as i64,
                least: least[t] as i64,
                most: most[t].min((hi[t] - before + demand[t]).max(0.0)) as i64,
                stock: cost(s.stock) * unit,
                make: cost(s.make) * unit,
                setup: cost(s.setup),
                idle: least[t] <= 0.0 && ends.is_none_or(|e| e.0 <= 0.0),
                open: s.make.is_some() && ends.is_none_or(|e| e.1 >= 1.0),
            }
        })
        .collect();
    let Some(plan) = cheapest(&periods) else {
        return Some(None);
    };
    let mut x = vec![0.0; part.n_vars];
    // Rounding: of the costs, and of a handful of operations per period on numbers no larger
    // than `size`.
    let (mut size, mut off, mut reach) = (0.0f64, 0.0f64, 1.0f64);
    for (t, (s, &(made, level))) in steps.iter().zip(&plan.periods).enumerate() {
        let far = lo[t].abs().max(hi[t].abs()) * unit;
        reach = reach.max(far);
        let ranges = [
            (s.stock, far),
            (s.make, periods[t].most as f64 * unit),
            (s.setup, 1.0),
        ];
        for (j, range) in ranges {
            if let Some(&(_, sum, count)) = j.and_then(|j| goal.get(&j)) {
                size += sum * (range + 1.0);
                off += (count + 8) as f64 * f64::EPSILON * sum * range;
            }
        }
        let mut set = |j: Option<usize>, v: f64| j.into_iter().for_each(|j| x[j] = v);
        set(s.stock, level as f64 * unit);
        if made >= 0 {
            set(s.make, made as f64 * unit);
            set(s.setup, 1.0);
        }
    }
    let loss = 16.0 * (steps.len() + 2) as f64 * f64::EPSILON * reach * size + off;
    // The plan must be a point of the block at that value, or something was misread.
    let value = PointCheck::new(part).ok()?.check(&x).ok()?.objective;
    let apart = (value - plan.cost).abs();
    (apart <= loss.max(1e-9 * size)).then_some(Some((plan.cost - loss.max(apart), x)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, ObjectiveSense, SolveStatus, Var};

    /// Chains of 2 to 4 periods with random bounds, costs of any sign, setups or none,
    /// opening and final stock, whole numbers or tenths, against ordinary solves.
    #[test]
    fn the_recursion_finds_what_a_solve_does() {
        let mut state = 11u64;
        let mut int = |lo: i32, hi: i32| {
            state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            f64::from(lo)
                + (((state >> 33) as f64 / (1u64 << 31) as f64) * f64::from(hi - lo + 1)).floor()
        };
        let (mut empty, mut solved) = (0, 0);
        for round in 0..60 {
            let unit = if round % 3 == 2 { 0.1 } else { 1.0 };
            let kind = [VarType::Integer, VarType::Continuous][usize::from(round % 3 > 0)];
            let mut m = Model::new();
            let mut cost = Expr::from(0.0);
            let mut before: Option<Var> = None;
            let count = int(2, 4) as usize;
            for t in 0..count {
                let least = if int(0, 3) == 0.0 { int(1, 2) } else { 0.0 };
                let q = m.add_var(kind, least * unit, int(2, 9) * unit).unwrap();
                cost += int(-3, 6) * q;
                if int(0, 3) > 0.0 {
                    let y = m
                        .add_var(VarType::Binary, int(-5, 1).max(0.0), 1.0)
                        .unwrap();
                    cost += int(-2, 20) * y;
                    m.add_constraint(f64::NEG_INFINITY, q - int(3, 9) * unit * y, 0.0)
                        .unwrap();
                }
                let mut flow = 1.0 * q;
                if let Some(s) = before {
                    flow += 1.0 * s;
                }
                if t + 1 < count || int(0, 1) == 1.0 {
                    let s = m
                        .add_var(kind, int(-1, 1) * unit, int(2, 6) * unit)
                        .unwrap();
                    cost += int(-1, 4) * s;
                    flow -= 1.0 * s;
                    before = Some(s);
                }
                let side = int(-1, 8) * unit;
                let (flow, side) = if int(0, 1) == 1.0 {
                    (-1.0 * flow, -side)
                } else {
                    (flow, side)
                };
                m.add_constraint(side, flow, side).unwrap();
            }
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let part = crate::kept::Kept::of(&m, None).split().0;
            let found = price(&part).expect("lot sizing");
            let whole = m.solve().unwrap();
            match found {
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
        assert!(empty > 5 && solved > 20, "{empty} {solved}");
    }

    /// One row or term more and it is another model.
    #[test]
    fn nothing_else_passes_for_lot_sizing() {
        let build = |change: usize| {
            let mut m = Model::new();
            let v: Vec<Var> = (0..4)
                .map(|_| m.add_var(VarType::Continuous, 0.0, 9.0).unwrap())
                .collect();
            let y = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            if change == 7 {
                m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
            }
            let end = f64::NEG_INFINITY;
            let two = if change == 1 { 2.0 } else { 1.0 };
            let side = if change == 2 { 1.0 } else { 0.0 };
            m.add_constraint(3.0, v[0] - v[1], 3.0).unwrap();
            m.add_constraint(4.0, two * v[1] + v[2] - v[3], 4.0)
                .unwrap();
            m.add_constraint(end, v[2] - 6.0 * y, side).unwrap();
            let more = [v[0] + v[2] - 7.0, v[0] - 6.0 * y, v[3] - 6.0 * y];
            if let Some(row) = (3..6).find(|&c| c == change).map(|c| more[c - 3].clone()) {
                m.add_constraint(end, row, 0.0).unwrap();
            }
            let mut cost: Expr = v[0] + v[1] + y;
            if change == 6 {
                cost += v[2] * v[2];
            }
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            crate::kept::Kept::of(&m, None).split().0
        };
        assert!(price(&build(0)).is_some());
        for change in 1..8 {
            assert!(price(&build(change)).is_none(), "{change}");
        }
    }

    /// A setup that is also what a balance row makes stands in two places. A count of the
    /// columns read then hid `z`, which is in no row, and the minimum came out 5 too high.
    #[test]
    fn a_column_read_twice_does_not_hide_one_read_never() {
        let mut m = Model::new();
        let y = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        let s = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        let q = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        let z = m.add_var(VarType::Continuous, 0.0, 5.0).unwrap();
        m.add_constraint(1.0, y - s, 1.0).unwrap();
        m.add_constraint(3.0, s + q, 3.0).unwrap();
        m.add_constraint(f64::NEG_INFINITY, q - 5.0 * y, 0.0)
            .unwrap();
        m.set_objective(ObjectiveSense::Minimize, q - z).unwrap();
        assert!(price(&crate::kept::Kept::of(&m, None).split().0).is_none());
    }
}
