//! Smaller boxes to look for a better point in, and points to start from (#2610).
//!
//! The searches of [`super::spatial_solve`] near the best point run a short tree search or
//! a local solve in a part of the box. The parts here come from
//!
//! - the relaxation alone: its whole values stay, the others keep the two values next to
//!   them (RENS, Berthold 2014);
//! - what the last few points have in common (crossover, Rothberg 2007);
//! - a small distance from the best point in every integer;
//! - a set of variables without which the model is linear, fixed (undercover, Berthold
//!   and Gleixner 2014).
//!
//! [`descend`] looks for integers that satisfy the rows themselves, not their relaxation,
//! by steps of one variable, or two, that lower the violation. [`assignments`] are all there
//! are, where they are few.
//!
//! Nothing here is a proof: whatever is found in a part is judged on the model.
//! After `_relax/{lns,crossover,undercover,primal_heuristics}.py`.

use super::point_check::operands;
use super::pump::whole_ends;
use crate::clock::Instant;
use crate::expr::{BinOp, ConstraintSense, ExprId, ExprNode, ModelRepr, UnOp};
use std::collections::BTreeSet;

/// A part of the box: new ends of some variables.
pub(super) type Part = Vec<(usize, f64, f64)>;

/// Integers this near a whole number have that value.
const WHOLE: f64 = 1e-6;
/// Most integers for steps of two at once, and restarts of [`descend`].
const PAIRS: usize = 40;
const RESTARTS: usize = 24;

/// RENS around the relaxation's point.
pub(super) fn rens(x: &[f64], integers: &[usize]) -> Part {
    (integers.iter())
        .map(|&j| match (x[j] - x[j].round()).abs() <= WHOLE {
            true => (j, x[j].round(), x[j].round()),
            false => (j, x[j].floor(), x[j].ceil()),
        })
        .collect()
}

/// The integers that all of the `last` points agree in.
pub(super) fn crossover(last: &[Vec<f64>], integers: &[usize]) -> Part {
    let Some((first, rest)) = last.split_first().filter(|(_, rest)| !rest.is_empty()) else {
        return Part::new();
    };
    (integers.iter())
        .filter(|&&j| rest.iter().all(|x| x[j].round() == first[j].round()))
        .map(|&j| (j, first[j].round(), first[j].round()))
        .collect()
}

/// Every integer at most `by` from its value at `best`.
pub(super) fn around(best: &[f64], integers: &[usize], by: f64) -> Part {
    (integers.iter())
        .map(|&j| (j, best[j].round() - by, best[j].round() + by))
        .collect()
}

/// Every choice of values for `integers` between `lo` and `hi`, the nearest to `x` last;
/// none if there are more than `most`. The tree proves what these points do not.
pub(super) fn assignments(
    x: &[f64],
    integers: &[usize],
    (lo, hi): (&[f64], &[f64]),
    most: usize,
) -> Vec<Vec<f64>> {
    let mut all = vec![Vec::new()];
    for &j in integers {
        let (l, u) = whole_ends(lo[j], hi[j]);
        let count = u - l + 1.0;
        if !(count >= 1.0 && count * all.len() as f64 <= most as f64) {
            return Vec::new();
        }
        let with = |a: &Vec<f64>, k: usize| {
            let mut a = a.clone();
            a.push(l + k as f64);
            a
        };
        all = (all.iter())
            .flat_map(|a| (0..count as usize).map(move |k| with(a, k)))
            .collect();
    }
    let far = |a: &Vec<f64>| -> f64 {
        (integers.iter().zip(a))
            .map(|(&j, v)| (x[j] - v).abs())
            .sum()
    };
    all.sort_by(|a, b| far(b).total_cmp(&far(a)));
    all
}

/// Variables that make every row and the objective linear once they are fixed, few of them
/// if possible: of a product one side, of a function all it is applied to. `fixed` are
/// constants already. `None` where a node is not understood.
pub(super) fn cover(
    model: &ModelRepr,
    fixed: &dyn Fn(usize) -> bool,
    until: Instant,
) -> Option<Vec<usize>> {
    let arena = &model.arena;
    let mut order = Vec::new();
    let mut state = vec![0u8; arena.len()];
    let bodies = model.constraints.iter().map(|c| c.body);
    let mut stack: Vec<(ExprId, bool)> = bodies.map(|b| (b, false)).collect();
    stack.push((model.objective, false));
    while let Some((id, ready)) = stack.pop() {
        if ready {
            order.push(id);
        } else if state[id.0] == 0 {
            state[id.0] = 1;
            stack.push((id, true));
            if !matches!(arena.get(id), ExprNode::Variable { .. }) {
                stack.extend(
                    operands(arena.get(id))
                        .ok()?
                        .into_iter()
                        .map(|c| (c, false)),
                );
            }
        }
    }
    // Per node the variables it still depends on, children first.
    let mut on: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); arena.len()];
    let mut products = Vec::new();
    let mut whole = BTreeSet::new();
    for &id in &order {
        if crate::clock::past(until) {
            return None;
        }
        let node = arena.get(id);
        if let ExprNode::Variable { index, .. } = node {
            if !fixed(*index) {
                on[id.0].insert(*index);
            }
            continue;
        }
        let children = operands(node).ok()?;
        let mut own = BTreeSet::new();
        for c in &children {
            own.extend(&on[c.0]);
        }
        match node {
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add | BinOp::Sub => {}
                BinOp::Mul => products.push((*left, *right)),
                BinOp::Div => whole.extend(&on[right.0]),
                BinOp::Pow => {
                    if !matches!(arena.get(*right), ExprNode::Constant(p) if *p == 1.0) {
                        whole.extend(&own);
                    }
                }
            },
            ExprNode::UnaryOp { op: UnOp::Neg, .. } | ExprNode::SumOver { .. } => {}
            ExprNode::UnaryOp { .. } | ExprNode::FunctionCall { .. } => whole.extend(&own),
            _ if children.is_empty() => {}
            _ => return None,
        }
        on[id.0] = own;
    }
    // Then greedily: the variable that settles most of the products left.
    let open = |s: &BTreeSet<usize>, by: &BTreeSet<usize>| -> Vec<usize> {
        s.iter().copied().filter(|j| !by.contains(j)).collect()
    };
    let mut left: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    loop {
        left.clear();
        for (a, b) in &products {
            if crate::clock::past(until) {
                return None;
            }
            let (a, b) = (open(&on[a.0], &whole), open(&on[b.0], &whole));
            if !a.is_empty() && !b.is_empty() {
                left.push((a, b));
            }
        }
        if left.is_empty() {
            return Some(whole.into_iter().collect());
        }
        let mut weight = vec![0.0f64; model.n_vars];
        for (a, b) in &left {
            for side in [a, b] {
                (side.iter()).for_each(|&j| weight[j] += 1.0 / side.len() as f64);
            }
        }
        let best = (0..weight.len()).max_by(|&i, &j| weight[i].total_cmp(&weight[j]))?;
        whole.insert(best);
    }
}

/// The rows by how far a point is from satisfying them.
struct Rows<'a> {
    model: &'a ModelRepr,
    /// Rows that contain a variable.
    of: Vec<Vec<usize>>,
    scale: Vec<f64>,
}

impl Rows<'_> {
    fn violation(&self, i: usize, x: &[f64]) -> f64 {
        let c = &self.model.constraints[i];
        let v = self.model.arena.evaluate(c.body, x) - c.rhs;
        let off = match c.sense {
            ConstraintSense::Le => v.max(0.0),
            ConstraintSense::Ge => (-v).max(0.0),
            ConstraintSense::Eq => v.abs(),
        };
        match off.is_nan() {
            true => f64::INFINITY,
            false => off / self.scale[i],
        }
    }

    /// The change of the total violation when `x` moves by `step`.
    fn change(&self, x: &mut [f64], now: &[f64], step: &[(usize, f64)]) -> f64 {
        let rows: BTreeSet<usize> = step.iter().flat_map(|s| &self.of[s.0]).copied().collect();
        step.iter().for_each(|&(j, by)| x[j] += by);
        let sum = rows.iter().map(|&i| self.violation(i, x) - now[i]).sum();
        step.iter().for_each(|&(j, by)| x[j] -= by);
        sum
    }
}

/// From `x`, integers for which the rows hold, or nearly: steps of one on one variable, or
/// on two where no single step helps, each the one that lowers the violation most. After
/// each descent `judge` gets the point, which may set the other variables, and ends the
/// search by returning `Some`. Restarts move some integers at random.
pub(super) fn descend<T>(
    model: &ModelRepr,
    x: &[f64],
    integers: &[usize],
    (lo, hi): (&[f64], &[f64]),
    unit: &mut dyn FnMut() -> f64,
    until: Instant,
    judge: &mut dyn FnMut(&[f64]) -> Option<T>,
) -> Option<T> {
    let mut of = vec![Vec::new(); model.n_vars];
    for (i, c) in model.constraints.iter().enumerate() {
        if crate::clock::past(until) {
            return None;
        }
        let (mut stack, mut seen) = (vec![c.body], BTreeSet::new());
        while let Some(id) = stack.pop() {
            if !seen.insert(id.0) {
                continue;
            }
            match model.arena.get(id) {
                ExprNode::Variable { index, .. } => of[*index].push(i),
                node => stack.extend(operands(node).ok()?),
            }
        }
    }
    of.iter_mut().for_each(|r| r.dedup());
    let scale = (model.constraints.iter()).map(|c| c.rhs.abs().max(1.0));
    let scale = scale.collect();
    let rows = Rows { model, of, scale };
    let mut start = x.to_vec();
    for &j in integers {
        start[j] = x[j].round().clamp(lo[j], hi[j]);
    }
    let allowed = |x: &[f64], j: usize, by: f64| x[j] + by >= lo[j] && x[j] + by <= hi[j];
    let mut tried = BTreeSet::new();
    for round in 0..RESTARTS {
        let mut x = start.clone();
        if round > 0 {
            for &j in integers {
                if unit() < 0.3 {
                    let by = (1.0 + (unit() * 3.0).floor()) * if unit() < 0.5 { 1.0 } else { -1.0 };
                    x[j] = (x[j] + by).clamp(lo[j], hi[j]);
                }
            }
        }
        let inside = |i: usize| (!crate::clock::past(until)).then(|| rows.violation(i, &x));
        let now: Option<Vec<f64>> = (0..model.constraints.len()).map(inside).collect();
        let mut now = now?;
        loop {
            if crate::clock::past(until) {
                return None;
            }
            if now.iter().all(|v| *v <= 1e-9) {
                break;
            }
            let broken: BTreeSet<usize> = (integers.iter().copied())
                .filter(|&j| rows.of[j].iter().any(|&i| now[i] > 1e-9))
                .collect();
            let steps: Vec<(usize, f64)> = (broken.iter())
                .flat_map(|&j| [(j, 1.0), (j, -1.0)])
                .filter(|&(j, by)| allowed(&x, j, by))
                .collect();
            let mut best: (f64, Vec<(usize, f64)>) = (-1e-9, Vec::new());
            for &s in &steps {
                if crate::clock::past(until) {
                    return None;
                }
                let c = rows.change(&mut x, &now, &[s]);
                if c < best.0 {
                    best = (c, vec![s]);
                }
            }
            if best.1.is_empty() && integers.len() <= PAIRS {
                'pairs: for (k, &a) in steps.iter().enumerate() {
                    for &b in steps[k + 1..].iter().filter(|b| b.0 != a.0) {
                        if crate::clock::past(until) {
                            break 'pairs;
                        }
                        let c = rows.change(&mut x, &now, &[a, b]);
                        if c < best.0 {
                            best = (c, vec![a, b]);
                        }
                    }
                }
            }
            if best.1.is_empty() {
                break;
            }
            for &(j, by) in &best.1 {
                x[j] += by;
                rows.of[j].iter().for_each(|&i| now[i] = -1.0);
            }
            for (i, now) in now.iter_mut().enumerate().filter(|n| *n.1 < 0.0) {
                *now = rows.violation(i, &x);
            }
        }
        let key: Vec<u64> = integers.iter().map(|&j| x[j].to_bits()).collect();
        if tried.insert(key) {
            if let Some(found) = judge(&x) {
                return Some(found);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nl_parser::parse_nl_file;

    fn load(name: &str) -> ModelRepr {
        let path = format!(
            "{}/../../python/tests/data/minlplib_nl/{name}.nl",
            env!("CARGO_MANIFEST_DIR")
        );
        parse_nl_file(&path).unwrap()
    }

    #[test]
    fn parts_hold_what_they_come_from() {
        let x = [0.2, 3.0, 4.5, 1.0 + 1e-9];
        assert_eq!(
            rens(&x, &[1, 2, 3]),
            vec![(1, 3.0, 3.0), (2, 4.0, 5.0), (3, 1.0, 1.0)]
        );
        let last = [vec![1.0, 2.0, 3.0], vec![1.0, 5.0, 3.0]];
        assert_eq!(
            crossover(&last, &[0, 1, 2]),
            vec![(0, 1.0, 1.0), (2, 3.0, 3.0)]
        );
        assert!(crossover(&last[..1], &[0, 1, 2]).is_empty());
        assert_eq!(around(&[2.0], &[0], 1.0), vec![(0, 1.0, 3.0)]);
    }

    #[test]
    fn few_assignments_are_all_listed() {
        let (lo, hi) = ([0.0, -1.0, 0.5], [1.0, 1.0, 9.0]);
        let all = assignments(&[0.9, 0.2, 3.0], &[0, 1], (&lo, &hi), 6);
        assert_eq!((all.len(), &all[5]), (6, &vec![1.0, 0.0]));
        assert!((0..6).all(|k| !all[..k].contains(&all[k])));
        assert!(assignments(&[0.9, 0.2, 3.0], &[0, 1], (&lo, &hi), 5).is_empty());
        assert!(assignments(&[0.0], &[0], (&[0.0], &[f64::INFINITY]), 99).is_empty());
    }

    /// With the cover fixed, second differences along the other variables vanish.
    #[test]
    fn a_cover_leaves_a_linear_model() {
        let mut checked = 0;
        for name in ["nvs13", "ex1225", "st_miqp5", "nvs05", "tls2", "alan"] {
            let m = load(name);
            let until = Instant::now() + std::time::Duration::from_secs(60);
            let set = cover(&m, &|_| false, until).expect(name);
            // Every variable of nvs13 is squared; tls2 has products of two.
            assert!(name != "nvs13" || set.len() == m.n_vars, "{set:?}");
            assert!(name != "tls2" || 2 * set.len() < m.n_vars, "{set:?}");
            let base: Vec<f64> = (0..m.n_vars).map(|j| 1.3 + 0.1 * j as f64).collect();
            let bodies = m.constraints.iter().map(|c| c.body).chain([m.objective]);
            for body in bodies {
                let at = |t: f64| {
                    let move_by = |(j, v): (usize, &f64)| match set.contains(&j) {
                        true => *v,
                        false => v + t * (1.0 + j as f64 * 0.3),
                    };
                    let x: Vec<f64> = base.iter().enumerate().map(move_by).collect();
                    m.arena.evaluate(body, &x)
                };
                let (a, b, c) = (at(0.0), at(1.0), at(2.0));
                let size = a.abs().max(b.abs()).max(c.abs()).max(1.0);
                assert!((a - 2.0 * b + c).abs() <= 1e-9 * size, "{name}");
                checked += 1;
            }
        }
        assert!(checked > 20, "{checked}");
    }

    #[test]
    fn a_descent_ends_at_integers_that_satisfy_the_rows() {
        let m = load("nvs13");
        let mut check = crate::bnb::point_check::PointCheck::new(&m).unwrap();
        let all: Vec<usize> = (0..m.n_vars).collect();
        let (lo, hi) = (vec![0.0; m.n_vars], vec![200.0; m.n_vars]);
        let mut state = 7u32;
        let mut unit = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1u32 << 24)
        };
        let until = Instant::now() + std::time::Duration::from_secs(60);
        let mut asked = 0;
        let found = descend(
            &m,
            &vec![40.0; m.n_vars],
            &all,
            (&lo, &hi),
            &mut unit,
            until,
            &mut |x| {
                asked += 1;
                check.check(x).ok().map(|p| p.objective)
            },
        );
        assert!(found.is_some(), "after {asked}");
    }
}
