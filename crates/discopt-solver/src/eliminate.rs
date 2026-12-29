//! Columns that are another one or a number (#2610).
//!
//! A variable whose bounds are equal is a constant, and one that a row makes a multiple
//! of another variable, `y = k x`, is written as that: every relaxation is one of fewer
//! columns, and a product `x y` is seen to be a square. `k` has to be exact in floating
//! point, so the models have the same points.
//!
//! After `_relax/spatial_presolve.py` (#2406), which reads the kernel's arrays.

use crate::rewrite::{moved, summands};
use discopt_core::bnb::convex_terms::{ColMap, NONE};
use discopt_core::bnb::point_check::operands;
use discopt_core::expr::{
    ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, VarType,
};
use discopt_core::presolve::directed::{next_down, next_up};
use num_traits::{ToPrimitive, Zero};

/// What a column is written as.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Is {
    Itself,
    Number(f64),
    /// A multiple of a column that is itself.
    Times(f64, usize),
}

/// A model with fewer columns.
pub(crate) struct Shrunk {
    pub(crate) model: ModelRepr,
    is: Vec<Is>,
    /// The column of each one that is left.
    left: Vec<usize>,
    /// The bounds of the whole model.
    ends: Vec<(f64, f64)>,
}

impl Shrunk {
    /// The point of the whole model.
    pub(crate) fn whole(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.is.len()];
        self.left.iter().zip(x).for_each(|(&j, x)| out[j] = *x);
        for j in 0..out.len() {
            match self.is[j] {
                Is::Itself => {}
                Is::Number(v) => out[j] = v,
                // The bounds that `x_i` took from this one are rounded outward.
                Is::Times(k, i) => out[j] = near(k * out[i], self.ends[j]),
            }
        }
        out
    }

    /// The columns of the whole model from those that are left.
    pub(crate) fn columns(&self) -> Vec<ColMap> {
        let mut place = vec![NONE; self.is.len()];
        (self.left.iter().enumerate()).for_each(|(k, &j)| place[j] = k);
        let at = |col, scale, off| ColMap { col, scale, off };
        (self.is.iter().enumerate())
            .map(|(j, is)| match *is {
                Is::Itself => at(place[j], 1.0, 0.0),
                Is::Number(v) => at(NONE, 0.0, v),
                Is::Times(k, i) => at(place[i], k, 0.0),
            })
            .collect()
    }

    /// What is left of a point of the whole model.
    pub(crate) fn part(&self, x: &[f64]) -> Vec<f64> {
        self.left
            .iter()
            .map(|&j| x.get(j).copied().unwrap_or(f64::NAN))
            .collect()
    }

    /// `model` with fewer columns, if there are any to leave out: those that are a multiple
    /// of another one, and with `numbers` also those that are a number.
    pub(crate) fn of(model: &ModelRepr, numbers: bool) -> Option<Shrunk> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let n = model.n_vars;
        let mut lo: Vec<f64> = model.variables.iter().map(|v| v.lb[0]).collect();
        let mut hi: Vec<f64> = model.variables.iter().map(|v| v.ub[0]).collect();
        let mut is: Vec<Is> = (0..n)
            .map(|j| match numbers && lo[j] == hi[j] {
                true => Is::Number(lo[j]),
                false => Is::Itself,
            })
            .collect();
        let mut gone = vec![false; model.constraints.len()];
        for (i, c) in model.constraints.iter().enumerate() {
            if c.sense != ConstraintSense::Eq || c.rhs != 0.0 {
                continue;
            }
            let Some((y, k, x)) = copy(model, c.body, &is) else {
                continue;
            };
            // The bounds of `y` are bounds of `x`.
            let (a, b) = (lo[y] / k, hi[y] / k);
            let (a, b) = if k > 0.0 { (a, b) } else { (b, a) };
            let exact = k.abs() == 1.0;
            let (a, b) = match exact {
                true => (a, b),
                false => (next_down(a), next_up(b)),
            };
            if a.max(lo[x]) > b.min(hi[x]) || a.is_nan() || b.is_nan() {
                continue; // for the search to find
            }
            (lo[x], hi[x]) = (lo[x].max(a), hi[x].min(b));
            for other in is.iter_mut() {
                if let Is::Times(m, on) = *other {
                    if on == y {
                        *other = Is::Times(m * k, x);
                    }
                }
            }
            is[y] = Is::Times(k, x);
            gone[i] = true;
        }
        if is.iter().all(|i| *i == Is::Itself) {
            return None;
        }
        written(model, is, (&lo, &hi), &gone)
    }
}

/// `v`, or the bound it is past by no more than the rounding of a bound and a product.
fn near(v: f64, (lo, hi): (f64, f64)) -> f64 {
    let few = |v: f64, step: fn(f64) -> f64| step(step(step(v)));
    if v < lo && few(v, next_up) >= lo {
        lo
    } else if v > hi && few(v, next_down) <= hi {
        hi
    } else {
        v
    }
}

/// `(y, k, x)` where `body = 0` says `y = k x`, `y` may be left out, and nothing is
/// rounded, also in the columns that are multiples of `y`.
fn copy(model: &ModelRepr, body: ExprId, is: &[Is]) -> Option<(usize, f64, usize)> {
    let mut on: Vec<(usize, num_rational::BigRational)> = Vec::new();
    for (q, id) in summands(&model.arena, body) {
        match model.arena.get(id) {
            ExprNode::Variable { index, .. } => {
                let (j, q) = match is[*index] {
                    Is::Itself => (*index, q),
                    Is::Number(0.0) => continue,
                    Is::Number(_) => return None,
                    Is::Times(k, x) => (x, q * crate::poly::exact(k)?),
                };
                match on.iter_mut().find(|o| o.0 == j) {
                    Some(o) => o.1 += q,
                    None => on.push((j, q)),
                }
            }
            ExprNode::Constant(0.0) => {}
            _ => return None,
        }
        if on.len() > 2 {
            return None;
        }
    }
    let [(a, p), (b, q)] = &on[..] else {
        return None;
    };
    if p.is_zero() || q.is_zero() {
        return None;
    }
    let kind = |j: usize| model.variables[j].var_type;
    let fits = |y: usize, x: usize, k: f64| {
        let ok = match (kind(y), kind(x)) {
            (VarType::Continuous, _) => true,
            // An integer that is a multiple of a continuous one has to stay.
            (_, VarType::Continuous) => false,
            _ => k.fract() == 0.0,
        };
        let short = |m: f64| (m * k).is_finite() && mul_is_exact(m, k);
        let below = is.iter().all(|i| match *i {
            Is::Times(m, on) if on == y => short(m),
            _ => true,
        });
        ok && below && (1e-4..=1e4).contains(&k.abs())
    };
    let ratio = |y: &num_rational::BigRational, x: &num_rational::BigRational| {
        let k = -x / y;
        let f = k.to_f64()?;
        (crate::poly::exact(f)? == k).then_some(f)
    };
    let first = ratio(p, q)
        .filter(|&k| fits(*a, *b, k))
        .map(|k| (*a, k, *b));
    first.or_else(|| {
        ratio(q, p)
            .filter(|&k| fits(*b, *a, k))
            .map(|k| (*b, k, *a))
    })
}

fn mul_is_exact(a: f64, b: f64) -> bool {
    let exact = crate::poly::exact;
    match (exact(a), exact(b), exact(a * b)) {
        (Some(p), Some(q), Some(r)) => p * q == r,
        _ => false,
    }
}

fn written(
    model: &ModelRepr,
    is: Vec<Is>,
    (lo, hi): (&[f64], &[f64]),
    gone: &[bool],
) -> Option<Shrunk> {
    let mut out = ModelRepr {
        arena: ExprArena::new(),
        variables: Vec::new(),
        constraints: Vec::new(),
        n_vars: 0,
        ..model.clone()
    };
    let left: Vec<usize> = (0..is.len()).filter(|&j| is[j] == Is::Itself).collect();
    let mut nodes = vec![None; is.len()];
    for &j in &left {
        let mut v = model.variables[j].clone();
        let index = out.n_vars;
        v.offset = index;
        (v.lb, v.ub) = (vec![lo[j]], vec![hi[j]]);
        nodes[j] = Some(out.arena.add(ExprNode::Variable {
            name: v.name.clone(),
            index,
            size: 1,
            shape: vec![],
        }));
        out.variables.push(v);
        out.n_vars += 1;
    }
    for (j, is) in is.iter().enumerate() {
        nodes[j] = match *is {
            Is::Itself => nodes[j],
            Is::Number(v) => Some(out.arena.add(ExprNode::Constant(v))),
            Is::Times(k, x) => {
                let x = nodes[x].expect("itself");
                Some(crate::model::scaled(&mut out.arena, k, x))
            }
        };
    }
    // Only what is read is copied.
    let mut at = vec![ExprId(0); model.arena.len()];
    let mut done = vec![false; at.len()];
    let mut copied = |arena: &mut ExprArena, root: ExprId| {
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if done[id.0] {
                continue;
            }
            let node = model.arena.get(id);
            if let ExprNode::Variable { index, .. } = node {
                at[id.0] = nodes[*index].expect("one for every column");
            } else if ready {
                at[id.0] = arena.add(moved(node.clone(), &at));
            } else {
                stack.push((id, true));
                stack.extend(operands(node).ok()?.into_iter().map(|c| (c, false)));
                continue;
            }
            done[id.0] = true;
        }
        Some(at[root.0])
    };
    out.objective = copied(&mut out.arena, model.objective)?;
    for (c, _) in model.constraints.iter().zip(gone).filter(|c| !c.1) {
        let body = copied(&mut out.arena, c.body)?;
        out.constraints.push(ConstraintRepr { body, ..c.clone() });
    }
    Some(Shrunk {
        model: out,
        is,
        left,
        ends: (model.variables.iter())
            .map(|v| (v.lb[0], v.ub[0]))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{solve, Model, SolveOptions, SolveStatus, VarType::*};
    use discopt_core::expr::ObjectiveSense::Minimize;

    /// The caller's points are points of its own model, not of the smaller one:
    /// crudeoil_lee2_09 dropped the only one it was given.
    #[test]
    fn a_start_and_a_finder_lose_the_same_columns() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -4.0, 3.0).unwrap();
        let _two = m.add_var(Continuous, 2.0, 2.0).unwrap();
        let y = m.add_var(Continuous, -5.0, 5.0).unwrap();
        m.add_constraint(0.0, y - x, 0.0).unwrap();
        m.set_objective(Minimize, x * x * x).unwrap();
        let less = std::sync::Arc::new(
            Shrunk::of(&crate::kept::Kept::of(&m, None).split().0, true).unwrap(),
        );
        assert_eq!(less.model.n_vars, 1);
        let point = vec![1.5, 2.0, 1.5];
        let opts = SolveOptions {
            start: Some(point.clone()),
            finder: Some(crate::PointFinder::new(move || Some(point.clone()))),
            ..SolveOptions::default()
        };
        let own = crate::with_points_of(&less, opts);
        assert_eq!(own.start, Some(vec![1.5]));
        assert_eq!(own.finder.unwrap().ask(), own.start);
    }

    /// `x` may be a rounding past `3 / k`, and `y = k x` is 3 all the same.
    #[test]
    fn a_value_ends_inside_its_bounds() {
        let mut past = 0;
        for i in 1..500 {
            let (k, end) = (f64::from(i) / 512.0, 3.1 + f64::from(i % 7) / 9.0);
            let mut m = Model::new();
            let y = m.add_var(Continuous, -end, end).unwrap();
            let x = m.add_var(Continuous, -1e6, 1e6).unwrap();
            m.add_constraint(0.0, y - k * x, 0.0).unwrap();
            m.set_objective(Minimize, x.exp()).unwrap();
            let less = Shrunk::of(&crate::kept::Kept::of(&m, None).split().0, true).unwrap();
            let v = &less.model.variables[0];
            if less.is[0] != Is::Times(k, 1) {
                continue;
            }
            for x in [v.lb[0], v.ub[0]] {
                past += usize::from((k * x).abs() > end);
                assert_eq!(less.whole(&[x])[0].abs(), end);
            }
        }
        assert!(past > 50, "{past}");
        assert_eq!(near(4.0, (0.0, 3.0)), 4.0);
    }

    /// Chains, a factor, a number, an integer that has to stay and a row that needs
    /// rounding; and the answer is the same.
    #[test]
    fn copies_and_numbers_go() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -4.0, 3.0).unwrap();
        let y = m.add_var(Continuous, -5.0, 1.0).unwrap();
        let z = m.add_var(Continuous, -9.0, 9.0).unwrap();
        let c = m.add_var(Continuous, 2.0, 2.0).unwrap();
        let k = m.add_var(Integer, -3.0, 3.0).unwrap();
        let w = m.add_var(Continuous, -9.0, 9.0).unwrap();
        m.add_constraint(0.0, y - 0.5 * x, 0.0).unwrap();
        m.add_constraint(0.0, 2.0 * y - z, 0.0).unwrap();
        m.add_constraint(0.0, w - k, 0.0).unwrap();
        m.add_constraint(0.0, 3.0 * x + 7.0 * w - c * k, 0.0)
            .unwrap();
        m.set_objective(Minimize, x * z - c * y + (w - 0.8).pow(2.0) + x.exp())
            .unwrap();
        let base = crate::kept::Kept::of(&m, None).split().0;
        let less = Shrunk::of(&base, true).unwrap();
        // Whichever of a pair stays, two free columns are left: one of x, y, z and `k`.
        assert_eq!((less.model.n_vars, less.model.constraints.len()), (2, 1));
        let v = &less.model.variables;
        assert_eq!(v[1].var_type, Integer);
        // `y <= 1` is a bound of the one that stays, rounded outward.
        assert!((v[0].ub[0].abs() - 1.0).abs() < 1.1, "{}", v[0].ub[0]);
        let point = less.whole(&less.part(&[2.0, 1.0, 2.0, 2.0, 2.0, 2.0]));
        assert_eq!(point, [2.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
        for (a, b) in base.constraints.iter().zip([0.0, 0.0, 0.0]) {
            assert_eq!(base.arena.evaluate(a.body, &point), b);
        }
        let value = base.arena.evaluate(base.objective, &point);
        let small = less.part(&point);
        assert_eq!(
            less.model.arena.evaluate(less.model.objective, &small),
            value
        );
        let found = solve(&base, &SolveOptions::default()).unwrap();
        let other = crate::search_as_is(&base, &SolveOptions::default(), true).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        assert!((found.objective.unwrap() - other.objective.unwrap()).abs() < 1e-5);
        assert_eq!(found.x.unwrap().len(), base.n_vars);
    }
}
