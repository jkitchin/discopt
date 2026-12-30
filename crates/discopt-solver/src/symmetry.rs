//! Changes of sign that map a model onto itself (#2610).
//!
//! Negating a set of variables is such a symmetry if every one of them has a box
//! `[-u, u]`, the objective stays the same and the rows are mapped onto rows. Then half of
//! the box is enough: one variable of the set, in no other set of the basis used, may be
//! taken `>= 0`. For a basis `g_1 .. g_k` with such variables `f_1 .. f_k`, the product of
//! the `g_i` with `x[f_i] < 0` takes a feasible `x` to one with all `f_i` nonnegative and
//! the same objective. Arrangements of points and frames of vectors have several.
//!
//! One bit per variable says whether it is negated, and the sum of a monomial's bits
//! whether that is. The rules are linear equations over GF(2): the monomials of the
//! objective and of a row are even; for `p = 0` and `-c <= p <= c` it is enough that they
//! are all even or all odd.
//!
//! After `_relax/spatial_symmetry.py` (#2430), which reads the kernel's arrays.

use crate::poly::{exact, spent, until, Monomial, Poly};
use crate::rewrite::summands;
use discopt_core::bnb::point_check::operands;
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Q = BigRational;
/// A polynomial, its monomials in order.
type Terms = Vec<(Monomial, Q)>;

/// The variables whose bits add up to 0.
type Equation = BTreeSet<usize>;

/// Most variables, and terms of all bodies together.
const MAX_VARS: usize = 3000;
const MAX_TERMS: usize = 200_000;

/// A model with half of its box, and how to get there.
pub(crate) struct Halved {
    pub(crate) model: ModelRepr,
    /// Sets of variables, each after the one that is nonnegative now.
    pub(crate) flips: Vec<(usize, Vec<usize>)>,
}

/// The image of `x` in the half of [`Halved::flips`].
pub(crate) fn mirror(flips: &[(usize, Vec<usize>)], mut x: Vec<f64>) -> Vec<f64> {
    for (first, all) in flips {
        if x[*first] < 0.0 {
            all.iter().for_each(|&j| x[j] = -x[j]);
        }
    }
    x
}

fn toggle(e: &mut Equation, j: usize) {
    if !e.remove(&j) {
        e.insert(j);
    }
}

fn odd(m: &Monomial) -> Equation {
    m.iter().filter(|t| t.1 % 2 == 1).map(|t| t.0).collect()
}

/// `root` as a polynomial, and the variables of the terms that are none.
///
/// `None` once `work`, of all bodies read with it, is more than one body may take: its
/// summands would only take that long again, each.
pub(crate) fn split(
    model: &ModelRepr,
    root: ExprId,
    work: &mut usize,
) -> Option<(Poly, BTreeSet<usize>)> {
    let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
    if let Some(p) = Poly::within(model, root, &plain, work) {
        return Some((p, BTreeSet::new()));
    }
    if spent(*work) {
        return None;
    }
    let (mut sum, mut pinned) = (Poly::default(), BTreeSet::new());
    for (s, id) in summands(&model.arena, root) {
        if let Some(p) = Poly::within(model, id, &plain, work) {
            sum = sum.plus(p, &s);
            continue;
        }
        if spent(*work) {
            return None;
        }
        let (mut stack, mut seen) = (vec![id], BTreeSet::new());
        while let Some(id) = stack.pop() {
            if !seen.insert(id.0) {
                continue;
            }
            match model.arena.get(id) {
                ExprNode::Variable { index, .. } => {
                    pinned.insert(*index);
                }
                node => stack.extend(operands(node).ok()?),
            }
        }
    }
    Some((sum, pinned))
}

fn opposite(sense: ConstraintSense) -> ConstraintSense {
    match sense {
        ConstraintSense::Eq => ConstraintSense::Eq,
        ConstraintSense::Le => ConstraintSense::Ge,
        ConstraintSense::Ge => ConstraintSense::Le,
    }
}

/// `model` with its box halved once per independent change of sign.
/// `None` when there is none, or `deadline` passes first. The columns `loose` keep their sign
/// ([`discopt_core::bnb::point_check::Completion::with_loose`]).
pub(crate) fn halved(
    model: &ModelRepr,
    loose: &[usize],
    deadline: Option<Instant>,
) -> Option<Halved> {
    let n = model.n_vars;
    if n > MAX_VARS || model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let free = |j: usize| {
        let v = &model.variables[j];
        v.lb[0] == -v.ub[0] && v.ub[0] > 0.0 && !loose.contains(&j)
    };
    if !(0..n).any(free) {
        return None;
    }
    let _until = until(deadline);
    let mut equations: Vec<Equation> = Vec::new();
    let (mut terms, mut work) = (0, 0);
    let (goal, pinned) = split(model, model.objective, &mut work)?;
    equations.extend(goal.0.keys().map(odd));
    equations.extend(pinned.into_iter().map(|j| Equation::from([j])));
    // The rows of polynomials by what they say of `p`, whose first coefficient is made
    // positive: `p <= c` and `p >= -c`, or `-p <= c`, belong together.
    let mut rows: Vec<(Terms, ConstraintSense, Q)> = Vec::new();
    for c in &model.constraints {
        if clock::over(deadline) {
            return None;
        }
        let (mut p, pinned) = split(model, c.body, &mut work)?;
        terms += p.0.len();
        if terms > MAX_TERMS {
            return None;
        }
        let alone = pinned.is_empty();
        equations.extend(pinned.into_iter().map(|j| Equation::from([j])));
        let constant = p.0.remove(&Vec::new()).unwrap_or_else(Q::zero);
        let rhs = exact(c.rhs)? - constant;
        if !alone {
            equations.extend(p.0.keys().map(odd));
            continue;
        }
        let mut p: Vec<(Monomial, Q)> = p.0.into_iter().collect();
        p.sort();
        let turned = p.first().is_some_and(|t| t.1 < Q::zero());
        if !turned {
            rows.push((p, c.sense, rhs));
            continue;
        }
        p.iter_mut().for_each(|t| t.1 = -&t.1);
        let sense = opposite(c.sense);
        rows.push((p, sense, -rhs));
    }
    // Which rows have a partner.
    let mut ends: HashMap<&Terms, Vec<(ConstraintSense, &Q)>> = HashMap::new();
    for (p, sense, rhs) in &rows {
        ends.entry(p).or_default().push((*sense, rhs));
    }
    for (p, sense, rhs) in &rows {
        let other = opposite(*sense);
        let partner = ends[p].iter().any(|(s, r)| *s == other && **r == -rhs);
        let mut all = p.iter().map(|(m, _)| odd(m));
        if !partner {
            equations.extend(all);
        } else if let Some(first) = all.next() {
            equations.extend(all.map(|e| e.symmetric_difference(&first).copied().collect()));
        }
    }
    equations.extend((0..n).filter(|&j| !free(j)).map(|j| Equation::from([j])));

    // Gauss and Jordan: each pivot in its own equation only.
    let mut solved: BTreeMap<usize, Equation> = BTreeMap::new();
    equations.sort_by_key(BTreeSet::len);
    for mut e in equations {
        if clock::over(deadline) {
            return None;
        }
        let known: Vec<usize> = e
            .iter()
            .copied()
            .filter(|j| solved.contains_key(j))
            .collect();
        for j in known {
            solved[&j].iter().for_each(|&k| toggle(&mut e, k));
        }
        let Some(&pivot) = e.first() else { continue };
        for other in solved.values_mut().filter(|o| o.contains(&pivot)) {
            e.iter().for_each(|&k| toggle(other, k));
        }
        solved.insert(pivot, e);
    }
    let mut out = Halved {
        model: model.clone(),
        flips: Vec::new(),
    };
    for j in (0..n).filter(|j| !solved.contains_key(j)) {
        let mut set = vec![j];
        set.extend(solved.iter().filter(|(_, e)| e.contains(&j)).map(|t| *t.0));
        out.model.variables[j].lb = vec![0.0];
        out.flips.push((j, set));
    }
    (!out.flips.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, SolveOptions, SolveStatus, Var, VarType};
    use discopt_core::expr::ObjectiveSense;

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    fn variables(m: &mut Model, n: usize, most: f64) -> Vec<Var> {
        (0..n)
            .map(|_| m.add_var(VarType::Continuous, -most, most).unwrap())
            .collect()
    }

    /// Three points in the plane at a distance: each axis can be turned round.
    #[test]
    fn an_arrangement_has_a_flip_per_axis() {
        let mut m = Model::new();
        let x = variables(&mut m, 6, 1.0);
        let t = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        for i in 0..3 {
            for j in 0..i {
                let d = (0..2).map(|k| (x[2 * i + k] - x[2 * j + k]).pow(2.0));
                let d: Expr = d.sum();
                m.add_constraint(0.0, d - t, f64::INFINITY).unwrap();
            }
        }
        m.set_objective(ObjectiveSense::Maximize, 1.0 * t).unwrap();
        let h = halved(&repr(&m), &[], None).expect("two flips");
        let sets: Vec<&Vec<usize>> = h.flips.iter().map(|f| &f.1).collect();
        assert_eq!(sets.len(), 2);
        assert!(sets.iter().all(|s| s.len() == 3), "{sets:?}");
        let there = mirror(&h.flips, vec![-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, 1.0]);
        assert!(h.flips.iter().all(|f| there[f.0] > 0.0));
        assert_eq!(there[6], 1.0);
    }

    /// 100 squares of sums over 200 variables, and a function that is no polynomial: each
    /// square is short enough to write out, all of them are not.
    #[test]
    fn a_long_objective_is_not_read_to_its_end() {
        let few = crate::poly::tests::squares(3, 20, |x| x.sin());
        let mut work = 0;
        let (_, pinned) = split(&few, few.objective, &mut work).expect("short");
        assert_eq!(pinned, BTreeSet::from([0]));
        assert!((3 * 400..3 * 500).contains(&work), "{work}");
        let model = crate::poly::tests::squares(100, 200, |x| x.sin());
        let now = Instant::now();
        assert!(split(&model, model.objective, &mut work).is_none());
        assert!(spent(work));
        assert!(halved(&model, &[], Some(now)).is_none());
    }

    /// The two sides of `|x + y| <= 1`, written either way round.
    #[test]
    fn rows_pair_up_whatever_their_sign() {
        for (turn, side, paired) in [(1.0, 1.0, true), (-1.0, 1.0, true), (-1.0, 2.0, false)] {
            let mut m = Model::new();
            let x = variables(&mut m, 2, 3.0);
            let inf = f64::INFINITY;
            m.add_constraint(-inf, x[0] + x[1], 1.0).unwrap();
            let (lower, upper) = if turn > 0.0 {
                (-side, inf)
            } else {
                (-inf, side)
            };
            m.add_constraint(lower, turn * x[0] + turn * x[1], upper)
                .unwrap();
            m.set_objective(ObjectiveSense::Minimize, x[0] * x[1])
                .unwrap();
            assert_eq!(
                halved(&repr(&m), &[], None).is_some(),
                paired,
                "{turn} {side}"
            );
        }
    }

    /// Random small models: the same optimum with half of the box, from grids.
    #[test]
    fn half_of_the_box_has_the_same_optimum() {
        let mut state = 3u64;
        let mut below = |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let mut taken = 0;
        for case in 0..400 {
            let mut m = Model::new();
            let x = variables(&mut m, 4, 2.0);
            let mut some = |count: usize| -> Expr {
                (0..count)
                    .map(|_| {
                        let c = below(7) as f64 - 3.0;
                        let (i, j) = (below(4) as usize, below(4) as usize);
                        c * match below(6) {
                            0 => 1.0 * x[i],
                            1 => (x[i] + 0.0).cos(),
                            _ => x[i] * x[j],
                        }
                    })
                    .sum()
            };
            let (goal, row, other) = (some(4), some(3), some(2));
            let (low, high) = [(-1.0, 1.0), (0.0, 0.0), (-9.0, 1.0)][case % 3];
            m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
            m.add_constraint(low, row, high).unwrap();
            m.add_constraint(f64::NEG_INFINITY, other, 2.0).unwrap();
            let base = repr(&m);
            let Some(h) = halved(&base, &[], None) else {
                continue;
            };
            taken += 1;
            let best = |model: &ModelRepr| -> f64 {
                let mut best = f64::INFINITY;
                for k in 0..625 {
                    let at = [k % 5, k / 5 % 5, k / 25 % 5, k / 125];
                    let x: Vec<f64> = at.iter().map(|&i| f64::from(i) - 2.0).collect();
                    let inside = (x.iter().zip(&model.variables)).all(|(x, v)| *x >= v.lb[0]);
                    let holds = model.constraints.iter().all(|c| {
                        let v = model.arena.evaluate(c.body, &x) - c.rhs;
                        match c.sense {
                            ConstraintSense::Le => v <= 1e-9,
                            ConstraintSense::Ge => v >= -1e-9,
                            ConstraintSense::Eq => v.abs() <= 1e-9,
                        }
                    });
                    if inside && holds {
                        best = best.min(model.arena.evaluate(model.objective, &x));
                    }
                }
                best
            };
            let (whole, half) = (best(&base), best(&h.model));
            assert!(
                whole == half || (whole - half).abs() < 1e-9,
                "{case} {whole} {half}"
            );
        }
        assert!(taken > 40, "{taken}");
    }

    #[test]
    fn a_solve_with_a_start_in_the_other_half() {
        let mut m = Model::new();
        let x = variables(&mut m, 2, 3.0);
        m.add_constraint(1.0, x[0] * x[1], f64::INFINITY).unwrap();
        let goal = x[0] * x[0] + 4.0 * (x[1] * x[1]) - 0.1 * (x[0] * x[0] * x[1] * x[1]);
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        let opts = SolveOptions {
            start: Some(vec![-2.0, -0.5]),
            ..SolveOptions::default()
        };
        let base = repr(&m);
        assert_eq!(halved(&base, &[], None).unwrap().flips.len(), 1);
        let s = crate::solve(&base, &opts).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!((s.objective.unwrap() - 3.9).abs() < 1e-3, "{s:?}");
    }
}
