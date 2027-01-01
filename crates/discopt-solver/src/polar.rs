//! The bodies of a model as polynomials, polar coordinates in it as rectangular ones.
//!
//! Where a model has points `(v, t)` of the plane, by their distance `v >= 0` from the origin and
//! their angle `t`, and uses the angles only in
//!
//! ```text
//! v_a v_b cos(t_a - t_b)      v_a v_b sin(t_a - t_b)      v_a cos t_a      v_a sin t_a
//! ```
//!
//! these are polynomials in `x = v cos t` and `y = v sin t`: `x_a x_b + y_a y_b`,
//! `y_a x_b - x_a y_b`, `x_a` and `y_a`, and `v^2` is `x^2 + y^2`. Power networks are written
//! that way, with the voltages as points, and so are polygons (`polygon25` of MINLPLib). A
//! relaxation of the products of variables, which is exact for many networks (Lavaei and Low
//! 2012), can be had of the polynomials, and not of the sines.
//!
//! A range `[l, h]` of an angle, or of a difference of two, that is no wider than half a turn
//! is `sin(t - l) >= 0` and `sin(h - t) >= 0`, which are polynomials too. Any other row that reads an
//! angle is left out.
//!
//! So [`Flat`] is a **relaxation**: each point of the model is one of its points, with the
//! same objective. [`Flat::back`] gives a point of the model for one of it, which has to be
//! checked.

use crate::moments::Row;
use crate::poly::{self, exact, Monomial, Poly};
use discopt_core::clock::Instant;
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, UnOp,
    VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

type Q = BigRational;

/// A bound from here on is none.
const INF: f64 = 1e20;
/// What the sine and the cosine of a bound may be off by, in roundings.
const OFF: f64 = 8.0 * f64::EPSILON;

/// `cos` or `sin` of `a - b`, or of `a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Turn {
    sine: bool,
    a: usize,
    b: Option<usize>,
}

/// A model by polynomials.
pub(crate) struct Flat {
    /// Minimised.
    pub(crate) objective: Poly,
    pub(crate) rows: Vec<Row>,
    /// A box with every point.
    pub(crate) lo: Vec<f64>,
    pub(crate) hi: Vec<f64>,
    /// Distance and angle of a point. Their columns hold `x` and `y` here.
    pub(crate) turned: Vec<(usize, usize)>,
    /// The distances that something else reads: the place in `turned` of each column after
    /// those of the model.
    kept: Vec<usize>,
    /// The bounds of the angles, and of their differences `a - b`.
    alone: BTreeMap<usize, (f64, f64)>,
    steps: BTreeMap<(usize, usize), (f64, f64)>,
    /// The distances as they are bounded.
    far: Vec<(f64, f64)>,
}

/// `c * x_i x_j`, more or less than one of each.
fn put(p: &mut Poly, i: usize, j: usize, c: Q) {
    p.add(
        match i.cmp(&j) {
            std::cmp::Ordering::Less => vec![(i, 1), (j, 1)],
            std::cmp::Ordering::Equal => vec![(i, 2)],
            std::cmp::Ordering::Greater => vec![(j, 1), (i, 1)],
        },
        c,
    );
}

/// The angles in `id` with their factors, where that is `t`, `-t` or `t - s`.
fn angles(arena: &ExprArena, id: ExprId) -> Option<Vec<(usize, i32)>> {
    let mut found: BTreeMap<usize, i32> = BTreeMap::new();
    let mut stack = vec![(id, 1)];
    let mut steps = 0;
    while let Some((id, sign)) = stack.pop() {
        steps += 1;
        if steps > 16 {
            return None;
        }
        match arena.get(id) {
            ExprNode::Variable { index, .. } => *found.entry(*index).or_default() += sign,
            ExprNode::Constant(0.0) => {}
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((*operand, -sign)),
            ExprNode::SumOver { terms } => stack.extend(terms.iter().map(|&t| (t, sign))),
            ExprNode::BinaryOp { op, left, right } => match (op, arena.get(*left)) {
                (BinOp::Add, _) => stack.extend([(*left, sign), (*right, sign)]),
                (BinOp::Sub, _) => stack.extend([(*left, sign), (*right, -sign)]),
                (BinOp::Mul, ExprNode::Constant(c)) if c.abs() == 1.0 => {
                    stack.push((*right, if *c > 0.0 { sign } else { -sign }));
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    found.retain(|_, s| *s != 0);
    Some(found.into_iter().collect())
}

/// `node` as a [`Turn`] and its sign.
fn turn(arena: &ExprArena, id: ExprId) -> Option<(Turn, i32)> {
    let ExprNode::FunctionCall { func, args } = arena.get(id) else {
        return None;
    };
    let sine = match func {
        MathFunc::Sin => true,
        MathFunc::Cos => false,
        _ => return None,
    };
    let [arg] = args[..] else { return None };
    let (a, b, sign) = match angles(arena, arg)?[..] {
        [(a, s)] if s.abs() == 1 => (a, None, s),
        [(a, 1), (b, -1)] => (a, Some(b), 1),
        [(a, -1), (b, 1)] => (a, Some(b), -1),
        _ => return None,
    };
    Some((Turn { sine, a, b }, if sine { sign } else { 1 }))
}

/// The distance that goes with each angle: one that each product with a [`Turn`] of it has.
fn matched(cases: &[(Vec<Turn>, BTreeSet<usize>)]) -> Option<BTreeMap<usize, usize>> {
    let mut may: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (turns, distances) in cases {
        for t in turns.iter().flat_map(|t| [Some(t.a), t.b]).flatten() {
            match may.get_mut(&t) {
                Some(known) => known.retain(|d| distances.contains(d)),
                None => {
                    may.insert(t, distances.clone());
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    while !may.is_empty() {
        // The one with the fewest left. Two angles that are only read together may be named
        // either way.
        let (&t, set) = may.iter().min_by_key(|(_, set)| set.len())?;
        let &d = set.first()?;
        may.remove(&t);
        may.values_mut().for_each(|set| {
            set.remove(&d);
        });
        out.insert(t, d);
    }
    Some(out)
}

/// The columns next to each, with the range of their difference.
type Near = BTreeMap<usize, Vec<(usize, (f64, f64))>>;

impl Flat {
    /// `None` if a body is no polynomial in these terms. `lo` and `hi` are bounds that every
    /// point of the model keeps.
    pub(crate) fn of(
        model: &ModelRepr,
        lo: &[f64],
        hi: &[f64],
        deadline: Option<Instant>,
    ) -> Option<Flat> {
        let n = model.n_vars;
        let _until = poly::until(deadline);
        let turns: RefCell<Vec<Turn>> = RefCell::default();
        let leaf = |j: usize| Poly::line(j, Q::one(), Q::zero());
        let read = |id: ExprId| -> Option<Poly> {
            let call = |id: ExprId| {
                let (t, sign) = turn(&model.arena, id)?;
                let mut turns = turns.borrow_mut();
                let k = turns.iter().position(|&u| u == t).unwrap_or(turns.len());
                if k == turns.len() {
                    turns.push(t);
                }
                Some(Poly::line(n + k, Q::from_integer(sign.into()), Q::zero()))
            };
            Poly::with(model, id, &leaf, &call, &mut 0)
        };
        let objective = read(model.objective)?;
        let bodies: Vec<Poly> = (model.constraints.iter())
            .map(|c| read(c.body))
            .collect::<Option<_>>()?;
        let turns = turns.into_inner();

        // Which distance goes with which angle. The columns of both hold coordinates then, so that
        // neither may be whole.
        let real = |j: usize| model.variables[j].var_type == VarType::Continuous;
        let far = |j: usize| real(j) && lo[j] >= 0.0 && hi[j] < INF;
        let mut cases = Vec::new();
        for m in bodies.iter().chain([&objective]).flat_map(|p| p.0.keys()) {
            let of: Vec<Turn> = (m.iter().filter(|t| t.0 >= n))
                .map(|t| turns[t.0 - n])
                .collect();
            if !of.is_empty() {
                let distances = m.iter().map(|t| t.0).filter(|&j| j < n && far(j));
                cases.push((of, distances.collect::<BTreeSet<usize>>()));
            }
        }
        let distance = matched(&cases)?;
        if (distance.iter()).any(|(&t, d)| !real(t) || distance.contains_key(d)) {
            return None;
        }
        let turned: Vec<(usize, usize)> = distance.iter().map(|(&t, &d)| (d, t)).collect();
        let place: BTreeMap<usize, usize> = (turned.iter().enumerate())
            .map(|(k, &(d, _))| (d, k))
            .collect();
        let mut out = Flat {
            objective: Poly::default(),
            rows: Vec::new(),
            lo: lo.to_vec(),
            hi: hi.to_vec(),
            kept: Vec::new(),
            alone: (distance.keys())
                .map(|&t| (t, (lo[t], hi[t])))
                .filter(|(_, (l, h))| *l > -INF || *h < INF)
                .collect(),
            steps: BTreeMap::new(),
            far: turned.iter().map(|&(d, _)| (lo[d], hi[d])).collect(),
            turned,
        };

        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => Q::one(),
            ObjectiveSense::Maximize => -Q::one(),
        };
        let costs = out.flat(&objective, n, &turns, &distance, &place)?;
        out.objective = Poly::default().plus(costs, &sign);
        for (c, body) in model.constraints.iter().zip(&bodies) {
            let side = exact(c.rhs)?;
            let upper = (c.sense != ConstraintSense::Ge).then(|| side.clone());
            let lower = (c.sense != ConstraintSense::Le).then_some(side);
            // In `lo` and `hi` already.
            let alone =
                |m: &Monomial| m.is_empty() || matches!(m[..], [(j, 1)] if place.contains_key(&j));
            if body.0.keys().all(alone) && body.0.len() <= 2 {
                continue;
            }
            if out.ranged(body, &lower, &upper, &distance) {
                continue;
            }
            // Without a row that reads an angle in some other way this is a relaxation.
            if let Some(body) = out.flat(body, n, &turns, &distance, &place) {
                out.rows.push(Row { body, lower, upper });
            }
        }
        out.wedges();
        Some(out)
    }

    /// `p` in the new coordinates. `None` where that cannot be.
    fn flat(
        &mut self,
        p: &Poly,
        n: usize,
        turns: &[Turn],
        distance: &BTreeMap<usize, usize>,
        place: &BTreeMap<usize, usize>,
    ) -> Option<Poly> {
        let mut out = Poly::default();
        let mut terms: Vec<_> = p.0.iter().collect();
        terms.sort();
        for (m, c) in terms {
            let mut power: BTreeMap<usize, u32> = m.iter().copied().filter(|t| t.0 < n).collect();
            let mut term = Poly::constant(c.clone());
            for &(k, times) in m.iter().filter(|t| t.0 >= n) {
                let t = turns[k - n];
                let mut p = Poly::default();
                match t.b {
                    None => p.add(
                        vec![(if t.sine { t.a } else { distance[&t.a] }, 1)],
                        Q::one(),
                    ),
                    Some(b) => {
                        let (x, y) = (distance[&t.a], t.a);
                        let (u, v) = (distance[&b], b);
                        if t.sine {
                            put(&mut p, y, u, Q::one());
                            put(&mut p, x, v, -Q::one());
                        } else {
                            put(&mut p, x, u, Q::one());
                            put(&mut p, y, v, Q::one());
                        }
                    }
                }
                for _ in 0..times {
                    for d in [Some(t.a), t.b].into_iter().flatten() {
                        let left = power.get_mut(&distance[&d])?;
                        *left = left.checked_sub(1)?;
                    }
                    term = term.times(&p, &mut 0)?;
                }
            }
            for (j, times) in power.into_iter().filter(|p| p.1 > 0) {
                if distance.contains_key(&j) {
                    return None;
                }
                let Some(&k) = place.get(&j) else {
                    let mut p = Poly::default();
                    p.add(vec![(j, times)], Q::one());
                    term = term.times(&p, &mut 0)?;
                    continue;
                };
                for _ in 0..times / 2 {
                    term = term.times(&self.square(k), &mut 0)?;
                }
                if times % 2 == 1 {
                    let own = self.distance(k, n);
                    term = term.times(&Poly::line(own, Q::one(), Q::zero()), &mut 0)?;
                }
            }
            out = out.plus(term, &Q::one());
        }
        Some(out)
    }

    /// `x^2 + y^2` of the point `k`.
    fn square(&self, k: usize) -> Poly {
        let (x, y) = self.turned[k];
        let mut p = Poly::default();
        p.add(vec![(x, 2)], Q::one());
        p.add(vec![(y, 2)], Q::one());
        p
    }

    /// A column with the distance of the point `k`.
    fn distance(&mut self, k: usize, n: usize) -> usize {
        if let Some(at) = self.kept.iter().position(|&own| own == k) {
            return n + at;
        }
        let own = n + self.kept.len();
        self.kept.push(k);
        self.lo.push(self.far[k].0);
        self.hi.push(self.far[k].1);
        let mut body = self.square(k);
        body.add(vec![(own, 2)], -Q::one());
        self.rows.push(Row {
            body,
            lower: Some(Q::zero()),
            upper: Some(Q::zero()),
        });
        own
    }

    /// Whether the row is a range of an angle or of a difference of two, which is noted.
    fn ranged(
        &mut self,
        body: &Poly,
        lower: &Option<Q>,
        upper: &Option<Q>,
        distance: &BTreeMap<usize, usize>,
    ) -> bool {
        let mut terms = Vec::new();
        let mut constant = Q::zero();
        for (m, c) in &body.0 {
            match m[..] {
                [] => constant = c.clone(),
                [(j, 1)] if distance.contains_key(&j) => terms.push((j, c.clone())),
                _ => return false,
            }
        }
        terms.sort();
        let (key, by) = match &terms[..] {
            [(a, c)] => ((*a, None), c.clone()),
            [(a, c), (b, d)] if (c + d).is_zero() => ((*a, Some(*b)), c.clone()),
            _ => return false,
        };
        let end = |side: &Option<Q>, up: f64| {
            let v = side.as_ref().map(|s| (s - &constant) / &by);
            v.map(|v| {
                let v = crate::certificate::near(&v);
                v + up * 4.0 * f64::EPSILON * v.abs()
            })
        };
        let (low, high) = match by.is_positive() {
            true => (end(lower, -1.0), end(upper, 1.0)),
            false => (end(upper, -1.0), end(lower, 1.0)),
        };
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        let known = match key {
            (a, None) => self.alone.entry(a).or_insert(open),
            (a, Some(b)) => self.steps.entry((a, b)).or_insert(open),
        };
        known.0 = low.map_or(known.0, |v| known.0.max(v));
        known.1 = high.map_or(known.1, |v| known.1.min(v));
        true
    }

    /// The bounds of the columns that hold `x` and `y`, and the rows for the distances and the
    /// ranges.
    fn wedges(&mut self) {
        for (k, &(d, t)) in self.turned.iter().enumerate() {
            let (near, far) = self.far[k];
            for j in [d, t] {
                (self.lo[j], self.hi[j]) = (-far, far);
            }
            if self.alone.get(&t) == Some(&(0.0, 0.0)) {
                (self.lo[d], self.hi[d]) = (near, far);
                (self.lo[t], self.hi[t]) = (0.0, 0.0);
            }
            let square = |v: f64| exact(v).map(|v| &v * &v);
            self.rows.push(Row {
                body: self.square(k),
                lower: square(near).filter(|v| !v.is_zero()),
                upper: square(far),
            });
        }
        let of: BTreeMap<usize, (usize, f64)> = (self.turned.iter().zip(&self.far))
            .map(|(&(d, t), f)| (t, (d, f.1)))
            .collect();
        // `cos` and `sin` of an angle times the distances, and the most that these can be.
        let mut ranges: Vec<(Poly, Poly, f64, (f64, f64))> = Vec::new();
        for (t, &range) in &self.alone {
            let (d, far) = of[t];
            let line = |j| Poly::line(j, Q::one(), Q::zero());
            if range != (0.0, 0.0) {
                ranges.push((line(d), line(*t), far, range));
            }
        }
        for (&(a, b), &range) in &self.steps {
            let (Some(&(x, p)), Some(&(u, q))) = (of.get(&a), of.get(&b)) else {
                continue;
            };
            let (mut cos, mut sin) = (Poly::default(), Poly::default());
            put(&mut cos, x, u, Q::one());
            put(&mut cos, a, b, Q::one());
            put(&mut sin, a, u, Q::one());
            put(&mut sin, x, b, -Q::one());
            ranges.push((cos, sin, 2.0 * p * q, range));
        }
        for (cos, sin, size, (l, h)) in ranges {
            if !(l > -INF && h < INF && h >= l && h - l <= PI) {
                continue;
            }
            // `sin(t - l)` and `sin(h - t)`
            for (end, sign) in [(l, 1.0), (h, -1.0)] {
                let (Some(s), Some(c)) = (exact(-sign * end.sin()), exact(sign * end.cos())) else {
                    continue;
                };
                let body = Poly::default().plus(cos.clone(), &s).plus(sin.clone(), &c);
                self.rows.push(Row {
                    body,
                    lower: exact(-OFF * size),
                    upper: None,
                });
            }
        }
    }

    /// The point `x` of the model here.
    #[cfg(test)]
    pub(crate) fn to(&self, x: &[f64]) -> Vec<f64> {
        let mut out = x.to_vec();
        for &(d, t) in &self.turned {
            (out[d], out[t]) = (x[d] * x[t].cos(), x[d] * x[t].sin());
        }
        out.extend(self.kept.iter().map(|&k| x[self.turned[k].0]));
        out
    }

    /// A point of the model, which has `n` variables, with the distances and angles of `x`.
    /// Whole turns are chosen for the bounds of the angles and of their differences.
    pub(crate) fn back(&self, x: &[f64], n: usize) -> Vec<f64> {
        let mut out = x[..n].to_vec();
        for (&(d, t), &(near, far)) in self.turned.iter().zip(&self.far) {
            out[d] = x[d].hypot(x[t]).max(near).min(far);
            out[t] = x[t].atan2(x[d]);
        }
        // As close to the middle of a range as whole turns get.
        let closest = |v: f64, (l, h): (f64, f64)| {
            let middle = match (l > -INF, h < INF) {
                (true, true) => 0.5 * l + 0.5 * h,
                (true, false) => l + PI,
                (false, true) => h - PI,
                (false, false) => return v,
            };
            v + TAU * ((middle - v) / TAU).round()
        };
        let mut near = Near::new();
        for (&(a, b), &(l, h)) in &self.steps {
            // What `b` may be from `a`, and the other way.
            near.entry(a).or_default().push((b, (-h, -l)));
            near.entry(b).or_default().push((a, (l, h)));
        }
        let mut done = BTreeSet::new();
        let first = self.alone.keys().copied();
        for t in first.chain(self.turned.iter().map(|p| p.1)) {
            if !done.insert(t) {
                continue;
            }
            out[t] = closest(out[t], self.alone.get(&t).copied().unwrap_or((-INF, INF)));
            let mut stack = vec![t];
            while let Some(a) = stack.pop() {
                for &(b, range) in near.get(&a).into_iter().flatten() {
                    if done.insert(b) {
                        out[b] = out[a] + closest(out[b] - out[a], range);
                        stack.push(b);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};

    /// Numbers in `[0, 1)`, by an xorshift.
    struct Dice(u64);
    impl Dice {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn at(p: &Poly, x: &[f64]) -> f64 {
        let term = |(m, c): (&Monomial, &Q)| {
            let v: f64 = m.iter().map(|t| x[t.0].powi(t.1 as i32)).product();
            crate::certificate::near(c) * v
        };
        p.0.iter().map(term).sum()
    }

    /// Three points by distance and angle with every kind of term, `z` beside them.
    fn three() -> (Model, Vec<Var>) {
        let mut m = Model::new();
        let v: Vec<Var> = (0..3)
            .map(|k| m.add_var(VarType::Continuous, 0.5, 2.0 + k as f64).unwrap())
            .collect();
        let mut t = vec![m.add_var(VarType::Continuous, 0.0, 0.0).unwrap()];
        t.push(
            m.add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY)
                .unwrap(),
        );
        t.push(m.add_var(VarType::Continuous, 0.25, 2.5).unwrap());
        let z = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        let sum: Expr = v[0] * v[1] * (t[0] - t[1]).cos() * 3.0
            - v[0] * v[1] * (t[0] - t[1]).sin() * z * 7.0
            + v[1] * v[2] * (t[2] - t[1]).sin() * 2.0
            + v[1] * v[1] * 1.5
            + v[2] * 4.0
            + z;
        m.add_constraint(f64::NEG_INFINITY, sum, 9.0).unwrap();
        m.add_constraint(-1.0, t[1] - t[2], 0.5).unwrap();
        m.set_objective(
            ObjectiveSense::Maximize,
            v[2] * t[2].cos() * 5.0 + v[2] * t[2].sin(),
        )
        .unwrap();
        let mut all = v;
        all.extend(t);
        all.push(z);
        (m, all)
    }

    fn read(m: &Model) -> (ModelRepr, Option<Flat>) {
        let model = whole(m);
        let end = |f: fn(&discopt_core::expr::VarInfo) -> f64| -> Vec<f64> {
            model.variables.iter().map(f).collect()
        };
        let flat = Flat::of(&model, &end(|v| v.lb[0]), &end(|v| v.ub[0]), None);
        (model, flat)
    }

    #[test]
    fn a_point_by_angles_has_the_same_values_by_coordinates() {
        let (m, _) = three();
        let (model, flat) = read(&m);
        let flat = flat.unwrap();
        assert_eq!(flat.turned.len(), 3);
        assert_eq!(flat.kept.len(), 1, "one distance is read alone");
        let mut dice = Dice(7);
        let mut seen = 0;
        while seen < 200 {
            let mut x: Vec<f64> = (0..3)
                .map(|k| 0.5 + dice.unit() * (1.5 + k as f64))
                .collect();
            x.extend([0.0, 0.0, 0.25 + 2.25 * dice.unit(), f64::from(seen % 2)]);
            x[4] = x[5] - 1.0 + 1.5 * dice.unit();
            let y = flat.to(&x);
            let value = |p: &Poly| at(p, &y);
            let cost = model.arena.evaluate(model.objective, &x);
            assert!(
                (value(&flat.objective) + cost).abs() < 1e-12,
                "it is minimised"
            );
            // The rows of the point hold, and that of the model has its value.
            let body = model.arena.evaluate(model.constraints[0].body, &x);
            assert!(flat
                .rows
                .iter()
                .any(|r| (value(&r.body) - body).abs() < 1e-12));
            for r in flat
                .rows
                .iter()
                .filter(|r| (value(&r.body) - body).abs() > 1e-12)
            {
                let v = value(&r.body);
                let side = |s: &Option<Q>| s.as_ref().map(crate::certificate::near);
                assert!(
                    side(&r.lower).is_none_or(|s| v >= s - 1e-12),
                    "{r:?} at {x:?}"
                );
                assert!(
                    side(&r.upper).is_none_or(|s| v <= s + 1e-12),
                    "{r:?} at {x:?}"
                );
            }
            for (j, v) in y.iter().enumerate() {
                assert!(flat.lo[j] <= *v && *v <= flat.hi[j], "{j}: {v}");
            }
            // And back, with the angles in their bounds.
            for (a, b) in flat.back(&y, 7).iter().zip(&x) {
                assert!((a - b).abs() < 1e-9, "{x:?}");
            }
            seen += 1;
        }
    }

    #[test]
    fn a_range_cuts_what_is_outside_it() {
        let (m, _) = three();
        let flat = read(&m).1.unwrap();
        // The third point has its angle in [0.25, 2.5]; the second is between 1 behind it and
        // 0.5 ahead.
        let broken = |x: &[f64]| {
            let y = flat.to(x);
            let near = crate::certificate::near;
            let low = |r: &Row| {
                r.lower
                    .as_ref()
                    .is_some_and(|s| at(&r.body, &y) < near(s) - 1e-9)
            };
            flat.rows.iter().filter(|r| low(r)).count()
        };
        assert_eq!(broken(&[1.0, 1.0, 1.0, 0.0, 0.5, 1.0, 0.0]), 0);
        assert_eq!(broken(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.2, 0.0]), 1, "alone");
        assert_eq!(broken(&[1.0, 1.0, 1.0, 0.0, 1.6, 1.0, 0.0]), 1, "ahead");
        assert_eq!(broken(&[1.0, 1.0, 1.0, 0.0, -0.1, 1.0, 0.0]), 1, "behind");
    }

    #[test]
    fn other_uses_of_an_angle_are_left_alone() {
        let model = |f: &dyn Fn(Var, Var, Var, Var) -> Expr| {
            let mut m = Model::new();
            let v = m.add_var(VarType::Continuous, 0.0, 2.0).unwrap();
            let w = m.add_var(VarType::Continuous, -1.0, 2.0).unwrap();
            let t = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
            let s = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, f(v, w, t, s))
                .unwrap();
            read(&m).1.is_some()
        };
        assert!(model(&|v, _, t, _| v * t.cos()));
        assert!(!model(&|_, _, t, _| t.cos() * 1.0), "without a distance");
        assert!(!model(&|_, w, t, _| w * t.cos()), "that may be negative");
        assert!(
            !model(&|v, _, t, s| v * (t - s).cos()),
            "one for two angles"
        );
        assert!(!model(&|v, _, t, _| v * t.cos() + t), "the angle itself");
        assert!(!model(&|v, _, t, _| v * (t * 2.0).cos()), "twice the angle");
        assert!(!model(&|v, _, t, _| v * t.exp()), "another function");
    }
}
