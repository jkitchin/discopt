//! Functions of variables with few values, as sums over a table (#2610).
//!
//! A variable has few values if it is 0/1, fixed, an integer in a short range, or defined
//! by a row over 0/1 variables of which at most one is 1, as in
//! `x = 1 + 3 b1 + 8 b2 + 15 b3`. Each value has an indicator that is 1 where the variable
//! takes it and 0 elsewhere: `b2`, or `1 - b1 - b2 - b3` for none of them. So `f(x, y)` is
//! the sum of `f(v, w)` times the indicators of `v` and `w` over all pairs, a polynomial in
//! 0/1 variables, with the same value at every feasible point.
//!
//! After `_relax/finite_domain_substitution.py` (#2487), which has no integers.

use crate::logic::Writer;
use crate::poly::{exact, Poly};
use discopt_core::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type Q = BigRational;

/// Most entries of one table.
const MAX_ENTRIES: usize = 1024;
/// Most values of an integer that gets indicators of its own.
const MAX_VALUES: f64 = 64.0;

/// The values of a variable and their indicators.
type Domain = Vec<(f64, Poly)>;

pub(crate) struct Tables {
    /// Of the variables a row defines.
    defined: BTreeMap<usize, Domain>,
    /// Of the integers that were given indicators.
    own: BTreeMap<usize, Domain>,
}

fn whole(v: i64) -> Q {
    Q::from_integer(v.into())
}

impl Tables {
    pub(crate) fn new(model: &ModelRepr, binary: &[bool], bounds: &[(f64, f64)]) -> Self {
        let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
        // The linear rows as `sum c x`, sense and right-hand side.
        let mut rows = Vec::new();
        for c in &model.constraints {
            if !model.arena.is_linear(c.body) {
                continue;
            }
            let Some((mut p, rhs)) = Poly::of(model, c.body, &plain).zip(exact(c.rhs)) else {
                continue;
            };
            let constant = p.0.remove(&Vec::new()).unwrap_or_else(Q::zero);
            let terms: BTreeMap<usize, Q> = p.0.into_iter().map(|(m, c)| (m[0].0, c)).collect();
            rows.push((terms, c.sense, rhs - constant));
        }
        // Sets with at most one 1, by the first of them.
        let mut sets: HashMap<usize, Vec<BTreeSet<usize>>> = HashMap::new();
        for (terms, sense, rhs) in &rows {
            let mut own = terms.values();
            let Some(a) = own.next().filter(|_| terms.keys().all(|&j| binary[j])) else {
                continue;
            };
            let most = match sense {
                ConstraintSense::Eq => true,
                ConstraintSense::Le => a.is_positive(),
                ConstraintSense::Ge => a.is_negative(),
            };
            if most && own.all(|c| c == a) && rhs / a < whole(2) {
                let set: BTreeSet<usize> = terms.keys().copied().collect();
                for &j in &set {
                    sets.entry(j).or_default().push(set.clone());
                }
            }
        }
        let mut defined = BTreeMap::new();
        for (terms, sense, rhs) in &rows {
            let mut others = terms.iter().filter(|(&j, _)| !binary[j]);
            let (Some((&x, a)), None, ConstraintSense::Eq) = (others.next(), others.next(), sense)
            else {
                continue;
            };
            let steps: Vec<(usize, Q)> = (terms.iter())
                .filter(|(&j, _)| j != x)
                .map(|(&j, c)| (j, -(c / a)))
                .collect();
            let within = |s: &BTreeSet<usize>| steps.iter().all(|(j, _)| s.contains(j));
            let one_set = |j: usize| sets.get(&j).is_some_and(|s| s.iter().any(within));
            if defined.contains_key(&x) || !steps.first().is_some_and(|s| one_set(s.0)) {
                continue;
            }
            let first = rhs / a;
            let mut none = Poly::constant(Q::one());
            for (j, _) in &steps {
                none.add(vec![(*j, 1)], -Q::one());
            }
            let some = steps.iter().map(|(j, d)| (&first + d, plain(*j)));
            let (l, u) = bounds[x];
            let room = |v: f64| {
                if v.is_finite() {
                    1e-6 * v.abs().max(1.0)
                } else {
                    0.0
                }
            };
            let domain = (std::iter::once((first.clone(), none)).chain(some))
                .map(|(v, p)| v.to_f64().map(|v| (v, p)))
                .collect::<Option<Domain>>();
            if let Some(mut domain) = domain {
                domain.retain(|(v, _)| (l - room(l)..=u + room(u)).contains(v));
                defined.insert(x, domain);
            }
        }
        Tables {
            defined,
            own: BTreeMap::new(),
        }
    }

    /// How many values `j` has, if they are few.
    fn count(&self, model: &ModelRepr, binary: &[bool], b: (f64, f64), j: usize) -> Option<usize> {
        if b.0 == b.1 {
            return Some(1);
        }
        if binary[j] {
            return Some(2);
        }
        if let Some(d) = self.defined.get(&j) {
            return Some(d.len());
        }
        let values = b.1.floor() - b.0.ceil() + 1.0;
        (model.variables[j].var_type == VarType::Integer
            && b.0.abs() < 1e9
            && (1.0..=MAX_VALUES).contains(&values))
        .then_some(values as usize)
    }

    fn domain(&mut self, w: &mut Writer, binary: &[bool], b: (f64, f64), j: usize) -> Domain {
        let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
        if b.0 == b.1 {
            return vec![(b.0, Poly::constant(Q::one()))];
        }
        if binary[j] {
            return vec![(0.0, Poly::line(j, -Q::one(), Q::one())), (1.0, plain(j))];
        }
        if let Some(d) = self.defined.get(&j).or_else(|| self.own.get(&j)) {
            return d.clone();
        }
        let name = w.model.variables[j].name.clone();
        let (mut one, mut value) = (Vec::new(), vec![(j, 1.0)]);
        let mut out = Domain::new();
        for v in b.0.ceil() as i64..=b.1.floor() as i64 {
            let e = w.binary(format!("{name} is {v}"), 0.0);
            one.push((e, 1.0));
            if v != 0 {
                value.push((e, -(v as f64)));
            }
            out.push((v as f64, plain(e)));
        }
        w.row(&one, 1.0, 1.0, "one value");
        w.row(&value, 0.0, 0.0, "value");
        self.own.insert(j, out.clone());
        out
    }

    /// The term `root` over its variables' indicators, whose columns `w` may get.
    /// `None` when a variable has too many values, or the term none at some of them.
    pub(crate) fn write(
        &mut self,
        w: &mut Writer,
        root: ExprId,
        binary: &[bool],
        bounds: &[(f64, f64)],
    ) -> Option<Poly> {
        let columns = read(&w.model, root)?;
        let mut entries = 1usize;
        for &j in &columns {
            entries = entries.checked_mul(self.count(&w.model, binary, bounds[j], j)?)?;
            if entries > MAX_ENTRIES {
                return None;
            }
        }
        // The values first, so that nothing is written for a term that has none.
        let values: Vec<Vec<f64>> = (columns.iter())
            .map(|&j| match (bounds[j], self.defined.get(&j)) {
                ((l, u), _) if l == u => vec![l],
                _ if binary[j] => vec![0.0, 1.0],
                (_, Some(d)) => d.iter().map(|(v, _)| *v).collect(),
                ((l, u), None) => (l.ceil() as i64..=u.floor() as i64)
                    .map(|v| v as f64)
                    .collect(),
            })
            .collect();
        let mut x = vec![0.0; w.model.n_vars];
        let mut table = Vec::with_capacity(entries);
        for k in 0..entries {
            let mut rest = k;
            for (&j, own) in columns.iter().zip(&values) {
                x[j] = own[rest % own.len()];
                rest /= own.len();
            }
            let v = w.model.arena.evaluate(root, &x);
            table.push(exact(v)?);
        }
        let domains: Vec<Domain> = (columns.iter())
            .map(|&j| self.domain(w, binary, bounds[j], j))
            .collect();
        let mut out = Poly::default();
        let mut work = 0;
        for (k, v) in table.into_iter().enumerate().filter(|(_, v)| !v.is_zero()) {
            let mut rest = k;
            let mut term = Poly::constant(v);
            for own in &domains {
                term = term.times(&own[rest % own.len()].1, &mut work)?;
                rest /= own.len();
            }
            out = out.plus(term, &Q::one());
        }
        Some(out)
    }
}

/// The columns `root` reads.
fn read(model: &ModelRepr, root: ExprId) -> Option<Vec<usize>> {
    let mut out = BTreeSet::new();
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        match model.arena.get(id) {
            ExprNode::Constant(_) => {}
            ExprNode::Variable { index, .. } => {
                out.insert(*index);
            }
            ExprNode::BinaryOp { left, right, .. } => stack.extend([*left, *right]),
            ExprNode::UnaryOp { operand, .. } => stack.push(*operand),
            ExprNode::FunctionCall { args, .. } => stack.extend(args),
            ExprNode::SumOver { terms } => stack.extend(terms),
            _ => return None,
        }
    }
    Some(out.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use crate::products::{expanded, linearized};
    use crate::{Expr, Model, SolveOptions, SolveStatus, Var};
    use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    fn answer(m: &Model) -> Option<(SolveStatus, Option<f64>)> {
        let base = repr(m);
        assert!(linearized(&base, None).is_none());
        let lowered = expanded(&base, None)?;
        let opts = SolveOptions::default();
        let s = crate::linear::solve_linear(lowered.model(), &opts).expect("linear");
        let s = lowered.judge(s.unwrap(), &opts, None);
        Some((s.status, s.objective))
    }

    /// `x = 1 + 3 b0 + 8 b1 + 15 b2` with at most one of them, as in `tls*`.
    fn squares(m: &mut Model, most: f64) -> Var {
        let b: Vec<Var> = (0..3)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        let x = m.add_var(VarType::Continuous, 0.0, most).unwrap();
        let own = x - 3.0 * b[0] - 8.0 * b[1] - 15.0 * b[2];
        m.add_constraint(1.0, own, 1.0).unwrap();
        m.add_constraint(f64::NEG_INFINITY, b[0] + b[1] + b[2], 1.0)
            .unwrap();
        x
    }

    /// Roots of products of such variables, against all their values.
    #[test]
    fn a_defined_variable_has_the_values_of_its_row() {
        for (need, most) in [(5.0, 99.0), (5.0, 10.0), (13.0, 99.0), (17.0, 99.0)] {
            let mut m = Model::new();
            let (x, y) = (squares(&mut m, most), squares(&mut m, 99.0));
            let root = (x * y).sqrt();
            m.add_constraint(need, root, f64::INFINITY).unwrap();
            m.set_objective(ObjectiveSense::Minimize, 2.0 * x + y)
                .unwrap();
            let mut best = f64::INFINITY;
            for x in [1.0f64, 4.0, 9.0, 16.0].into_iter().filter(|&x| x <= most) {
                for y in [1.0f64, 4.0, 9.0, 16.0] {
                    if (x * y).sqrt() >= need {
                        best = best.min(2.0 * x + y);
                    }
                }
            }
            let (status, value) = answer(&m).expect("a table");
            if best.is_finite() {
                assert_eq!(status, SolveStatus::Optimal);
                assert!((value.unwrap() - best).abs() < 1e-6);
            } else {
                assert_eq!(status, SolveStatus::Infeasible);
            }
            assert!(
                (crate::solve(&repr(&m), &SolveOptions::default())
                    .unwrap()
                    .status)
                    == status
            );
        }
    }

    /// Without the row that allows one of them only, the sums are values too.
    #[test]
    fn two_steps_at_once_are_no_table() {
        let mut m = Model::new();
        let b: Vec<Var> = (0..2)
            .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
            .collect();
        let x = m.add_var(VarType::Continuous, 0.0, 99.0).unwrap();
        m.add_constraint(1.0, x - 3.0 * b[0] - 8.0 * b[1], 1.0)
            .unwrap();
        let goal = (x + 0.0).sqrt() - 0.3 * x;
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        assert!(answer(&m).is_none());
    }

    #[test]
    fn functions_of_integers_are_tables() {
        let mut m = Model::new();
        let a = m.add_var(VarType::Integer, -2.0, 4.0).unwrap();
        let b = m.add_var(VarType::Integer, 1.0, 5.0).unwrap();
        let z = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        let goal = (1.7 * a).sin() * (b + 0.0).log() + (0.3 * a * b).cos() - 0.1 * z;
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        m.add_constraint(f64::NEG_INFINITY, z - a * b, 0.0).unwrap();
        let mut best = f64::INFINITY;
        for (a, b) in (0..35).map(|k| (f64::from(k % 7 - 2), f64::from(k / 7 + 1))) {
            if a >= 0.0 {
                let z = (a * b).min(9.0);
                let v = (1.7 * a).sin() * b.ln() + (0.3 * a * b).cos() - 0.1 * z;
                best = best.min(v);
            }
        }
        let (status, value) = answer(&m).expect("tables");
        assert_eq!(status, SolveStatus::Optimal);
        assert!((value.unwrap() - best).abs() < 1e-6, "{value:?} {best}");
        // The logarithm has no value at 0.
        let c = m.add_var(VarType::Integer, 0.0, 5.0).unwrap();
        let goal: Expr = a * b + (c + 0.0).log();
        m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
        assert!(answer(&m).is_none());
    }
}
