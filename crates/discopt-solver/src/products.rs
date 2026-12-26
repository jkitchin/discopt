//! Products with 0/1 variables written as linear rows (#2610).
//!
//! `w = x1 x2 ... xk` of 0/1 variables is `w <= xi`, `w >= sum xi - k + 1`, `0 <= w <= 1`
//! (Fortet 1960; Glover & Woolsey 1974), and `v = w z` with `z` in `[l, u]` is
//! `l w <= v <= u w`, `z - u (1 - w) <= v <= z - l (1 - w)` (Glover 1975). Both are exact
//! where the `xi` are 0 or 1, so a model with no other nonlinear terms is a MILP.
//!
//! An integer `x` in `[l, u]` is `l + sum_k 2^k e_k` with 0/1 variables `e_k`. With all
//! factors of a product but one written so, [`expanded`] makes a MILP of a model whose
//! products have at most one continuous factor (`_relax/integer_product_reform.py`).
//! What is no such polynomial may still be a table ([`crate::tables`]).

use crate::boolean::flattened;
use crate::linear::is_linear;
use crate::logic::{implied_bounds, Lowered, Writer};
use crate::poly::{exact, Monomial, Poly};
use crate::rewrite::summands;
use crate::tables::Tables;
use discopt_core::bnb::vertex_cuts::Product;
use discopt_core::clock::Instant;
use discopt_core::expr::{ConstraintSense, ExprId, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Most products written out. A MILP of more is slower than the spatial search.
const MAX_PRODUCTS: usize = 20_000;
/// The solver's infinity.
const INF: f64 = 1e20;

/// Bits of the widest integer that is written with 0/1 variables.
const MAX_BITS: u32 = 12;

/// `model` as a linear one with more variables, if its nonlinear terms are products with
/// 0/1 variables.
pub(crate) fn linearized(model: &ModelRepr, deadline: Option<Instant>) -> Option<Lowered> {
    Some(linearized_products(model, deadline)?.0)
}

/// [`linearized`], and its columns that are products.
pub(crate) fn linearized_products(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> Option<(Lowered, Vec<Product>)> {
    written_out(model, deadline, Form::Products)
}

/// The same with integers written with 0/1 variables, and functions as tables, where that
/// is needed.
pub(crate) fn expanded(model: &ModelRepr, deadline: Option<Instant>) -> Option<Lowered> {
    Some(written_out(model, deadline, Form::Bits)?.0)
}

/// The same for a model whose functions are all of variables with few values, without a bit.
///
/// Such a function is a number at every choice of the integers, so a tangent says little and
/// the MILP is better than the convex method (`tls4` 6 s and not in 20 s, `stockcycle` 0.1 s
/// and 3.9 s). With squares of integers in bits it is worse (`smallinvDAXr1b010-011` not in
/// 20 s and 0.4 s). `_exact_binary_multilinear_milp` in Python has the same limit.
pub(crate) fn tabulated(model: &ModelRepr, deadline: Option<Instant>) -> Option<Lowered> {
    Some(written_out(model, deadline, Form::Tables)?.0)
}

/// What a model may be written with.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// Products with 0/1 variables.
    Products,
    /// And tables.
    Tables,
    /// And integers as sums of bits.
    Bits,
}

fn written_out(
    model: &ModelRepr,
    deadline: Option<Instant>,
    form: Form,
) -> Option<(Lowered, Vec<Product>)> {
    let integers = form != Form::Products;
    if model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let kind = |j: usize| model.variables[j].var_type;
    let mut binary: Vec<bool> = (model.variables.iter())
        .map(|v| match v.var_type {
            VarType::Binary => true,
            VarType::Integer => v.lb[0] >= 0.0 && v.ub[0] <= 1.0,
            VarType::Continuous => false,
        })
        .collect();
    let whole = integers && (0..binary.len()).any(|j| kind(j) == VarType::Integer);
    if !binary.contains(&true) && !whole {
        return None;
    }
    // A fixed variable is a number (for the plain form the MILP engine sees to that).
    let plain = |j: usize| {
        let v = &model.variables[j];
        let fixed = (integers && v.lb[0] == v.ub[0])
            .then(|| exact(v.lb[0]))
            .flatten();
        let line = || Poly::line(j, BigRational::one(), BigRational::zero());
        fixed.map_or_else(line, Poly::constant)
    };
    let roots = std::iter::once(model.objective).chain(model.constraints.iter().map(|c| c.body));
    // Whether a monomial has more than one factor that is not 0/1, and whether that is
    // more than bits help with.
    let judge = |p: &Poly| -> (bool, bool) {
        let count = |m: &Monomial, all: bool| -> u32 {
            (m.iter().filter(|t| !binary.get(t.0).unwrap_or(&true)))
                .filter(|t| all || kind(t.0) == VarType::Continuous)
                .map(|t| t.1)
                .sum()
        };
        let mut many = p.0.keys().filter(|m| nonlinear(m) && count(m, true) > 1);
        match many.next() {
            None => (false, false),
            Some(first) => {
                let mut all = std::iter::once(first).chain(many);
                (true, !integers || all.any(|m| count(m, false) > 1))
            }
        }
    };
    let flat = |p: Poly| flattened(p, &|j| *binary.get(j).unwrap_or(&true));
    let mut w = Writer::new(model.clone());
    let mut bounds: Option<Vec<(f64, f64)>> = None;
    let mut tables: Option<Tables> = None;
    let mut bodies: Vec<Option<Poly>> = Vec::new();
    let mut products = 0;
    let mut wide = false;
    for root in roots {
        if model.arena.is_linear(root) {
            bodies.push(None);
            continue;
        }
        let whole = Poly::of(model, root, &plain).map(flat);
        let body = match whole.filter(|p| !judge(p).1) {
            Some(p) => p,
            None => {
                let mut sum = Poly::default();
                for (s, id) in summands(&model.arena, root) {
                    let own = Poly::of(model, id, &plain).map(flat);
                    let own = match own.filter(|p| !judge(p).1) {
                        Some(p) => p,
                        None if !integers => return None,
                        None => {
                            let b = bounds.get_or_insert_with(|| implied_bounds(model, deadline));
                            let new = || Tables::new(model, &binary, b);
                            let tables = tables.get_or_insert_with(new);
                            flat(tables.write(&mut w, id, &binary, b)?)
                        }
                    };
                    sum = sum.plus(own, &s);
                    if sum.0.len() > MAX_PRODUCTS {
                        return None;
                    }
                }
                sum
            }
        };
        wide |= judge(&body).0;
        products += body.0.keys().filter(|m| nonlinear(m)).count();
        if products > MAX_PRODUCTS {
            return None;
        }
        bodies.push(Some(body));
    }

    let mut bounds = bounds.unwrap_or_else(|| implied_bounds(model, deadline));
    // The new columns are all 0/1.
    binary.resize(w.model.n_vars, true);
    bounds.resize(w.model.n_vars, (0.0, 1.0));
    if wide {
        if form == Form::Tables {
            return None;
        }
        let bits = with_bits(&mut w, &bodies, &binary, &bounds)?;
        binary.resize(w.model.n_vars, true);
        bounds.resize(w.model.n_vars, (0.0, 1.0));
        products = 0;
        for body in bodies.iter_mut().flatten() {
            *body = in_bits(body, &w.model, &bits, &binary, &bounds)?;
            products += body.0.keys().filter(|m| nonlinear(m)).count();
            if products > MAX_PRODUCTS {
                return None;
            }
        }
    }
    let sides = sides_needed(model, &bodies, &binary);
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
                _ => terms.push((product(&mut w, &mut made, m, &sides, &binary, &bounds)?, c)),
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
    let mut products: Vec<Product> = (made.into_iter())
        .map(|(m, column)| Product {
            column,
            scale: 1.0,
            of: m.into_iter().map(|t| t.0).collect(),
        })
        .collect();
    products.sort_by_key(|p| p.column);
    is_linear(&w.model).then(|| (Lowered::rewritten(model.clone(), w.model), products))
}

fn nonlinear(m: &Monomial) -> bool {
    m.len() > 1 || m.iter().any(|t| t.1 > 1)
}

/// The factor of `m` that stays as it is: the continuous one, else the widest integer.
/// The other integers are written with bits.
fn kept(m: &Monomial, w: &ModelRepr, binary: &[bool], bounds: &[(f64, f64)]) -> Option<usize> {
    let width = |j: usize| match w.variables[j].var_type {
        VarType::Continuous => f64::INFINITY,
        _ => bounds[j].1 - bounds[j].0,
    };
    (m.iter().map(|t| t.0).filter(|&j| !binary[j]))
        .max_by(|&a, &b| width(a).total_cmp(&width(b)).then(b.cmp(&a)))
}

/// An integer as `sum + e_0 + 2 e_1 + ...`, by its column.
type Bits = BTreeMap<usize, Poly>;

/// Write the integers that are multiplied with another variable that is not 0/1.
fn with_bits(
    w: &mut Writer,
    bodies: &[Option<Poly>],
    binary: &[bool],
    bounds: &[(f64, f64)],
) -> Option<Bits> {
    let mut needed = BTreeSet::new();
    for m in bodies.iter().flatten().flat_map(|b| b.0.keys()) {
        let stays = kept(m, &w.model, binary, bounds);
        let others = m.iter().filter(|t| !binary[t.0]);
        needed.extend(
            others
                .filter(|t| t.1 > 1 || Some(t.0) != stays)
                .map(|t| t.0),
        );
    }
    let mut bits = Bits::new();
    for j in needed {
        let (l, u) = (bounds[j].0.ceil(), bounds[j].1.floor());
        if !(l.abs() < 1e9 && u - l < f64::from(1u32 << MAX_BITS)) {
            return None;
        }
        let width = (u - l).max(0.0) as u32;
        let count = u32::BITS - width.leading_zeros();
        let name = w.model.variables[j].name.clone();
        let mut value = Poly::constant(exact(l)?);
        let mut row = vec![(j, 1.0)];
        for k in 0..count {
            let e = w.binary(format!("{name}, bit {k}"), 0.0);
            let size = f64::from(1u32 << k);
            value.add(vec![(e, 1)], exact(size)?);
            row.push((e, -size));
        }
        w.row(&row, l, l, "bits");
        bits.insert(j, value);
    }
    Some(bits)
}

/// `body` with at most one variable that is not 0/1 per monomial.
fn in_bits(
    body: &Poly,
    model: &ModelRepr,
    bits: &Bits,
    binary: &[bool],
    bounds: &[(f64, f64)],
) -> Option<Poly> {
    let mut out = Poly::default();
    let mut work = 0;
    for (m, c) in &body.0 {
        let stays = kept(m, model, binary, bounds);
        let mut rest = Monomial::new();
        let mut term = Poly::constant(BigRational::one());
        for &(j, power) in m {
            let own = u32::from(binary[j] || Some(j) == stays);
            if own > 0 {
                rest.push((j, own));
            }
            for _ in own..(if binary[j] { 1 } else { power }) {
                // The powers of a bit are the bit.
                term = flattened(term.times(&bits[&j], &mut work)?, &|j| binary[j]);
            }
        }
        let mut own = Poly::default();
        own.add(rest, c.clone());
        out = out.plus(term.times(&own, &mut work)?, &BigRational::one());
    }
    Some(flattened(out, &|j| binary[j]))
}

/// The sides on which the column `w` of a product of 0/1 variables must be held.
#[derive(Clone, Copy, Default)]
struct Sides {
    /// Something gains from a smaller `w`: it needs `w >= sum xi - k + 1`.
    below: bool,
    /// Something gains from a larger one: it needs `w <= xi`.
    above: bool,
}

/// [`Sides`] of the products in `bodies`, the objective and then the rows of `model`.
///
/// Where only one side is held, the product itself is as good as any other value of its
/// column in the objective and in every row, so the MILP is still exact; and at an optimum
/// of the LP the other rows hold by themselves, so its bound is the same. Two thirds of the
/// rows go (after `_emit_product_rows` of `_relax/binary_multilinear_reform.py`, #2487).
fn sides_needed(
    model: &ModelRepr,
    bodies: &[Option<Poly>],
    binary: &[bool],
) -> HashMap<Monomial, Sides> {
    let mut out: HashMap<Monomial, Sides> = HashMap::new();
    let falls = match model.objective_sense {
        ObjectiveSense::Minimize => ConstraintSense::Le,
        ObjectiveSense::Maximize => ConstraintSense::Ge,
    };
    let senses = std::iter::once(falls).chain(model.constraints.iter().map(|c| c.sense));
    for (body, sense) in bodies.iter().zip(senses) {
        for (m, c) in body.iter().flat_map(|p| &p.0) {
            let switches: Monomial = m.iter().copied().filter(|t| binary[t.0]).collect();
            // The product with another variable takes its switch at both values.
            let both = switches.len() < m.len() || sense == ConstraintSense::Eq;
            let down = c.is_positive() == (sense == ConstraintSense::Le);
            let s = out.entry(switches).or_default();
            s.below |= both || down;
            s.above |= both || !down;
        }
    }
    out
}

/// The column of a product, written if it is new.
fn product(
    w: &mut Writer,
    made: &mut HashMap<Monomial, usize>,
    m: Monomial,
    sides: &HashMap<Monomial, Sides>,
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
            let held = sides[&m];
            if held.above {
                for &(x, _) in &m {
                    w.row(&[(j, 1.0), (x, -1.0)], f64::NEG_INFINITY, 0.0, "product");
                }
            }
            if held.below {
                let mut all: Vec<(usize, f64)> = m.iter().map(|t| (t.0, -1.0)).collect();
                all.push((j, 1.0));
                w.row(&all, 1.0 - m.len() as f64, f64::INFINITY, "product");
            }
            j
        }
        Some(z) => {
            let switches: Monomial = m.iter().copied().filter(|t| t.0 != z).collect();
            let s = match switches.len() {
                1 => switches[0].0,
                _ => product(w, made, switches, sides, binary, bounds)?,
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

    /// A product needs three rows only where it is pushed both ways.
    #[test]
    fn a_product_is_held_on_the_side_it_is_pushed_to() {
        let rows = |goal: f64, row: Option<(f64, f64)>| {
            let mut m = Model::new();
            let x: Vec<Var> = (0..2)
                .map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap())
                .collect();
            if let Some((c, upper)) = row {
                let body = c * x[0] * x[1] + x[0];
                m.add_constraint(f64::NEG_INFINITY, body, upper).unwrap();
            }
            m.set_objective(ObjectiveSense::Minimize, goal * x[0] * x[1])
                .unwrap();
            let repr = crate::kept::Kept::of(&m, None).split().0;
            let own = repr.constraints.len();
            linearized(&repr, None).unwrap().model().constraints.len() - own
        };
        assert_eq!(rows(1.0, None), 1);
        assert_eq!(rows(-1.0, None), 2);
        assert_eq!(rows(1.0, Some((1.0, 1.5))), 1);
        assert_eq!(rows(1.0, Some((-1.0, 0.5))), 3);
    }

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
            let (sense, sign) = match case % 2 {
                0 => (ObjectiveSense::Minimize, 1.0),
                _ => (ObjectiveSense::Maximize, -1.0),
            };
            m.set_objective(sense, sign * write(&goal)).unwrap();
            // Products that are pushed one way in the row, or both.
            let below = [-3.0, f64::NEG_INFINITY][case / 2 % 2];
            m.add_constraint(below, write(&row), 2.0).unwrap();
            let mut best = f64::INFINITY;
            for bits in 0..8 {
                for z in -2..=3 {
                    let z = f64::from(z);
                    if (below..=2.0).contains(&value(&row, bits, z)) {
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
                assert!((sign * s.objective.unwrap() - best).abs() < 1e-6, "{case}");
                assert_eq!(s.x.unwrap().len(), 4);
            }
            taken += 1;
        }
        assert!(taken > 40, "{taken}");
    }

    /// Random polynomials in two integers, a 0/1 variable and at most one continuous one
    /// per term, against every integer point.
    #[test]
    fn integers_in_bits_agree_with_every_point() {
        let mut state = 0x77u64;
        let mut below = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut optimal, mut infeasible) = (0, 0);
        for case in 0..25 {
            let mut m = Model::new();
            let a = m.add_var(VarType::Integer, -2.0, 3.0).unwrap();
            let b = m.add_var(VarType::Integer, 1.0, 5.0).unwrap();
            let e = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            let z = m.add_var(VarType::Continuous, -1.0, 2.0).unwrap();
            // `(coefficient, powers of a, b and e, times z)`
            let mut some = |count: usize| -> Vec<(f64, [i32; 3], bool)> {
                (0..count)
                    .map(|_| {
                        let p = [below(3) as i32, below(3) as i32, below(2) as i32];
                        (below(9) as f64 - 4.0, p, below(3) == 0)
                    })
                    .collect()
            };
            let (goal, row) = (some(4), some(3));
            let write = |p: &[(f64, [i32; 3], bool)]| -> Expr {
                (p.iter())
                    .map(|&(c, p, with)| {
                        let start = if with { c * z } else { Expr::from(c) };
                        let factors = [a, b, e].into_iter().zip(p);
                        factors.fold(start, |t, (x, p)| t * (x + 0.0).pow(f64::from(p)))
                    })
                    .sum()
            };
            m.set_objective(ObjectiveSense::Minimize, write(&goal))
                .unwrap();
            m.add_constraint(f64::NEG_INFINITY, write(&row), -2.0)
                .unwrap();
            // At an integer point both are lines in `z`.
            let mut best = f64::INFINITY;
            for (i, j, k) in (0i32..60).map(|n| (n % 6 - 2, n / 6 % 5 + 1, n / 30)) {
                let at = |p: &[(f64, [i32; 3], bool)], z: f64| -> f64 {
                    (p.iter())
                        .map(|&(c, p, with)| {
                            let of = [i, j, k].into_iter().zip(p);
                            let v: f64 = of.map(|(x, p)| f64::from(x.pow(p as u32))).product();
                            c * v * if with { z } else { 1.0 }
                        })
                        .sum()
                };
                let (r0, slope) = (at(&row, 0.0), at(&row, 1.0) - at(&row, 0.0));
                let mut ends = vec![-1.0, 2.0];
                if slope != 0.0 {
                    ends.push(((-2.0 - r0) / slope).clamp(-1.0, 2.0));
                }
                for z in ends {
                    if at(&row, z) <= -2.0 + 1e-9 {
                        best = best.min(at(&goal, z));
                    }
                }
            }
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            if is_linear(&repr) || linearized(&repr, None).is_some() {
                continue;
            }
            let lowered = expanded(&repr, None).expect("one continuous factor");
            let opts = SolveOptions::default();
            let s = crate::linear::solve_linear(lowered.model(), &opts).unwrap();
            let s = lowered.judge(s.unwrap(), &opts, None);
            if best == f64::INFINITY {
                assert_eq!(s.status, SolveStatus::Infeasible, "{case}");
                infeasible += 1;
            } else {
                assert_eq!(s.status, SolveStatus::Optimal, "{case}");
                let v = s.objective.unwrap();
                assert!(
                    (v - best).abs() < 1e-4 * best.abs().max(1.0),
                    "{case} {v} {best}"
                );
                optimal += 1;
            }
        }
        assert!(optimal > 9 && infeasible > 0, "{optimal} {infeasible}");
    }

    /// A convex model whose functions become tables is a MILP, one with squares of integers
    /// is left to the convex method.
    #[test]
    fn tables_are_a_milp_and_bits_are_not() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Integer, 0.0, 9.0).unwrap();
        let y = m.add_var(VarType::Integer, 0.0, 9.0).unwrap();
        m.add_constraint(f64::NEG_INFINITY, x + 2.0 * y, 9.5)
            .unwrap();
        let opts = SolveOptions::default();
        let root = |v: Var| -((v + 1.0).pow(0.5));
        for (goal, table) in [
            (root(x) + root(y), true),
            ((x - 3.4) * (x - 3.4) + (y - 3.3) * (y - 3.3), false),
        ] {
            m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            assert_eq!(tabulated(&repr, None).is_some(), table);
            let mut best = f64::INFINITY;
            for (a, b) in (0..100).map(|k| (f64::from(k / 10), f64::from(k % 10))) {
                let v = match table {
                    true => -(a + 1.0).sqrt() - (b + 1.0).sqrt(),
                    false => (a - 3.4).powi(2) + (b - 3.3).powi(2),
                };
                if a + 2.0 * b <= 9.5 {
                    best = best.min(v);
                }
            }
            let own = crate::solve_if_convex(&repr, &opts, None).unwrap();
            assert_eq!(own.is_none(), table);
            let s = crate::solve(&repr, &opts).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!((s.objective.unwrap() - best).abs() < 1e-6);
        }
    }

    #[test]
    fn two_continuous_factors_are_no_milp() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Integer, 0.0, 9.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        let far = m.add_var(VarType::Integer, 0.0, 9000.0).unwrap();
        for e in [x * y * y, far * far, y * y] {
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            let (repr, _) = crate::kept::Kept::of(&m, None).split();
            assert!(expanded(&repr, None).is_none());
        }
        // The wide one stays as it is.
        m.set_objective(ObjectiveSense::Minimize, x * far).unwrap();
        let (repr, _) = crate::kept::Kept::of(&m, None).split();
        assert_eq!(expanded(&repr, None).unwrap().model().n_vars, 3 + 4 + 4);
    }
}
