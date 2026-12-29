//! The ways to write a disjunction as rows with a binary `y_k` per case (#2610), and one to
//! merge disjunctions before that.
//!
//! - **Big-M**: a row of case `k` with room for the largest value its body has anywhere.
//! - **One big-M per other case** (Trespalacios and Grossmann 2015): the room that a row of
//!   `k` has under case `j` is the largest value of its body where the rows of `j` hold, from
//!   an LP. For rows on one variable these are `sum L_k y_k <= x <= sum U_k y_k`, what
//!   `gdp/bound_pretransform.py` writes. No valid number is smaller for the linear part of a
//!   model, so there is no use for one given by the caller (`gdp/user_big_m.py`).
//! - **Hull** (Balas 1985): a copy `v_k` of the variables per case. A convex function
//!   `f` goes in as its perspective `s f(v_k / s)` with `s = (1 - E) y_k + E`, less
//!   `E f(0) (1 - y_k)` (Furman, Sawaya and Grossmann 2020). At `y_k = 1` that is `f(v_k)`, at
//!   `y_k = 0`, where `v_k = 0`, it is 0, so the rows are exact for any `E`. Such rows are
//!   written only if the whole model with them is proven convex; big-M rows otherwise.
//! - **Whole hull**: the hull with every row. Its copies have the box `[l, u]` that the
//!   rows of their own case leave, `l y_k <= v_k <= u y_k`, and a row `a x + f(x) <= b` that is not
//!   convex, or any that is not linear if the model is not convex as a whole, becomes one of
//!
//!   ```text
//!   homogenized   a v y^(d-1) + sum_m c_m v^m y^(d-|m|) <= b y^d     f a polynomial, a x + f of degree d
//!   lifted        a v + y f(t) <= b y,   t = v + r (1 - y),  l <= t <= u     f with a range on [l, u]
//!   ```
//!
//!   with `r` the point of `[l, u]` nearest to 0. At `y = 1` both are the row at `v = x`: there
//!   `t = v`. At `y = 0` the box makes `v = 0`, all terms are 0 and `t = r`, so no point is
//!   lost and none is held to the row. Between, `t = y (v / y) + (1 - y) r` is in `[l, u]`, so the
//!   bounds of `t` say nothing new, `f` is not evaluated outside the box of its case, and nothing
//!   is divided by `y`: near 0 all numbers stay as large as at 0 or 1. At such a `y` the homogenized
//!   row is `y^d` times the row at `v / y`, so it holds at every average of points of the cases,
//!   and is a hull relaxation as such. The lifted one is exact at 0 and 1 and promises nothing
//!   between. After `_homogenized_hull_row` and `_origin_free_hull_row`
//!   of `_relax/gdp_reformulate.py`, which have the linear terms under the product too.
//! - **Products**: `(body - b) y_k <= 0`. It needs a value of the body everywhere, but no bound
//!   (`gdp.binary_multiplication`).
//! - **Weights** (Wehbeh and Kerrigan 2026): no binaries. "One of `p_j <= 0` holds" is
//!   `sum w_j p_j <= 0` for some weights `w >= 0` with sum 1: such an average is only at most 0
//!   if one of its parts is. A disjunction of lists of rows is first written as all choices of a
//!   row from each list, one of which holds (`_relax/simplex_lowering.py`).
//! - **Split** (Kronqvist, Misener and Tsay 2021): a function that is a sum of parts without
//!   a variable in common gets a column `a_p >= f_p(x)` per part, outside of the
//!   disjunction, whose rows are then linear, and are written as a hull. That is exact for any
//!   function with a range, convex or not: where the case is not chosen `a_p = f_p(x)` is
//!   free to be. The parts are one per group of terms with a variable in common, those packed
//!   into fewer, or the caller's. After `gdp/partition.py`.

use crate::blocks;
use crate::logic::{
    fixed, has_values, implied_bounds, largest, name_rows, write_switched, Group, LogicRow, Writer,
    INF, ROOM,
};
use crate::model::{Cases, ConstrData};
use crate::poly::{exact, Monomial, Poly};
use crate::rewrite::moved;
use crate::{Constr, Model, ModelError};
use discopt_core::bnb::convex_solve::is_convex;
use discopt_core::bnb::point_check::operands;
use discopt_core::bnb::spatial_solve::SolveOptions;
use discopt_core::clock::Instant;
use discopt_core::expr::{
    BinOp, ExprArena, ExprId, ExprNode, ModelRepr, ObjectiveSense, UnOp, VarType,
};
use discopt_core::presolve::fbbt::{forward_propagate, Interval};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::Duration;

/// `E` of the perspective: small is tight, and large keeps the numbers near 1.
const E: f64 = 1e-3;
/// Longest and highest polynomial that is homogenized.
const MOST_MONOMIALS: usize = 512;
const MOST_DEGREE: u32 = 8;
/// Most rows with weights for one disjunction.
const MOST_CHOICES: usize = 1024;
/// Most LPs for the big-Ms of one disjunction, and the time of one.
const MOST_LPS: usize = 2000;
const LP_TIME: Duration = Duration::from_secs(1);

/// How the rows of a disjunction are written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Writing {
    BigM,
    MultipleBigM,
    Hull,
    WholeHull,
    Split,
    Products,
    Weights,
}

/// How [`Writing::Split`] groups the terms of a row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Parts {
    /// Terms without a variable in common are apart, in at most this many parts.
    Most(usize),
    /// By these lists of variables, each term within one of them.
    Of(Vec<Vec<usize>>),
}

/// The list that has all of `own`.
fn place(lists: &[Vec<usize>], own: &BTreeSet<usize>) -> Option<usize> {
    let has = |l: &Vec<usize>| own.iter().all(|j| l.contains(j));
    lists.iter().position(has)
}

impl Parts {
    /// Whether there is a part for each term of the function in `row`.
    pub(crate) fn has(&self, arena: &ExprArena, row: &LogicRow) -> bool {
        let (Parts::Of(lists), Some(f)) = (self, row.rest) else {
            return true;
        };
        let fits = |own: BTreeSet<usize>| place(lists, &own).is_some();
        (blocks::terms(arena, f).into_iter())
            .all(|(_, id)| blocks::columns(arena, id).is_none_or(fits))
    }
}

impl Writing {
    /// The value of the option `disjunctions`.
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "big_m" => Writing::BigM,
            "multiple_big_m" => Writing::MultipleBigM,
            "hull" => Writing::Hull,
            "whole_hull" => Writing::WholeHull,
            "products" => Writing::Products,
            "weights" => Writing::Weights,
            "split" => Writing::Split,
            _ => return None,
        })
    }
}

/// A disjunction, as [`crate::logic::Logic::Either`] has it.
pub(crate) struct Either<'a> {
    pub(crate) name: &'a str,
    pub(crate) alternatives: &'a [Vec<LogicRow>],
    pub(crate) groups: &'a [Group],
    pub(crate) names: &'a [Option<usize>],
    pub(crate) how: Writing,
    pub(crate) parts: &'a Parts,
}

/// `lower <= terms + rest <= upper` with one side, a convex function that way, and
/// the function at 0.
struct Curved {
    row: LogicRow,
    at_zero: f64,
}

/// A row that is not convex, with its functions as [`Writing::WholeHull`] has them.
enum Form {
    /// The coefficients of its monomials, and the largest rounding of their sum, for sides
    /// that are moved out by it.
    Homogenized(Vec<(Monomial, f64)>, f64),
    Lifted(ExprId),
}

/// The rows of a case by how they are written.
#[derive(Default)]
struct Rows {
    /// On copies of the variables.
    linear: Vec<LogicRow>,
    curved: Vec<Curved>,
    formed: Vec<(LogicRow, Form)>,
    /// With a big-M.
    other: Vec<LogicRow>,
}

/// Write `either` and return the column of each case, if it has one, and whether a perspective is among
/// the rows. That is only so where `perspective` allows it.
pub(crate) fn write(
    w: &mut Writer,
    base: &ModelRepr,
    bounds: &[(f64, f64)],
    either: &Either,
    perspective: bool,
    deadline: Option<Instant>,
) -> Result<(Vec<Option<usize>>, bool), String> {
    let Either { name, how, .. } = *either;
    if how == Writing::Weights && write_weights(w, bounds, either)? {
        return Ok((vec![None; either.alternatives.len()], false));
    }
    let columns: Vec<usize> = (0..either.alternatives.len())
        .map(|k| {
            either.names[k].unwrap_or_else(|| w.binary(format!("{name}, alternative {k}"), 0.0))
        })
        .collect();
    let hull = matches!(how, Writing::Hull | Writing::WholeHull);
    // The box of each case. What was added for a part of a row has the same one in all.
    let mut boxes: Vec<Vec<(f64, f64)>> = (either.alternatives.iter())
        .map(|rows| match how {
            Writing::WholeHull => {
                let own = implied_bounds(&with_rows(base, rows), deadline).into_iter();
                let both = own.zip(bounds).map(|(a, b)| (a.0.max(b.0), a.1.min(b.1)));
                let both: Vec<_> = both.collect();
                // An empty one is for the search to prove.
                match both.iter().all(|(l, u)| l <= u) {
                    true => both,
                    false => bounds.to_vec(),
                }
            }
            _ => bounds.to_vec(),
        })
        .collect();
    let mut rows: Vec<Rows> = Vec::new();
    for (all, own) in either.alternatives.iter().zip(&boxes) {
        let mut out = Rows::default();
        for row in all {
            match (how, row.rest) {
                (Writing::Hull | Writing::WholeHull | Writing::Split, None) => {
                    out.linear.push(row.clone());
                }
                (_, Some(rest)) if hull && perspective => halves(w, own, row, rest, &mut out),
                (Writing::Split, Some(rest)) => match split(w, bounds, either, row, rest) {
                    Some(row) => out.linear.push(row),
                    None => out.other.push(row.clone()),
                },
                _ => out.other.push(row.clone()),
            }
        }
        if how == Writing::WholeHull {
            for row in std::mem::take(&mut out.other) {
                match formed(w, own, &row) {
                    Some(form) => out.formed.push((row, form)),
                    None => out.other.push(row),
                }
            }
        }
        rows.push(out);
    }
    // With the columns that were added.
    let mut bounds = bounds.to_vec();
    let added = &w.model.variables[bounds.len()..];
    let added: Vec<_> = added.iter().map(|v| (v.lb[0], v.ub[0])).collect();
    bounds.extend(&added);
    boxes.iter_mut().for_each(|b| b.extend(&added));
    let mut own = BTreeSet::new();
    for r in rows.iter().flat_map(Rows::copied) {
        own.extend(reads(w, r));
    }
    let ended = |b: &(f64, f64)| b.0.abs() < INF && b.1.abs() < INF;
    let whole = boxes.iter().all(|b| own.iter().all(|&j| ended(&b[j])));
    let copied = whole && (hull || how == Writing::Split);
    if !copied {
        for (out, all) in rows.iter_mut().zip(either.alternatives) {
            *out = Rows {
                other: all.clone(),
                ..Rows::default()
            };
        }
    }
    // The copies add up over exactly one case, and so do the big-Ms per case. A name says
    // which one it is.
    let named = either.names.iter().any(Option::is_some);
    let one = named || copied || how == Writing::MultipleBigM;
    for group in either.groups {
        let mut all: Vec<_> = group.members.iter().map(|&k| (columns[k], 1.0)).collect();
        let always = if group.under.is_some() { 0.0 } else { 1.0 };
        all.extend(group.under.map(|k| (columns[k], -1.0)));
        w.row(&all, always, if one { always } else { f64::INFINITY }, name);
    }
    if copied {
        write_hull(w, &boxes, name, &rows, either.groups, &columns);
    }
    match how {
        Writing::MultipleBigM => write_multiple(w, base, &bounds, either, &columns, deadline)?,
        // Beyond the most choices too.
        Writing::Products | Writing::Weights => {
            for (rows, &switch) in either.alternatives.iter().zip(&columns) {
                for row in rows {
                    write_product(w, &bounds, name, switch, row)?;
                }
            }
        }
        _ => {
            for (rows, &switch) in rows.iter().zip(&columns) {
                for row in &rows.other {
                    write_switched(w, &bounds, name, switch, true, row)?;
                }
            }
        }
    }
    let curved = rows.iter().any(|r| !r.curved.is_empty());
    Ok((columns.into_iter().map(Some).collect(), curved))
}

impl Rows {
    /// The rows on copies of the variables.
    fn copied(&self) -> impl Iterator<Item = &LogicRow> {
        let curved = self.curved.iter().map(|c| &c.row);
        (self.linear.iter())
            .chain(curved)
            .chain(self.formed.iter().map(|f| &f.0))
    }
}

/// The columns of a row.
fn reads(w: &Writer, r: &LogicRow) -> BTreeSet<usize> {
    let more = r.rest.and_then(|f| blocks::columns(&w.model.arena, f));
    let terms = r.terms.iter().map(|t| t.0);
    terms.chain(more.unwrap_or_default()).collect()
}

/// `base` with `rows`.
fn with_rows(base: &ModelRepr, rows: &[LogicRow]) -> ModelRepr {
    let mut w = Writer::new(base.clone());
    for r in rows {
        w.whole_row(&r.terms, r.rest, r.lower, r.upper, "a case");
    }
    w.model
}

/// The bounds as intervals, with those of further 0/1 columns.
fn intervals(w: &Writer, bounds: &[(f64, f64)]) -> Vec<Interval> {
    let mut at: Vec<Interval> = bounds.iter().map(|b| Interval::new(b.0, b.1)).collect();
    at.resize(w.model.n_vars.max(at.len()), Interval::new(0.0, 1.0));
    at
}

/// How the function of `row` goes into the hull of a case with the box `own`; `None` where it
/// has no range there.
fn formed(w: &Writer, own: &[(f64, f64)], row: &LogicRow) -> Option<Form> {
    let rest = row.rest?;
    blocks::columns(&w.model.arena, rest)?;
    let plain = |j: usize| Poly::line(j, BigRational::one(), BigRational::zero());
    if let Some(p) = Poly::of(&w.model, rest, &plain).filter(|p| p.0.len() <= MOST_MONOMIALS) {
        let (mut all, mut size) = (Vec::with_capacity(p.0.len()), 0.0);
        for (m, c) in p.0 {
            let v = c.to_f64().filter(|v| v.is_finite())?;
            if exact(v)? != c {
                let far =
                    |&(j, e): &(usize, u32)| own[j].0.abs().max(own[j].1.abs()).powi(e as i32);
                size += v.abs() * m.iter().map(far).product::<f64>();
            }
            all.push((m, v));
        }
        let degree = |m: &Monomial| m.iter().map(|t| t.1).sum::<u32>();
        if size < INF && all.iter().all(|(m, _)| degree(m) <= MOST_DEGREE) {
            all.sort_by(|a, b| a.0.cmp(&b.0));
            return Some(Form::Homogenized(all, 4.0 * f64::EPSILON * size));
        }
    }
    let ranges = forward_propagate(&w.model.arena, rest, &intervals(w, own));
    let r = ranges[rest.0];
    let fits = has_values(&w.model.arena, rest, &ranges) && r.lo > -INF && r.hi < INF;
    fits.then_some(Form::Lifted(rest))
}

/// `row` where the column `y` is 1: its sides on `y` times the row.
fn write_product(
    w: &mut Writer,
    bounds: &[(f64, f64)],
    name: &str,
    y: usize,
    row: &LogicRow,
) -> Result<(), String> {
    if let Some(f) = row.rest {
        let ranges = forward_propagate(&w.model.arena, f, &intervals(w, bounds));
        if !has_values(&w.model.arena, f, &ranges) {
            return Err(format!("the row of {name}"));
        }
    }
    let body = w.whole(&row.terms, row.rest);
    let on = w.sum(&[(y, 1.0)], 0.0);
    let on = w.model.arena.add(product(on, body));
    if row.lower == row.upper {
        w.whole_row(&[(y, -row.lower)], Some(on), 0.0, 0.0, name);
        return Ok(());
    }
    for (side, lower, upper) in [
        (row.lower, 0.0, f64::INFINITY),
        (row.upper, f64::NEG_INFINITY, 0.0),
    ] {
        if side.is_finite() {
            w.whole_row(&[(y, -side)], Some(on), lower, upper, name);
        }
    }
    Ok(())
}

fn product(left: ExprId, right: ExprId) -> ExprNode {
    let op = BinOp::Mul;
    ExprNode::BinaryOp { op, left, right }
}

/// The disjunction as averages with weights; false, and nothing written, if that takes too
/// many.
fn write_weights(w: &mut Writer, bounds: &[(f64, f64)], either: &Either) -> Result<bool, String> {
    // `body <= side` for each side of each row of a case, those of its names too.
    let mut sides: Vec<Vec<LogicRow>> = Vec::new();
    for (k, rows) in either.alternatives.iter().enumerate() {
        let names = name_rows(either.groups, either.names, k);
        let named = names.into_iter().map(|(z, v)| fixed(z, v));
        let mut own = Vec::new();
        for row in rows.iter().cloned().chain(named) {
            if let Some(f) = row.rest {
                let ranges = forward_propagate(&w.model.arena, f, &intervals(w, bounds));
                if !has_values(&w.model.arena, f, &ranges) {
                    return Err(format!("the row of {}", either.name));
                }
            }
            if row.lower.is_finite() {
                let negated = row.rest.map(|f| {
                    let (op, operand) = (UnOp::Neg, f);
                    w.model.arena.add(ExprNode::UnaryOp { op, operand })
                });
                own.push(LogicRow {
                    terms: row.terms.iter().map(|&(j, a)| (j, -a)).collect(),
                    rest: negated,
                    lower: f64::NEG_INFINITY,
                    upper: -row.lower,
                });
            }
            if row.upper.is_finite() {
                own.push(LogicRow {
                    lower: f64::NEG_INFINITY,
                    ..row
                });
            }
        }
        sides.push(own);
    }
    // The choices for a group: for each of its cases a row of that, or a choice for a group in
    // it. A list of rows as case and number.
    type Choices = Vec<Vec<(usize, usize)>>;
    let mut of: Vec<Choices> = Vec::new();
    for (g, group) in either.groups.iter().enumerate().rev() {
        of.resize_with(of.len().max(either.groups.len()), Vec::new);
        let mut all: Choices = vec![Vec::new()];
        for &k in &group.members {
            let mut own: Choices = (0..sides[k].len()).map(|r| vec![(k, r)]).collect();
            for (h, inner) in either.groups.iter().enumerate() {
                if inner.under == Some(k) {
                    own.append(&mut of[h]);
                }
            }
            if all.len().saturating_mul(own.len()) > MOST_CHOICES {
                return Ok(false);
            }
            let with = |a: &Vec<(usize, usize)>| {
                let one = |b: &Vec<(usize, usize)>| [&a[..], &b[..]].concat();
                own.iter().map(one).collect::<Choices>()
            };
            all = all.iter().flat_map(with).collect();
        }
        of[g] = all;
    }
    let name = either.name;
    let outer = |g: &usize| either.groups[*g].under.is_none();
    for choice in (0..of.len()).filter(outer).flat_map(|g| of[g].clone()) {
        if let [(k, r)] = choice[..] {
            let row = &sides[k][r];
            w.whole_row(&row.terms, row.rest, row.lower, row.upper, name);
            continue;
        }
        let (mut one, mut rest) = (Vec::new(), Vec::new());
        for (k, r) in choice {
            let label = format!("{name}, a weight");
            let weight = w.column(&label, VarType::Continuous, 0.0, 1.0);
            let row = &sides[k][r];
            let body = w.whole(&row.terms, row.rest);
            let shift = w.sum(&[], -row.upper);
            let body = w.model.arena.add(ExprNode::SumOver {
                terms: vec![body, shift],
            });
            let on = w.sum(&[(weight, 1.0)], 0.0);
            rest.push(w.model.arena.add(product(on, body)));
            one.push((weight, 1.0));
        }
        // Without a case no point is left.
        w.row(&one, 1.0, 1.0, name);
        if !rest.is_empty() {
            let sum = w.model.arena.add(ExprNode::SumOver { terms: rest });
            w.whole_row(&[], Some(sum), f64::NEG_INFINITY, 0.0, name);
        }
    }
    Ok(true)
}

/// The sides of a nonlinear row, each in `curved` if its perspective is convex.
fn halves(w: &Writer, bounds: &[(f64, f64)], row: &LogicRow, rest: ExprId, out: &mut Rows) {
    if row.lower == row.upper {
        return out.other.push(row.clone());
    }
    let at_zero = w.model.arena.evaluate(rest, &vec![0.0; w.model.n_vars]);
    let own = blocks::columns(&w.model.arena, rest).unwrap_or_default();
    let ended = |j: usize| bounds[j].0.abs() < INF && bounds[j].1.abs() < INF;
    let fits = at_zero.is_finite()
        && !own.is_empty()
        && own
            .iter()
            .chain(row.terms.iter().map(|t| &t.0))
            .all(|&j| ended(j));
    for (sign, side) in [(1.0, row.upper), (-1.0, row.lower)] {
        if side.is_infinite() {
            continue;
        }
        let mut half = row.clone();
        match sign > 0.0 {
            true => half.lower = f64::NEG_INFINITY,
            false => half.upper = f64::INFINITY,
        }
        // Convex on a box that has 0, where `v / s` may be.
        let convex = || {
            let mut alone = blocks::Writer::new(&w.model, own.iter().copied());
            for (v, &j) in alone.out.variables.iter_mut().zip(&own) {
                v.var_type = VarType::Continuous;
                (v.lb[0], v.ub[0]) = (bounds[j].0.min(0.0), bounds[j].1.max(0.0));
            }
            let f = alone.term((sign, rest));
            alone.aim(f);
            is_convex(&alone.finish(), None)
        };
        match fits && convex() {
            true => out.curved.push(Curved { row: half, at_zero }),
            false => out.other.push(half),
        }
    }
}

/// `row` as a linear one over a new column per part of its function. `None` where a part
/// has no range.
fn split(
    w: &mut Writer,
    bounds: &[(f64, f64)],
    either: &Either,
    row: &LogicRow,
    rest: ExprId,
) -> Option<LogicRow> {
    let name = either.name;
    let mut terms = Vec::new();
    for (factor, id) in blocks::terms(&w.model.arena, rest) {
        let own = blocks::columns(&w.model.arena, id)?;
        let id = crate::model::scaled(&mut w.model.arena, factor, id);
        terms.push((own, id));
    }
    let parts = grouped(terms, either.parts);
    let mut at: Vec<Interval> = bounds.iter().map(|b| Interval::new(b.0, b.1)).collect();
    at.resize(w.model.n_vars, Interval::new(0.0, 1.0));
    let mut with = Vec::new();
    for ids in parts {
        let f = crate::model::sum_of(&mut w.model.arena, ids);
        let ranges = forward_propagate(&w.model.arena, f, &at);
        let room = |v: f64| ROOM * v.abs().max(1.0);
        let (lo, hi) = (ranges[f.0].lo, ranges[f.0].hi);
        let (lo, hi) = (lo - room(lo), hi + room(hi));
        if !has_values(&w.model.arena, f, &ranges) || !(lo > -INF && hi < INF) {
            return None;
        }
        with.push((f, lo, hi));
    }
    let mut out = LogicRow {
        rest: None,
        ..row.clone()
    };
    for (f, lo, hi) in with {
        let label = format!("{name}, a part");
        let a = w.column(&label, VarType::Continuous, lo, hi);
        // `f <= a` for an upper side, `f >= a` for a lower one.
        let lower = if row.lower.is_finite() {
            0.0
        } else {
            f64::NEG_INFINITY
        };
        let upper = if row.upper.is_finite() {
            0.0
        } else {
            f64::INFINITY
        };
        w.whole_row(&[(a, -1.0)], Some(f), lower, upper, &label);
        out.terms.push((a, 1.0));
    }
    Some(out)
}

/// The terms of a function, each with its columns, in parts.
fn grouped(terms: Vec<(BTreeSet<usize>, ExprId)>, how: &Parts) -> Vec<Vec<ExprId>> {
    if let Parts::Of(lists) = how {
        let mut parts = vec![Vec::new(); lists.len()];
        for (own, id) in terms {
            let k = place(lists, &own).expect("checked by `Parts::has`");
            parts[k].push(id);
        }
        parts.retain(|p| !p.is_empty());
        return parts;
    }
    // Terms that have a variable in common belong together.
    let mut parts: Vec<(BTreeSet<usize>, Vec<ExprId>)> = Vec::new();
    for (mut own, id) in terms {
        let mut ids = vec![id];
        let (meet, apart) = (parts.into_iter()).partition(|p| !p.0.is_disjoint(&own));
        parts = apart;
        for (more, others) in meet {
            own.extend(more);
            ids.splice(0..0, others);
        }
        parts.push((own, ids));
    }
    let mut parts: Vec<Vec<ExprId>> = parts.into_iter().map(|p| p.1).collect();
    if let Parts::Most(most) = *how {
        // Into the shortest one each.
        let rest = parts.split_off(most.min(parts.len()));
        for more in rest {
            let shortest = parts.iter_mut().min_by_key(|p| p.len());
            shortest.expect("at least one").extend(more);
        }
    }
    parts
}

/// The hull: for alternative `k` with switch `y_k` and each of the variables `x`, a copy
/// `v_k` with `l y_k <= v_k <= u y_k` for its box, the rows on the copies with their sides times `y_k`,
/// and `x = sum v_k`. Under an alternative the copies add up to its own copy.
fn write_hull(
    w: &mut Writer,
    boxes: &[Vec<(f64, f64)>],
    name: &str,
    rows: &[Rows],
    groups: &[Group],
    columns: &[usize],
) {
    // What each alternative copies: its own variables and those of the groups under it,
    // which come after it.
    let mut own: Vec<BTreeSet<usize>> = (rows.iter())
        .map(|r| r.copied().flat_map(|r| reads(w, r)).collect())
        .collect();
    for group in groups.iter().rev() {
        let all: BTreeSet<usize> = group
            .members
            .iter()
            .flat_map(|&k| &own[k])
            .copied()
            .collect();
        for &k in group.members.iter().chain(&group.under) {
            own[k].extend(&all);
        }
    }
    // A group under an alternative has all of the variables that one copies, or it is
    // left free.
    let mut copy: Vec<HashMap<usize, usize>> = vec![HashMap::new(); rows.len()];
    for (k, own) in own.iter().enumerate() {
        for &j in own {
            let (l, u) = boxes[k][j];
            let label = format!("{name}, variable {j} in alternative {k}");
            let v = w.column(&label, VarType::Continuous, l.min(0.0), u.max(0.0));
            w.row(&[(v, 1.0), (columns[k], -l)], 0.0, f64::INFINITY, &label);
            w.row(
                &[(v, 1.0), (columns[k], -u)],
                f64::NEG_INFINITY,
                0.0,
                &label,
            );
            copy[k].insert(j, v);
        }
        let on = |row: &LogicRow| -> Vec<(usize, f64)> {
            row.terms.iter().map(|&(j, a)| (copy[k][&j], a)).collect()
        };
        for row in &rows[k].linear {
            let on = on(row);
            if row.lower == row.upper {
                let mut on = on;
                on.push((columns[k], -row.lower));
                w.row(&on, 0.0, 0.0, name);
                continue;
            }
            for (side, lower, upper) in [
                (row.lower, 0.0, f64::INFINITY),
                (row.upper, f64::NEG_INFINITY, 0.0),
            ] {
                if side.is_finite() {
                    let mut on = on.clone();
                    on.push((columns[k], -side));
                    w.row(&on, lower, upper, name);
                }
            }
        }
        for Curved { row, at_zero } in &rows[k].curved {
            let f = row.rest.expect("a curved row has a function");
            let s = perspective(w, f, columns[k], &copy[k]);
            // The side is one of the two; the other is infinite and stays so.
            let side = if row.upper.is_finite() {
                row.upper
            } else {
                row.lower
            };
            let (free, mut on) = (E * at_zero, on(row));
            on.push((columns[k], free - side));
            let ends = [row.lower, row.upper].map(|v| if v.is_finite() { free } else { v });
            w.whole_row(&on, Some(s), ends[0], ends[1], name);
        }
        write_formed(w, &boxes[k], name, &rows[k].formed, columns[k], &copy[k]);
    }
    for group in groups {
        let Some(&first) = group.members.first() else {
            continue;
        };
        for &j in &own[first] {
            let mut sum: Vec<_> = group.members.iter().map(|&k| (copy[k][&j], 1.0)).collect();
            sum.push((group.under.map_or(j, |k| copy[k][&j]), -1.0));
            w.row(&sum, 0.0, 0.0, name);
        }
    }
}

/// The rows of a case that are homogenized or lifted, on its copies. `y` is its column and
/// `own` its box.
fn write_formed(
    w: &mut Writer,
    own: &[(f64, f64)],
    name: &str,
    rows: &[(LogicRow, Form)],
    y: usize,
    copy: &HashMap<usize, usize>,
) {
    // `t` of the lifted rows, by variable.
    let mut lifted: HashMap<usize, usize> = HashMap::new();
    for (row, form) in rows {
        // The body is at least or at most `side * on`.
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let (body, on, room);
        match form {
            Form::Homogenized(all, rounding) => {
                room = *rounding;
                let power = |m: &Monomial| m.iter().map(|t| t.1).sum::<u32>();
                let least = u32::from(!row.terms.is_empty()).max(1);
                let d = all.iter().map(|(m, _)| power(m)).fold(least, u32::max);
                let mut term = |m: &[(usize, u32)], c: f64| {
                    let own: u32 = m.iter().map(|t| t.1).sum();
                    let with = m.iter().map(|&(j, e)| (copy[&j], e));
                    let factors = with.chain([(y, d - own)]);
                    let factors = factors.flat_map(|(j, e)| (0..e).map(move |_| j));
                    let ids: Vec<ExprId> = factors.map(|j| w.sum(&[(j, 1.0)], 0.0)).collect();
                    let arena = &mut w.model.arena;
                    let ids = ids.into_iter();
                    let p = ids.reduce(|a, b| arena.add(product(a, b)));
                    crate::model::scaled(arena, c, p.expect("of degree 1 or more"))
                };
                let mut sum: Vec<ExprId> = Vec::with_capacity(all.len());
                sum.extend(row.terms.iter().map(|&(j, a)| term(&[(j, 1)], a)));
                sum.extend(all.iter().map(|(m, c)| term(m, *c)));
                on = term(&[], 1.0);
                body = crate::model::sum_of(&mut w.model.arena, sum);
            }
            Form::Lifted(f) => {
                room = 0.0;
                terms.extend(row.terms.iter().map(|&(j, a)| (copy[&j], a)));
                let reads = blocks::columns(&w.model.arena, *f).expect("read before");
                for j in reads {
                    lifted.entry(j).or_insert_with(|| {
                        let (l, u) = own[j];
                        let home = 0f64.max(l).min(u);
                        let label = format!("{name}, variable {j} or {home}");
                        let t = w.column(&label, VarType::Continuous, l, u);
                        w.row(&[(t, 1.0), (copy[&j], -1.0), (y, home)], home, home, &label);
                        t
                    });
                }
                let g = replaced(w, *f, &mut |w, j| w.sum(&[(lifted[&j], 1.0)], 0.0));
                on = w.sum(&[(y, 1.0)], 0.0);
                body = w.model.arena.add(product(on, g));
            }
        }
        let equal = row.lower == row.upper && room == 0.0;
        for (side, lower, upper) in [
            (
                row.lower - room,
                0.0,
                if equal { 0.0 } else { f64::INFINITY },
            ),
            (row.upper + room, f64::NEG_INFINITY, 0.0),
        ] {
            if side.is_infinite() || (equal && upper == 0.0 && lower < 0.0) {
                continue;
            }
            let arena = &mut w.model.arena;
            let far = (side != 0.0).then(|| crate::model::scaled(arena, -side, on));
            let parts = [body].into_iter().chain(far).collect();
            let whole = crate::model::sum_of(arena, parts);
            w.whole_row(&terms, Some(whole), lower, upper, name);
        }
    }
}

/// `s f(v / s)` for `s = (1 - E) y + E` and the copies `v` of the variables of `f`.
fn perspective(w: &mut Writer, f: ExprId, y: usize, copy: &HashMap<usize, usize>) -> ExprId {
    let s = w.sum(&[(y, 1.0 - E)], E);
    let g = replaced(w, f, &mut |w, j| {
        let (op, left, right) = (BinOp::Div, w.sum(&[(copy[&j], 1.0)], 0.0), s);
        w.model.arena.add(ExprNode::BinaryOp { op, left, right })
    });
    w.model.arena.add(product(s, g))
}

/// `f` with what `put` gives in the place of each variable.
fn replaced(
    w: &mut Writer,
    f: ExprId,
    put: &mut dyn FnMut(&mut Writer, usize) -> ExprId,
) -> ExprId {
    let (mut below, mut stack) = (BTreeSet::from([f.0]), vec![f]);
    while let Some(id) = stack.pop() {
        let node = w.model.arena.get(id);
        if !matches!(node, ExprNode::Variable { .. }) {
            let more = operands(node).expect("scalar, as `columns` read it");
            stack.extend(more.into_iter().filter(|c| below.insert(c.0)));
        }
    }
    // Operands are in the arena before what reads them.
    let mut at: Vec<ExprId> = (0..=f.0).map(ExprId).collect();
    for id in below {
        at[id] = match w.model.arena.get(ExprId(id)) {
            ExprNode::Variable { index, .. } => {
                let index = *index;
                put(w, index)
            }
            node => {
                let node = moved(node.clone(), &at);
                w.model.arena.add(node)
            }
        };
    }
    at[f.0]
}

/// All rows with a big-M per other case of their group, where one case is chosen.
fn write_multiple(
    w: &mut Writer,
    base: &ModelRepr,
    bounds: &[(f64, f64)],
    either: &Either,
    columns: &[usize],
    deadline: Option<Instant>,
) -> Result<(), String> {
    // What holds under each case: a box, and the linear rows in it.
    let under: Vec<ModelRepr> = (either.alternatives.iter())
        .map(|rows| {
            let mut model = with_rows(base, rows);
            let box_ = implied_bounds(&model, deadline);
            let arena = &model.arena;
            model.constraints.retain(|c| arena.is_linear(c.body));
            for (v, b) in model.variables.iter_mut().zip(box_) {
                v.var_type = VarType::Continuous;
                (v.lb[0], v.ub[0]) = b;
            }
            model
        })
        .collect();
    let mut lps = 0;
    for group in either.groups {
        for &k in &group.members {
            for row in &either.alternatives[k] {
                let ranges = |bounds: &[(f64, f64)]| {
                    let at: Vec<Interval> =
                        bounds.iter().map(|b| Interval::new(b.0, b.1)).collect();
                    (row.rest).map(|f| (f, forward_propagate(&base.arena, f, &at)))
                };
                let everywhere = ranges(&bounds[..base.n_vars]);
                if let Some((f, ranges)) = &everywhere {
                    if !has_values(&base.arena, *f, ranges) {
                        return Err(format!("the row of {}", either.name));
                    }
                }
                for (sign, side) in [(1.0, row.upper), (-1.0, -row.lower)] {
                    if side == f64::INFINITY {
                        continue;
                    }
                    let terms: Vec<_> = row.terms.iter().map(|&(j, a)| (j, sign * a)).collect();
                    // The largest value of the function, and of the terms on top of that.
                    let function = |ranges: &Option<(ExprId, Vec<Interval>)>| {
                        let far = (ranges.as_ref()).map_or(0.0, |(f, r)| match sign > 0.0 {
                            true => r[f.0].hi,
                            false => -r[f.0].lo,
                        });
                        far + ROOM * far.abs()
                    };
                    let most = largest(&terms, bounds) + function(&everywhere);
                    if most <= side {
                        continue; // it holds whatever is chosen
                    }
                    let mut rooms = vec![(columns[k], side)];
                    for &j in group.members.iter().filter(|&&j| j != k) {
                        let vars = under[j].variables.iter();
                        let own: Vec<_> = vars.map(|v| (v.lb[0], v.ub[0])).collect();
                        let mut far = largest(&terms, &own);
                        if row.terms.len() > 1 && lps < MOST_LPS {
                            lps += 1;
                            far = far.min(by_lp(&under[j], &terms, deadline));
                        }
                        let far = (far + function(&ranges(&own))).min(most);
                        rooms.push((columns[j], far));
                    }
                    let mut rhs = 0.0;
                    if let Some(p) = group.under {
                        // Nothing is chosen here where `p` is not.
                        rooms.push((columns[p], -most));
                        rhs = most;
                    }
                    if rooms.iter().any(|r| r.1.is_nan() || r.1.abs() >= INF) {
                        return Err(format!("the row of {}", either.name));
                    }
                    let mut on = row.terms.clone();
                    on.extend(rooms.iter().map(|&(j, room)| (j, -sign * room)));
                    let (lower, upper) = match sign > 0.0 {
                        true => (f64::NEG_INFINITY, rhs),
                        false => (-rhs, f64::INFINITY),
                    };
                    w.whole_row(&on, row.rest, lower, upper, either.name);
                }
            }
        }
    }
    Ok(())
}

/// A proven bound of the largest value of `terms` in the linear program `model`.
fn by_lp(model: &ModelRepr, terms: &[(usize, f64)], deadline: Option<Instant>) -> f64 {
    let mut w = Writer::new(model.clone());
    w.model.objective = w.sum(terms, 0.0);
    w.model.objective_sense = ObjectiveSense::Maximize;
    let left = deadline.map_or(LP_TIME, |d| d.saturating_duration_since(Instant::now()));
    let opts = SolveOptions {
        // A cap (role 2): under `determine` the LP ends on its pivots.
        time_limit: Some(discopt_core::clock::budget(left.min(LP_TIME))),
        ..SolveOptions::default()
    };
    let bound = crate::solve(&w.model, &opts).ok().and_then(|s| s.bound);
    bound.map_or(f64::INFINITY, |b| b + ROOM * b.abs().max(1.0))
}

impl Model {
    /// Replace the disjunctions `which` by one with a case for every way to choose a
    /// case of each, a "basic step" (Balas 1985, Ruiz and Grossmann 2012). The solutions are the
    /// same, and the hull (option `disjunctions`) of the new one is at least as tight as that of
    /// all of them. Fails with [`ModelError::NotCombined`] if that would be more than `most`
    /// cases, or if one is named twice or is no disjunction. The model is then as it was.
    /// The [names](crate::Case::named) of old cases stay tied to them; a new case has none.
    pub fn combine_disjunctions(
        &mut self,
        which: &[Constr],
        most: usize,
    ) -> Result<Constr, ModelError> {
        let refuse = |why: &str| Err(ModelError::NotCombined(why.into()));
        let mut from = Vec::new();
        for (i, &c) in which.iter().enumerate() {
            let slot = self.row(c)?;
            if which[..i].contains(&c) {
                return refuse("one is named twice");
            }
            match &self.constraints[slot] {
                Some(ConstrData::Either(cases)) => {
                    let whole: Vec<_> = (0..cases.lists.len()).map(|k| cases.whole(k)).collect();
                    from.push((whole, &cases.groups));
                }
                _ => return refuse("one is not a disjunction"),
            }
        }
        // A case is now several of the old ones, as disjunction and number.
        let mut all: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
        for (i, (_, groups)) in from.iter().enumerate() {
            let cases = &groups[0].members;
            if all.len().saturating_mul(cases.len()) > most {
                return refuse("too many cases");
            }
            let with = |a: &Vec<(usize, usize)>| {
                let one = |&k: &usize| [a.clone(), vec![(i, k)]].concat();
                cases.iter().map(one).collect::<Vec<_>>()
            };
            all = all.iter().flat_map(with).collect();
        }
        let (mut lists, mut out) = (Vec::new(), Vec::new());
        let mut open = VecDeque::from([(None, all)]);
        while let Some((under, cases)) = open.pop_front() {
            let mut members = Vec::with_capacity(cases.len());
            for case in cases {
                let k = lists.len();
                members.push(k);
                lists.push(
                    case.iter()
                        .flat_map(|&(i, j)| from[i].0[j].clone())
                        .collect(),
                );
                for (i, j) in case {
                    let own = from[i].1.iter().filter(|g| g.under == Some(j));
                    let one = |&m: &usize| vec![(i, m)];
                    open.extend(own.map(|g| (Some(k), g.members.iter().map(one).collect())));
                }
            }
            out.push(Group { under, members });
        }
        for &c in which {
            self.delete_constraint(c)?;
        }
        Ok(self.push(ConstrData::Either(Cases {
            names: vec![None; lists.len()],
            lists,
            groups: out,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logic::Lowered;
    use crate::{Case, Expr};

    /// `x^2 + exp(y) <= 2` or `(x - 3)^2 + y <= 1`, with `more` as another row, lowered.
    fn lowered(how: &str, more: impl Fn(crate::Var, crate::Var) -> Expr) -> ModelRepr {
        let mut m = Model::new();
        m.set_option("disjunctions", how).unwrap();
        let x = m.add_var(VarType::Continuous, -4.0, 4.0).unwrap();
        let y = m.add_var(VarType::Continuous, -1.0, 4.0).unwrap();
        let no_end = f64::NEG_INFINITY;
        m.add_constraint(no_end, more(x, y), 9.0).unwrap();
        m.add_either(vec![
            vec![(no_end, x.pow(2.0) + y.exp(), 2.0)],
            vec![(no_end, (x - 3.0).pow(2.0) + y, 1.0)],
        ])
        .unwrap();
        let (mut base, places) = crate::kept::Kept::of(&m, None).split();
        let logic = m.logic(&mut base.arena, &places).unwrap();
        Lowered::new(base, logic, None).unwrap().model().clone()
    }

    fn quotients(model: &ModelRepr) -> usize {
        let is = |k: &usize| {
            matches!(
                model.arena.get(ExprId(*k)),
                ExprNode::BinaryOp { op: BinOp::Div, .. }
            )
        };
        (0..model.arena.len()).filter(is).count()
    }

    #[test]
    fn a_perspective_is_written_where_the_model_stays_convex() {
        let convex = lowered("hull", |x, y| x + y);
        assert_eq!((quotients(&convex), is_convex(&convex, None)), (3, true));
        let other = lowered("hull", |x, y| x * y);
        assert_eq!(quotients(&other), 0);
        assert_eq!(quotients(&lowered("big_m", |x, y| x + y)), 0);

        // Without integrality the hull is closer to the solution than the big-M rows.
        let relaxed = |mut model: ModelRepr| {
            let mut w = Writer::new(model.clone());
            w.model.objective = w.sum(&[(0, -1.0), (1, -1.0)], 0.0);
            model = w.model;
            let continuous = |v: &mut discopt_core::expr::VarInfo| v.var_type = VarType::Continuous;
            model.variables.iter_mut().for_each(continuous);
            let s = crate::solve(&model, &SolveOptions::default()).unwrap();
            s.objective.unwrap()
        };
        let [hull, split, multiple, big] = ["hull", "split", "multiple_big_m", "big_m"]
            .map(|how| relaxed(lowered(how, |x, y| x + y)));
        // The solution is `x = 3.5, y = 0.75`.
        assert!(
            hull <= -4.25 + 1e-3 && hull > split + 0.01,
            "{hull} {split}"
        );
        assert!(
            split >= big - 1e-3 && multiple >= big - 1e-3,
            "{split} {multiple} {big}"
        );
    }

    /// Rows on one variable: the bounds of each case times its binary.
    #[test]
    fn a_big_m_per_case_is_the_bound_of_the_case() {
        let new = || {
            let mut m = Model::new();
            m.set_option("disjunctions", "multiple_big_m").unwrap();
            m
        };
        // The row of the first case holds under the second too, and is needed all the same.
        let mut m = new();
        let x = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
        m.add_either(vec![vec![(0.0, x + y, 3.0)], vec![(0.0, x + y, 2.0)]])
            .unwrap();
        m.set_objective(ObjectiveSense::Maximize, x + y).unwrap();
        assert!((m.solve().unwrap().objective.unwrap() - 3.0).abs() < 1e-6);

        let mut m = new();
        let x = m.add_var(VarType::Continuous, 0.0, 100.0).unwrap();
        m.add_either(vec![vec![(1.0, x.into(), 2.0)], vec![(5.0, x.into(), 7.0)]])
            .unwrap();
        let (mut base, places) = crate::kept::Kept::of(&m, None).split();
        let logic = m.logic(&mut base.arena, &places).unwrap();
        let full = Lowered::new(base, logic, None).unwrap();
        for (y, lo, hi) in [(0.0, 5.0, 7.0), (1.0, 1.0, 2.0), (0.5, 3.0, 4.5)] {
            for (x, fits) in [
                (lo, true),
                (hi, true),
                (lo - 0.01, false),
                (hi + 0.01, false),
            ] {
                let all = full.model().constraints.iter().all(|c| {
                    let v = full.model().arena.evaluate(c.body, &[x, y, 1.0 - y]) - c.rhs;
                    match c.sense {
                        discopt_core::expr::ConstraintSense::Le => v <= 1e-6,
                        discopt_core::expr::ConstraintSense::Ge => v >= -1e-6,
                        discopt_core::expr::ConstraintSense::Eq => v.abs() <= 1e-6,
                    }
                });
                assert_eq!(all, fits, "{x} {y}");
            }
        }
    }

    /// By how much a point misses the rows and bounds of a model.
    fn missed(model: &ModelRepr, x: &[f64]) -> f64 {
        use discopt_core::expr::ConstraintSense::{Ge, Le};
        let rows = model.constraints.iter().map(|c| {
            let v = model.arena.evaluate(c.body, x) - c.rhs;
            assert!(v.is_finite());
            match c.sense {
                Le => v,
                Ge => -v,
                _ => v.abs(),
            }
        });
        let ends = |(v, x): (&discopt_core::expr::VarInfo, &f64)| (v.lb[0] - x).max(x - v.ub[0]);
        rows.chain(model.variables.iter().zip(x).map(ends))
            .fold(0.0, f64::max)
    }

    /// The whole hull at a switch of 0 and 1, near them and between: a point of the first case
    /// and one of the second, averaged.
    #[test]
    fn a_whole_hull_holds_at_and_near_the_ends_of_its_switches() {
        let (mut held, mut cut, mut averages) = (0, 0, 0);
        for lifted in [false, true] {
            let f = |x: f64, y: f64| match lifted {
                false => x * x * y - 2.0 * y * y * y + 0.3 * x,
                true => (2.0 * x + y).sin() * y + 0.3 * x,
            };
            let mut m = Model::new();
            m.set_option("disjunctions", "whole_hull").unwrap();
            let x = m.add_var(VarType::Continuous, -4.0, 4.0).unwrap();
            let y = m.add_var(VarType::Continuous, -1.0, 4.0).unwrap();
            m.add_constraint(-20.0, x * y, 20.0).unwrap();
            let body = match lifted {
                false => x.pow(2.0) * y - 2.0 * y.pow(3.0) + 0.3 * x,
                true => (2.0 * x + y).sin() * y + 0.3 * x,
            };
            // The second case is away from 0.
            let ends = [(-0.7, 0.4), (-1.1, 0.9)];
            let near = Case::new().row(ends[0].0, body.clone(), ends[0].1);
            let far = Case::new().row(ends[1].0, body, ends[1].1).row(1.5, x, 3.0);
            m.add_disjunction(vec![near, far.row(0.5, y, 2.0)]).unwrap();
            let (mut base, places) = crate::kept::Kept::of(&m, None).split();
            let logic = m.logic(&mut base.arena, &places).unwrap();
            let full = Lowered::new(base, logic, None).unwrap();
            let model = full.model();
            let column = |label: &str| {
                let is = |v: &discopt_core::expr::VarInfo| v.name.contains(label);
                model.variables.iter().position(is)
            };
            let names = |k: usize| [0, 1].map(|j| format!("variable {j} in alternative {k}"));
            let copies = [0, 1].map(|k| names(k).map(|n| column(&n).unwrap()));
            // The column of `t`, with its value at a switch of 0.
            let homes = [[0.0, 0.0], [1.5, 0.5]];
            let point = |on: f64, parts: [[f64; 2]; 2]| {
                let mut at = vec![f64::NAN; model.n_vars];
                for j in [0, 1] {
                    at[j] = on * parts[0][j] + (1.0 - on) * parts[1][j];
                }
                let switch = |k: usize| full.switches[0][k].unwrap();
                (at[switch(0)], at[switch(1)]) = (on, 1.0 - on);
                for (k, share) in [(0, on), (1, 1.0 - on)] {
                    for j in [0, 1] {
                        let v = share * parts[k][j];
                        at[copies[k][j]] = v;
                        let (own, home) = (copies[k][j], homes[k][j]);
                        // The ones for a case follow its copies.
                        let next = if k == 0 { copies[1][0] } else { model.n_vars };
                        let of = |c: &usize| {
                            let label = format!("variable {j} or");
                            *c > own && model.variables[*c].name.contains(&label)
                        };
                        if let Some(t) = (own..next).find(of) {
                            at[t] = v + home * (1.0 - share);
                        }
                    }
                }
                assert!(at.iter().all(|v| !v.is_nan()));
                at
            };
            assert_eq!(column(" or ").is_some(), lifted);
            assert!(column("alternative 0").is_some());
            let grid = |k: usize| -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
                let (from, to) = [([-4.0, -1.0], [4.0, 4.0]), ([1.5, 0.5], [3.0, 2.0])][k];
                let at = |i: usize, j: usize| from[j] + (to[j] - from[j]) * i as f64 / 12.0;
                let all = (0..13).flat_map(|a| (0..13).map(move |b| [at(a, 0), at(b, 1)]));
                let fits = |p: &[f64; 2]| {
                    let v = f(p[0], p[1]);
                    v >= ends[k].0 && v <= ends[k].1 && (p[0] * p[1]).abs() <= 20.0
                };
                all.partition(fits)
            };
            let ((inside, outside), (others, _)) = (grid(0), grid(1));
            assert!(inside.len() > 5 && others.len() > 5 && outside.len() > 5);
            for (n, &a) in inside.iter().enumerate() {
                let b = others[n % others.len()];
                for on in [0.0, 1e-12, 1e-6, 1.0 - 1e-6, 1.0] {
                    assert!(
                        missed(model, &point(on, [a, b])) <= 1e-4,
                        "{a:?} {b:?} {on}"
                    );
                    held += 1;
                }
                if !lifted {
                    let between = point(0.3, [a, b]);
                    // The row `x y` is no part of the hull.
                    if (between[0] * between[1]).abs() <= 20.0 {
                        assert!(missed(model, &between) <= 1e-9, "{a:?} {b:?}");
                        averages += 1;
                    }
                }
            }
            for &a in &outside {
                let v = f(a[0], a[1]);
                let by = (ends[0].0 - v).max(v - ends[0].1);
                let row = missed(model, &point(1.0, [a, others[0]]));
                assert!(row >= by - 1e-9, "{a:?}: {row} {by}");
                cut += 1;
            }
        }
        assert!(
            held > 100 && cut > 100 && averages > 20,
            "{held} {cut} {averages}"
        );
    }

    /// The parts of a function: by variables in common, in fewer, and by lists.
    #[test]
    fn a_row_is_split_into_the_parts_that_are_asked_for() {
        let parts = |most: Option<f64>, lists: &[&[usize]]| {
            let mut m = Model::new();
            m.set_option("disjunctions", "split").unwrap();
            let v: Vec<_> = (0..4)
                .map(|_| m.add_var(VarType::Continuous, -1.0, 1.0).unwrap())
                .collect();
            let body = v[0] * v[1] + v[1].exp() + v[2].pow(2.0) + v[3].sin();
            m.add_disjunction(vec![
                Case::new().row(f64::NEG_INFINITY, body, 1.0),
                Case::new().row(0.5, v[0], 1.0),
            ])
            .unwrap();
            if let Some(most) = most {
                m.set_option("split_parts", most).unwrap();
            }
            let lists: Vec<Vec<_>> = lists
                .iter()
                .map(|l| l.iter().map(|&k| v[k]).collect())
                .collect();
            m.set_split_parts(&lists).unwrap();
            let (mut base, places) = crate::kept::Kept::of(&m, None).split();
            let logic = m.logic(&mut base.arena, &places)?;
            let full = Lowered::new(base, logic, None).unwrap();
            let is = |v: &&discopt_core::expr::VarInfo| v.name.contains("a part");
            // Whatever the parts are, the rows mean the same.
            m.set_objective(ObjectiveSense::Minimize, v[0] + v[1] - v[2])
                .unwrap();
            let best = m.solve()?.objective.unwrap();
            assert!((best + 2.68818).abs() < 1e-3, "{best}");
            Ok(full.model().variables.iter().filter(is).count())
        };
        assert_eq!(parts(None, &[]), Ok(3));
        assert_eq!(parts(Some(2.0), &[]), Ok(2));
        assert_eq!(parts(None, &[&[0, 1, 3], &[2]]), Ok(2));
        assert_eq!(parts(None, &[&[0, 1], &[2], &[3]]), Ok(3));
        for lists in [&[&[0, 2][..], &[1, 3]], &[&[0, 1][..], &[2]]] {
            assert!(matches!(
                parts(None, lists),
                Err(crate::ModelError::NoPart(_))
            ));
        }
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
        let twice = m.set_split_parts(&[vec![x], vec![x]]);
        assert_eq!(twice, Err(crate::ModelError::Repeated));
        assert!(m.set_option("split_parts", 0.0).is_err());
    }
}
