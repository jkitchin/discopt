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
//! - **Split** (Kronqvist, Misener and Tsay 2021): a function that is a sum of parts without
//!   a variable in common gets a column `a_p >= f_p(x)` per part, outside of the
//!   disjunction, whose rows are then linear, and are written as a hull. That is exact for any
//!   function with a range, convex or not: where the case is not chosen `a_p = f_p(x)` is
//!   free to be. After `gdp/partition.py`.

use crate::blocks;
use crate::logic::{
    has_values, implied_bounds, largest, write_switched, Group, LogicRow, Writer, INF, ROOM,
};
use crate::model::ConstrData;
use crate::rewrite::moved;
use crate::{Constr, Model, ModelError};
use discopt_core::bnb::convex_solve::is_convex;
use discopt_core::bnb::point_check::operands;
use discopt_core::bnb::spatial_solve::SolveOptions;
use discopt_core::expr::{BinOp, ExprId, ExprNode, ModelRepr, ObjectiveSense, VarType};
use discopt_core::presolve::fbbt::{forward_propagate, Interval};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::{Duration, Instant};

/// `E` of the perspective: small is tight, and large keeps the numbers near 1.
const E: f64 = 1e-3;
/// Most LPs for the big-Ms of one disjunction, and the time of one.
const MOST_LPS: usize = 2000;
const LP_TIME: Duration = Duration::from_secs(1);

/// How the rows of a disjunction are written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Writing {
    BigM,
    MultipleBigM,
    Hull,
    Split,
}

impl Writing {
    /// The value of the option `disjunctions`.
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "big_m" => Writing::BigM,
            "multiple_big_m" => Writing::MultipleBigM,
            "hull" => Writing::Hull,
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
    pub(crate) how: Writing,
}

/// `lower <= terms + rest <= upper` with one side, a convex function that way, and
/// the function at 0.
struct Curved {
    row: LogicRow,
    at_zero: f64,
}

/// The rows of a case by how they are written.
#[derive(Default)]
struct Rows {
    /// On copies of the variables.
    linear: Vec<LogicRow>,
    curved: Vec<Curved>,
    /// With a big-M.
    other: Vec<LogicRow>,
}

/// Write `either` and return the column of each case, and whether a perspective is among
/// the rows. That is only so where `perspective` allows it.
pub(crate) fn write(
    w: &mut Writer,
    base: &ModelRepr,
    bounds: &[(f64, f64)],
    either: &Either,
    perspective: bool,
    deadline: Option<Instant>,
) -> Result<(Vec<usize>, bool), String> {
    let Either { name, how, .. } = *either;
    let columns: Vec<usize> = (0..either.alternatives.len())
        .map(|k| w.binary(format!("{name}, alternative {k}"), 0.0))
        .collect();
    let copied = matches!(how, Writing::Hull | Writing::Split);
    let mut rows: Vec<Rows> = Vec::new();
    for all in either.alternatives {
        let mut out = Rows::default();
        for row in all {
            match (how, row.rest) {
                (Writing::Hull | Writing::Split, None) => out.linear.push(row.clone()),
                (Writing::Hull, Some(rest)) if perspective => {
                    halves(w, bounds, row, rest, &mut out);
                }
                (Writing::Split, Some(rest)) => match split(w, bounds, name, row, rest) {
                    Some(row) => out.linear.push(row),
                    None => out.other.push(row.clone()),
                },
                _ => out.other.push(row.clone()),
            }
        }
        rows.push(out);
    }
    // With the columns that were added.
    let mut bounds = bounds.to_vec();
    let added = &w.model.variables[bounds.len()..];
    bounds.extend(added.iter().map(|v| (v.lb[0], v.ub[0])));
    let ended = |&(j, _): &(usize, f64)| bounds[j].0.abs() < INF && bounds[j].1.abs() < INF;
    let whole = |r: &Rows| r.linear.iter().flat_map(|r| &r.terms).all(ended);
    let copied = copied && rows.iter().all(whole);
    if !copied {
        for (out, all) in rows.iter_mut().zip(either.alternatives) {
            *out = Rows {
                other: all.clone(),
                ..Rows::default()
            };
        }
    }
    // The copies add up over exactly one case, and so do the big-Ms per case.
    let one = copied || how == Writing::MultipleBigM;
    for group in either.groups {
        let mut all: Vec<_> = group.members.iter().map(|&k| (columns[k], 1.0)).collect();
        let always = if group.under.is_some() { 0.0 } else { 1.0 };
        all.extend(group.under.map(|k| (columns[k], -1.0)));
        w.row(&all, always, if one { always } else { f64::INFINITY }, name);
    }
    if copied {
        write_hull(w, &bounds, name, &rows, either.groups, &columns);
    }
    if how == Writing::MultipleBigM {
        write_multiple(w, base, &bounds, either, &columns, deadline)?;
    } else {
        for (rows, &switch) in rows.iter().zip(&columns) {
            for row in &rows.other {
                write_switched(w, &bounds, name, switch, true, row)?;
            }
        }
    }
    let curved = rows.iter().any(|r| !r.curved.is_empty());
    Ok((columns, curved))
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
    name: &str,
    row: &LogicRow,
    rest: ExprId,
) -> Option<LogicRow> {
    // Parts that have a variable in common belong together.
    let mut parts: Vec<(BTreeSet<usize>, Vec<ExprId>)> = Vec::new();
    for (factor, id) in blocks::terms(&w.model.arena, rest) {
        let mut own = blocks::columns(&w.model.arena, id)?;
        let mut ids = vec![crate::model::scaled(&mut w.model.arena, factor, id)];
        let (meet, apart) = (parts.into_iter()).partition(|p| !p.0.is_disjoint(&own));
        parts = apart;
        for (more, others) in meet {
            own.extend(more);
            ids.splice(0..0, others);
        }
        parts.push((own, ids));
    }
    let mut at: Vec<Interval> = bounds.iter().map(|b| Interval::new(b.0, b.1)).collect();
    at.resize(w.model.n_vars, Interval::new(0.0, 1.0));
    let mut with = Vec::new();
    for (_, ids) in parts {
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

/// The hull: for alternative `k` with switch `y_k` and each of the variables `x`, a copy
/// `v_k` with `l y_k <= v_k <= u y_k`, the rows on the copies with their sides times `y_k`,
/// and `x = sum v_k`. Under an alternative the copies add up to its own copy.
fn write_hull(
    w: &mut Writer,
    bounds: &[(f64, f64)],
    name: &str,
    rows: &[Rows],
    groups: &[Group],
    columns: &[usize],
) {
    // What each alternative copies: its own variables and those of the groups under it,
    // which come after it.
    let of = |w: &Writer, r: &LogicRow| {
        let more = r.rest.and_then(|f| blocks::columns(&w.model.arena, f));
        let terms: Vec<usize> = r.terms.iter().map(|t| t.0).collect();
        terms.into_iter().chain(more.unwrap_or_default())
    };
    let mut own: Vec<BTreeSet<usize>> = (rows.iter())
        .map(|r| {
            let curved = r.curved.iter().map(|c| &c.row);
            r.linear
                .iter()
                .chain(curved)
                .flat_map(|r| of(w, r))
                .collect()
        })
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
            let (l, u) = bounds[j];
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

/// `s f(v / s)` for `s = (1 - E) y + E` and the copies `v` of the variables of `f`.
fn perspective(w: &mut Writer, f: ExprId, y: usize, copy: &HashMap<usize, usize>) -> ExprId {
    let s = w.sum(&[(y, 1.0 - E)], E);
    let (mut below, mut stack) = (BTreeSet::from([f.0]), vec![f]);
    while let Some(id) = stack.pop() {
        let node = w.model.arena.get(id);
        if !matches!(node, ExprNode::Variable { .. }) {
            let more = operands(node).expect("scalar, as `columns` read it");
            stack.extend(more.into_iter().filter(|c| below.insert(c.0)));
        }
    }
    let quotient = |op, left, right| ExprNode::BinaryOp { op, left, right };
    // Operands are in the arena before what reads them.
    let mut at: Vec<ExprId> = (0..=f.0).map(ExprId).collect();
    for id in below {
        let node = match w.model.arena.get(ExprId(id)) {
            ExprNode::Variable { index, .. } => {
                let v = w.sum(&[(copy[index], 1.0)], 0.0);
                quotient(BinOp::Div, v, s)
            }
            node => moved(node.clone(), &at),
        };
        at[id] = w.model.arena.add(node);
    }
    w.model.arena.add(quotient(BinOp::Mul, s, at[f.0]))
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
            let mut w = Writer::new(base.clone());
            for r in rows {
                w.whole_row(&r.terms, r.rest, r.lower, r.upper, "a case");
            }
            let mut model = w.model;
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
        time_limit: Some(left.min(LP_TIME)),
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
                Some(ConstrData::Either(lists, groups)) => from.push((lists, groups)),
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
        Ok(self.push(ConstrData::Either(lists, out)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logic::Lowered;
    use crate::Expr;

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
}
