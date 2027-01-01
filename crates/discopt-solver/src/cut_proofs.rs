//! What a bound owes to the rows that a caller wrote ([`crate::cut_at_nodes`]), looked at after
//! the search (#2610).
//!
//! A bound that was proved with rows is one if no better solution breaks a row. So for each row
//! that the search was given: is there a solution, better than the bound, that breaks it? That is
//! a model of its own, the given one with two more rows, and mostly a small one: the bound and the
//! broken row leave little of the box. It takes the rows that were proved before as well, for a
//! solution that breaks some row breaks one of them first.
//!
//! Bounds alone are tried first, then whether there is any better solution, and then the rows one
//! by one. None is a proof that the answer does not rest on the row. A solution shows that the row is
//! wrong, and the answer with it. Neither comes where the time is over, and the report says so.

use crate::cuts::{Kept, Look, Shared};
use crate::separate::CUT_TOL;
use crate::verdict::{sum_of, write};
use crate::{Row, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::convex_solve::is_empty;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::clock;
use discopt_core::expr::{ConstraintRepr, ConstraintSense, ModelRepr, ObjectiveSense, VarType};

/// A solution breaks a row if it does so by more than this, relative to the row's numbers, and is
/// better than a bound if it is so by more. Ten times what a point may miss a row by.
const MARGIN: f64 = 10.0 * CUT_TOL;
/// The part of the time that is left for the look for any better solution, before the rows one by
/// one.
const WHOLE: f64 = 0.25;
/// Nodes of the first look at a row. Each later one has ten times as many.
const FIRST_NODES: usize = 100;
/// The part of the time that is left which one look may take, times the rows that are left.
const SHARE: f64 = 4.0;
/// Most rows that a look takes with it, the ones proved last.
const TAKEN_ALONG: usize = 200;

/// Look at the rows of `shared` that the search was given, for the claim of `answer`, for as long as
/// `look` allows. `other` solves another model for its solutions, as the caller counts them.
pub(crate) fn prove(
    shared: &Shared,
    answer: &Solution,
    opts: &SolveOptions,
    look: &Look,
    other: impl Fn(&ModelRepr, &SolveOptions) -> Option<Solution>,
) {
    let _watching = clock::watch(opts.interrupt.clone());
    let empty = answer.status == SolveStatus::Infeasible;
    if !empty && answer.bound.is_none_or(|b| !b.is_finite()) {
        return; // nothing is claimed
    }
    let mut base = shared.model();
    if let (false, Some(b)) = (empty, answer.bound) {
        let off = MARGIN * b.abs().max(1.0);
        let (sense, rhs) = match base.objective_sense {
            ObjectiveSense::Minimize => (ConstraintSense::Le, b - off),
            ObjectiveSense::Maximize => (ConstraintSense::Ge, b + off),
        };
        base.constraints.push(ConstraintRepr {
            body: base.objective,
            sense,
            rhs,
            name: None,
        });
    }
    let given = shared.model();
    let Ok(mut check) = PointCheck::new(&given).map(|c| c.switched(opts.switched)) else {
        return;
    };
    let solve = |m: &ModelRepr, nodes: usize, part: f64| {
        let (time, most) = look.share(part);
        let own = SolveOptions {
            time_limit: Some(time),
            max_nodes: nodes.min(most).min(opts.max_nodes),
            threads: opts.threads,
            one_thread: opts.one_thread,
            deterministic: opts.deterministic,
            rel_gap: 0.5,
            interrupt: opts.interrupt.clone(),
            local_options: opts.local_options.clone(),
            trial: true,
            switched: opts.switched,
            extra: opts.extra,
            ..SolveOptions::default()
        };
        let found = other(m, &own);
        look.spent.count(found.as_ref().map_or(0, |f| f.nodes));
        found
    };
    let mut proved: Vec<Row> = Vec::new();
    // Bounds alone prove a cover of a knapsack row: with 100 variables this took 0.6 ms for each,
    // and a search 7 ms.
    let mut open = Vec::new();
    for (k, row) in shared.to_prove() {
        if look.is_over() {
            return;
        }
        look.spent.count(1);
        if is_empty(&broken(&base, &row, &[]), Some(look.deadline())) {
            shared.is_proved(k);
            proved.push(Sides::of(&row, &given).kept());
        } else {
            open.push((k, row));
        }
    }
    // No better solution at all breaks no row, not even one that is not kept any more. For no
    // solution at all, that was tried.
    if !empty && (!open.is_empty() || shared.has_forgotten()) && !look.is_over() {
        let share = if open.is_empty() { 1.0 } else { WHOLE };
        let found = solve(&base, usize::MAX, share);
        if found
            .as_ref()
            .is_some_and(|f| f.status == SolveStatus::Infeasible)
        {
            shared.all_proved();
            return;
        }
        let point = found.and_then(|f| check.check(&f.x?).ok());
        if point.is_some_and(|p| (open.iter()).any(|(k, _)| shared.is_wrong(*k, &p))) {
            return;
        }
    }
    let mut nodes = FIRST_NODES;
    while !open.is_empty() {
        let mut later = Vec::new();
        let n = open.len();
        for (i, (k, row)) in open.into_iter().enumerate() {
            if look.is_over() {
                return;
            }
            let share = (SHARE / (n - i) as f64).min(1.0);
            let along = &proved[proved.len().saturating_sub(TAKEN_ALONG)..];
            let Some(found) = solve(&broken(&base, &row, along), nodes, share) else {
                continue;
            };
            if found.status == SolveStatus::Infeasible {
                shared.is_proved(k);
                proved.push(Sides::of(&row, &given).kept());
                continue;
            }
            let point = found.x.and_then(|x| check.check(&x).ok());
            if point.is_some_and(|p| shared.is_wrong(k, &p)) {
                return;
            }
            // Where the best is known, more nodes find nothing else.
            if found.status != SolveStatus::Optimal {
                later.push((k, row));
            }
        }
        open = later;
        nodes = nodes.saturating_mul(10);
    }
}

/// The two sides of a row: what is above the second one breaks it, and nothing that counts is
/// between the two.
struct Sides {
    terms: Vec<(usize, f64)>,
    most: f64,
    broken: f64,
}

impl Sides {
    fn of(row: &Kept, m: &ModelRepr) -> Sides {
        let whole = |&(j, a): &(usize, f64)| {
            m.variables[j].var_type != VarType::Continuous && a.fract() == 0.0
        };
        if row.terms.iter().all(whole) {
            let most = (row.rhs + CUT_TOL * row.rhs.abs().max(1.0)).floor();
            return Sides {
                terms: row.terms.clone(),
                most,
                broken: most + 1.0,
            };
        }
        let largest = row.terms.iter().fold(0.0f64, |m, t| m.max(t.1.abs()));
        let rhs = row.rhs / largest;
        let least = rhs + MARGIN * rhs.abs().max(1.0);
        Sides {
            terms: row.terms.iter().map(|&(j, a)| (j, a / largest)).collect(),
            most: least,
            broken: least,
        }
    }

    /// What every solution keeps if none breaks it.
    fn kept(self) -> Row {
        Row {
            terms: self.terms,
            lower: f64::NEG_INFINITY,
            upper: self.most,
        }
    }
}

/// The points of `base` that keep the rows `along` and break `row`, the most broken one best.
fn broken(base: &ModelRepr, row: &Kept, along: &[Row]) -> ModelRepr {
    let mut m = base.clone();
    along.iter().for_each(|r| write(&mut m, r));
    let Sides { terms, broken, .. } = Sides::of(row, base);
    m.objective = sum_of(&mut m, &terms, -broken);
    m.objective_sense = ObjectiveSense::Maximize;
    let (lower, upper) = (broken, f64::INFINITY);
    write(
        &mut m,
        &Row {
            terms,
            lower,
            upper,
        },
    );
    m
}
