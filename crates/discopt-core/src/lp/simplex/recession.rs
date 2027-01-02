//! Whether the objective of a linear program has an end, decided in exact arithmetic (#3020).
//!
//! `min -0.3 x - 0.1 y` over `3 x + y = 1` with free `x` and `y` has an optimum or none depending
//! on the last digit of the costs, and no solve in floating point can tell. A search that takes
//! `1e-17` for a cost keeps finding points that are better by nothing, and one that takes it for
//! rounding may claim an optimum that is none.
//!
//! The question is about directions: `min c d` over `A d = 0`, with `d_j >= 0` where only the
//! upper side of `x_j` is open, `d_j <= 0` where only the lower one is, and `d_j = 0` where none
//! is. Every vertex of this cone is 0, so a simplex step has length zero or no end, and there are
//! only signs to look at. Bland's rule ends with one of two proofs: costs `c - A'y` of the sign
//! that every open side asks for, by which the program is bounded wherever its rows are met, or a
//! direction of negative cost that no row and no bound stops.

use super::one_lp::{lp_options, solve_cold};
use super::{LpSolve, LpStatus, SparseCols};
use crate::bnb::milp_driver::lp_safe_bound;
use crate::clock::{self, Instant};
use crate::lp::basis::{Basis, AT_LOWER, BASIC};
use crate::work;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

/// The most work of one decision: the products of all operands' lengths in words, and the rows
/// looked at. It is a few seconds.
pub(crate) const WORK: u64 = 5_000_000;
/// The same for a second look at a program whose ties leave no direction: some hundredths of a
/// second.
pub(crate) const SECOND_LOOK: u64 = WORK / 100;
/// The largest multiplier of a row that proves a bound, for costs of 1. A point misses its rows by
/// a tolerance, and what it gains by that is as many times larger.
const MULTIPLIER: f64 = 1e6;
/// The LP layer's infinity.
const INF: f64 = 1e20;
/// A reduced cost that is a smaller share of its terms may be 0 but for rounding.
const TIE: f64 = 1e-9;
/// By how much an objective with costs of 1 goes down along a direction with components of at most
/// 1, for that to be more than the tolerance of the solve.
const FALL: f64 = 1e-7;
/// How often [`Program::confine`] goes over the rows. What it leaves only takes more time.
const CONFINE_PASSES: usize = 20;

/// `min c x, A x = b, l <= x <= u`.
#[derive(Clone, Copy)]
pub struct Program<'a> {
    /// `A`, by columns.
    pub a: &'a SparseCols,
    /// Its rows.
    pub m: usize,
    /// Its columns.
    pub n: usize,
    /// The costs.
    pub c: &'a [f64],
    /// The lower bounds, -1e20 or less for none.
    pub l: &'a [f64],
    /// The upper bounds, 1e20 or more for none.
    pub u: &'a [f64],
    /// The right-hand sides.
    pub b: &'a [f64],
}

/// What [`Program::end`] finds.
#[derive(Clone, Debug, PartialEq)]
pub enum End {
    /// The objective has a lower bound on the feasible points, if there are any.
    Bounded,
    /// It goes down for ever along this direction, from any feasible point: the components that
    /// are not 0.
    Ray(Vec<(usize, BigRational)>),
    /// Not decided within the work or the time.
    Open,
}

/// Why [`Program::exact_bound`] has none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoBound {
    /// It is not decided within the work or the time.
    TooMuchWork,
    /// The objective has no end, or the multipliers that show one are too large.
    NotProven,
}

type Row = BTreeMap<usize, BigRational>;
/// Whether a column may go up, and down.
type Ways = (bool, bool);
/// It stays where it is.
const SHUT: Ways = (false, false);

/// The rows solved for a basic column each: `x_basic + row x = 0`. A column with two bounds
/// stays where it is, and the right-hand side is one of these.
struct Cone {
    rows: Vec<Row>,
    /// `None` for a row that no column was found for yet: nothing in it may move.
    basic: Vec<Option<usize>>,
    cost: Row,
    ways: Vec<Ways>,
    work: u64,
    most: u64,
    deadline: Option<Instant>,
}

/// `row - by * other`, without the zeros.
fn take_off(row: &mut Row, by: &BigRational, other: &Row, work: &mut u64) {
    for (k, v) in other {
        let term = by * v;
        let words = (term.numer().bits() + term.denom().bits()) / 64 + 1;
        *work += words * words;
        let entry = row.entry(*k).or_insert_with(BigRational::zero);
        *entry -= term;
        if entry.is_zero() {
            row.remove(k);
        }
    }
}

impl Cone {
    /// Put column `j` in the basis for row `i`, which has it.
    fn pivot(&mut self, i: usize, j: usize) {
        self.work += self.rows.len() as u64;
        let mut row = std::mem::take(&mut self.rows[i]);
        let a = row.remove(&j).expect("the pivot is in its row");
        row.values_mut().for_each(|v| *v /= &a);
        if let Some(old) = self.basic[i].replace(j) {
            row.insert(old, a.recip());
        }
        for other in self.rows.iter_mut().chain([&mut self.cost]) {
            if let Some(by) = other.remove(&j) {
                take_off(other, &by, &row, &mut self.work);
                // Nothing looks at the rows after this.
                if self.work > self.most || clock::over(self.deadline) {
                    return;
                }
            }
        }
        self.rows[i] = row;
    }

    fn is_over(&self) -> bool {
        self.work > self.most || clock::over(self.deadline)
    }

    /// Every row gets a column below `n`, those of `first` before others. A row that is left has
    /// none.
    fn start(&mut self, first: &[usize], n: usize) -> bool {
        for &j in first {
            let free = (0..self.rows.len())
                .filter(|&i| self.basic[i].is_none() && self.rows[i].contains_key(&j));
            if let Some(i) = free.min_by_key(|&i| self.rows[i].len()) {
                self.pivot(i, j);
            }
            if self.is_over() {
                return false;
            }
        }
        for i in 0..self.rows.len() {
            if self.basic[i].is_none() {
                if let Some(&j) = self.rows[i].keys().next().filter(|&&j| j < n) {
                    self.pivot(i, j);
                }
            }
            if self.is_over() {
                return false;
            }
        }
        true
    }

    fn decide(&mut self) -> End {
        while !self.is_over() {
            // The first column whose cost asks it to go where it may.
            let wanted = self.cost.iter().find_map(|(&j, c)| {
                let (up, down) = self.ways[j];
                match c.is_negative() {
                    true => up.then_some((j, true)),
                    false => down.then_some((j, false)),
                }
            });
            let Some((j, up)) = wanted else {
                return End::Bounded;
            };
            let mut stops: Option<(usize, usize)> = None;
            for (i, row) in self.rows.iter().enumerate() {
                let (Some(a), Some(k)) = (row.get(&j), self.basic[i]) else {
                    continue;
                };
                // It goes against its coefficient.
                let may = match a.is_negative() == up {
                    true => self.ways[k].0,
                    false => self.ways[k].1,
                };
                if !may && stops.is_none_or(|(least, _)| k < least) {
                    stops = Some((k, i));
                }
            }
            if let Some((_, i)) = stops {
                self.pivot(i, j);
                continue;
            }
            let one = match up {
                true => BigRational::one(),
                false => -BigRational::one(),
            };
            let mut ray: Vec<_> = (self.rows.iter().zip(&self.basic))
                .filter_map(|(row, k)| Some(((*k)?, -(row.get(&j)? * &one))))
                .collect();
            ray.push((j, one));
            ray.sort_by_key(|t| t.0);
            return End::Ray(ray);
        }
        End::Open
    }
}

impl Program<'_> {
    /// The columns that are open on a side, or `all` with the right-hand side as column `n` and
    /// after it one for each row, which ends with the multiplier of the row as its cost.
    /// `None` where a pivot for each row is more than `most` work.
    fn cone(&self, all: bool, most: u64, deadline: Option<Instant>) -> Option<Cone> {
        if self.least_work() > most {
            return None;
        }
        let mut cone = Cone {
            rows: vec![Row::new(); self.m],
            basic: vec![None; self.m],
            cost: Row::new(),
            ways: (0..self.n)
                .map(|j| (self.u[j] >= INF, self.l[j] <= -INF))
                .collect(),
            work: self.a.raw().2.len() as u64,
            most,
            deadline,
        };
        cone.ways.resize(self.n + 1 + self.m, (false, false));
        for j in (0..self.n).filter(|&j| all || cone.ways[j] != (false, false)) {
            let (rows, values) = self.a.col(j);
            for (&i, &v) in rows.iter().zip(values).filter(|(_, v)| **v != 0.0) {
                // A column may name a row twice.
                let entry = cone.rows[i].entry(j).or_insert_with(BigRational::zero);
                *entry += BigRational::from_float(v)?;
            }
            cone.cost.insert(j, BigRational::from_float(self.c[j])?);
        }
        for (i, row) in cone.rows.iter_mut().enumerate().filter(|_| all) {
            row.insert(self.n, -BigRational::from_float(self.b[i])?);
            row.insert(self.n + 1 + i, -BigRational::one());
        }
        for row in cone.rows.iter_mut().chain([&mut cone.cost]) {
            row.retain(|_, v| !v.is_zero());
        }
        Some(cone)
    }

    fn decided(
        &self,
        all: bool,
        basis: &Basis,
        most: u64,
        deadline: Option<Instant>,
    ) -> Option<(End, Cone)> {
        let mut cone = self.cone(all, most, deadline)?;
        let known = basis.col_status.len() == self.n;
        let first: Vec<usize> = (0..self.n)
            .filter(|&j| known && basis.col_status[j] == BASIC)
            .collect();
        let end = cone.start(&first, self.n).then(|| cone.decide())?;
        (end != End::Open).then_some((end, cone))
    }

    /// Whether the objective has an end. That does not depend on `b`, as long as there is a
    /// feasible point. `basis` is where to begin: the last one of a solve in floating point
    /// leaves the fewest steps.
    pub fn end(&self, basis: &Basis, deadline: Option<Instant>) -> End {
        self.end_within(WORK, basis, deadline)
    }

    fn end_within(&self, most: u64, basis: &Basis, deadline: Option<Instant>) -> End {
        self.decided(false, basis, most, deadline)
            .map_or(End::Open, |(end, _)| end)
    }

    /// A lower bound of the objective, proven by exact multipliers for the rows. Where rows and
    /// costs tie on an open column, none in floating point may prove any. It is the optimum if
    /// `basis` is optimal.
    pub fn exact_bound(&self, basis: &Basis, deadline: Option<Instant>) -> Result<f64, NoBound> {
        self.exact_bound_within(WORK, basis, deadline)
    }

    /// [`Self::exact_bound`] for at most so much work.
    pub(crate) fn exact_bound_within(
        &self,
        most: u64,
        basis: &Basis,
        deadline: Option<Instant>,
    ) -> Result<f64, NoBound> {
        let decided = self.decided(true, basis, most, deadline);
        let (End::Bounded, cone) = decided.ok_or(NoBound::TooMuchWork)? else {
            return Err(NoBound::NotProven);
        };
        self.bound_of(&cone).ok_or(NoBound::NotProven)
    }

    /// What the costs of `cone`, which has all columns, prove.
    fn bound_of(&self, cone: &Cone) -> Option<f64> {
        let largest = self.c.iter().fold(0.0f64, |a, c| a.max(c.abs()));
        let most = BigRational::from_float(MULTIPLIER * largest)?;
        if cone.cost.range(self.n + 1..).any(|(_, y)| y.abs() > most) {
            return None;
        }
        // What the rows leave of the objective is a sum over the columns, each at its best end.
        let mut bound = BigRational::zero();
        for (&j, d) in cone.cost.range(..=self.n) {
            let end = match (j == self.n, d.is_positive()) {
                (true, _) => 1.0,
                (false, true) => self.l[j],
                (false, false) => self.u[j],
            };
            bound += d * BigRational::from_float(end)?;
        }
        let mut below = bound.to_f64().filter(|v| v.is_finite())?;
        while BigRational::from_float(below)? > bound {
            below = below.next_down();
        }
        Some(below)
    }

    fn solved(&self, deadline: Option<Instant>) -> LpSolve {
        let options = lp_options(1e-9, 100_000, deadline, false);
        let Program {
            a,
            m,
            n,
            c,
            l,
            u,
            b,
        } = *self;
        solve_cold(a.clone(), m, n, c, l, u, b, &options)
    }

    /// [`Self::end`] from the basis at which a solve in floating point ends.
    pub fn solved_end(&self, deadline: Option<Instant>) -> End {
        self.end(&self.solved(deadline).basis, deadline)
    }

    /// [`Self::end`] from what ties alone, which takes far less work; `None` where nothing does,
    /// and floating point can tell that the objective has an end.
    ///
    /// Columns that the signs of a row keep where they are, and then those that cost something by
    /// more than rounding, are left out. Where more is left than a basis, which has no direction
    /// of its own, that is decided in exact arithmetic. A ray is one of the whole program. That
    /// there is none is exact for a small program. For a larger one it is so but for the columns
    /// left out for their cost: a ray may need 1e-17 of one. `known` are the last basis and the
    /// multipliers of a solve of this program.
    pub fn end_of_ties(
        &self,
        known: Option<(&Basis, &[f64])>,
        deadline: Option<Instant>,
    ) -> Option<End> {
        let mut ways: Vec<Ways> = (0..self.n)
            .map(|j| (self.u[j] >= INF, self.l[j] <= -INF))
            .collect();
        self.confine(&mut ways);
        if self.never_pays(&ways) {
            return None;
        }
        let solved;
        // Not every solve has them.
        let all = |(b, y): &(&Basis, &[f64])| y.len() == self.m && b.col_status.len() == self.n;
        let (basis, dual) = match known.filter(all) {
            Some((basis, dual)) => (basis.clone(), dual),
            None => {
                // Also where it is too large to be decided: most often nothing ties.
                let part = self.part(&ways);
                let r = part.solved_in_the_unit_box(deadline);
                if r.status != LpStatus::Optimal {
                    return Some(End::Open);
                }
                solved = part.of_the_whole(&r, self);
                (solved.0, &solved.1[..])
            }
        };
        for (j, (up, down)) in ways.iter_mut().enumerate() {
            let (rows, values) = self.a.col(j);
            let (mut cost, mut size) = (self.c[j], self.c[j].abs());
            for (&i, &a) in rows.iter().zip(values) {
                cost -= a * dual[i];
                size += (a * dual[i]).abs();
            }
            *up &= cost <= TIE * size;
            *down &= cost >= -TIE * size;
        }
        self.confine(&mut ways);
        let mut left = ways.iter().zip(&basis.col_status);
        if left.all(|(way, status)| *way == SHUT || *status == BASIC) || self.never_pays(&ways) {
            return None;
        }
        let part = self.part(&ways);
        let status = part.columns.iter().map(|&j| basis.col_status[j]);
        let its = Basis {
            col_status: status.collect(),
            basic_vars: Vec::new(),
            dse: None,
        };
        Some(match part.program().end(&its, deadline) {
            End::Ray(ray) => End::Ray(ray.into_iter().map(|(k, v)| (part.columns[k], v)).collect()),
            End::Bounded => match self.end_within(SECOND_LOOK, &basis, deadline) {
                End::Open => End::Bounded,
                end => end,
            },
            End::Open => End::Open,
        })
    }

    /// Whether the objective goes down along a direction that no row and no side stops, by a solve
    /// in floating point: a hint, and no proof. `None` where `deadline` or the `most` work of the
    /// factorizations ends it.
    ///
    /// It takes the columns with an open side alone, and where the signs of the rows shut all
    /// that pay it takes no solve. In `min t` over `t >= f(x)` with a bounded `x` only `t` is
    /// open, however many rows the relaxation of `f` has.
    pub(crate) fn seems_to_fall(
        &self,
        most: Option<u64>,
        deadline: Option<Instant>,
    ) -> Option<bool> {
        let mut ways: Vec<Ways> = (0..self.n)
            .map(|j| (self.u[j] >= INF, self.l[j] <= -INF))
            .collect();
        self.confine(&mut ways);
        if self.never_pays(&ways) {
            return Some(false);
        }
        let _work = most.map(|units| {
            work::Scope::new_solve(Some(work::Limit {
                units,
                weight: [0, 1, 0],
            }))
        });
        let part = self.part(&ways);
        let r = part.solved_in_the_unit_box(deadline);
        let size = part.c.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        (r.status == LpStatus::Optimal).then(|| r.obj < -FALL * size)
    }

    /// Close the ways that no direction takes: what goes up in a row needs something else that can
    /// go down in it.
    fn confine(&self, ways: &mut [Ways]) {
        // What the way of a column does to a row, by the sign of its coefficient.
        let in_row = |(up, down): Ways, a: f64| if a > 0.0 { (up, down) } else { (down, up) };
        let entries = |j: usize| {
            let (rows, values) = self.a.col(j);
            let all = rows.iter().copied().zip(values.iter().copied());
            all.filter(|(_, a)| *a != 0.0)
        };
        for _ in 0..CONFINE_PASSES {
            // How many can go up in each row, and down.
            let mut can = vec![(0usize, 0usize); self.m];
            for (j, &way) in ways.iter().enumerate().filter(|(_, w)| **w != SHUT) {
                for (i, a) in entries(j) {
                    let (up, down) = in_row(way, a);
                    can[i].0 += usize::from(up);
                    can[i].1 += usize::from(down);
                }
            }
            let mut closed = false;
            for (j, way) in ways.iter_mut().enumerate().filter(|(_, w)| **w != SHUT) {
                let before = *way;
                for (i, a) in entries(j) {
                    let (up, down) = in_row(before, a);
                    let others = (can[i].0 > usize::from(up), can[i].1 > usize::from(down));
                    let (up, down) = in_row((up && others.1, down && others.0), a);
                    *way = (way.0 && up, way.1 && down);
                }
                closed |= *way != before;
            }
            if !closed {
                return;
            }
        }
    }

    /// Whether every way that is open costs something or nothing.
    fn never_pays(&self, ways: &[Ways]) -> bool {
        let pays = |(&(up, down), &c): (&Ways, &f64)| up && c < 0.0 || down && c > 0.0;
        !ways.iter().zip(self.c).any(pays)
    }

    /// What a pivot for each row takes.
    fn least_work(&self) -> u64 {
        self.a.raw().2.len() as u64 + (self.m as u64).pow(2)
    }

    /// The columns with an open way, and the rows they are in.
    fn part(&self, ways: &[Ways]) -> Part {
        let open = |j: &usize| ways[*j] != SHUT;
        let columns: Vec<usize> = (0..self.n).filter(open).collect();
        let mut at = vec![usize::MAX; self.m];
        let mut rows = Vec::new();
        let (mut col_ptr, mut row_idx, mut vals) = (vec![0], Vec::new(), Vec::new());
        for &j in &columns {
            let (of, values) = self.a.col(j);
            for (&i, &a) in of.iter().zip(values).filter(|(_, a)| **a != 0.0) {
                if at[i] == usize::MAX {
                    at[i] = rows.len();
                    rows.push(i);
                }
                row_idx.push(at[i]);
                vals.push(a);
            }
            col_ptr.push(row_idx.len());
        }
        let side = |open: bool, end: f64| if open { end } else { 0.0 };
        Part {
            a: SparseCols::from_csc(col_ptr, row_idx, vals),
            c: columns.iter().map(|&j| self.c[j]).collect(),
            l: columns.iter().map(|&j| side(ways[j].1, -INF)).collect(),
            u: columns.iter().map(|&j| side(ways[j].0, INF)).collect(),
            b: vec![0.0; rows.len()],
            columns,
            rows,
        }
    }

    /// Whether the objective is proven to have an end.
    pub fn is_bounded(&self, deadline: Option<Instant>) -> bool {
        let r = self.solved(deadline);
        let Program {
            a,
            m,
            n,
            c,
            l,
            u,
            b,
        } = *self;
        let solved = r.status == LpStatus::Optimal && r.dual.len() == m;
        let bound = || lp_safe_bound(&r, a, m, n, c, l, u, b);
        solved && bound().is_some_and(f64::is_finite)
            || self.end(&r.basis, deadline) == End::Bounded
    }
}

/// Some columns of a program and the rows they are in, with the directions for its points.
struct Part {
    a: SparseCols,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    b: Vec<f64>,
    columns: Vec<usize>,
    rows: Vec<usize>,
}

impl Part {
    fn program(&self) -> Program<'_> {
        Program {
            a: &self.a,
            m: self.rows.len(),
            n: self.columns.len(),
            c: &self.c,
            l: &self.l,
            u: &self.u,
            b: &self.b,
        }
    }

    /// Each direction up to a component of 1.
    fn solved_in_the_unit_box(&self, deadline: Option<Instant>) -> LpSolve {
        let (l, u): (Vec<f64>, Vec<f64>) = (self.l.iter().zip(&self.u))
            .map(|(l, u)| (l.max(-1.0), u.min(1.0)))
            .unzip();
        let boxed = Program {
            l: &l,
            u: &u,
            ..self.program()
        };
        boxed.solved(deadline)
    }

    /// The basis and the multipliers of `r` by the columns and rows of the `whole`.
    fn of_the_whole(&self, r: &LpSolve, whole: &Program) -> (Basis, Vec<f64>) {
        let (mut col_status, mut dual) = (vec![AT_LOWER; whole.n], vec![0.0; whole.m]);
        for (&j, &s) in self.columns.iter().zip(&r.basis.col_status) {
            col_status[j] = s;
        }
        for (&i, &y) in self.rows.iter().zip(&r.dual) {
            dual[i] = y;
        }
        let basis = Basis {
            col_status,
            basic_vars: Vec::new(),
            dse: None,
        };
        (basis, dual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EDGE: f64 = 1e20;

    fn q(v: f64) -> BigRational {
        BigRational::from_float(v).unwrap()
    }

    fn slack_basis(n: usize) -> Basis {
        Basis {
            col_status: vec![0; n],
            basic_vars: Vec::new(),
            dse: None,
        }
    }

    /// `min c x` over `0.1 x + 0.7 y <= 1.5` with free `y`: the costs are the row times -0.7, but
    /// for the last digit of that of `x`. By it the program is bounded or not.
    #[test]
    fn the_last_digit_of_a_cost_decides() {
        let a = SparseCols::from_dense(&[0.1, 0.7, 1.0], 1, 3);
        let (l, u) = ([-8.0, -EDGE, 0.0], [EDGE; 3]);
        // The cost of `x` at which the two tie: 0.1 of the multiplier that `y` asks for.
        let c_y = -0.48999999999999994;
        let tie = q(c_y) / q(0.7) * q(0.1);
        let near = tie.to_f64().unwrap();
        let (mut ended, mut endless) = (0, 0);
        for c_x in [near.next_down().next_down(), near.next_up().next_up()] {
            let c = [c_x, c_y, 0.0];
            let program = Program {
                a: &a,
                m: 1,
                n: 3,
                c: &c,
                l: &l,
                u: &u,
                b: &[1.5],
            };
            let end = program.solved_end(None);
            let bound = program.exact_bound(&slack_basis(3), None).ok();
            if q(c_x) >= tie {
                ended += 1;
                assert_eq!(end, End::Bounded);
                assert!(program.is_bounded(None));
                // All of the row at the multiplier of `y`, and `x` at its bound.
                let y = q(c_y) / q(0.7);
                let exact = &y * q(1.5) + (q(c_x) - &tie) * q(-8.0);
                let bound = bound.unwrap();
                assert!(q(bound) <= exact && q(bound.next_up().next_up()) > exact);
            } else {
                endless += 1;
                assert!(matches!(end, End::Ray(_)), "{end:?}");
                assert!(!program.is_bounded(None));
                assert_eq!(bound, None);
            }
        }
        assert_eq!((ended, endless), (1, 1));
    }

    /// An exact proof takes seconds for some hundred rows, and most programs of that size need
    /// none. Where it is too much work, [`Program::exact_bound`] says so, and
    /// [`Program::end_of_ties`] only if there is a tie.
    #[test]
    fn exact_work_is_for_what_ties() {
        for (m, bound) in [(200, None), (2300, Some(Err(NoBound::TooMuchWork)))] {
            // `x_i + 0.7 x_(i-1) - s_i = 1`, all of them positive.
            let (mut col_ptr, mut row_idx, mut vals) = (vec![0], Vec::new(), Vec::new());
            for j in 0..m {
                row_idx.extend([j, (j + 1) % m]);
                vals.extend([1.0, 0.7]);
                col_ptr.push(row_idx.len());
            }
            for i in 0..m {
                row_idx.push(i);
                vals.push(-1.0);
                col_ptr.push(row_idx.len());
            }
            // `x_0` pays for itself, and its slack costs more than that.
            let mut c = [vec![1.0; m], vec![0.0; m]].concat();
            (c[0], c[m]) = (-0.5, 1.0);
            let program = Program {
                a: &SparseCols::from_csc(col_ptr, row_idx, vals),
                m,
                n: 2 * m,
                c: &c,
                l: &vec![0.0; 2 * m],
                u: &vec![EDGE; 2 * m],
                b: &vec![1.0; m],
            };
            assert_eq!(program.end_of_ties(None, None), None);
            if let Some(bound) = bound {
                assert_eq!(program.exact_bound(&slack_basis(2 * m), None), bound);
            }
        }
    }

    /// As many small ties as there are rows: `c z - 0.1 x` over `x - 3 z + s = 0`, which has an
    /// end for `0.1 + 0.2` and none for `0.3`.
    #[test]
    fn too_many_ties_are_left_open() {
        for (m, c_z, falls) in [(40, 0.1 + 0.2, false), (40, 0.3, true), (2300, 0.3, true)] {
            let n = 3 * m;
            let rows = (0..m).flat_map(|i| [i; 3]).collect();
            let entries = [1.0, -3.0, 1.0].repeat(m);
            let program = Program {
                a: &SparseCols::from_csc((0..=n).collect(), rows, entries),
                m,
                n,
                c: &[-0.1, c_z, 0.0].repeat(m),
                l: &vec![0.0; n],
                u: &vec![EDGE; n],
                b: &vec![0.0; m],
            };
            match program.end_of_ties(None, None) {
                Some(End::Ray(_)) => assert!(falls && m == 40),
                end if m == 40 => assert!(!falls && end == Some(End::Bounded), "{end:?}"),
                end => assert_eq!(end, Some(End::Open)),
            }
        }
    }

    /// Either proof is checked against the program it is given for, on ties and beside them.
    #[test]
    fn either_proof_holds() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut up_to = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let (mut bounded, mut proven, mut rays, mut nothing, mut seen) = (0, 0, 0, 0, 0);
        for _ in 0..3000 {
            let (m, n) = (1 + up_to(3), 2 + up_to(5));
            let numbers = [0.0, 0.0, 1.0, -1.0, 0.7, -0.3, 0.1, 3.0];
            let a: Vec<f64> = (0..m * n).map(|_| numbers[up_to(8)]).collect();
            let at: Vec<f64> = (0..n).map(|_| up_to(9) as f64 / 2.0 - 2.0).collect();
            let (mut l, mut u) = (vec![-EDGE; n], vec![EDGE; n]);
            for j in 0..n {
                match up_to(4) {
                    0 => l[j] = at[j],
                    1 => u[j] = at[j],
                    2 => (l[j], u[j]) = (at[j] - 1.0, at[j]),
                    _ => (),
                }
            }
            let mut c = vec![0.0; n];
            for i in 0..m {
                let y = [1.0, 0.3, -0.7, 0.0][up_to(4)];
                (0..n).for_each(|j| c[j] += y * a[i * n + j]);
            }
            if up_to(3) == 0 {
                c[up_to(n)] += [1.0, -0.1][up_to(2)];
            }
            // The right-hand side is met at `at` up to rounding only, and nothing here needs it.
            let row = |x: &[f64], i: usize| (0..n).map(|j| a[i * n + j] * x[j]).sum::<f64>();
            let b: Vec<f64> = (0..m).map(|i| row(&at, i)).collect();
            let columns = SparseCols::from_dense(&a, m, n);
            let program = Program {
                a: &columns,
                m,
                n,
                c: &c,
                l: &l,
                u: &u,
                b: &b,
            };
            let least = |bound: f64| {
                let value: f64 = c.iter().zip(&at).map(|(c, x)| c * x).sum();
                assert!(
                    bound <= value + 1e-9 * (1.0 + value.abs()),
                    "{bound} {value}"
                );
            };
            let solved = program.solved(None);
            let known = (solved.status == LpStatus::Optimal)
                .then(|| program.end_of_ties(Some((&solved.basis, &solved.dual)), None));
            let of_ties = [Some(program.end_of_ties(None, None)), known];
            let of_ties = of_ties.into_iter().flatten();
            match program.end(&slack_basis(n), None) {
                End::Bounded => {
                    bounded += 1;
                    assert_eq!(program.seems_to_fall(None, None), Some(false));
                    for ties in of_ties {
                        assert!(matches!(ties, None | Some(End::Bounded)), "{ties:?}");
                        nothing += usize::from(ties.is_none());
                    }
                    // None where the rows agree up to rounding only.
                    let bounds = [slack_basis(n), program.solved(None).basis]
                        .map(|basis| program.exact_bound(&basis, None).ok());
                    bounds.into_iter().flatten().for_each(least);
                    proven += usize::from(bounds[1].is_some());
                    assert_eq!(program.solved_end(None), End::Bounded);
                }
                End::Ray(ray) => {
                    rays += 1;
                    let keeps_everything = |ray: Vec<(usize, BigRational)>| {
                        let mut d = vec![BigRational::zero(); n];
                        for (j, v) in ray {
                            assert!(!v.is_positive() || u[j] >= EDGE);
                            assert!(!v.is_negative() || l[j] <= -EDGE);
                            d[j] = v;
                        }
                        for i in 0..m {
                            let sum: BigRational = (0..n).map(|j| q(a[i * n + j]) * &d[j]).sum();
                            assert!(sum.is_zero());
                        }
                        let cost: BigRational = (0..n).map(|j| q(c[j]) * &d[j]).sum();
                        assert!(cost.is_negative());
                        let longest = d.iter().map(BigRational::abs).max().unwrap();
                        (cost / longest).to_f64().unwrap()
                    };
                    // By more than rounding, and then a solve in floating point sees it.
                    if keeps_everything(ray) < -1e-3 {
                        seen += 1;
                        assert_eq!(program.seems_to_fall(None, None), Some(true));
                    }
                    for ties in of_ties {
                        let Some(End::Ray(ray)) = ties else {
                            panic!("{ties:?}")
                        };
                        keeps_everything(ray);
                    }
                    let none = Err(NoBound::NotProven);
                    assert_eq!(program.exact_bound(&slack_basis(n), None), none);
                    assert!(matches!(program.solved_end(None), End::Ray(_)));
                }
                End::Open => panic!("a small program is decided"),
            }
        }
        assert!(rays > 500 && proven > 500 && nothing > 500);
        assert!(seen > 150, "{seen}");
        assert!(100 * proven > 95 * bounded, "{proven} of {bounded}");
    }

    /// `t >= x_i + y_i` for many `i` with bounded `x` and `y`: only `t` is open, and the signs of
    /// its rows say that it has an end. That takes no solve, and so no time.
    #[test]
    fn rows_that_hold_the_objective_take_no_solve() {
        for (c, falls) in [(1.0, Some(false)), (-1.0, None)] {
            let m = 500;
            // `t`, then `x` and `y`, then the slacks: `t - x_i - y_i - s_i = 0`.
            let mut row_idx: Vec<usize> = (0..m).collect();
            let (mut col_ptr, mut vals) = (vec![0, m], vec![1.0; m]);
            for j in 0..3 * m {
                row_idx.push(j % m);
                vals.push(-1.0);
                col_ptr.push(row_idx.len());
            }
            let n = 1 + 3 * m;
            let (mut l, mut u) = (vec![0.0; n], vec![1.0; n]);
            (l[0], u[0]) = (-EDGE, EDGE);
            u[1 + 2 * m..].fill(EDGE);
            let mut costs = vec![0.0; n];
            costs[0] = c;
            let program = Program {
                a: &SparseCols::from_csc(col_ptr, row_idx, vals),
                m,
                n,
                c: &costs,
                l: &l,
                u: &u,
                b: &vec![0.0; m],
            };
            let over = Some(Instant::now());
            assert_eq!(program.seems_to_fall(None, over), falls);
            assert_eq!(program.seems_to_fall(None, None), Some(c < 0.0));
        }
    }
}
