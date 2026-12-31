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
use crate::lp::basis::{Basis, BASIC};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

/// The most work of one decision: the products of all operands' lengths in words, and the rows
/// looked at. It is about a second.
const WORK: u64 = 5_000_000;
/// The largest multiplier of a row that proves a bound, for costs of 1. A point misses its rows by
/// a tolerance, and what it gains by that is as many times larger.
const MULTIPLIER: f64 = 1e6;
/// The LP layer's infinity.
const INF: f64 = 1e20;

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

type Row = BTreeMap<usize, BigRational>;

/// The rows solved for a basic column each: `x_basic + row x = 0`. A column with two bounds
/// stays where it is, and the right-hand side is one of these.
struct Cone {
    rows: Vec<Row>,
    /// `None` for a row that no column was found for yet: nothing in it may move.
    basic: Vec<Option<usize>>,
    cost: Row,
    /// Whether each column may go up, and down.
    ways: Vec<(bool, bool)>,
    work: u64,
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
            }
        }
        self.rows[i] = row;
    }

    fn is_over(&self) -> bool {
        self.work > WORK || clock::over(self.deadline)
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
    /// `None` where a pivot for each row is too much work.
    fn cone(&self, all: bool, deadline: Option<Instant>) -> Option<Cone> {
        let entries = self.a.raw().2.len() as u64;
        let work = entries + (self.m as u64).pow(2);
        if work > WORK {
            return None;
        }
        let mut cone = Cone {
            rows: vec![Row::new(); self.m],
            basic: vec![None; self.m],
            cost: Row::new(),
            ways: (0..self.n)
                .map(|j| (self.u[j] >= INF, self.l[j] <= -INF))
                .collect(),
            work: entries,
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

    fn decided(&self, all: bool, basis: &Basis, deadline: Option<Instant>) -> Option<(End, Cone)> {
        let mut cone = self.cone(all, deadline)?;
        let known = basis.col_status.len() == self.n;
        let first: Vec<usize> = (0..self.n)
            .filter(|&j| known && basis.col_status[j] == BASIC)
            .collect();
        let end = cone.start(&first, self.n).then(|| cone.decide())?;
        Some((end, cone))
    }

    /// Whether the objective has an end. That does not depend on `b`, as long as there is a
    /// feasible point. `basis` is where to begin: the last one of a solve in floating point
    /// leaves the fewest steps.
    pub fn end(&self, basis: &Basis, deadline: Option<Instant>) -> End {
        self.decided(false, basis, deadline)
            .map_or(End::Open, |(end, _)| end)
    }

    /// A lower bound of the objective, proven by exact multipliers for the rows. Where rows and
    /// costs tie on an open column, none in floating point may prove any. It is the optimum if
    /// `basis` is optimal.
    pub fn exact_bound(&self, basis: &Basis, deadline: Option<Instant>) -> Option<f64> {
        let (End::Bounded, cone) = self.decided(true, basis, deadline)? else {
            return None;
        };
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
            let bound = program.exact_bound(&slack_basis(3), None);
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
        let (mut bounded, mut proven, mut rays) = (0, 0, 0);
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
            match program.end(&slack_basis(n), None) {
                End::Bounded => {
                    bounded += 1;
                    // None where the rows agree up to rounding only.
                    let bounds = [slack_basis(n), program.solved(None).basis]
                        .map(|basis| program.exact_bound(&basis, None));
                    bounds.into_iter().flatten().for_each(least);
                    proven += usize::from(bounds[1].is_some());
                    assert_eq!(program.solved_end(None), End::Bounded);
                }
                End::Ray(ray) => {
                    rays += 1;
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
                    assert_eq!(program.exact_bound(&slack_basis(n), None), None);
                    assert!(matches!(program.solved_end(None), End::Ray(_)));
                }
                End::Open => panic!("a small program is decided"),
            }
        }
        assert!(rays > 500 && proven > 500);
        assert!(100 * proven > 95 * bounded, "{proven} of {bounded}");
    }
}
