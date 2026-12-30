//! Linear rows through a pole, divided by what is 0 there.
//!
//! With `t > 0` wherever the model has a value, take a point `c` with `t = 0`. A row
//! `a (x - c) + b t <= 0` says, over the shares `r_j = (x_j - c_j) / t`,
//!
//! ```text
//! a r + b <= 0
//! ```
//!
//! and nothing of the pole is left. `z / t >= 2` with `z <= t` has no solution, but each box
//! `0 <= z, t <= 1e-9` has points that miss a row by less than any tolerance, and no split of a
//! box ends that. Over the share it is `r >= 2` and `r <= 1`. So a row counts here if it holds with
//! equality at `c`, or is broken there, and `c` is picked to make that so for as many as it can:
//! rows are looked at from the columns that stand over `t` outwards, and a column that has no place
//! yet gets the end of its range, or the value that a row then needs.
//!
//! An integer column has a place per row, the end of its range that the row is loosest at. A
//! row `z <= t + M (1 - b)` is then `r - 1 + M s <= 0` with `s = (b - 1) / t`, which is 0 once `b` is 1.
//!
//! All of this is exact. A number that is not one of floating point leaves its row out.

use crate::poly::{exact, Poly};
use discopt_core::expr::{ConstraintSense, ExprId, ModelRepr, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{HashMap, HashSet, VecDeque};

type Q = BigRational;

/// Most columns that the rows of one pole may bring in.
const REACH: usize = 40;
/// The solver's infinity.
const INF: f64 = 1e20;

/// `sum k_j x_j + constant`, by column.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) terms: Vec<(usize, Q)>,
    pub(crate) constant: Q,
}

/// `v` as a number, if it is one.
pub(crate) fn plain(v: &Q) -> Option<f64> {
    v.to_f64().filter(|&f| exact(f).as_ref() == Some(v))
}

impl Line {
    /// The linear node `id`.
    pub(crate) fn of(model: &ModelRepr, id: ExprId) -> Option<Line> {
        if !model.arena.is_linear(id) {
            return None;
        }
        let column = |j| Poly::line(j, Q::one(), Q::zero());
        let (mut terms, mut constant) = (Vec::new(), Q::zero());
        for (m, c) in Poly::of(model, id, &column)?.0 {
            match m.as_slice() {
                [] => constant = c,
                [(j, 1)] => terms.push((*j, c)),
                _ => return None,
            }
        }
        terms.sort_by_key(|(j, _)| *j);
        Some(Line { terms, constant })
    }

    pub(crate) fn times(&self, k: &Q) -> Line {
        Line {
            terms: self.terms.iter().map(|(j, c)| (*j, c * k)).collect(),
            constant: &self.constant * k,
        }
    }

    fn slope(&self, j: usize) -> Option<&Q> {
        (self.terms.binary_search_by_key(&j, |(i, _)| *i).ok()).map(|k| &self.terms[k].1)
    }

    /// Its least value in the box, `None` for none.
    fn least(&self, bounds: &[(f64, f64)]) -> Option<Q> {
        let mut sum = self.constant.clone();
        for (j, k) in &self.terms {
            sum += k * end(bounds[*j], !k.is_positive())?;
        }
        Some(sum)
    }
}

/// The upper or the lower end of a range, if it has one.
fn end((lo, hi): (f64, f64), upper: bool) -> Option<Q> {
    let v = if upper { hi } else { lo };
    (v.abs() < INF).then(|| exact(v)).flatten()
}

/// The linear rows of a model, as `line <sense> 0`.
pub(crate) struct Rows<'a> {
    all: Vec<(Line, ConstraintSense)>,
    of: HashMap<usize, Vec<usize>>,
    bounds: &'a [(f64, f64)],
    whole: Vec<bool>,
}

/// The terms by the place of their share, the sense and the side.
type ShareRow = (Vec<(usize, f64)>, ConstraintSense, f64);

/// The shares over one divisor, and what the rows say about them.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Shares {
    /// Each column with a share, and its value where the divisor is 0. An integer column can
    /// be here twice.
    pub(crate) at: Vec<(usize, f64)>,
    /// How many of them stand over the divisor or are part of it. They come first.
    pub(crate) linked: usize,
    /// `sum k r <sense> side`, with `r` by its place in `at`.
    pub(crate) rows: Vec<ShareRow>,
}

impl Shares {
    /// The share of column `j`, one of the [`Self::linked`].
    pub(crate) fn of(&self, j: usize) -> Option<usize> {
        self.at[..self.linked].iter().position(|(i, _)| *i == j)
    }

    /// Whether `line` is 0 where the divisor is, and more than a number.
    pub(crate) fn holds(&self, line: &Line) -> bool {
        let mut sum = line.constant.clone();
        for (j, k) in &line.terms {
            let Some(c) = self.of(*j).and_then(|s| exact(self.at[s].1)) else {
                return false;
            };
            if plain(k).is_none() {
                return false;
            }
            sum += k * c;
        }
        sum.is_zero() && !line.terms.is_empty()
    }

    /// The ends of share `s` over a divisor above 0.
    pub(crate) fn range(&self, s: usize, bounds: &[(f64, f64)]) -> (f64, f64) {
        let ((j, c), inf) = (self.at[s], f64::INFINITY);
        let (lo, hi) = bounds[j];
        (
            if c <= lo { 0.0 } else { -inf },
            if c >= hi { 0.0 } else { inf },
        )
    }
}

impl<'a> Rows<'a> {
    pub(crate) fn of(model: &ModelRepr, bounds: &'a [(f64, f64)]) -> Self {
        let mut all = Vec::new();
        for c in &model.constraints {
            let (Some(mut line), Some(rhs)) = (Line::of(model, c.body), exact(c.rhs)) else {
                continue;
            };
            line.constant -= rhs;
            all.push((line, c.sense));
        }
        let mut of: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, (line, _)) in all.iter().enumerate() {
            for (j, _) in &line.terms {
                of.entry(*j).or_default().push(i);
            }
        }
        let whole = |v: &discopt_core::expr::VarInfo| v.var_type != VarType::Continuous;
        Rows {
            all,
            of,
            bounds,
            whole: model.variables.iter().map(whole).collect(),
        }
    }

    /// A lower bound of `line` by the box, or by one row and the box: the best, or the first
    /// that is above 0, for a divisor asks for no more. MINLPLib arki0021 has 3,186 divisors
    /// `x >= 5e-5` and a row over all of them, which took 45 s here to say the same.
    pub(crate) fn least(&self, line: &Line) -> Option<Q> {
        let mut best = line.least(self.bounds);
        let (p, k) = line.terms.first()?;
        for (row, sense) in (self.of.get(p).into_iter().flatten()).map(|&i| &self.all[i]) {
            if best.as_ref().is_some_and(|v| v.is_positive()) {
                break;
            }
            // `row = by * line + rest`, so `line >= -rest / by` where the sense has it so.
            let by = row.slope(*p).expect("a row of its column") / k;
            let from_below = match sense {
                ConstraintSense::Eq => true,
                ConstraintSense::Ge => by.is_positive(),
                ConstraintSense::Le => by.is_negative(),
            };
            if from_below {
                best = best.max(self.rest_least(row, line, &by));
            }
        }
        best
    }

    /// The least value of `line - row / by` in the box, `None` for none.
    fn rest_least(&self, row: &Line, line: &Line, by: &Q) -> Option<Q> {
        let mut own = line.terms.iter().peekable();
        let mut sum = &line.constant - &row.constant / by;
        for (j, a) in &row.terms {
            while let Some((i, k)) = own.next_if(|(i, _)| i < j) {
                sum += k * end(self.bounds[*i], !k.is_positive())?;
            }
            let mut k = -(a / by);
            if let Some((_, own)) = own.next_if(|(i, _)| i == j) {
                k += own;
            }
            if !k.is_zero() {
                sum += &k * end(self.bounds[*j], !k.is_positive())?;
            }
        }
        for (i, k) in own {
            sum += k * end(self.bounds[*i], !k.is_positive())?;
        }
        Some(sum)
    }

    /// The shares over a divisor that is `column`, or `base` as a new column. The `above` stand
    /// over it, and `placed` have the value 0 where it is 0. `None` where no row says anything about
    /// what stands above.
    pub(crate) fn shares(
        &self,
        column: Option<usize>,
        base: Option<&Line>,
        above: &[Line],
        placed: &[usize],
    ) -> Option<Shares> {
        let mut c: HashMap<usize, Q> = placed.iter().map(|&j| (j, Q::zero())).collect();
        c.extend(column.map(|t| (t, Q::zero())));
        let mut out = Shares::default();
        for &j in placed {
            out.at.push((j, 0.0));
        }
        if let Some(base) = base {
            if !self.zero(base, End::Least, &mut c) {
                return None;
            }
        }
        for line in above {
            self.zero(line, End::Lower, &mut c);
        }
        // What stands above, or is part of it, comes first.
        let first: Vec<usize> = (above.iter().flat_map(|l| &l.terms))
            .chain(base.into_iter().flat_map(|l| &l.terms))
            .map(|(j, _)| *j)
            .chain(placed.iter().copied())
            .filter(|j| c.contains_key(j) && Some(*j) != column)
            .collect();
        let mut slot: HashMap<(usize, u64), usize> = HashMap::new();
        for (s, (j, _)) in out.at.iter().enumerate() {
            slot.insert((*j, 0), s);
        }
        for &j in &first {
            let v = plain(&c[&j])?;
            slot.entry((j, (v + 0.0).to_bits())).or_insert_with(|| {
                out.at.push((j, v));
                out.at.len() - 1
            });
        }
        out.linked = out.at.len();
        let most = out.linked + REACH;
        if let Some(base) = base {
            // `base - t = 0`, and the share of `t` is 1.
            let terms = (base.terms.iter())
                .map(|(j, k)| Some((slot[&(*j, (plain(&c[j])? + 0.0).to_bits())], plain(k)?)));
            let terms = terms.collect::<Option<Vec<_>>>()?;
            out.rows.push((terms, ConstraintSense::Eq, 1.0));
        }
        let own: HashSet<usize> = (above.iter().flat_map(|l| &l.terms).map(|(j, _)| *j))
            .chain(placed.iter().copied())
            .collect();
        let mut useful = false;
        let mut queue: VecDeque<usize> = first.iter().copied().chain(column).collect();
        let mut seen: HashSet<usize> = HashSet::new();
        while let Some(j) = queue.pop_front() {
            for &i in self.of.get(&j).into_iter().flatten() {
                let (row, sense) = &self.all[i];
                if row.terms.len() > REACH || !seen.insert(i) {
                    continue;
                }
                let Some(places) = self.place(row, *sense, &mut c) else {
                    continue;
                };
                // A row over integers and the divisor says nothing.
                let says = |j: usize| (!self.whole[j] || own.contains(&j)) && Some(j) != column;
                if !row.terms.iter().any(|(j, _)| says(*j)) {
                    continue;
                }
                let new = (row.terms.iter().zip(&places)).filter(|((j, _), v)| {
                    Some(*j) != column && !slot.contains_key(&(*j, (**v + 0.0).to_bits()))
                });
                if out.at.len() + new.count() > most {
                    continue;
                }
                let (mut terms, mut side) = (Vec::new(), 0.0);
                for ((j, k), v) in row.terms.iter().zip(&places) {
                    let k = plain(k).expect("by `place`");
                    if Some(*j) == column {
                        side = -k;
                        continue;
                    }
                    let s = *slot.entry((*j, (v + 0.0).to_bits())).or_insert_with(|| {
                        out.at.push((*j, *v));
                        out.at.len() - 1
                    });
                    terms.push((s, k));
                    if !self.whole[*j] {
                        queue.push_back(*j);
                    }
                }
                useful |= row.terms.iter().any(|(j, _)| own.contains(j));
                out.rows.push((terms, *sense, side));
            }
        }
        useful.then_some(out)
    }

    /// Where the columns of `line` are for it to be 0, or broken as `<sense> 0`: those that `c`
    /// has a place for stay there, and the others get one. `None`, and `c` as it was, where that
    /// cannot be or a number is none of floating point.
    fn place(
        &self,
        line: &Line,
        sense: ConstraintSense,
        c: &mut HashMap<usize, Q>,
    ) -> Option<Vec<f64>> {
        let switched =
            line.terms.iter().any(|(j, _)| self.whole[*j]) && sense != ConstraintSense::Eq;
        let own = self.placed(line, sense, End::Lower, c).or_else(|| {
            let loose = End::Loose(sense == ConstraintSense::Le);
            self.placed(line, sense, loose, c).filter(|_| switched)
        })?;
        let places: Option<Vec<f64>> = line.terms.iter().map(|(j, _)| plain(&own[j])).collect();
        for (j, v) in own.into_iter().filter(|_| places.is_some()) {
            if !self.whole[j] {
                c.entry(j).or_insert(v);
            }
        }
        places
    }

    /// [`Self::place`] for a line that is 0, also for good for its integer columns.
    fn zero(&self, line: &Line, from: End, c: &mut HashMap<usize, Q>) -> bool {
        let own = self.placed(line, ConstraintSense::Eq, from, c);
        let own = own.filter(|own| own.values().all(|v| plain(v).is_some()));
        let found = own.is_some();
        for (j, v) in own.into_iter().flatten() {
            c.entry(j).or_insert(v);
        }
        found
    }

    fn placed(
        &self,
        line: &Line,
        sense: ConstraintSense,
        from: End,
        c: &HashMap<usize, Q>,
    ) -> Option<HashMap<usize, Q>> {
        let mut new: Vec<usize> = Vec::new();
        let mut own: HashMap<usize, Q> = HashMap::new();
        let mut sum = line.constant.clone();
        for (j, k) in &line.terms {
            plain(k)?;
            let (range, whole) = (self.bounds[*j], self.whole[*j]);
            let v = match (c.get(j), from) {
                (Some(v), End::Lower | End::Least) => v.clone(),
                (Some(v), _) if !whole => v.clone(),
                (_, End::Loose(up)) if whole => end(range, k.is_positive() == up)?,
                _ => {
                    let upper = matches!(from, End::Least) && k.is_negative();
                    let either = end(range, upper).or_else(|| end(range, !upper));
                    if !whole {
                        new.push(*j);
                    }
                    either.unwrap_or_else(Q::zero)
                }
            };
            sum += k * &v;
            own.insert(*j, v);
        }
        if sum.is_zero() {
            return Some(own);
        }
        // The value of one of the new columns that makes it 0, inside its range.
        let fits = new.iter().find_map(|&j| {
            let v = &own[&j] - &sum / line.slope(j)?;
            let inside = end(self.bounds[j], false).is_none_or(|l| l <= v)
                && end(self.bounds[j], true).is_none_or(|u| v <= u);
            (inside && plain(&v).is_some()).then_some((j, v))
        });
        match sense {
            _ if fits.is_some() => own.extend(fits),
            ConstraintSense::Le if sum.is_positive() => {}
            ConstraintSense::Ge if sum.is_negative() => {}
            _ => return None,
        }
        Some(own)
    }
}

/// The end of its range that a column without a place gets.
#[derive(Clone, Copy)]
enum End {
    Lower,
    /// The one that the line is least at.
    Least,
    /// For an integer column, the one that the line is largest at, or least for `false`.
    Loose(bool),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `line - row / by` over random boxes, by its terms and as one line.
    #[test]
    fn the_least_rest_is_that_of_the_difference() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut dice = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut finite, mut open) = (0, 0);
        for _ in 0..2000 {
            let mut line = || {
                let terms = (0..6).filter_map(|j| {
                    let c = dice(7) as f64 - 3.0;
                    (c != 0.0).then(|| (j, exact(c).unwrap()))
                });
                let terms = terms.collect();
                let constant = exact(dice(9) as f64 - 4.0).unwrap();
                Line { terms, constant }
            };
            let (row, own) = (line(), line());
            let by = exact([-3.0, -0.5, 1.0, 2.0][dice(4) as usize]).unwrap();
            let bounds: Vec<(f64, f64)> = (0..6)
                .map(|_| {
                    let low = dice(5) as f64 - 2.0;
                    match dice(12) {
                        0 => (low, f64::INFINITY),
                        1 => (f64::NEG_INFINITY, low),
                        _ => (low, low + dice(4) as f64),
                    }
                })
                .collect();
            let mut all: std::collections::BTreeMap<usize, Q> = own.terms.iter().cloned().collect();
            for (j, c) in &row.terms {
                *all.entry(*j).or_insert_with(Q::zero) -= c / &by;
            }
            let whole = Line {
                terms: all.into_iter().filter(|(_, c)| !c.is_zero()).collect(),
                constant: &own.constant - &row.constant / &by,
            };
            let rows = Rows {
                all: Vec::new(),
                of: HashMap::new(),
                bounds: &bounds,
                whole: vec![false; 6],
            };
            let least = rows.rest_least(&row, &own, &by);
            assert_eq!(least, whole.least(&bounds), "{bounds:?}");
            *(if least.is_some() {
                &mut finite
            } else {
                &mut open
            }) += 1;
        }
        assert!(finite > 500 && open > 200, "{finite} {open}");
    }
}
