//! Where to put facilities when a distance is a sum over the coordinates: on the kinks.
//!
//! A model of location and allocation chooses the places of some facilities in the plane and how much
//! of each customer's demand each of them serves, and pays demand times distance. That is a product
//! of a distance with a share, and both are open in every box of a tree until it is small, in
//! all coordinates of all facilities.
//!
//! With the rectangular distance `|x - a| + |y - b|` no such tree is needed. For given shares the cost
//! is a sum of convex piecewise linear functions of one coordinate each, so some best point has each
//! coordinate at a kink of one of them: at the coordinate of a customer (Wendell and Hurter,
//! "Location theory, dominance, and convexity", Operations Research 21, 1973; for one facility and
//! networks of lines the same grid is Hanan's, 1966). Which shares are the best ones is not
//! needed for that. So the facilities are on the points of a finite grid, and what is left is an
//! integer linear program, the capacitated median problem on that grid.
//!
//! *What is read.* A coordinate stands only in rows `t >= b x + c` with one other column, which makes
//! that column at least a convex function of it, and in rows that order facilities. Such a `t`, or a
//! sum of them in a column of its own, stands in the objective in products with a share, and perhaps with
//! a 0/1 variable (a demand that depends on a decision), with a factor that is never negative. Columns that
//! an equation or the lower side of a cost defines are written out first. The facilities have to be
//! alike: the same functions, factors and rows for each. An order of them is then a choice of names.
//!
//! *The linear program.* `U_g` is how many facilities are at the point `g` and `F_ig` the demand of `i`
//! that they serve: `sum_g U_g = p`, `sum_g F_ig = s_i`, `F_ig <= s_i U_g`, and a row of each facility,
//! such as its capacity, is summed over those at `g`. A product `F_ig b` with a 0/1 variable is a column `H`
//! with `H <= F` and `sum_g H_ig = s_i b`, which is exact where `b` is 0 or 1. Facilities at the
//! same point share what is served there evenly, which gives a point of the model back.
//!
//! Each step leaves every point of the model one of the program that costs no more. So its bound
//! holds without a look at what was left out, such as the ends of a distance, and a point
//! counts only after a check on the model itself.

use crate::linear::{gap_closed, solve_linear};
use crate::poly::{exact, Poly};
use crate::tanks::{column, has, is_linear, put, solved};
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};

/// Most columns and rows of a model that is read.
const COLUMNS: usize = 10_000;
/// Most points of the grid, and most columns of the program.
const GRID: usize = 4_096;
const WRITTEN: usize = 100_000;
/// Part of the time for reading.
const SHARE: u32 = 10;

type Q = BigRational;

/// `slope * x + height`
type Line = (Q, Q);

/// The greatest of some lines.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Roof(Vec<Line>);

impl Roof {
    fn at(&self, x: &Q) -> Q {
        let all = self.0.iter().map(|(a, b)| a * x + b);
        all.max().expect("it has a line")
    }

    fn kinks(&self) -> Vec<Q> {
        let mut out = Vec::new();
        for (k, a) in self.0.iter().enumerate() {
            for b in self.0[..k].iter().filter(|b| b.0 != a.0) {
                let x = (&b.1 - &a.1) / (&a.0 - &b.0);
                if self.at(&x) == &a.0 * &x + &a.1 {
                    out.push(x);
                }
            }
        }
        out
    }

    /// Whether it falls, or is level, far to the left, and rises, or is level, far to the right.
    fn is_valley(&self) -> (bool, bool) {
        let some = |f: fn(&Q) -> bool| self.0.iter().any(|l| f(&l.0));
        (some(|a| !a.is_positive()), some(|a| !a.is_negative()))
    }
}

/// The factor of a product of a distance with a share: a number, and one for each 0/1 variable.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Factor {
    number: Q0,
    with: BTreeMap<usize, Q>,
}

/// A number that starts at 0.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Q0(Q);

impl Default for Q0 {
    fn default() -> Self {
        Q0(Q::zero())
    }
}

/// A coordinate as the customers see it: its ends, and for each customer the function and its factor.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Axis {
    low: Option<Q>,
    high: Option<Q>,
    of: Vec<(Roof, Factor)>,
}

impl Axis {
    /// Where a sum of these functions, with factors that are not negative, has its least value.
    fn candidates(&self) -> Option<Vec<Q>> {
        let (mut out, mut left, mut right) = (BTreeSet::new(), false, false);
        for (roof, _) in &self.of {
            let (falls, rises) = roof.is_valley();
            (left, right) = (left || !falls, right || !rises);
            for x in roof.kinks() {
                let (below, above) = (
                    self.low.as_ref().is_some_and(|l| x < *l),
                    self.high.as_ref().is_some_and(|h| x > *h),
                );
                (left, right) = (left || below, right || above);
                if !below && !above {
                    out.insert(x);
                }
            }
        }
        if left {
            out.insert(self.low.clone()?);
        }
        if right {
            out.insert(self.high.clone()?);
        }
        (!out.is_empty()).then(|| out.into_iter().collect())
    }
}

/// A row of one facility: whether it is an equation, its factor by customer, and its number.
type Own = (bool, BTreeMap<usize, Q>, Q);

/// A facility: its coordinates in the order of the axes, and its share of each customer.
struct Facility {
    places: Vec<usize>,
    shares: Vec<usize>,
}

/// What the model is about.
struct Location {
    /// Columns that were written out, each with what it is, in that order.
    defined: Vec<(usize, Poly)>,
    axes: Vec<Axis>,
    facilities: Vec<Facility>,
    /// What is served of each customer in all.
    demands: Vec<Q>,
    /// The distances: a column, its coordinate, and the function.
    sides: BTreeMap<usize, (usize, Roof)>,
    /// Rows of each facility, the same for all.
    own: Vec<Own>,
    /// Rows without a facility, each 0 or at most 0, and that part of the objective.
    rest: Vec<(bool, Poly)>,
    number: Poly,
    /// `x_a <= x_b`, for coordinates on one axis.
    order: Vec<(usize, usize)>,
    along: usize,
}

/// Rows `p = 0` (`true`) and `p <= 0`.
type Rows = Vec<(bool, Poly)>;

fn columns(p: &Poly) -> BTreeSet<usize> {
    p.0.keys().flatten().map(|t| t.0).collect()
}

/// The factor of column `j` in a linear `p`.
fn factor(p: &Poly, j: usize) -> Q {
    p.0.get(&vec![(j, 1)]).cloned().unwrap_or_else(Q::zero)
}

fn number(p: &Poly) -> Q {
    p.0.get(&Vec::new()).cloned().unwrap_or_else(Q::zero)
}

/// The rows and the objective, which is to be the least; `None` if one is no polynomial.
fn read(model: &ModelRepr) -> Option<(Rows, Poly)> {
    let minus = -Q::one();
    let of = |id| Poly::of(model, id, &column);
    let mut objective = of(model.objective)?;
    if model.objective_sense == ObjectiveSense::Maximize {
        objective = Poly::default().plus(objective, &minus);
    }
    let rows = model.constraints.iter().map(|c| {
        let p = of(c.body)?.plus(Poly::constant(exact(c.rhs)?), &minus);
        Some(match c.sense {
            ConstraintSense::Eq => (true, p),
            ConstraintSense::Le => (false, p),
            ConstraintSense::Ge => (false, Poly::default().plus(p, &minus)),
        })
    });
    Some((rows.collect::<Option<Rows>>()?, objective))
}

impl Location {
    fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Location> {
        let small = model.n_vars.max(model.constraints.len()) <= COLUMNS;
        if !small || model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let smooth = |j: usize| model.variables[j].var_type == VarType::Continuous;
        let (mut rows, mut goal) = read(model)?;
        // A column that is only in rows with one other is all that there is to look for.
        let mut seen: BTreeMap<usize, bool> = BTreeMap::new();
        for (equal, p) in &rows {
            let on = columns(p);
            let good = !equal && on.len() == 2 && is_linear(p);
            for j in on {
                *seen.entry(j).or_insert(true) &= good && smooth(j);
            }
        }
        columns(&goal).iter().for_each(|j| {
            seen.insert(*j, false);
        });
        if !seen.values().any(|&b| b) {
            return None;
        }
        let defined = write_out(&mut rows, &mut goal, &smooth, deadline)?;

        // The functions: rows of a column of the objective with one that is not there.
        let aimed = columns(&goal);
        let mut lines: BTreeMap<usize, (usize, Vec<Line>)> = BTreeMap::new();
        let mut order: Vec<(usize, usize)> = Vec::new();
        let mut others: Rows = Vec::new();
        let mut places: BTreeSet<usize> = BTreeSet::new();
        for (equal, p) in rows {
            let on: Vec<usize> = columns(&p).into_iter().collect();
            let pair = match on[..] {
                [a, b] if !equal && is_linear(&p) && smooth(a) && smooth(b) => Some((a, b)),
                _ => None,
            };
            let inside = |j: usize| aimed.contains(&j);
            match pair {
                Some((a, b)) if inside(a) != inside(b) => {
                    let (t, x) = if inside(a) { (a, b) } else { (b, a) };
                    let w = -factor(&p, t);
                    if !w.is_positive() {
                        return None;
                    }
                    let to = lines.entry(t).or_insert((x, Vec::new()));
                    if to.0 != x {
                        return None;
                    }
                    to.1.push((factor(&p, x) / &w, number(&p) / &w));
                    places.insert(x);
                }
                Some((a, b)) if !inside(a) && number(&p).is_zero() => {
                    let (w, v) = (factor(&p, a), factor(&p, b));
                    if (&w + &v).is_zero() {
                        // `w a <= w b`
                        order.push(if w.is_positive() { (a, b) } else { (b, a) });
                    } else {
                        others.push((false, p));
                    }
                }
                _ => others.push((equal, p)),
            }
        }
        // An order of two columns that are no places is a row like others.
        let order: Vec<(usize, usize)> = (order.into_iter())
            .filter(|&(a, b)| {
                let (one, two) = (places.contains(&a), places.contains(&b));
                if !one && !two {
                    others.push((false, column(a).plus(column(b), &-Q::one())));
                }
                one || two
            })
            .collect();
        let sides: BTreeMap<usize, (usize, Roof)> = (lines.into_iter())
            .map(|(t, (x, mut of))| {
                of.extend(exact(model.variables[t].lb[0]).map(|l| (Q::zero(), l)));
                of.sort();
                of.dedup();
                (t, (x, Roof(of)))
            })
            .collect();
        let apart = |j: &usize| !places.contains(j) && !sides.contains_key(j);
        if sides.is_empty() || !others.iter().all(|r| columns(&r.1).iter().all(apart)) {
            return None;
        }

        // The products: for each share, its distances with their factors.
        let mut products: BTreeMap<usize, BTreeMap<usize, Factor>> = BTreeMap::new();
        let mut rest = Poly::default();
        for (m, a) in goal.0 {
            let (far, on): (Vec<_>, Vec<_>) = m.iter().partition(|t| sides.contains_key(&t.0));
            if far.is_empty() {
                if !matches!(on[..], [] | [(_, 1)]) {
                    return None;
                }
                rest.add(m, a);
                continue;
            }
            let (&[(t, 1)], true) = (&far[..], on.iter().all(|t| t.1 == 1)) else {
                return None;
            };
            let (own, with): (Vec<usize>, Vec<usize>) =
                on.iter().map(|t| t.0).partition(|&j| smooth(j));
            let &[y] = &own[..] else { return None };
            let to = products.entry(y).or_default().entry(t).or_default();
            match with[..] {
                [] => to.number.0 += a,
                [b] => *to.with.entry(b).or_insert_with(Q::zero) += a,
                _ => return None,
            }
        }
        let end = |j: usize| {
            let v = &model.variables[j];
            (v.lb[0], v.ub[0])
        };
        let good = |f: &Factor| {
            let worst = f.with.values().filter(|a| a.is_negative());
            let worst = worst.fold(f.number.0.clone(), |s, a| s + a);
            f.with.keys().all(|&b| end(b) == (0.0, 1.0)) && !worst.is_negative()
        };
        let shares: BTreeSet<usize> = products.keys().copied().collect();
        if !products.values().flat_map(|p| p.values()).all(good)
            || !shares.iter().all(|&y| end(y).0 >= 0.0)
            || rest.0.keys().flatten().any(|t| shares.contains(&t.0))
        {
            return None;
        }

        // The facilities: sets of coordinates that the distances of a share are of.
        let mut all: BTreeMap<Vec<usize>, BTreeSet<usize>> = BTreeMap::new();
        for (&y, of) in &products {
            let at: BTreeSet<usize> = of.keys().map(|t| sides[t].0).collect();
            if at.len() != of.len() {
                return None;
            }
            all.entry(at.into_iter().collect()).or_default().insert(y);
        }
        let count: usize = all.keys().map(Vec::len).sum();
        let different: BTreeSet<usize> = all.keys().flatten().copied().collect();
        if count != different.len() || different != places {
            return None;
        }
        let of_share: BTreeMap<usize, usize> = (all.values().enumerate())
            .flat_map(|(k, ys)| ys.iter().map(move |&y| (y, k)))
            .collect();

        // The customers: equations with one share of each facility. And the rows of one facility.
        let mut demands: Vec<Q> = Vec::new();
        let mut customer: BTreeMap<usize, usize> = BTreeMap::new();
        let mut table: Vec<Vec<usize>> = vec![Vec::new(); all.len()];
        let (mut left, mut own): (Rows, Rows) = Default::default();
        for (equal, p) in others {
            let on = columns(&p);
            let mine = on.iter().filter(|j| shares.contains(j)).count();
            if mine == 0 {
                if !is_linear(&p) {
                    return None;
                }
                left.push((equal, p));
                continue;
            }
            if mine != on.len() || !is_linear(&p) {
                return None;
            }
            let of: BTreeSet<usize> = on.iter().map(|y| of_share[y]).collect();
            let first = factor(&p, *on.iter().next()?);
            let even = on.iter().all(|&y| factor(&p, y) == first);
            if equal && of.len() == all.len() && on.len() == all.len() && even {
                let s = -number(&p) / first;
                if !s.is_positive() {
                    return None;
                }
                for y in on {
                    if customer.insert(y, demands.len()).is_some() {
                        return None;
                    }
                    table[of_share[&y]].push(y);
                }
                demands.push(s);
            } else if of.len() == 1 {
                own.push((equal, p));
            } else {
                return None;
            }
        }
        if customer.len() != shares.len() {
            return None;
        }

        // All facilities are alike, with their coordinates in some order.
        let mut facilities: Vec<Facility> = Vec::new();
        let mut axes: Vec<Axis> = Vec::new();
        for (at, ys) in all.keys().zip(table) {
            let mut mine: Vec<(Axis, usize)> = Vec::new();
            for &x in at {
                let of = ys.iter().map(|y| {
                    let mut all = products[y].iter().filter(|t| sides[t.0].0 == x);
                    let (t, f) = all.next()?;
                    Some((sides[t].1.clone(), f.clone()))
                });
                let axis = Axis {
                    low: exact(end(x).0),
                    high: exact(end(x).1),
                    of: of.collect::<Option<_>>()?,
                };
                mine.push((axis, x));
            }
            mine.sort();
            let (is, places): (Vec<Axis>, Vec<usize>) = mine.into_iter().unzip();
            if facilities.is_empty() {
                axes = is;
            } else if axes != is {
                return None;
            }
            facilities.push(Facility { places, shares: ys });
        }
        let mut rows: Vec<Vec<Own>> = vec![Vec::new(); facilities.len()];
        for (equal, p) in own {
            let on = columns(&p);
            let of = on.iter().map(|&y| (customer[&y], factor(&p, y)));
            let row = (equal, of.collect(), number(&p));
            rows[of_share[on.iter().next()?]].push(row);
        }
        rows.iter_mut().for_each(|r| r.sort());
        if rows.iter().any(|r| *r != rows[0]) {
            return None;
        }
        let axis = |x: usize| {
            let mut all = facilities.iter().flat_map(|f| f.places.iter().enumerate());
            all.find(|t| *t.1 == x).map(|t| t.0)
        };
        let along = match order.first() {
            Some(&(a, _)) => axis(a)?,
            None => 0,
        };
        if !order
            .iter()
            .all(|&(a, b)| (axis(a), axis(b)) == (Some(along), Some(along)))
        {
            return None;
        }
        Some(Location {
            defined,
            axes,
            facilities,
            demands,
            sides,
            own: rows.swap_remove(0),
            rest: left,
            number: rest,
            order,
            along,
        })
    }

    /// The facilities, each after those that an order has before it.
    fn sorted(&self) -> Option<Vec<usize>> {
        let of = |x: usize| (self.facilities.iter()).position(|f| f.places.contains(&x));
        let pairs: Vec<(usize, usize)> = (self.order.iter())
            .map(|&(a, b)| Some((of(a)?, of(b)?)))
            .collect::<Option<_>>()?;
        let mut out: Vec<usize> = Vec::new();
        while out.len() < self.facilities.len() {
            let free = |k: &usize| {
                !out.contains(k) && pairs.iter().all(|&(a, b)| b != *k || out.contains(&a))
            };
            out.push((0..self.facilities.len()).find(free)?);
        }
        Some(out)
    }
}

/// Writes out the columns that stand alone in a row which says what they are: an equation in which
/// all else has the other sign, or 0/1 variables of any sign; and for a column that the objective
/// has and one other row, which it is at least by, that row.
fn write_out(
    rows: &mut Rows,
    goal: &mut Poly,
    smooth: &dyn Fn(usize) -> bool,
    deadline: Option<Instant>,
) -> Option<Vec<(usize, Poly)>> {
    let (mut out, mut work) = (Vec::new(), 0);
    let mut found = true;
    while std::mem::take(&mut found) {
        for i in (0..rows.len()).rev() {
            if clock::over(deadline) {
                return None;
            }
            let (equal, p) = &rows[i];
            let once = |j: usize| p.0.keys().filter(|m| m.iter().any(|t| t.0 == j)).count() == 1;
            let defines = |m: &Vec<(usize, u32)>, a: &Q| -> Option<usize> {
                let &[(j, 1)] = &m[..] else { return None };
                let turned = |(n, b): (&Vec<(usize, u32)>, &Q)| {
                    let whole = n.iter().all(|t| !smooth(t.0));
                    n == m || whole || b.is_negative() != a.is_negative()
                };
                (smooth(j) && once(j) && p.0.len() > 1 && p.0.iter().all(turned)).then_some(j)
            };
            let pick = if *equal {
                p.0.iter().find_map(|(m, a)| defines(m, a))
            } else {
                // `-a z + rest <= 0`, where the objective has `z` alone and is to have it low.
                let low = |(m, a): (&Vec<(usize, u32)>, &Q)| -> Option<usize> {
                    let &[(j, 1)] = &m[..] else { return None };
                    let aims = || goal.0.iter().filter(|t| t.0.iter().any(|t| t.0 == j));
                    let good = a.is_negative()
                        && smooth(j)
                        && once(j)
                        && aims().count() == 1
                        && aims().all(|t| t.0 == m && t.1.is_positive())
                        && rows.iter().filter(|r| has(&r.1, j)).count() == 1;
                    good.then_some(j)
                };
                p.0.iter().find_map(low)
            };
            let Some(j) = pick else { continue };
            let of = solved(rows.remove(i).1, j)?;
            for (_, p) in rows.iter_mut().filter(|r| has(&r.1, j)) {
                *p = put(p, j, &of, &mut work)?;
            }
            *goal = put(goal, j, &of, &mut work)?;
            out.push((j, of));
            found = true;
        }
    }
    Some(out)
}

/// The program, and where its columns are.
struct Written {
    model: ModelRepr,
    grid: Vec<Vec<Q>>,
    /// The first of the columns `U_g`, and the first of `F_ig` for each customer.
    count: usize,
    served: Vec<usize>,
    /// Columns of the model that are here too.
    at: BTreeMap<usize, usize>,
}

impl Written {
    fn of(model: &ModelRepr, loc: &Location) -> Option<Written> {
        let candidates: Vec<Vec<Q>> = (loc.axes.iter())
            .map(Axis::candidates)
            .collect::<Option<_>>()?;
        let size = candidates
            .iter()
            .try_fold(1usize, |n, c| n.checked_mul(c.len()))?;
        // The 0/1 variables that the demand of a customer depends on.
        let with: Vec<BTreeSet<usize>> = (0..loc.demands.len())
            .map(|i| {
                let all = loc.axes.iter().flat_map(|a| a.of[i].1.with.keys());
                all.copied().collect()
            })
            .collect();
        let blocks: usize = with.iter().map(|w| 1 + w.len()).sum();
        if size > GRID || size * (1 + blocks) > WRITTEN {
            return None;
        }
        let mut grid: Vec<Vec<Q>> = vec![Vec::new()];
        for axis in &candidates {
            let longer = |g: &Vec<Q>| {
                let g = g.clone();
                axis.iter()
                    .map(move |x| [&g[..], std::slice::from_ref(x)].concat())
            };
            grid = grid.iter().flat_map(longer).collect();
        }
        let mut keep: BTreeSet<usize> = with.iter().flatten().copied().collect();
        keep.extend(loc.rest.iter().flat_map(|r| columns(&r.1)));
        keep.extend(columns(&loc.number));
        let mut w = crate::blocks::Writer::new(model, keep);
        let many = loc.facilities.len() as f64;
        let count = w.out.n_vars;
        for _ in &grid {
            w.variable(VarType::Integer, 0.0, many);
        }
        let all = (0..size).map(|g| w.times(1.0, count + g)).collect();
        w.row(all, ConstraintSense::Eq, many);

        // What each demand costs at each point, by axis.
        let far: Vec<Vec<Vec<Q>>> = (0..loc.demands.len())
            .map(|i| {
                let at = |g: &Vec<Q>| {
                    let all = loc.axes.iter().zip(g);
                    all.map(|(a, x)| a.of[i].0.at(x)).collect()
                };
                grid.iter().map(at).collect()
            })
            .collect();
        let mut served = Vec::new();
        for (i, s) in loc.demands.iter().enumerate() {
            let s = s.to_f64()?;
            let cost = |g: usize, of: &dyn Fn(&Factor) -> Option<Q>| -> Option<f64> {
                let all = loc.axes.iter().zip(&far[i][g]);
                let sum = all.fold(Q::zero(), |t, (a, d)| match of(&a.of[i].1) {
                    Some(f) => t + f * d,
                    None => t,
                });
                sum.to_f64()
            };
            let first = w.out.n_vars;
            served.push(first);
            for g in 0..size {
                let f = w.variable(VarType::Continuous, 0.0, s);
                let c = cost(g, &|f| Some(f.number.0.clone()))?;
                let t = w.times(c, f);
                w.aim(t);
                let row = vec![w.times(1.0, f), w.times(-s, count + g)];
                w.row(row, ConstraintSense::Le, 0.0);
            }
            let all = (0..size).map(|g| w.times(1.0, first + g)).collect();
            w.row(all, ConstraintSense::Eq, s);
            for &b in &with[i] {
                let here = w.out.n_vars;
                for g in 0..size {
                    let h = w.variable(VarType::Continuous, 0.0, s);
                    let c = cost(g, &|f| f.with.get(&b).cloned())?;
                    let t = w.times(c, h);
                    w.aim(t);
                    let row = vec![w.times(1.0, h), w.times(-1.0, first + g)];
                    w.row(row, ConstraintSense::Le, 0.0);
                }
                let mut all: Vec<_> = (0..size).map(|g| w.times(1.0, here + g)).collect();
                all.push(w.times(-s, w.at[&b]));
                w.row(all, ConstraintSense::Eq, 0.0);
            }
        }
        let sense = |equal: bool| match equal {
            true => ConstraintSense::Eq,
            false => ConstraintSense::Le,
        };
        for (equal, of, c) in &loc.own {
            for g in 0..size {
                let mut row = vec![w.times(c.to_f64()?, count + g)];
                for (&i, a) in of {
                    row.push(w.times(a.to_f64()?, served[i] + g));
                }
                w.row(row, sense(*equal), 0.0);
            }
        }
        let linear = |w: &mut crate::blocks::Writer, p: &Poly| {
            let of = p.0.iter().filter(|t| !t.0.is_empty());
            of.map(|(m, a)| Some(w.times(a.to_f64()?, w.at[&m[0].0])))
                .collect::<Option<Vec<_>>>()
        };
        for (equal, p) in &loc.rest {
            let row = linear(&mut w, p)?;
            w.row(row, sense(*equal), -number(p).to_f64()?);
        }
        for t in linear(&mut w, &loc.number)? {
            w.aim(t);
        }
        let fixed = w.variable(VarType::Continuous, 1.0, 1.0);
        let t = w.times(number(&loc.number).to_f64()?, fixed);
        w.aim(t);
        let at = w.at.clone();
        Some(Written {
            model: w.finish(),
            grid,
            count,
            served,
            at,
        })
    }

    /// The point of the model that a point here stands for.
    fn whole(&self, loc: &Location, n: usize, x: &[f64]) -> Option<Vec<f64>> {
        let mut out = vec![0.0; n];
        self.at.iter().for_each(|(&j, &here)| out[j] = x[here]);
        let mut sites: Vec<usize> = (0..self.grid.len())
            .flat_map(|g| vec![g; x[self.count + g].round().max(0.0) as usize])
            .collect();
        if sites.len() != loc.facilities.len() {
            return None;
        }
        sites.sort_by(|&a, &b| self.grid[a][loc.along].cmp(&self.grid[b][loc.along]));
        for (k, g) in loc.sorted()?.into_iter().zip(sites) {
            let facility = &loc.facilities[k];
            for (&j, v) in facility.places.iter().zip(&self.grid[g]) {
                out[j] = v.to_f64()?;
            }
            let here = x[self.count + g].round();
            for (&j, first) in facility.shares.iter().zip(&self.served) {
                out[j] = (x[first + g] / here).max(0.0);
            }
        }
        for (&t, (j, roof)) in &loc.sides {
            let line = |(a, b): &Line| Some(a.to_f64()? * out[*j] + b.to_f64()?);
            let all: Option<Vec<f64>> = roof.0.iter().map(line).collect();
            out[t] = all?.into_iter().fold(f64::NEG_INFINITY, f64::max);
        }
        for (j, of) in loc.defined.iter().rev() {
            let term = |(m, a): (&Vec<(usize, u32)>, &Q)| {
                let all = m.iter().map(|&(i, k)| out[i].powi(k as i32));
                Some(a.to_f64()? * all.product::<f64>())
            };
            let all: Option<Vec<f64>> = of.0.iter().map(term).collect();
            out[*j] = all?.into_iter().sum();
        }
        Some(out)
    }
}

/// `model` as the linear program of its grid; `None` where it is no such model. The status is
/// `Unresolved` where a gap is left, and the bound holds.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.places || hooked {
        return None;
    }
    let started = Instant::now();
    let reading = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = reading.and_then(|t| started.checked_add(t));
    let loc = {
        let _until = crate::poly::until(deadline);
        Location::of(model, deadline)?
    };
    let _part = within("facilities on a grid");
    let written = Written::of(model, &loc)?;
    if let Some(log) = &opts.log {
        log.line(&format!(
            "{} facilities for {} customers are on a grid of {} points: a linear program with {} \
             columns and {} rows",
            loc.facilities.len(),
            loc.demands.len(),
            written.grid.len(),
            written.model.n_vars,
            written.model.constraints.len(),
        ));
    }
    let mut own = crate::remaining(opts, started);
    (own.start, own.finder) = (None, None);
    let found = solve_linear(&written.model, &own)?.ok()?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    (out.nodes, out.solutions) = (found.nodes, found.solutions);
    if found.status == SolveStatus::Infeasible {
        out.status = SolveStatus::Infeasible;
        return Some(out);
    }
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    out.bound = found.bound.map(|b| sign * b);
    let point = found.x.and_then(|x| written.whole(&loc, model.n_vars, &x));
    if let Some(x) = point {
        if let Ok(p) = PointCheck::new(model).ok()?.check(&x) {
            (out.x, out.objective) = (Some(p.x), Some(p.objective));
        }
    }
    if let (Some(v), Some(b)) = (out.objective, out.bound) {
        if gap_closed(v, b, opts) {
            out.status = SolveStatus::Optimal;
        }
    }
    Some(out)
}

#[cfg(test)]
#[path = "places_tests.rs"]
mod tests;
