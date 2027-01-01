//! Points of a model whose products have two sides, by linear programs (#2981).
//!
//! In a pooling model each product is a proportion times a flow. With all proportions held the
//! rest is a linear program, and so it is with all flows held. More generally the columns of
//! the products are of two colours, and the factors of a product have different ones. A step
//! linearizes the products at the present point and solves the linear program in a trust
//! region around it, with a penalty on what the rows miss. Then one side is held at what the
//! step gave, and the linear program that is left ends at a point that keeps every term. An
//! interior-point solve of such a model takes longer than the whole search here.
//!
//! The side matters: it must be the proportions. They have rows of their own, which the
//! relaxation's point keeps, and the flows can all be 0. With the flows held there is mostly
//! no point.
//!
//! To alternate between the sides (Audet et al. 2004, *Pooling problem: alternate
//! formulations and solution methods*) ends early here, and so does a step from a point where
//! a pool has no flow: no tangent there shows what better proportions give. So the steps begin
//! at the relaxation's point, which keeps no product but has all flows.
//!
//! Nothing here is a proof: the caller judges each point on the model.

use crate::bnb::slp::{Tangent, Which};
use crate::bnb::spatial_kernel::{assemble_node_lp, EnvTerm, SpatialKernelSpec};
use crate::clock::{stage_end, Instant};
use crate::lp::simplex::farkas_exact::ExactFarkasNotNeeded;
use crate::lp::simplex::lp_presolve::{solve_presolved, RowLp};
use crate::lp::simplex::{LpStatus, SimplexOptions};
use std::collections::HashMap;

const INF: f64 = 1e20;
/// The first penalty, in units of the largest cost, and how far it may grow. Of 1, 10 and 100
/// the first had the best point after 1 s on 11 of 15 pooling models, and after 5 s on 9.
const PENALTY: f64 = 1.0;
const PENALTY_GROWTH: f64 = 1e8;
/// The first trust region, as a share of each column's width, and the smallest.
const RADIUS: f64 = 0.2;
const RADIUS_LEAST: f64 = 1e-6;
/// The width of a column that is wider or open.
const WIDEST: f64 = 1e6;
/// Steps whose linear program may have no answer.
const FAILED: usize = 3;
/// Rows that miss no more than this hold.
const HOLDS: f64 = 1e-7;
/// Rows of held columns alone that miss no more than this are rounding.
const NEARLY: f64 = 1e-6;
/// The steps end where so many of them together gain less than this share of the value.
const LAST: usize = 8;
const GAIN: f64 = 1e-4;
/// What makes a point better than another, as a share of the value or of 1.
const BETTER: f64 = 1e-4;
/// The share of the time that the relaxation may take.
const RELAXED: f64 = 0.5;

/// The columns in two colours, so that the factors of every product have different ones.
struct Colours {
    /// The next column on the way to the one that stands for its component, and whether it
    /// has the other colour.
    next: Vec<(usize, bool)>,
}

impl Colours {
    /// The column that stands for the component of `j`, and whether `j` has its other colour.
    fn of(&mut self, j: usize) -> (usize, bool) {
        let (mut top, mut other) = (j, false);
        while self.next[top].0 != top {
            other ^= self.next[top].1;
            top = self.next[top].0;
        }
        self.next[j] = (top, other);
        (top, other)
    }

    /// `i` and `j` have the same colour, or `differ`. Whether that can be.
    fn join(&mut self, i: usize, j: usize, differ: bool) -> bool {
        let ((a, of_i), (b, of_j)) = (self.of(i), self.of(j));
        if a == b {
            return (of_i ^ of_j) == differ;
        }
        self.next[a] = (b, of_i ^ of_j ^ differ);
        true
    }
}

/// Two sets of columns such that with either held every term is linear in the rest, the
/// better one first. Each component of the products has one side in each: first the side of
/// what a function is applied to, which is in both sets anyway, then the one with fewer
/// lifted columns, with more rows over its own columns alone, and the smaller one. `None`
/// without products, or where three columns are multiplied in a ring.
fn sides(spec: &SpatialKernelSpec) -> Option<[Vec<usize>; 2]> {
    let n = spec.n_cols;
    let open = |j: &usize| spec.global_lo[*j] < spec.global_hi[*j];
    let mut colours = Colours {
        next: (0..n).map(|j| (j, false)).collect(),
    };
    let (mut factor, mut held) = (vec![false; n], vec![false; n]);
    let mut product = |a: &[usize], b: &[usize]| {
        let a: Vec<usize> = a.iter().copied().filter(open).collect();
        let b: Vec<usize> = b.iter().copied().filter(open).collect();
        let (Some(&i), Some(&j)) = (a.first(), b.first()) else {
            return true; // linear
        };
        a.iter().chain(&b).for_each(|&j| factor[j] = true);
        colours.join(i, j, true)
            && a.iter().all(|&k| colours.join(i, k, false))
            && b.iter().all(|&k| colours.join(j, k, false))
    };
    let mut function = |cols: &[usize]| cols.iter().for_each(|&j| held[j] |= open(&j));
    for t in &spec.terms {
        match *t {
            EnvTerm::Bilinear { i, j, .. } if i != j => {
                if !product(&[i], &[j]) {
                    return None;
                }
            }
            EnvTerm::Bilinear { i, .. } | EnvTerm::Monomial { i, .. } => function(&[i]),
            EnvTerm::AffineSquare { j, .. } => function(&[j]),
            EnvTerm::Sqrt { x, .. }
            | EnvTerm::AffinePow { x, .. }
            | EnvTerm::AffineAbs { x, .. } => function(&[x]),
        }
    }
    for t in &spec.blf_terms {
        if t.square {
            function(&t.a_cols);
        } else if !product(&t.a_cols, &t.b_cols) {
            return None;
        }
    }
    (spec.uni_terms.iter()).for_each(|t| function(&t.cols));
    (spec.norm_terms.iter().flat_map(|t| &t.forms)).for_each(|(cols, _, _)| function(cols));
    let factors: Vec<usize> = (0..n).filter(|&j| factor[j]).collect();
    if factors.is_empty() {
        return None;
    }
    // Of each colour of a component: held columns, lifted ones, own rows, columns.
    let mut count = vec![[[0i64; 4]; 2]; n];
    for &j in &factors {
        let (top, other) = colours.of(j);
        let c = &mut count[top][usize::from(other)];
        c[0] += i64::from(held[j]);
        c[1] -= i64::from(j >= spec.n_orig);
        c[3] -= 1;
    }
    for row in &spec.fixed_rows {
        let mut cols = row.cols.iter().copied().filter(open);
        let Some(first) = cols.next().filter(|&j| factor[j]) else {
            continue;
        };
        let of = colours.of(first);
        let mut more = 0;
        if cols.all(|j| {
            more += 1;
            factor[j] && colours.of(j) == of
        }) && more > 0
        {
            count[of.0][usize::from(of.1)][2] += 1;
        }
    }
    let mut sets = [Vec::new(), Vec::new()];
    for j in (0..n).filter(|&j| factor[j] || held[j]) {
        let (top, other) = colours.of(j);
        let better = usize::from(count[top][1] > count[top][0]);
        let second = factor[j] && usize::from(other) != better;
        for (k, set) in sets.iter_mut().enumerate() {
            if held[j] || second == (k == 1) {
                set.push(j);
            }
        }
    }
    Some(sets)
}

/// A sum over columns, and a constant.
type Sum = (Vec<(usize, f64)>, f64);

/// The model with its lifted columns as functions of the others.
struct Flat<'a> {
    spec: &'a SpatialKernelSpec,
    /// The terms, each after those it reads.
    order: Vec<Which>,
    /// Whether a column is the value of a term.
    lifted: Vec<bool>,
    /// The rows, those that an equation is made of as one.
    rows: Vec<Row>,
}

/// `lo <= a x <= up`.
struct Row {
    a: Vec<(usize, f64)>,
    lo: f64,
    up: f64,
    /// Whether it reads a lifted column.
    terms: bool,
}

/// The terms at a point: their values are in `x`, and here is how each changes with the
/// columns that are not lifted.
struct At {
    x: Vec<f64>,
    slopes: HashMap<usize, Vec<(usize, f64)>>,
}

/// The entries of one column together.
fn merged(mut sum: Vec<(usize, f64)>) -> Vec<(usize, f64)> {
    sum.sort_by_key(|e| e.0);
    sum.dedup_by(|b, a| {
        let same = a.0 == b.0;
        a.1 += if same { b.1 } else { 0.0 };
        same
    });
    sum
}

impl<'a> Flat<'a> {
    /// `None` where two terms have the same column.
    fn new(spec: &'a SpatialKernelSpec) -> Option<Self> {
        let n = spec.n_cols;
        let mut of = vec![None; n];
        for t in Which::all(spec) {
            if of[t.column(spec)].replace(t).is_some() {
                return None;
            }
        }
        // Depth first: 0 is new, 1 is open, 2 is done.
        let (mut order, mut state) = (Vec::new(), vec![0u8; n]);
        for w in 0..n {
            let mut stack = vec![(w, false)];
            while let Some((j, ready)) = stack.pop() {
                let Some(t) = of[j] else {
                    continue;
                };
                if ready {
                    state[j] = 2;
                    order.push(t);
                } else if state[j] == 0 {
                    state[j] = 1;
                    stack.push((j, true));
                    stack.extend(t.reads(spec).into_iter().map(|k| (k, false)));
                }
            }
        }
        let lifted: Vec<bool> = of.iter().map(Option::is_some).collect();
        let mut rows: Vec<Row> = Vec::new();
        for row in &spec.fixed_rows {
            let sum = merged(
                row.cols
                    .iter()
                    .copied()
                    .zip(row.coeffs.iter().copied())
                    .collect(),
            );
            // An equation is two rows, one after the other.
            let turned = |(a, b): (&(usize, f64), &(usize, f64))| a.0 == b.0 && a.1 == -b.1;
            let other = |r: &&mut Row| {
                r.lo == -INF && r.a.len() == sum.len() && r.a.iter().zip(&sum).all(turned)
            };
            if let Some(last) = rows.last_mut().filter(other) {
                last.lo = -row.rhs;
                continue;
            }
            rows.push(Row {
                terms: sum.iter().any(|e| lifted[e.0]),
                a: sum,
                lo: -INF,
                up: row.rhs,
            });
        }
        Some(Flat {
            spec,
            order,
            lifted,
            rows,
        })
    }

    /// The terms at `x`, whose lifted columns are not read.
    fn at(&self, mut x: Vec<f64>) -> Option<At> {
        let mut slopes: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
        for t in &self.order {
            let Tangent {
                w,
                value,
                slopes: s,
            } = t.tangent(self.spec, &x)?;
            x[w] = value;
            let sum = self.through(&s, &slopes);
            slopes.insert(w, sum);
        }
        Some(At { x, slopes })
    }

    /// `sum` over the columns that are not lifted.
    fn through(
        &self,
        sum: &[(usize, f64)],
        slopes: &HashMap<usize, Vec<(usize, f64)>>,
    ) -> Vec<(usize, f64)> {
        let mut out = Vec::with_capacity(sum.len());
        for &(j, a) in sum.iter().filter(|e| e.1 != 0.0) {
            match self.lifted[j] {
                true => out.extend(slopes[&j].iter().map(|&(k, s)| (k, a * s))),
                false => out.push((j, a)),
            }
        }
        merged(out)
    }

    /// `sum` with the terms at their tangents.
    fn tangent(&self, sum: &[(usize, f64)], at: &At) -> Sum {
        let flat = self.through(sum, &at.slopes);
        let value: f64 = sum.iter().map(|&(j, a)| a * at.x[j]).sum();
        let moved: f64 = flat.iter().map(|&(j, a)| a * at.x[j]).sum();
        (flat, value - moved)
    }

    fn cost(&self, x: &[f64]) -> f64 {
        self.spec.c.iter().zip(x).map(|(c, x)| c * x).sum()
    }

    /// What the rows miss at a point with the terms at their values: the sum, and the most.
    fn missing(&self, x: &[f64]) -> (f64, f64) {
        (self.rows.iter()).fold((0.0, 0.0f64), |(sum, most), row| {
            let v: f64 = row.a.iter().map(|&(j, a)| a * x[j]).sum();
            let off = (row.lo - v).max(v - row.up).max(0.0);
            (sum + off, most.max(off))
        })
    }

    /// The linear program at the tangents, in `lo..hi`. With `loose` its rows with terms can
    /// be missed at a cost of 1 a unit, and the costs of the model are over `big`. `held` are
    /// lifted columns that keep their value. The point has its terms as in `at`.
    fn solve(
        &self,
        at: &At,
        (lo, hi): (&[f64], &[f64]),
        (loose, big): (bool, f64),
        held: &[usize],
        lp: &SimplexOptions,
    ) -> Option<(Vec<f64>, f64)> {
        let n = self.spec.n_cols;
        let costs: Vec<(usize, f64)> = self.spec.c.iter().map(|c| c / big).enumerate().collect();
        let (costs, constant) = self.tangent(&costs, at);
        let mut p = RowLp {
            n,
            rows: Vec::with_capacity(self.rows.len()),
            lo: Vec::with_capacity(self.rows.len()),
            up: Vec::with_capacity(self.rows.len()),
            c: vec![0.0; n],
            l: lo.to_vec(),
            u: hi.to_vec(),
        };
        costs.iter().for_each(|&(j, c)| p.c[j] = c);
        for j in (0..n).filter(|&j| self.lifted[j]) {
            (p.l[j], p.u[j]) = (0.0, 0.0); // in no row
        }
        for row in &self.rows {
            let (l, u) = (row.lo, row.up);
            let (mut sum, constant) = match row.terms {
                true => self.tangent(&row.a, at),
                false => (row.a.clone(), 0.0),
            };
            // Held columns are known to rounding only. A row of nothing else holds, or not.
            if !loose && sum.iter().all(|&(j, _)| p.l[j] == p.u[j]) {
                let v = constant + sum.iter().map(|&(j, a)| a * p.l[j]).sum::<f64>();
                if (l - v).max(v - u) > NEARLY {
                    return None;
                }
                continue;
            }
            if row.terms && loose {
                for (_, by) in [(l, 1.0), (u, -1.0)].iter().filter(|(e, _)| e.abs() < INF) {
                    sum.push((p.n, *by));
                    p.n += 1;
                    p.c.push(1.0);
                    p.l.push(0.0);
                    p.u.push(INF);
                }
            }
            p.rows.push(sum);
            p.lo.push(if l <= -INF { l } else { l - constant });
            p.up.push(if u >= INF { u } else { u - constant });
        }
        for &w in held {
            let (sum, constant) = self.tangent(&[(w, 1.0)], at);
            p.rows.push(sum);
            p.lo.push(at.x[w] - constant);
            p.up.push(at.x[w] - constant);
        }
        let (sol, _) = solve_presolved(&p, lp)?;
        if sol.status != LpStatus::Optimal {
            return None;
        }
        let x = (0..n).map(|j| sol.x[j].clamp(p.l[j], p.u[j])).collect();
        Some((x, sol.obj + constant))
    }
}

/// The linear rows alone, or with `terms` the relaxation on the whole box.
fn relaxation(flat: &Flat, terms: bool) -> RowLp {
    let spec = flat.spec;
    let rows = flat.rows.iter();
    let mut p = RowLp {
        n: spec.n_cols,
        rows: rows.clone().map(|r| r.a.clone()).collect(),
        lo: rows.clone().map(|r| r.lo).collect(),
        up: rows.map(|r| r.up).collect(),
        c: spec.c.clone(),
        l: spec.global_lo.clone(),
        u: spec.global_hi.clone(),
    };
    if !terms {
        return p;
    }
    // The rows after the fixed ones are the envelopes of the terms.
    let all = assemble_node_lp(spec, &p.l, &p.u);
    let first = spec.fixed_rows.len();
    let mut envelopes = vec![Vec::new(); all.m - first];
    for j in 0..p.n {
        let (at, a) = all.sp.col(j);
        for (&i, &a) in at.iter().zip(a).filter(|(&i, _)| i >= first) {
            envelopes[i - first].push((j, a));
        }
    }
    p.rows.extend(envelopes);
    p.lo.resize(p.rows.len(), -INF);
    p.up.extend(&all.b[first..]);
    (p.l, p.u) = (all.l[..p.n].to_vec(), all.u[..p.n].to_vec());
    p
}

fn solved(p: &RowLp, lp: &SimplexOptions) -> Option<Vec<f64>> {
    let (s, _) = solve_presolved(p, lp)?;
    (s.status == LpStatus::Optimal).then(|| s.x[..p.n].to_vec())
}

/// Less than this is another local optimum than one worth `v`, and not the same one a little
/// less accurate.
pub(super) fn better_than(v: f64) -> f64 {
    v - BETTER * v.abs().max(1.0)
}

/// Another start for the steps (#3013): the least and the greatest value of each of the `own`
/// columns of the held side, over the part of the relaxation (`whole`) that is worth `aim` or
/// better. `held` gives the point with that side held there. The first one worth less than `aim`.
///
/// The steps begin in the middle of what the relaxation allows, and of two local optima the
/// other can lie at an end. On Haverly's second problem the quality of the pool is 1 at the
/// one worth 400 and 3 at the one worth 600.
fn better_end(
    (spec, whole): (&SpatialKernelSpec, &mut RowLp),
    own: &[usize],
    aim: f64,
    lp: &SimplexOptions,
    over: &dyn Fn() -> bool,
    held: &mut dyn FnMut(Vec<f64>) -> Option<(f64, At)>,
) -> Option<(f64, At)> {
    let costs = spec.c.iter().copied().enumerate().filter(|e| e.1 != 0.0);
    whole.rows.push(costs.collect());
    whole.lo.push(-INF);
    whole.up.push(aim);
    let mut found = None;
    for (j, sign) in own.iter().flat_map(|&j| [(j, 1.0), (j, -1.0)]) {
        if over() {
            break;
        }
        whole.c.fill(0.0);
        whole.c[j] = sign;
        // Without an answer nothing there is better, or the time is up.
        let Some(x) = solved(whole, lp) else {
            break;
        };
        found = held(x).filter(|f| f.0 < aim);
        if found.is_some() {
            break;
        }
    }
    whole.rows.pop();
    whole.lo.pop();
    whole.up.pop();
    found
}

/// Points of a model without integers whose products have two [`sides`], until `over`. First
/// with either side held at the point of the linear rows; its linear programs have until
/// `first`, those after it until `until`. If that gives no point there is no more. Then steps
/// from the relaxation's point, each with the linear program with that side held. `judge`
/// gives the value of a point, `None` if the model does not accept it. The best of these.
///
/// With `known`, the value of a point there is, this looks for another local optimum, so it goes
/// on from other starts ([`better_end`]).
pub(super) fn search(
    spec: &SpatialKernelSpec,
    lp: &SimplexOptions,
    [first, until]: [Instant; 2],
    known: Option<f64>,
    over: &dyn Fn() -> bool,
    judge: &mut dyn FnMut(&[f64]) -> Option<f64>,
) -> Option<f64> {
    let _no_exact = ExactFarkasNotNeeded::enter();
    let mut sets = sides(spec)?.to_vec();
    let flat = Flat::new(spec)?;
    let mut lp = SimplexOptions {
        deadline: Some(first),
        ..lp.clone()
    };
    let ends = (&spec.global_lo[..], &spec.global_hi[..]);
    if !ends.0.iter().zip(ends.1).all(|(l, h)| l <= h) {
        return None;
    }
    let within = |x: Vec<f64>| -> Vec<f64> {
        (0..x.len())
            .map(|j| x[j].clamp(ends.0[j], ends.1[j]))
            .collect()
    };
    let mut hold = |sets: &mut Vec<Vec<usize>>, at: &At, lp: &SimplexOptions| {
        for k in 0..sets.len() {
            let (mut lo, mut hi) = (ends.0.to_vec(), ends.1.to_vec());
            let (held, own): (Vec<usize>, Vec<usize>) =
                sets[k].iter().partition(|&&j| flat.lifted[j]);
            for j in own {
                (lo[j], hi[j]) = (at.x[j], at.x[j]);
            }
            let found = flat.solve(at, (&lo, &hi), (false, 1.0), &held, lp);
            let found = found.and_then(|(x, _)| {
                let at = flat.at(x)?;
                judge(&at.x).map(|v| (v, at))
            });
            if found.is_some() {
                *sets = vec![sets.swap_remove(k)]; // the one that has points
                return found;
            }
        }
        None
    };
    let mut here = flat.at(within(solved(&relaxation(&flat, false), &lp)?))?;
    let mut best = hold(&mut sets, &here, &lp)?.0;
    if over() {
        return Some(best);
    }
    let time = until.saturating_duration_since(Instant::now());
    lp.deadline = Some(stage_end(Instant::now() + time.mul_f64(RELAXED)));
    let mut whole = relaxation(&flat, true);
    if let Some(at) = solved(&whole, &lp).and_then(|x| flat.at(within(x))) {
        here = at;
    }
    lp.deadline = Some(until);
    best = hold(&mut sets, &here, &lp).map_or(best, |f| best.min(f.0));
    // What the terms are functions of, also where a slope is 0 at this point.
    let mut read: Vec<usize> = Which::all(spec).flat_map(|t| t.reads(spec)).collect();
    read.retain(|&j| !flat.lifted[j]);
    read.sort_unstable();
    read.dedup();
    let largest = spec.c.iter().fold(1.0f64, |m, c| m.max(c.abs()));
    loop {
        let (mut big, mut radius) = (PENALTY * largest, RADIUS);
        let (mut sum, mut most) = flat.missing(&here.x);
        let mut failed = 0;
        let mut values = Vec::new();
        while !over() {
            let (mut lo, mut hi) = (ends.0.to_vec(), ends.1.to_vec());
            for &j in &read {
                let step = radius * (hi[j] - lo[j]).min(WIDEST);
                (lo[j], hi[j]) = (lo[j].max(here.x[j] - step), hi[j].min(here.x[j] + step));
            }
            let Some((x, value)) = flat.solve(&here, (&lo, &hi), (true, big), &[], &lp) else {
                failed += 1;
                if failed > FAILED {
                    break;
                }
                radius *= 0.25; // another program from the same point
                continue;
            };
            let merit = flat.cost(&here.x) + big * sum;
            let gain = merit - big * value;
            if gain < 1e-7 * merit.abs().max(1.0) {
                if most <= HOLDS || big >= PENALTY_GROWTH * PENALTY * largest {
                    break;
                }
                big *= 10.0; // it cannot be made better, and is no point yet
                radius = radius.max(RADIUS);
                continue;
            }
            let there = flat.at(x).map(|at| (flat.missing(&at.x), at));
            match there {
                Some(((s, m), at)) if flat.cost(&at.x) + big * s < merit - 1e-4 * gain => {
                    if flat.cost(&at.x) + big * s < merit - 0.25 * gain {
                        radius = (2.0 * radius).min(1.0);
                    }
                    (here, sum, most) = (at, s, m);
                    best = hold(&mut sets, &here, &lp).map_or(best, |f| best.min(f.0));
                    values.push(best);
                    let before = values.len().checked_sub(LAST + 1).map(|k| values[k]);
                    if before.is_some_and(|v| v - best < GAIN * best.abs()) {
                        break;
                    }
                }
                _ => {
                    radius *= 0.25;
                    if radius < RADIUS_LEAST {
                        break;
                    }
                }
            }
        }
        let Some(known) = known else {
            break;
        };
        // The same steps from an end of the held side, if that is a better point.
        let own: Vec<usize> = (sets[0].iter().copied())
            .filter(|&j| !flat.lifted[j])
            .collect();
        let mut held = |x: Vec<f64>| hold(&mut sets, &flat.at(within(x))?, &lp);
        let end = better_end(
            (spec, &mut whole),
            &own,
            better_than(known.min(best)),
            &lp,
            over,
            &mut held,
        );
        let Some((value, at)) = end else {
            break;
        };
        (best, here) = (value, at);
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::point_check::PointCheck;
    use crate::bnb::spatial_build::build_spatial_spec;
    use crate::bnb::spatial_kernel::FixedRow;
    use crate::bnb::spatial_solve::root_box;
    use crate::expr::ModelRepr;
    use crate::nl_parser::parse_nl_file;
    use std::cell::Cell;
    use std::time::Duration;

    const CORPUS: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/tests/data/minlplib_nl"
    );

    fn load(name: &str) -> (ModelRepr, Option<SpatialKernelSpec>) {
        let m = parse_nl_file(&format!("{CORPUS}/{name}.nl")).unwrap();
        let spec = root_box(&m, None).and_then(|(lo, hi)| {
            let build = build_spatial_spec(&m, &lo, &hi, None).ok();
            build.map(|b| b.spec)
        });
        (m, spec)
    }

    /// Columns `0..n` in `[0, 1]`, a lifted one for each of `products`, and `rows` that sum
    /// their columns to at most 1.
    fn spec(n: usize, products: &[(usize, usize)], rows: &[&[usize]]) -> SpatialKernelSpec {
        let n_cols = n + products.len();
        let terms = products.iter().enumerate();
        SpatialKernelSpec {
            n_cols,
            n_orig: n,
            c: vec![0.0; n_cols],
            integrality: vec![false; n_cols],
            global_lo: vec![0.0; n_cols],
            global_hi: vec![1.0; n_cols],
            fixed_rows: (rows.iter())
                .map(|cols| FixedRow {
                    cols: cols.to_vec(),
                    coeffs: vec![1.0; cols.len()],
                    rhs: 1.0,
                })
                .collect(),
            terms: terms
                .map(|(k, &(i, j))| EnvTerm::Bilinear { i, j, w: n + k })
                .collect(),
            blf_terms: vec![],
            uni_terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        }
    }

    /// Two pools with two proportions and three flows each. The proportions have a row of
    /// their own, so they come first, in whatever order the factors are.
    #[test]
    fn the_side_with_rows_of_its_own_is_first() {
        let (first, second) = ([0, 1, 5, 6], [2, 3, 4, 7, 8, 9]);
        let mut products = Vec::new();
        for (pool, [p, q]) in [(0, [0, 1]), (5, [5, 6])] {
            for flow in pool + 2..pool + 5 {
                products.extend([(p, flow), (flow, q)]);
            }
        }
        let own: &[&[usize]] = &[&[0, 1], &[5, 6]];
        let found = sides(&spec(10, &products, own)).unwrap();
        assert_eq!(found, [first.to_vec(), second.to_vec()]);
        // Rows of the flows alone, and of both: the flows are first.
        let own: &[&[usize]] = &[&[2, 3], &[7, 8, 9], &[0, 2]];
        let found = sides(&spec(10, &products, own)).unwrap();
        assert_eq!(found, [second.to_vec(), first.to_vec()]);
    }

    /// Three columns multiplied in a ring have no two sides, unless one of them is fixed.
    #[test]
    fn a_ring_of_three_has_no_sides() {
        let mut ring = spec(3, &[(0, 1), (1, 2), (2, 0)], &[]);
        assert!(sides(&ring).is_none());
        ring.global_hi[2] = 0.0;
        let found = sides(&ring).unwrap();
        assert_eq!(found.map(|s| s.len()), [1, 1]);
        assert!(sides(&spec(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], &[])).is_some());
        // Nothing to hold.
        assert!(sides(&spec(3, &[], &[&[0, 1]])).is_none());
    }

    /// With either side held every term of every model that has them is linear.
    #[test]
    fn with_a_side_held_the_terms_are_linear() {
        let (mut two_sided, mut products) = (0, 0);
        for file in std::fs::read_dir(CORPUS).unwrap() {
            let file = file.unwrap().file_name().into_string().unwrap();
            let Some(name) = file.strip_suffix(".nl") else {
                continue;
            };
            let Some(spec) = load(name).1 else {
                continue;
            };
            let Some(sets) = sides(&spec) else {
                continue;
            };
            two_sided += 1;
            for set in &sets {
                let mut held: Vec<bool> = (0..spec.n_cols)
                    .map(|j| spec.global_lo[j] == spec.global_hi[j])
                    .collect();
                set.iter().for_each(|&j| held[j] = true);
                let all = |cols: &[usize]| cols.iter().all(|&j| held[j]);
                for t in Which::all(&spec) {
                    let linear = match t {
                        Which::Fixed(k) => match spec.terms[k] {
                            EnvTerm::Bilinear { i, j, .. } if i != j => held[i] || held[j],
                            _ => all(&t.reads(&spec)),
                        },
                        Which::Product(k) => {
                            let t = &spec.blf_terms[k];
                            let one = all(&t.a_cols) || all(&t.b_cols);
                            all(&t.a_cols) && all(&t.b_cols) || one && !t.square
                        }
                        _ => all(&t.reads(&spec)),
                    };
                    assert!(linear, "{name}");
                    products += 1;
                }
            }
        }
        assert!(two_sided >= 10 && products > 200, "{two_sided} {products}");
    }

    /// The values of the points that the model accepts, in order, and what the search returns.
    fn run(
        name: &str,
        looks: usize,
        max_iter: usize,
        known: Option<f64>,
    ) -> (Vec<f64>, Option<f64>) {
        let (m, spec) = load(name);
        let spec = spec.unwrap();
        let mut check = PointCheck::new(&m).unwrap();
        let mut values = Vec::new();
        let mut judge = |x: &[f64]| {
            let p = check.check(&x[..m.n_vars]).ok()?;
            // Every one has the value of the model.
            let v: f64 = spec.c.iter().zip(x).map(|(c, x)| c * x).sum();
            values.push(v);
            assert!(p.objective.is_finite());
            Some(v)
        };
        let lp = SimplexOptions {
            max_iter,
            ..SimplexOptions::default()
        };
        let until = Instant::now() + Duration::from_secs(60);
        let asked = Cell::new(0);
        let over = || {
            asked.set(asked.get() + 1);
            asked.get() > looks
        };
        let best = search(&spec, &lp, [until; 2], known, &over, &mut judge);
        (values, best)
    }

    /// Haverly's pooling problem: a profit of 400.
    #[test]
    fn haverly_is_solved() {
        let most = SimplexOptions::default().max_iter;
        let (values, best) = run("haverly", usize::MAX, most, None);
        assert!((best.unwrap() + 400.0).abs() < 1e-3, "{best:?} {values:?}");
        assert_eq!(values, run("haverly", usize::MAX, most, None).0);
    }

    /// #2981: a linear program without an answer after there is a point does not lose it, nor
    /// does the end of the time. Each step and each number of pivots ends it in turn.
    #[test]
    fn the_best_point_is_kept_wherever_the_search_ends() {
        let most = SimplexOptions::default().max_iter;
        let ends = (0..12).map(|k| (k, most));
        let (mut with, mut without) = (0, 0);
        for (looks, max_iter) in ends.chain((0..40).map(|k| (usize::MAX, k))) {
            for known in [None, Some(0.0)] {
                let (values, best) = run("haverly", looks, max_iter, known);
                let least = values.iter().copied().reduce(f64::min);
                assert_eq!(best, least, "{looks} {max_iter} {known:?}");
                with += usize::from(best.is_some());
                without += usize::from(best.is_none());
            }
        }
        assert!(with > 40 && without > 0, "{with} {without}");
    }
}
