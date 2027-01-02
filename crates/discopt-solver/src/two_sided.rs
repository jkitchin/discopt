//! Points of a model whose products have two sides, by linear programs.
//!
//! Where every product is one of a column of one side and a column of the other, the model is an LP
//! once the columns of a side are held. So are the flows of a pooling problem with the mixtures held,
//! or those of a water network with its concentrations. A local solver for nonlinear models stops at
//! a point whose first-order conditions hold, and a pool without flow meets them whatever it would be
//! best used for: there are very many such points, most of them poor.
//!
//! This is a search over the held side alone. From values `b` of it:
//!
//! 1. the LP with `b` held gives the best `a` of all the rest, and its value;
//! 2. the LP of the model linearised at `(a, b)`, with `b` free in a trust region, gives the next `b`,
//!    which counts only if 1. is better for it (Fletcher and de la Maza 1989; on pooling problems,
//!    successive linear programming is as old as Lasdon et al. 1979);
//! 3. where the region has become small, some groups of held columns get other values (a pool another
//!    mixture) and it starts again from there, as a basin-hopping search does (Wales and Doye 1997).
//!
//! Both LPs have the same rows and columns, so each starts from the basis of the one before. A
//! column that an equation makes a product (`w = a b`, as the pq and tp forms of a pooling problem
//! have it) is written out first: `pooling_sppb5tp` of MINLPLib has 8991 columns and its LPs 1044.
//!
//! What it finds is a point, judged on the given model, and no bound. It pays where the relaxation is
//! exact or nearly so and only a point that says so is missing.

use crate::pounce_local::PounceLocal;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ConstraintSense, ModelRepr, VarType};
use discopt_core::lp::basis::Basis;
use discopt_core::lp::simplex::dual::{milp_lp_members, solve_lp_dual_routes_csc};
use discopt_core::lp::simplex::ExactFarkasNotNeeded;
use discopt_core::lp::simplex::{LpStatus, SimplexOptions, SparseCols};
use discopt_core::presolve::fbbt::fbbt_until;
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

/// Most products that are read, and the least that make this worth its time.
const PRODUCTS: usize = 50_000;
const LEAST: usize = 20;
/// The engine's infinity.
const INF: f64 = 1e20;
/// The part of the time for the first look at the tree, and the most for that and the search.
const ENDS: [f64; 2] = [0.4, 0.8];
/// The part of the time that the search has in any case.
const SURE: f64 = 0.15;
/// Entries of a row below this, in units of its largest one, are left out while searching.
/// Where a mixture just meets a limit the terms cancel, and what is left is rounding, in the
/// data too. With it a simplex method can go on for a minute on an LP that takes a tenth of a
/// second without. The LP of the point that is given back has them all.
const SMALL: f64 = 1e-7;
/// What a row may miss by where the held columns alone decide it, in units of 1 and of what they
/// add to it.
const NEARLY: f64 = 1e-6;
/// Most times that the search begins anew, where no gains came any more.
const TURNS: usize = 20;
/// Most starts of each.
const STARTS: usize = 12;
/// The part of its time after which no more of them follow, if there is a point.
const STARTING: f64 = 0.25;
/// The first radius of the trust region and the least, as a part of a column's range.
const FIRST: f64 = 0.2;
const LAST: f64 = 1e-4;
/// Most rounds of a search that is counted and not timed.
const ROUNDS: usize = 300;
/// A gain counts from this part of the value on.
const GAIN: f64 = 1e-7;
/// Most pivots of an LP, for each of its rows and columns.
const PIVOTS: usize = 10;
/// The longest that one LP may take.
const ONE: Duration = Duration::from_secs(5);

/// `linear + products`, each of a free and a held column, and a number.
#[derive(Clone, Default)]
struct Sum {
    linear: BTreeMap<usize, f64>,
    products: BTreeMap<(usize, usize), f64>,
    number: f64,
}

struct Row {
    sum: Sum,
    lo: f64,
    up: f64,
}

/// Held columns that are chosen together.
struct Group {
    /// `sum factor x = total` with factors above 0, or one column without such a row.
    members: Vec<(usize, f64)>,
    total: Option<f64>,
}

struct Form {
    /// To be made small.
    goal: Sum,
    rows: Vec<Row>,
    /// The ends of each column, and whether it is in the LPs.
    lo: Vec<f64>,
    up: Vec<f64>,
    held: Vec<bool>,
    /// Columns that are a sum of the others, which the LPs do without.
    defined: Vec<(usize, Sum)>,
    kept: Vec<usize>,
    groups: Vec<Group>,
}

/// A point by the columns of the model, without the defined ones, and its value.
#[derive(Clone)]
struct Point {
    value: f64,
    x: Vec<f64>,
}

fn read(
    model: &ModelRepr,
    deadline: Option<Instant>,
    body: discopt_core::expr::ExprId,
) -> Option<Sum> {
    let q = (model.arena).quadratic_form_until(body, 20 * PRODUCTS, deadline)?;
    Some(Sum {
        linear: (q.linear.iter().filter(|t| *t.1 != 0.0))
            .map(|(&j, &a)| (j, a))
            .collect(),
        products: (q.quadratic.iter().filter(|t| *t.1 != 0.0))
            .map(|(&k, &a)| (k, a))
            .collect(),
        number: q.constant,
    })
}

impl Form {
    fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Form> {
        let simple =
            |v: &discopt_core::expr::VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
        if !model.variables.iter().all(simple) {
            return None;
        }
        let sign = crate::benders::sign(model);
        let mut goal = read(model, deadline, model.objective)?;
        goal.scale(sign);
        let mut rows = Vec::with_capacity(model.constraints.len());
        let mut count = goal.products.len();
        for c in &model.constraints {
            let sum = read(model, deadline, c.body)?;
            count += sum.products.len();
            let rhs = c.rhs - sum.number;
            let (lo, up) = match c.sense {
                ConstraintSense::Le => (-INF, rhs),
                ConstraintSense::Ge => (rhs, INF),
                ConstraintSense::Eq => (rhs, rhs),
            };
            rows.push(Row {
                sum: Sum { number: 0.0, ..sum },
                lo,
                up,
            });
        }
        if !(LEAST..=PRODUCTS).contains(&count) {
            return None;
        }
        let n = model.n_vars;
        // With an end that the rows give a flow, most ends of its products say nothing more.
        let tight = fbbt_until(model, 5, 1e-6, deadline);
        let ends: Vec<(f64, f64)> = (model.variables.iter().zip(tight))
            .map(|(v, t)| {
                let (lo, up) = (v.lb[0].max(-INF), v.ub[0].min(INF));
                let room = |e: f64| 1e-9 * e.abs().max(1.0);
                let (a, b) = (t.lo - room(t.lo), t.hi + room(t.hi));
                if a <= b {
                    (lo.max(a), up.min(b))
                } else {
                    (lo, up)
                }
            })
            .collect();
        let mut form = Form {
            goal,
            rows,
            lo: ends.iter().map(|e| e.0).collect(),
            up: ends.iter().map(|e| e.1).collect(),
            held: vec![false; n],
            defined: Vec::new(),
            kept: Vec::new(),
            groups: Vec::new(),
        };
        form.sides()?;
        form.write_out();
        let gone: Vec<usize> = form.defined.iter().map(|d| d.0).collect();
        let mut stays = vec![true; n];
        gone.iter().for_each(|&j| stays[j] = false);
        form.kept = (0..n).filter(|&j| stays[j]).collect();
        form.group();
        Some(form)
    }

    /// Tell the two sides apart and put the free column of each product first.
    fn sides(&mut self) -> Option<()> {
        let n = self.lo.len();
        let mut near: Vec<Vec<usize>> = vec![Vec::new(); n];
        let all = self.rows.iter().map(|r| &r.sum).chain([&self.goal]);
        for &(i, j) in all.flat_map(|s| s.products.keys()) {
            if i == j {
                return None;
            }
            near[i].push(j);
            near[j].push(i);
        }
        // What an equation of such columns alone ties together is best held.
        let mut tied = vec![false; n];
        for r in &self.rows {
            let of_products = |j: &usize| !near[*j].is_empty();
            let own = r.sum.products.is_empty() && r.sum.linear.keys().all(of_products);
            if own && r.lo == r.up {
                r.sum.linear.keys().for_each(|&j| tied[j] = true);
            }
        }
        let mut side: Vec<Option<bool>> = vec![None; n];
        for first in 0..n {
            if near[first].is_empty() || side[first].is_some() {
                continue;
            }
            let (mut part, mut next) = (vec![first], 0);
            side[first] = Some(false);
            while let Some(&j) = part.get(next) {
                next += 1;
                let other = !side[j].expect("it has one");
                for &k in &near[j] {
                    match side[k] {
                        None => {
                            side[k] = Some(other);
                            part.push(k);
                        }
                        Some(s) if s != other => return None,
                        Some(_) => {}
                    }
                }
            }
            let rank = |s: bool| {
                let own = || part.iter().filter(|&&j| side[j] == Some(s));
                let bounded = own().all(|&j| self.up[j] - self.lo[j] < INF);
                let tied = own().filter(|&&j| tied[j]).count();
                // The smaller side, where nothing else tells.
                (bounded, tied, std::cmp::Reverse(own().count()))
            };
            let held = rank(true) > rank(false);
            if !rank(held).0 {
                return None;
            }
            part.iter()
                .for_each(|&j| self.held[j] = side[j] == Some(held));
        }
        let held = &self.held;
        for s in (self.rows.iter_mut().map(|r| &mut r.sum)).chain([&mut self.goal]) {
            s.products = (s.products.iter())
                .map(|(&(i, j), &a)| (if held[i] { (j, i) } else { (i, j) }, a))
                .collect();
        }
        Some(())
    }

    /// Take out each column that an equation with no other linear term makes a sum of products.
    fn write_out(&mut self) {
        let n = self.lo.len();
        let mut factor = vec![false; n];
        for s in self.rows.iter().map(|r| &r.sum).chain([&self.goal]) {
            s.products
                .keys()
                .for_each(|&(i, j)| (factor[i], factor[j]) = (true, true));
        }
        // What a row without negative terms leaves a column at most.
        let mut given = vec![f64::INFINITY; n];
        for r in self.rows.iter().filter(|r| r.up < INF) {
            let linear = r
                .sum
                .linear
                .iter()
                .all(|(&j, &a)| a > 0.0 && self.lo[j] >= 0.0);
            if linear && r.sum.products.is_empty() {
                for (&j, a) in &r.sum.linear {
                    given[j] = given[j].min(r.up / a);
                }
            }
        }
        let mut as_sum: HashMap<usize, Sum> = HashMap::new();
        let mut rows = Vec::new();
        for r in std::mem::take(&mut self.rows) {
            let one = (r.sum.linear.iter().next()).filter(|_| r.sum.linear.len() == 1);
            let one = one.map(|(&w, &a)| (w, a));
            match one {
                Some((w, a))
                    if r.lo == r.up
                        && !r.sum.products.is_empty()
                        && !factor[w]
                        && !as_sum.contains_key(&w) =>
                {
                    let mut of = Sum {
                        linear: BTreeMap::new(),
                        products: r.sum.products,
                        number: -r.lo,
                    };
                    of.scale(-1.0 / a);
                    let (lo, up) = of.range(&self.lo, &self.up);
                    let room = |e: f64| 1e-8 * e.abs().max(1.0);
                    if lo < self.lo[w] - room(self.lo[w])
                        || up.min(given[w]) > self.up[w] + room(self.up[w])
                    {
                        let number = of.number;
                        rows.push(Row {
                            sum: Sum {
                                number: 0.0,
                                ..of.clone()
                            },
                            lo: if self.lo[w] > -INF {
                                self.lo[w] - number
                            } else {
                                -INF
                            },
                            up: if self.up[w] < INF {
                                self.up[w] - number
                            } else {
                                INF
                            },
                        });
                    }
                    as_sum.insert(w, of);
                }
                _ => rows.push(r),
            }
        }
        for r in &mut rows {
            r.sum.replace(&as_sum);
            let number = std::mem::take(&mut r.sum.number);
            r.lo = if r.lo > -INF { r.lo - number } else { r.lo };
            r.up = if r.up < INF { r.up - number } else { r.up };
        }
        self.goal.replace(&as_sum);
        self.rows = rows;
        self.defined = as_sum.into_iter().collect();
        self.defined.sort_by_key(|d| d.0);
    }

    fn group(&mut self) {
        let mut of = vec![false; self.lo.len()];
        for r in &self.rows {
            let own = |t: (&usize, &f64)| self.held[*t.0] && *t.1 > 0.0 && self.lo[*t.0] >= 0.0;
            let whole = r.sum.products.is_empty()
                && r.lo == r.up
                && r.lo > 0.0
                && r.sum.linear.iter().all(own)
                && !r.sum.linear.keys().any(|&j| of[j]);
            if whole {
                r.sum.linear.keys().for_each(|&j| of[j] = true);
                self.groups.push(Group {
                    members: r.sum.linear.iter().map(|(&j, &a)| (j, a)).collect(),
                    total: Some(r.lo),
                });
            }
        }
        for &j in self.kept.iter().filter(|&&j| self.held[j] && !of[j]) {
            self.groups.push(Group {
                members: vec![(j, 1.0)],
                total: None,
            });
        }
    }

    /// Held columns that are at an end but for the tolerance of an LP, put there: a factor of 1e-15
    /// is none to have in the next one.
    fn tidy(&self, x: &mut [f64]) {
        for g in &self.groups {
            for &(j, _) in &g.members {
                let near = 1e-7 * (self.up[j] - self.lo[j]);
                x[j] = match x[j] {
                    v if v - self.lo[j] < near => self.lo[j],
                    v if self.up[j] - v < near => self.up[j],
                    v => v,
                };
            }
            if let Some(total) = g.total {
                let sum: f64 = g.members.iter().map(|&(j, a)| a * x[j]).sum();
                if sum > 0.0 {
                    g.members.iter().for_each(|&(j, _)| x[j] *= total / sum);
                }
            }
        }
    }

    /// `x` with the defined columns.
    fn whole(&self, x: &[f64]) -> Vec<f64> {
        let mut out = x.to_vec();
        for (w, of) in &self.defined {
            out[*w] = of.at(x).clamp(self.lo[*w], self.up[*w]);
        }
        out
    }
}

impl Sum {
    fn scale(&mut self, k: f64) {
        self.linear.values_mut().for_each(|a| *a *= k);
        self.products.values_mut().for_each(|a| *a *= k);
        self.number *= k;
    }

    fn at(&self, x: &[f64]) -> f64 {
        let linear: f64 = self.linear.iter().map(|(&j, a)| a * x[j]).sum();
        let products = self.products.iter().map(|(&(i, j), a)| a * x[i] * x[j]);
        linear + products.sum::<f64>() + self.number
    }

    /// Put sums in the place of columns.
    fn replace(&mut self, by: &HashMap<usize, Sum>) {
        let out: Vec<usize> = self
            .linear
            .keys()
            .copied()
            .filter(|j| by.contains_key(j))
            .collect();
        for w in out {
            let a = self.linear.remove(&w).expect("it is there");
            let of = &by[&w];
            for (&k, b) in &of.products {
                *self.products.entry(k).or_default() += a * b;
            }
            self.number += a * of.number;
        }
    }

    /// The ends of the products over the boxes of their columns.
    fn range(&self, lo: &[f64], up: &[f64]) -> (f64, f64) {
        let (mut l, mut u) = (self.number, self.number);
        for (&(i, j), a) in &self.products {
            let ends = [lo[i], up[i]].map(|x| {
                [lo[j], up[j]].map(|y| if x == 0.0 || y == 0.0 { 0.0 } else { a * x * y })
            });
            let ends = ends.concat();
            l += ends.iter().copied().fold(f64::INFINITY, f64::min);
            u += ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
        (
            if l <= -INF { f64::NEG_INFINITY } else { l },
            if u >= INF { f64::INFINITY } else { u },
        )
    }
}

/// The LPs of a form: a column for each that is free, and for each held one what it goes up and
/// what it goes down from where it is. So the basis of the LP with the held ones where they are is
/// one of a feasible point of the other LP, too.
struct Lps<'a> {
    form: &'a Form,
    /// The position of a free column, and that of a held one after all of these.
    at: Vec<usize>,
    /// How many there are.
    free: usize,
    held: Vec<usize>,
    end: Option<Instant>,
    /// What is no entry of a row, in units of its largest one.
    small: f64,
    solves: usize,
}

/// A point, and the basis of its LP.
type Based = (Point, Basis);

impl<'a> Lps<'a> {
    fn of(form: &'a Form, end: Option<Instant>) -> Self {
        let mut at = vec![usize::MAX; form.lo.len()];
        let (held, free): (Vec<usize>, Vec<usize>) = form.kept.iter().partition(|&&j| form.held[j]);
        for side in [&free, &held] {
            side.iter().enumerate().for_each(|(k, &j)| at[j] = k);
        }
        Lps {
            form,
            at,
            free: free.len(),
            held,
            end,
            small: SMALL,
            solves: 0,
        }
    }

    /// The best point with the held columns where they are in `x`.
    fn hold(&mut self, x: &[f64], start: Option<&Basis>) -> Option<Based> {
        self.solve(x, 0.0, start)
    }

    /// The best point of the model linearised at the one given, with the held columns no further
    /// from there than `radius` times their range.
    fn step(&mut self, from: &Based, radius: f64) -> Option<Based> {
        self.solve(&from.0.x, radius, Some(&from.1))
    }

    fn solve(&mut self, x: &[f64], radius: f64, start: Option<&Basis>) -> Option<Based> {
        let form = self.form;
        let (f, h, m) = (self.free, self.held.len(), form.rows.len());
        let n = f + 2 * h;
        let mut columns: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n + m];
        let (mut value, mut met) = (vec![0.0; f + h], Vec::new());
        // The sum with its products as tangents, and the number that the held columns make of it.
        let tangent = |s: &Sum, value: &mut Vec<f64>, met: &mut Vec<usize>| -> f64 {
            let mut number = 0.0;
            let mut add = |k: usize, a: f64| {
                if value[k] == 0.0 {
                    met.push(k);
                }
                value[k] += a;
            };
            for (&j, &a) in &s.linear {
                if form.held[j] {
                    number += a * x[j];
                    add(f + self.at[j], a);
                } else {
                    add(self.at[j], a);
                }
            }
            for (&(i, j), &a) in &s.products {
                if x[j] != 0.0 {
                    add(self.at[i], a * x[j]);
                }
                // Also where they are held: a basis that has them is one still.
                if x[i] != 0.0 {
                    add(f + self.at[j], a * x[i]);
                }
            }
            number
        };
        let (mut l, mut u) = (vec![0.0; n + m], vec![0.0; n + m]);
        for &j in form.kept.iter().filter(|&&j| !form.held[j]) {
            (l[self.at[j]], u[self.at[j]]) = (form.lo[j], form.up[j]);
        }
        for (k, &j) in self.held.iter().enumerate() {
            let r = radius * (form.up[j] - form.lo[j]);
            u[f + k] = r.min(form.up[j] - x[j]).max(0.0);
            u[f + h + k] = r.min(x[j] - form.lo[j]).max(0.0);
        }
        for (i, r) in form.rows.iter().enumerate() {
            let number = tangent(&r.sum, &mut value, &mut met);
            let largest = met.iter().fold(0.0f64, |t, &k| t.max(value[k].abs()));
            // The least and the most that the columns can make of the row.
            let (mut least, mut most) = (0.0, 0.0);
            for k in met.drain(..) {
                let a = std::mem::take(&mut value[k]);
                if a.abs() <= self.small * largest {
                    continue;
                }
                columns[k].push((i, a));
                let (mut p, mut q) = (a * l[k], a * u[k]);
                if k >= f {
                    columns[h + k].push((i, -a));
                    (p, q) = (-a * u[h + k], q);
                }
                least += p.min(q);
                most += p.max(q);
            }
            columns[n + i].push((i, -1.0));
            // Held columns meet a row of their own by the LP that gave them, to its tolerance,
            // and what is left of a row without them can miss by as little.
            let (mut lo, mut up) = (r.lo - number, r.up - number);
            let room = NEARLY * number.abs().max(1.0);
            if lo > most + room || up < least - room {
                return None;
            }
            (lo, up) = (lo.min(most), up.max(least));
            l[n + i] = if r.lo <= -INF { -INF } else { lo };
            u[n + i] = if r.up >= INF { INF } else { up };
        }
        let mut c = vec![0.0; n + m];
        let number = tangent(&form.goal, &mut value, &mut met) + form.goal.number;
        for k in met.drain(..) {
            c[k] = std::mem::take(&mut value[k]);
            if k >= f {
                c[h + k] = -c[k];
            }
        }
        let (mut ptr, mut index, mut number_of) = (vec![0], Vec::new(), Vec::new());
        for column in columns {
            for (i, a) in column {
                index.push(i);
                number_of.push(a);
            }
            ptr.push(index.len());
        }
        let now = Instant::now();
        let most = now.checked_add(clock::budget(ONE));
        let mut opts = SimplexOptions {
            deadline: self.end.into_iter().chain(most).min(),
            max_iter: PIVOTS * (n + m),
            ..SimplexOptions::default()
        };
        milp_lp_members(&mut opts);
        let _no_proof = ExactFarkasNotNeeded::enter();
        self.solves += 1;
        let (a, b) = (SparseCols::from_csc(ptr, index, number_of), vec![0.0; m]);
        let s = solve_lp_dual_routes_csc(&a, m, n + m, &c, &l, &u, &b, start, &opts)?;
        if s.status != LpStatus::Optimal {
            return None;
        }
        let mut out = vec![0.0; form.lo.len()];
        for &j in form.kept.iter().filter(|&&j| !form.held[j]) {
            out[j] = s.x[self.at[j]].clamp(form.lo[j], form.up[j]);
        }
        for (k, &j) in self.held.iter().enumerate() {
            let to = x[j] + s.x[f + k] - s.x[f + h + k];
            out[j] = to.clamp(form.lo[j], form.up[j]);
        }
        let point = Point {
            value: s.obj + number,
            x: out,
        };
        Some((point, s.basis))
    }

    fn late(&self) -> bool {
        clock::over(self.end)
    }

    /// The best point that steps lead to from the held columns of `x`.
    /// It ends early where its next steps hope for no value below `than`.
    fn descend(&mut self, x: &[f64], start: Option<&Basis>, than: f64) -> Option<Based> {
        let mut x = x.to_vec();
        self.form.tidy(&mut x);
        let mut best = self.hold(&x, start)?;
        let mut radius = FIRST;
        while radius > LAST && !self.late() {
            let Some(mut step) = self.step(&best, radius) else {
                radius /= 3.0;
                continue;
            };
            let value = best.0.value;
            let hoped = value - step.0.value;
            // What a step hopes for is mostly far more than the steps after it get.
            if step.0.value > than {
                break;
            }
            self.form.tidy(&mut step.0.x);
            let next = (hoped > 0.0)
                .then(|| self.hold(&step.0.x, Some(&step.1)))
                .flatten();
            match next {
                Some(next) if next.0.value < value - GAIN * value.abs().max(1.0) => {
                    if value - next.0.value > 0.5 * hoped {
                        radius = (1.5 * radius).min(0.5);
                    }
                    best = next;
                }
                _ => radius /= 3.0,
            }
        }
        Some(best)
    }
}

/// SplitMix64 (Steele, Lea and Flood 2014).
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }
    fn exponential(&mut self) -> f64 {
        -(1.0 - self.unit()).ln()
    }
}

/// How a group gets other values.
#[derive(Clone, Copy)]
enum Kick {
    /// Any.
    New,
    /// Those it has, each times a number.
    Near,
    /// Two of its columns alone.
    Few,
    /// A step towards one of them.
    Toward,
}

const KICKS: [Kick; 4] = [Kick::New, Kick::Near, Kick::Few, Kick::Toward];

impl Form {
    /// Each member of the group has the same part of the total, and a column alone is halfway.
    fn equal(&self, group: &Group, x: &mut [f64]) {
        for &(j, a) in &group.members {
            let to = match group.total {
                Some(total) => total / (a * group.members.len() as f64),
                None => 0.5 * (self.lo[j] + self.up[j]),
            };
            x[j] = to.clamp(self.lo[j], self.up[j]);
        }
    }

    fn kick(&self, r: &mut Rng, kind: Kick, group: &Group, x: &mut [f64]) {
        let Some(total) = group.total else {
            let j = group.members[0].0;
            let (lo, up) = (self.lo[j], self.up[j]);
            let to = lo + r.unit() * (up - lo);
            x[j] = match kind {
                Kick::New => to,
                Kick::Near => (x[j] + 0.1 * (to - x[j])).clamp(lo, up),
                Kick::Few if r.unit() < 0.5 => lo,
                Kick::Few => up,
                Kick::Toward => x[j] + r.unit() * (to - x[j]),
            };
            return;
        };
        // By the part of the total that each has.
        let mut part: Vec<f64> = (group.members.iter())
            .map(|&(j, a)| a * x[j] / total)
            .collect();
        let pick = r.below(part.len());
        match kind {
            Kick::New => part.iter_mut().for_each(|p| *p = r.exponential().powi(3)),
            Kick::Near => part
                .iter_mut()
                .for_each(|p| *p = *p * 2.0 * r.exponential() + 0.02 * r.exponential().powi(2)),
            Kick::Few => {
                part.fill(0.0);
                part[pick] = 0.1 + r.unit();
                part[r.below(group.members.len())] += 0.1 + r.unit();
            }
            Kick::Toward => {
                let by = r.unit();
                part.iter_mut().for_each(|p| *p *= 1.0 - by);
                part[pick] += by;
            }
        }
        let sum: f64 = part.iter().sum();
        if sum > 0.0 {
            for (&(j, a), p) in group.members.iter().zip(&part) {
                let p = if p / sum < 1e-4 { 0.0 } else { p / sum };
                x[j] = (p * total / a).clamp(self.lo[j], self.up[j]);
            }
        }
    }
}

/// `model` by points of [`Form`], after one of `look`, which has the bound: its root. `None` where
/// the products have no two sides.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
    look: impl Fn(&ModelRepr, &SolveOptions, &mut PounceLocal) -> Option<Solution>,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.two_sided || hooked {
        return None;
    }
    let started = Instant::now();
    let [look_ends, search_ends] = match opts.time_limit {
        Some(limit) => ENDS.map(|part| Some(clock::budget(limit.mul_f64(part)))),
        None => [None, None],
    };
    let end = |t: Option<Duration>| t.and_then(|t| started.checked_add(t));
    let form = Form::of(model, end(look_ends))?;
    let part = discopt_core::debug::within("points by linear programs");
    let inner = SolveOptions {
        time_limit: look_ends,
        max_nodes: 1,
        log: None,
        first_point: None,
        memory: None,
        ..opts.clone()
    };
    let mut found = look(model, &inner, local)?;
    if matches!(found.status, SolveStatus::Optimal | SolveStatus::Infeasible) {
        return Some(found);
    }
    found.status = SolveStatus::Unresolved;
    let sign = crate::benders::sign(model);
    let bound = found.bound.map_or(f64::NEG_INFINITY, |b| sign * b);
    let first_value = found.objective.map_or(f64::INFINITY, |v| sign * v);
    let mut lps = Lps::of(&form, end(search_ends));
    let mut r = Rng(1);
    let mut from = vec![0.0; model.n_vars];
    for &j in &form.kept {
        from[j] = 0.0f64.clamp(form.lo[j], form.up[j]);
    }
    let all_new = |r: &mut Rng, x: &mut Vec<f64>| {
        (form.groups.iter()).for_each(|g| form.kick(r, Kick::New, g, x));
    };
    let closed = |v: f64| bound > f64::NEG_INFINITY && crate::benders::near(v, bound.min(v), opts);
    let say = |v: f64, rounds: usize| {
        if let Some(log) = &opts.log {
            log.line(&format!(
                "points by linear programs: {:.9} after {rounds} rounds, bound {:.9}",
                sign * v,
                sign * bound
            ));
        }
    };
    let mut judge = Judge {
        check: PointCheck::new(model).ok()?,
        sign,
        best: None,
    };
    let counted = clock::is_deterministic() || opts.time_limit.is_none();
    let given = found.x.as_ref().or(opts.start.as_ref());
    let given = given.filter(|x| x.iter().all(|v| v.is_finite()));
    let (mut rounds, mut told) = (0, Instant::now());
    for turn in 0..TURNS {
        if lps.late()
            || judge
                .best
                .as_ref()
                .is_some_and(|b| closed(sign * b.objective))
        {
            break;
        }
        // From where nothing flows through a pool no step shows what another mixture would give,
        // and a point of the root is mostly one of those. So there are more starts: equal shares,
        // and new ones.
        let begun = Instant::now();
        let long = |part: f64| {
            let all = end(search_ends).map(|e| e.saturating_duration_since(begun));
            all.is_some_and(|all| begun.elapsed() > all.mul_f64(part))
        };
        let mut best: Option<Based> = None;
        for k in 0..STARTS {
            if lps.late() || best.is_some() && long(STARTING) {
                break;
            }
            match (turn, k, given) {
                (0, 0, Some(x)) => from.copy_from_slice(x),
                (0, 0 | 1, _) => (form.groups.iter()).for_each(|g| form.equal(g, &mut from)),
                _ => all_new(&mut r, &mut from),
            }
            let next = lps.descend(&from, None, f64::INFINITY);
            let next = next.and_then(|next| judge.true_to(&form, &mut lps, next));
            best = (best.into_iter().chain(next)).min_by(|a, b| a.0.value.total_cmp(&b.0.value));
        }
        let Some(mut best) = best else {
            break;
        };
        say(best.0.value, rounds);
        let (mut here, first) = (best.clone(), rounds);
        let mut weight = [1.0; KICKS.len()];
        let mut gained = Instant::now();
        // It goes on while gains still come: the last one in the later half of its time.
        let least = opts.time_limit.unwrap_or_default().mul_f64(SURE);
        let stale = |gained: Instant| {
            let spent = begun.elapsed();
            spent > least && gained.duration_since(begun) * 2 < spent
        };
        while !closed(best.0.value) && !lps.late() {
            let over = match counted {
                true => rounds - first >= ROUNDS,
                false => stale(gained),
            };
            if over {
                break;
            }
            rounds += 1;
            let mut at = r.unit() * weight.iter().sum::<f64>();
            let kind = (0..KICKS.len() - 1)
                .find(|&k| {
                    at -= weight[k];
                    at < 0.0
                })
                .unwrap_or(KICKS.len() - 1);
            let mut x = here.0.x.clone();
            for _ in 0..[1, 1, 1, 2, 2, 3][r.below(6)] {
                let g = &form.groups[r.below(form.groups.len())];
                form.kick(&mut r, KICKS[kind], g, &mut x);
            }
            let Some(mut next) = lps.descend(&x, Some(&here.1), here.0.value) else {
                continue;
            };
            let size = best.0.value.abs().max(1.0);
            let better = |v: f64| v < best.0.value - GAIN * size;
            if better(next.0.value) {
                // Only what the model takes is better.
                let Some(of) = judge.true_to(&form, &mut lps, next) else {
                    continue;
                };
                next = of;
            }
            if better(next.0.value) {
                weight[kind] += 1.0;
                (best, here, gained) = (next.clone(), next, Instant::now());
                if told.elapsed() > Duration::from_secs(5) {
                    say(best.0.value, rounds);
                    told = gained;
                }
            } else if next.0.value < here.0.value + 3e-5 * size * r.exponential() {
                here = next;
            } else if r.unit() < 0.01 {
                here = best.clone();
            }
        }
        say(best.0.value, rounds);
        if counted {
            break;
        }
    }
    drop(part);
    if let Some(p) = judge.best.filter(|p| sign * p.objective < first_value) {
        found.local_improvements += 1;
        if closed(sign * p.objective) {
            found.status = SolveStatus::Optimal;
        }
        (found.x, found.objective) = (Some(p.x), Some(p.objective));
    }
    Some(found)
}

/// What the model says of the points, and the best one that it takes.
struct Judge<'a> {
    check: PointCheck<'a>,
    /// Of the objective where it is to be made small.
    sign: f64,
    best: Option<CheckedPoint>,
}

impl Judge<'_> {
    /// `at`, or with the same held columns the point of an LP with more of the small entries, the
    /// first that the model takes.
    fn true_to(&mut self, form: &Form, lps: &mut Lps, at: Based) -> Option<Based> {
        let mut next = Some(at);
        for small in [1e-9, 1e-11, 0.0] {
            let Some(at) = next else {
                break;
            };
            if let Ok(p) = self.check.check(&form.whole(&at.0.x)) {
                let less = |b: &CheckedPoint| self.sign * p.objective < self.sign * b.objective;
                if self.best.as_ref().is_none_or(less) {
                    self.best = Some(p);
                }
                return Some(at);
            }
            lps.small = small;
            next = lps.hold(&at.0.x, Some(&at.1));
            lps.small = SMALL;
        }
        let at = next?;
        self.check.check(&form.whole(&at.0.x)).ok().map(|_| at)
    }
}

#[cfg(test)]
#[path = "two_sided_tests.rs"]
mod tests;
