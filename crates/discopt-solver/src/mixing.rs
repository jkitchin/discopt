//! Concentrations of a mixing network as shares of its supplies.
//!
//! Where streams meet, each of their concentrations mixes by the same amounts:
//!
//! ```text
//! N c_q = sum_p F_p c_pq + sum_s F_s k_sq     for every quality q,     N = sum_p F_p + sum_s F_s
//! ```
//!
//! with the concentrations `k_s` of the supplies. A model of such a network has a product of a flow
//! and a concentration for each quality, and a relaxation takes each of them alone. But what has
//! been mixed of supplies lies in their convex hull: `c = k_0 + sum_i (k_i - k_0) y_i` with shares
//! `y_i >= 0` that add up to at most 1, and the shares mix as the concentrations do. So one set of
//! equations for the shares stands for those of all qualities. With two supplies one share is all
//! there is, whatever the number of qualities.
//!
//! *Why it holds.* By induction over the equations, which have to have an order: what a place holds
//! is a sum of what it is made of, with weights that are not negative. Where a place loses some of
//! what it held, the weight of the rest is `stock - what goes`. That is not negative where nothing
//! goes in while something goes out, by the 0/1 variables that open the two, as then one of them is 0:
//! either the stock stays, or the rest is all that `N` is. A place that holds nothing (`N = 0`) may
//! have any concentration in the model. It gets one of the hull here, and every row that reads it is
//! shown to hold for all of these ([`Net::free_when_empty`]). So the smaller model has a point for
//! each point of the given one, with the same flows and the same value, and the other way round.
//!
//! *Limits of a delivery.* `b = 1` opens a flow `f` and asks for `c <= u`. Then `c f <= u f` holds
//! for the amounts, also where `b` is a fraction, and the relaxation has these products already.
//!
//! With the supplies themselves as columns this is the pq-formulation of a pooling problem
//! (Tawarmalani and Sahinidis 2002), and for a model with tanks over time the amounts by source that
//! Lotero et al. (2016) add to the blending problem. Both write another model. Here it is read off
//! the one that is given.

use crate::blocks::Writer;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{BinOp, ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};
use discopt_core::presolve::fbbt::{fbbt_until, Interval};
use discopt_core::presolve::probing::probe_binary_vars_until;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Most products that are read, and most shares of a place.
const PRODUCTS: usize = 50_000;
const SHARES: usize = 8;
/// The least number of equations that are products.
const LEAST: usize = 3;
/// Two numbers of the data are the same.
const SAME: f64 = 1e-9;
/// A place with less in it is empty.
const EMPTY: f64 = 1e-7;

/// `sum a x + sum a f c (sense) rhs`.
struct Row {
    linear: Vec<(usize, f64)>,
    products: Vec<(usize, usize, f64)>,
    sense: ConstraintSense,
    rhs: f64,
}

/// What flows into an equation with one concentration: what a place held, or a supply.
struct Inflow {
    from: From,
    /// What comes, and what is taken from it before.
    plus: Vec<(usize, f64)>,
    minus: Vec<(usize, f64)>,
    /// An amount that is a number.
    fixed: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum From {
    Place(usize),
    Supply(usize),
}

/// An equation of a quality, by its row, and what it has for each flow.
type Factors = (usize, BTreeMap<usize, f64>);

/// The equation of a place.
struct Mix {
    place: usize,
    /// `N`, with factors above 0.
    own: Vec<(usize, f64)>,
    inflows: Vec<Inflow>,
}

/// Places that equations join, and the concentrations that they have.
struct Family {
    /// The concentration of a quality at a place.
    columns: Vec<Vec<usize>>,
    supplies: Vec<Vec<f64>>,
    /// In an order in which each needs only those before it.
    mixes: Vec<Mix>,
    /// `c_q = base[q] + sum_i slope[q][i] y_i`, and the shares of each supply.
    base: Vec<f64>,
    slope: Vec<Vec<f64>>,
    shares: Vec<Vec<f64>>,
    /// The ends of the shares at a place.
    ends: Vec<Vec<(f64, f64)>>,
}

/// A model with shares in place of concentrations.
pub(crate) struct Mixed {
    pub(crate) model: ModelRepr,
    /// The column there of each column that stays, and of the shares of each place.
    at: BTreeMap<usize, usize>,
    shares: Vec<Vec<Vec<usize>>>,
    families: Vec<Family>,
    given: usize,
    /// For the log.
    pub(crate) columns: (usize, usize),
    pub(crate) products: (usize, usize),
}

struct Net<'a> {
    model: &'a ModelRepr,
    rows: Vec<Row>,
    ends: Vec<Interval>,
    /// `f > 0` only with this 0/1 variable at 1; and the flows that are above 0 when it is.
    opener: HashMap<usize, usize>,
    opened: HashMap<usize, Vec<usize>>,
    /// Pairs of 0/1 variables that are not 1 together.
    apart: HashSet<(usize, usize)>,
    concentrations: HashSet<usize>,
    /// The rows that read a column.
    reads: Vec<Vec<usize>>,
}

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME * a.abs().max(b.abs()).max(1.0)
}

impl<'a> Net<'a> {
    fn of(model: &'a ModelRepr, deadline: Option<Instant>) -> Option<Self> {
        let mut rows = Vec::with_capacity(model.constraints.len());
        let (mut products, mut mixing) = (0, 0);
        for c in &model.constraints {
            if clock::over(deadline) {
                return None;
            }
            let q = model
                .arena
                .quadratic_form_until(c.body, PRODUCTS, deadline)?;
            let linear = q.linear.iter().filter(|t| *t.1 != 0.0);
            let linear: Vec<(usize, f64)> = linear.map(|(&j, &a)| (j, a)).collect();
            let product = q.quadratic.iter().filter(|t| *t.1 != 0.0);
            let product: Vec<_> = product.map(|(&(i, j), &a)| (i, j, a)).collect();
            if product.iter().any(|p| p.0 == p.1) {
                return None;
            }
            products += product.len();
            mixing += usize::from(!product.is_empty() && c.sense == ConstraintSense::Eq);
            if products > PRODUCTS {
                return None;
            }
            rows.push(Row {
                linear,
                products: product,
                sense: c.sense,
                rhs: c.rhs - q.constant,
            });
        }
        if mixing < LEAST {
            return None;
        }
        let mut net = Net {
            model,
            rows,
            ends: Vec::new(),
            opener: HashMap::new(),
            opened: HashMap::new(),
            apart: HashSet::new(),
            concentrations: HashSet::new(),
            reads: vec![Vec::new(); model.n_vars],
        };
        net.sides()?;
        for (i, r) in net.rows.iter().enumerate() {
            net.concentrations.extend(r.products.iter().map(|t| t.1));
            let all = r.linear.iter().map(|t| t.0);
            for j in all.chain(r.products.iter().flat_map(|t| [t.0, t.1])) {
                if net.reads[j].last() != Some(&i) {
                    net.reads[j].push(i);
                }
            }
        }
        net.switches();
        net.ends = fbbt_until(model, 20, 1e-6, deadline);
        if net
            .model
            .variables
            .iter()
            .any(|v| v.var_type == VarType::Binary)
        {
            net.ends = probe_binary_vars_until(model, &net.ends, deadline).tightened_bounds;
        }
        (!clock::over(deadline)).then_some(net)
    }

    /// Put the flow of each product first. A flow is in an equation that is linear, and a
    /// concentration in none.
    fn sides(&mut self) -> Option<()> {
        let n = self.model.n_vars;
        let mut near: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut balanced = vec![false; n];
        for r in &self.rows {
            for &(i, j, _) in &r.products {
                near[i].push(j);
                near[j].push(i);
            }
            if r.products.is_empty() && r.sense == ConstraintSense::Eq {
                r.linear.iter().for_each(|t| balanced[t.0] = true);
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
            let none_is_balanced =
                |s: bool| !part.iter().any(|&j| side[j] == Some(s) && balanced[j]);
            // `true` is for a concentration.
            match (none_is_balanced(false), none_is_balanced(true)) {
                (false, true) => {}
                (true, false) => part.iter().for_each(|&j| side[j] = side[j].map(|s| !s)),
                _ => return None,
            }
        }
        for r in &mut self.rows {
            for p in &mut r.products {
                if side[p.0] == Some(true) {
                    *p = (p.1, p.0, p.2);
                }
            }
        }
        Some(())
    }

    /// Read what the 0/1 variables open, and which of them exclude each other.
    fn switches(&mut self) {
        let binary = |j: usize| {
            let v = &self.model.variables[j];
            v.var_type == VarType::Binary && v.lb[0] >= 0.0 && v.ub[0] <= 1.0
        };
        for r in self.rows.iter().filter(|r| r.products.is_empty()) {
            let sign = match r.sense {
                ConstraintSense::Le => 1.0,
                ConstraintSense::Ge => -1.0,
                ConstraintSense::Eq => continue,
            };
            let rhs = sign * r.rhs;
            if let [a, b] = r.linear[..] {
                let (z, f) = if binary(a.0) { (a, b) } else { (b, a) };
                if binary(z.0) && !binary(f.0) && self.model.variables[f.0].lb[0] >= 0.0 {
                    let (z, f) = ((z.0, sign * z.1), (f.0, sign * f.1));
                    if f.1 > 0.0 && rhs <= 0.0 {
                        // `f <= cap z`
                        self.opener.insert(f.0, z.0);
                    } else if f.1 < 0.0 && z.1 > rhs {
                        // `least z <= f`, with the least amount above 0
                        self.opened.entry(z.0).or_default().push(f.0);
                    }
                    continue;
                }
            }
            if r.linear.len() <= 50 && r.linear.iter().all(|&(j, a)| binary(j) && sign * a > 0.0) {
                for (k, a) in r.linear.iter().enumerate() {
                    for b in &r.linear[..k] {
                        if sign * (a.1 + b.1) > rhs + SAME {
                            self.apart.insert(pair(a.0, b.0));
                        }
                    }
                }
            }
        }
    }

    fn is_zero(&self, j: usize) -> bool {
        self.ends[j].lo == 0.0 && self.ends[j].hi == 0.0
    }

    /// Whether one of the two flows is 0 at every point.
    fn exclude(&self, f: usize, g: usize) -> bool {
        let open = |f: usize| self.opener.get(&f);
        self.is_zero(f)
            || self.is_zero(g)
            || (open(f).zip(open(g))).is_some_and(|(&a, &b)| self.apart.contains(&pair(a, b)))
    }

    fn families(&self) -> Option<Vec<Family>> {
        // The flows that a concentration is multiplied by tell its place.
        let mut flows: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for r in &self.rows {
            for &(f, c, _) in &r.products {
                flows.entry(c).or_default().insert(f);
            }
        }
        let fits = |&c: &usize| self.model.variables[c].var_type == VarType::Continuous;
        if !flows.keys().all(fits) || flows.values().flatten().any(|&f| self.ends[f].lo < 0.0) {
            return None;
        }
        // A quality is what equations join.
        let equations: Vec<usize> = (0..self.rows.len())
            .filter(|&i| !self.rows[i].products.is_empty())
            .filter(|&i| self.rows[i].sense == ConstraintSense::Eq)
            .collect();
        let mut up: BTreeMap<usize, usize> = flows.keys().map(|&c| (c, c)).collect();
        fn root(up: &mut BTreeMap<usize, usize>, mut c: usize) -> usize {
            while up[&c] != c {
                let above = up[&up[&c]];
                up.insert(c, above);
                c = above;
            }
            c
        }
        for &i in &equations {
            let p = &self.rows[i].products;
            for t in &p[1..] {
                let (a, b) = (root(&mut up, p[0].1), root(&mut up, t.1));
                up.insert(a, b);
            }
        }
        // Qualities at the same places are of one family.
        let mut qualities: BTreeMap<usize, BTreeMap<&BTreeSet<usize>, usize>> = BTreeMap::new();
        for (&c, of) in &flows {
            let q = root(&mut up, c);
            if qualities.entry(q).or_default().insert(of, c).is_some() {
                return None; // two places that no flow tells apart
            }
        }
        let mut alike: BTreeMap<Vec<&BTreeSet<usize>>, Vec<usize>> = BTreeMap::new();
        for (&q, places) in &qualities {
            let key = places.keys().copied().collect();
            alike.entry(key).or_default().push(q);
        }
        let mut of_quality: HashMap<usize, Vec<usize>> = HashMap::new();
        for &i in &equations {
            let q = root(&mut up, self.rows[i].products[0].1);
            of_quality.entry(q).or_default().push(i);
        }
        let mut out = Vec::new();
        for (places, members) in alike {
            let columns: Vec<Vec<usize>> = (members.iter())
                .map(|q| places.iter().map(|p| qualities[q][p]).collect())
                .collect();
            let rows: Option<Vec<&Vec<usize>>> =
                members.iter().map(|q| of_quality.get(q)).collect();
            out.push(self.family(columns, rows?)?);
        }
        Some(out)
    }

    /// The family of these `columns`, by quality and place, with the equations of each quality.
    fn family(&self, columns: Vec<Vec<usize>>, rows: Vec<&Vec<usize>>) -> Option<Family> {
        let places = columns[0].len();
        if rows.iter().any(|r| r.len() != places) {
            return None; // one that is not mixed of anything, or that two equations give
        }
        // The equations of all qualities for one place, by their flows and places.
        let mut groups: BTreeMap<Vec<(usize, usize)>, Vec<Factors>> = BTreeMap::new();
        for (q, of) in rows.iter().enumerate() {
            let at: HashMap<usize, usize> = (columns[q].iter().enumerate())
                .map(|(p, &c)| (c, p))
                .collect();
            for &i in *of {
                let products = self.rows[i].products.iter();
                let by_flow: BTreeMap<usize, (usize, f64)> =
                    products.map(|t| (t.0, (at[&t.1], t.2))).collect();
                if by_flow.len() != self.rows[i].products.len() {
                    return None; // a flow from two places
                }
                let key = by_flow.iter().map(|(&f, t)| (f, t.0)).collect();
                let group = groups.entry(key).or_default();
                if group.len() != q {
                    return None;
                }
                let by_flow = by_flow.into_iter().map(|(f, t)| (f, t.1)).collect();
                group.push((i, by_flow));
            }
        }
        if groups.values().any(|g| g.len() != rows.len()) {
            return None;
        }
        let mut supplies: Vec<Vec<f64>> = Vec::new();
        let mut read: Vec<(Vec<Inflow>, Vec<usize>)> = Vec::new();
        for (key, group) in &groups {
            let inflows = self.balanced(key, group, &mut supplies)?;
            let mut at: Vec<usize> = key.iter().map(|t| t.1).collect();
            at.sort_unstable();
            at.dedup();
            read.push((inflows, at));
        }
        // An equation gives the one place that none before it gives.
        let (mut known, mut mixes) = (vec![false; places], Vec::with_capacity(places));
        while !read.is_empty() {
            let open = |at: &[usize]| at.iter().filter(|&&p| !known[p]).count();
            let k = read.iter().position(|r| open(&r.1) == 1)?;
            let (inflows, at) = read.swap_remove(k);
            let place = at.into_iter().find(|&p| !known[p])?;
            mixes.push(self.mix(place, inflows)?);
            known[place] = true;
        }
        let (base, slope, shares) = coordinates(&supplies)?;
        let mut family = Family {
            ends: vec![Vec::new(); places],
            columns,
            supplies,
            mixes,
            base,
            slope,
            shares,
        };
        family.reach(self);
        self.free_when_empty(&family)?;
        Some(family)
    }

    /// The equations of `group`, one for each quality, as one with amounts and where they are
    /// from: with all concentrations 1 it is a linear equation of the model.
    fn balanced(
        &self,
        key: &[(usize, usize)],
        group: &[Factors],
        supplies: &mut Vec<Vec<f64>>,
    ) -> Option<Vec<Inflow>> {
        // From the first quality. The equations of the others may be multiples.
        let total = &group[0].1;
        let least = key[0].0;
        let scale: Vec<f64> = group.iter().map(|g| total[&least] / g.1[&least]).collect();
        for ((_, of), s) in group.iter().zip(&scale) {
            if !of.iter().all(|(f, a)| same(a * s, total[f])) {
                return None;
            }
        }
        // What each quality adds for a column, and as a number.
        let mut gains: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        let mut number = vec![0.0; group.len()];
        for (q, (&(i, _), s)) in group.iter().zip(&scale).enumerate() {
            for &(j, a) in &self.rows[i].linear {
                if !self.is_zero(j) {
                    gains.entry(j).or_insert_with(|| vec![0.0; group.len()])[q] = a * s;
                }
            }
            number[q] = -self.rows[i].rhs * s;
        }
        let (k, equation) = (self.rows.iter())
            .filter(|r| r.products.is_empty() && r.sense == ConstraintSense::Eq)
            .find_map(|r| Some((self.is_total(r, total, &gains)?, r)))?;
        let mut out: Vec<Inflow> = Vec::new();
        let mut add = |from: From, column: Option<usize>, a: f64| {
            let k = out.iter().position(|i| i.from == from).unwrap_or_else(|| {
                out.push(Inflow {
                    from,
                    plus: Vec::new(),
                    minus: Vec::new(),
                    fixed: 0.0,
                });
                out.len() - 1
            });
            match column {
                // On the other side of the equation.
                Some(j) if a < 0.0 => out[k].plus.push((j, -a)),
                Some(j) => out[k].minus.push((j, a)),
                None => out[k].fixed -= a,
            }
        };
        let mut supply = |of: Vec<f64>| {
            let found = supplies
                .iter()
                .position(|s| s.iter().zip(&of).all(|(a, b)| same(*a, *b)));
            found.unwrap_or_else(|| {
                supplies.push(of);
                supplies.len() - 1
            })
        };
        for &(f, p) in key {
            if !self.is_zero(f) {
                add(From::Place(p), Some(f), total[&f]);
            }
        }
        for &(j, a) in &equation.linear {
            if total.contains_key(&j) || self.is_zero(j) {
                continue;
            }
            if self.ends[j].lo < 0.0 {
                return None;
            }
            let amount = a / k;
            let of = gains
                .get(&j)
                .cloned()
                .unwrap_or_else(|| vec![0.0; group.len()]);
            let of = supply(of.iter().map(|g| g / amount).collect());
            add(From::Supply(of), Some(j), amount);
        }
        let amount = -equation.rhs / k;
        if amount != 0.0 {
            let of = supply(number.iter().map(|g| g / amount).collect());
            add(From::Supply(of), None, amount);
        } else if number.iter().any(|g| *g != 0.0) {
            return None;
        }
        Some(out)
    }

    /// The multiple of `total` that the row is, with all columns of `gains` and no flow that
    /// is not in `total`.
    fn is_total(
        &self,
        row: &Row,
        total: &BTreeMap<usize, f64>,
        gains: &BTreeMap<usize, Vec<f64>>,
    ) -> Option<f64> {
        let of: HashMap<usize, f64> = row.linear.iter().copied().collect();
        let mut k = None;
        for (f, &a) in total.iter().filter(|t| !self.is_zero(*t.0)) {
            let b = of.get(f).copied().unwrap_or(0.0);
            match k {
                _ if (a == 0.0) != (b == 0.0) => return None,
                _ if a == 0.0 => {}
                None => k = Some(b / a),
                Some(k) if !same(b, k * a) => return None,
                Some(_) => {}
            }
        }
        gains.keys().all(|j| of.contains_key(j)).then_some(k?)
    }

    /// The equation of `place`, if every weight in it is one that is never negative.
    fn mix(&self, place: usize, inflows: Vec<Inflow>) -> Option<Mix> {
        let (own, mut inflows): (Vec<_>, Vec<_>) = inflows
            .into_iter()
            .partition(|i| i.from == From::Place(place));
        let mut own = match own.into_iter().next() {
            Some(own) => own,
            None => {
                return Some(Mix {
                    place,
                    own: Vec::new(),
                    inflows,
                })
            } // always empty
        };
        // `N` on the left, so that what comes in is above 0 on the right.
        if !own.plus.is_empty() {
            for i in inflows.iter_mut().chain([&mut own]) {
                std::mem::swap(&mut i.plus, &mut i.minus);
                i.fixed = -i.fixed;
            }
        }
        if !own.plus.is_empty() || inflows.iter().any(|i| i.fixed < 0.0) {
            return None;
        }
        for (k, i) in inflows.iter().enumerate() {
            for &(out, _) in &i.minus {
                let others = inflows.iter().enumerate().filter(|o| o.0 != k).map(|o| o.1);
                let apart = |o: &Inflow| {
                    o.fixed == 0.0
                        && o.minus.is_empty()
                        && o.plus.iter().all(|&(f, _)| self.exclude(out, f))
                };
                if !others.into_iter().all(apart) {
                    return None;
                }
            }
        }
        Some(Mix {
            place,
            own: own.minus,
            inflows,
        })
    }

    /// Whether an empty place may have any concentration of the hull: all that it is multiplied
    /// by is 0 then, and the other rows that read it hold.
    fn free_when_empty(&self, family: &Family) -> Option<()> {
        for mix in &family.mixes {
            let p = mix.place;
            let mut zero: BTreeSet<usize> = mix.own.iter().map(|t| t.0).collect();
            for later in &family.mixes {
                for i in later.inflows.iter().filter(|i| i.from == From::Place(p)) {
                    if i.fixed == 0.0 && i.plus.iter().all(|t| zero.contains(&t.0)) {
                        zero.extend(i.minus.iter().map(|t| t.0));
                    }
                }
            }
            for (q, of) in family.columns.iter().enumerate() {
                let c = of[p];
                let hull = family.supplies.iter().map(|s| s[q]);
                let (lo, hi) = hull.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                    (l.min(v), h.max(v))
                });
                let v = &self.model.variables[c];
                let off = SAME * lo.abs().max(hi.abs()).max(1.0);
                if lo < v.lb[0] - off || hi > v.ub[0] + off {
                    return None;
                }
                for r in self.reads[c].iter().map(|&i| &self.rows[i]) {
                    let multiplied = r.products.iter().filter(|t| t.1 == c);
                    for &(f, ..) in multiplied {
                        if !zero.contains(&f) && !self.is_zero(f) {
                            return None;
                        }
                    }
                    let Some(&(_, a)) = r.linear.iter().find(|t| t.0 == c) else {
                        continue;
                    };
                    let sign = match r.sense {
                        ConstraintSense::Le => 1.0,
                        ConstraintSense::Ge => -1.0,
                        ConstraintSense::Eq => return None,
                    };
                    if !r.products.is_empty() {
                        return None;
                    }
                    // The most that the row's body can be while the place is empty.
                    let shut = |j: usize| {
                        let opened = self.opened.get(&j);
                        opened.is_some_and(|of| of.iter().any(|f| zero.contains(f)))
                    };
                    let most: f64 = (r.linear.iter())
                        .map(|&(j, a)| {
                            let v = &self.model.variables[j];
                            let (lo, hi) = match j {
                                _ if j == c => (lo, hi),
                                // Another place may be empty, too.
                                _ if self.concentrations.contains(&j) => (v.lb[0], v.ub[0]),
                                _ if shut(j) || zero.contains(&j) => (0.0, 0.0),
                                _ => (self.ends[j].lo, self.ends[j].hi),
                            };
                            (sign * a * lo).max(sign * a * hi)
                        })
                        .sum();
                    let size = (a * lo).abs().max((a * hi).abs()).max(r.rhs.abs()).max(1.0);
                    if most.is_nan() || most > sign * r.rhs + SAME * size {
                        return None;
                    }
                }
            }
        }
        Some(())
    }
}

/// Coordinates for the hull of the supplies: the concentrations at 0, what each coordinate adds to
/// them, and the coordinates of the supplies.
#[allow(clippy::type_complexity)]
fn coordinates(supplies: &[Vec<f64>]) -> Option<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let (first, others) = supplies.split_first()?;
    if others.is_empty() || others.len() > SHARES {
        return None;
    }
    let slope = (0..first.len())
        .map(|q| others.iter().map(|s| s[q] - first[q]).collect())
        .collect();
    let shares = (0..supplies.len())
        .map(|s| {
            (1..supplies.len())
                .map(|i| f64::from(u8::from(i == s)))
                .collect()
        })
        .collect();
    Some((first.clone(), slope, shares))
}

impl Family {
    fn dimension(&self) -> usize {
        self.shares[0].len()
    }

    /// The ends of the shares at each place, from the supplies that reach it.
    fn reach(&mut self, net: &Net) {
        for mix in &self.mixes {
            let comes = |i: &&Inflow| i.fixed > 0.0 || i.plus.iter().any(|t| !net.is_zero(t.0));
            let all = mix.inflows.iter().filter(comes);
            let mut ends: Option<Vec<(f64, f64)>> = None;
            for i in all {
                let of: Vec<(f64, f64)> = match i.from {
                    From::Place(p) => self.ends[p].clone(),
                    From::Supply(s) => self.shares[s].iter().map(|&y| (y, y)).collect(),
                };
                ends = Some(match ends {
                    None => of,
                    Some(e) => (e.iter().zip(&of))
                        .map(|(a, b)| (a.0.min(b.0), a.1.max(b.1)))
                        .collect(),
                });
            }
            // What is always empty has no share that matters.
            self.ends[mix.place] = ends.unwrap_or_else(|| vec![(0.0, 0.0); self.shares[0].len()]);
        }
    }

    /// The least and the most of `factor c` at a place.
    fn range(&self, q: usize, place: usize, factor: f64) -> (f64, f64) {
        let ends = &self.ends[place];
        let mut out = (f64::INFINITY, f64::NEG_INFINITY);
        for (s, k) in self.shares.iter().zip(&self.supplies) {
            // A supply that does not reach the place has a share above the end there.
            if s.iter().zip(ends).all(|(y, e)| *y <= e.1) {
                out = (out.0.min(factor * k[q]), out.1.max(factor * k[q]));
            }
        }
        out
    }

    /// The shares at every place for these flows, by the equations. `given` is for an empty one.
    fn mixed(&self, x: &[f64], given: impl Fn(usize, usize) -> f64) -> Vec<Vec<f64>> {
        let d = self.dimension();
        let mut out = vec![Vec::new(); self.ends.len()];
        for mix in &self.mixes {
            let sum = |of: &[(usize, f64)]| of.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
            let amount = |i: &Inflow| sum(&i.plus) - sum(&i.minus) + i.fixed;
            let whole: f64 = mix.inflows.iter().map(|i| amount(i).max(0.0)).sum();
            let ends = &self.ends[mix.place];
            let share = |k: usize| {
                let y = match whole > EMPTY {
                    true => {
                        let part = mix.inflows.iter().map(|i| {
                            let y = match i.from {
                                From::Place(p) => out[p][k],
                                From::Supply(s) => self.shares[s][k],
                            };
                            let y: f64 = y;
                            amount(i).max(0.0) * y
                        });
                        part.sum::<f64>() / whole
                    }
                    false => given(mix.place, k),
                };
                y.clamp(ends[k].0, ends[k].1)
            };
            out[mix.place] = (0..d).map(share).collect::<Vec<f64>>();
        }
        out
    }
}

impl Mixed {
    /// `model` with shares for its concentrations; `None` where it is no such network, or where
    /// one of the conditions is not shown by `deadline`.
    pub(crate) fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Mixed> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let net = Net::of(model, deadline)?;
        let families = net.families()?;
        let goal = crate::blocks::columns(&model.arena, model.objective)?;
        let mut place: HashMap<usize, (usize, usize, usize)> = HashMap::new();
        for (k, family) in families.iter().enumerate() {
            for (q, of) in family.columns.iter().enumerate() {
                of.iter().enumerate().for_each(|(p, &c)| {
                    place.insert(c, (k, q, p));
                });
            }
        }
        if goal.iter().any(|c| place.contains_key(c)) {
            return None;
        }
        let stay = (0..model.n_vars).filter(|j| !place.contains_key(j));
        let mut w = Writer::new(model, stay);
        let shares: Vec<Vec<Vec<usize>>> = (families.iter())
            .map(|family| {
                let of = |e: &(f64, f64)| w.variable(VarType::Continuous, e.0, e.1);
                let mut of = of;
                (family.ends.iter())
                    .map(|ends| ends.iter().map(&mut of).collect())
                    .collect()
            })
            .collect();
        let mut form = Form {
            net: &net,
            families: &families,
            place: &place,
            shares: &shares,
            w,
            products: HashMap::new(),
        };
        form.rows();
        let count = form.products.len();
        let Form { mut w, .. } = form;
        let objective = w.term((1.0, model.objective));
        w.aim(objective);
        let at = w.at.clone();
        let mut made = w.finish();
        made.objective_sense = model.objective_sense;
        for (&j, &here) in at.iter().filter(|t| net.is_zero(*t.0)) {
            debug_assert!(model.variables[j].lb[0] <= 0.0 && model.variables[j].ub[0] >= 0.0);
            (made.variables[here].lb[0], made.variables[here].ub[0]) = (0.0, 0.0);
        }
        let before: HashSet<(usize, usize)> = (net.rows.iter())
            .flat_map(|r| r.products.iter().map(|t| (t.0, t.1)))
            .collect();
        Some(Mixed {
            columns: (model.n_vars, made.n_vars),
            products: (before.len(), count),
            model: made,
            at,
            shares,
            families,
            given: model.n_vars,
        })
    }

    /// The point of the given model, with the concentrations that its flows make.
    pub(crate) fn whole(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.given];
        self.at.iter().for_each(|(&j, &here)| out[j] = x[here]);
        for (family, shares) in self.families.iter().zip(&self.shares) {
            let y = family.mixed(&out, |p, k| x[shares[p][k]]);
            for (q, of) in family.columns.iter().enumerate() {
                for (p, &c) in of.iter().enumerate() {
                    let more = family.slope[q].iter().zip(&y[p]).map(|(a, y)| a * y);
                    out[c] = family.base[q] + more.sum::<f64>();
                }
            }
        }
        out
    }

    /// A point of the given model in the columns here.
    pub(crate) fn part(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NAN; self.model.n_vars];
        self.at.iter().for_each(|(&j, &here)| out[here] = x[j]);
        for (family, shares) in self.families.iter().zip(&self.shares) {
            let y = family.mixed(x, |p, k| family.ends[p][k].0);
            for (of, y) in shares.iter().zip(&y) {
                of.iter().zip(y).for_each(|(&here, &y)| out[here] = y);
            }
        }
        out
    }
}

struct Form<'a, 'm> {
    net: &'a Net<'m>,
    families: &'a [Family],
    /// The family, the quality and the place of a concentration.
    place: &'a HashMap<usize, (usize, usize, usize)>,
    shares: &'a [Vec<Vec<usize>>],
    w: Writer<'m>,
    products: HashMap<(usize, usize), ExprId>,
}

impl Form<'_, '_> {
    /// `factor f y`, with a flow of the given model.
    fn product(&mut self, factor: f64, flow: usize, y: usize) -> ExprId {
        let flow = self.w.at[&flow];
        let id = match self.products.get(&(flow, y)) {
            Some(&id) => id,
            None => {
                let (left, right) = (self.w.times(1.0, flow), self.w.times(1.0, y));
                let id = self.w.out.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left,
                    right,
                });
                self.products.insert((flow, y), id);
                id
            }
        };
        crate::model::scaled(&mut self.w.out.arena, factor, id)
    }

    /// `factor c f`, or `factor c` without a flow: terms, and a number.
    fn concentration(&mut self, factor: f64, c: usize, flow: Option<usize>, to: &mut Terms) {
        let (k, q, p) = self.place[&c];
        let family = &self.families[k];
        let base = factor * family.base[q];
        match flow {
            Some(f) => *to.linear.entry(f).or_default() += base,
            None => to.number += base,
        }
        for (i, slope) in family.slope[q].iter().enumerate() {
            let y = self.shares[k][p][i];
            if *slope != 0.0 && family.ends[p][i].1 > 0.0 {
                let term = match flow {
                    Some(f) => self.product(factor * slope, f, y),
                    None => self.w.times(factor * slope, y),
                };
                to.written.push(term);
            }
        }
    }

    fn write(&mut self, terms: Terms, sense: ConstraintSense, rhs: f64) {
        let mut all = terms.written;
        for (j, a) in terms.linear.into_iter().filter(|t| t.1 != 0.0) {
            let here = self.w.at[&j];
            all.push(self.w.times(a, here));
        }
        if !all.is_empty() {
            self.w.row(all, sense, rhs - terms.number);
        }
    }

    fn rows(&mut self) {
        let (net, families) = (self.net, self.families);
        for (i, r) in net.rows.iter().enumerate() {
            if r.sense == ConstraintSense::Eq && !r.products.is_empty() {
                continue; // one of the equations of a place
            }
            let reads: Vec<(usize, f64)> = (r.linear.iter().copied())
                .filter(|t| self.place.contains_key(&t.0))
                .collect();
            if r.products.is_empty() && reads.is_empty() {
                self.w.copy_row(i, Vec::new());
                continue;
            }
            if let ([(c, a)], true) = (&reads[..], r.products.is_empty()) {
                if self.limit(r, *c, *a) {
                    continue;
                }
            }
            let mut terms = Terms::default();
            for &(j, a) in &r.linear {
                match self.place.contains_key(&j) {
                    true => self.concentration(a, j, None, &mut terms),
                    false => *terms.linear.entry(j).or_default() += a,
                }
            }
            for &(f, c, a) in &r.products {
                self.concentration(a, c, Some(f), &mut terms);
            }
            self.write(terms, r.sense, r.rhs);
        }
        for (k, family) in families.iter().enumerate() {
            self.mixes(k, family);
        }
    }

    /// A row `a c + m b <= rhs` that limits `c` where `b` is 1, without more in the way than
    /// the hull needs; and the same limit for the amounts that `b` opens. `false` for another row.
    fn limit(&mut self, r: &Row, c: usize, a: f64) -> bool {
        let [s, t] = r.linear[..] else { return false };
        let (b, m) = if s.0 == c { t } else { s };
        let sign = match r.sense {
            ConstraintSense::Le => 1.0,
            ConstraintSense::Ge => -1.0,
            ConstraintSense::Eq => return false,
        };
        let is_switch = self.net.opener.values().any(|&z| z == b);
        if !is_switch {
            return false;
        }
        let (k, q, p) = self.place[&c];
        let family = &self.families[k];
        let (a, most) = (sign * a, sign * (r.rhs - m));
        let (least, hull) = family.range(q, p, a);
        let off = SAME * hull.abs().max(least.abs()).max(1.0);
        if hull <= most + off && hull <= sign * r.rhs + off {
            return true; // every mixture has it
        }
        if hull > sign * r.rhs + off {
            return false; // it limits `c` where `b` is 0, too
        }
        let mut terms = Terms::default();
        if least > most + off {
            terms.linear.insert(b, 1.0); // none has it
            self.write(terms, ConstraintSense::Le, 0.0);
            return true;
        }
        self.concentration(a, c, None, &mut terms);
        terms.linear.insert(b, hull - most);
        self.write(terms, ConstraintSense::Le, hull);
        let opens: BTreeSet<usize> = (self.net.reads[c].iter())
            .flat_map(|&i| self.net.rows[i].products.iter().filter(|t| t.1 == c))
            .map(|t| t.0)
            .filter(|f| self.net.opener.get(f) == Some(&b))
            .collect();
        for f in opens {
            let mut terms = Terms::default();
            self.concentration(a, c, Some(f), &mut terms);
            *terms.linear.entry(f).or_default() -= most;
            self.write(terms, ConstraintSense::Le, 0.0);
        }
        true
    }

    /// The equations of the shares, and what holds for shares that add up to at most 1.
    fn mixes(&mut self, k: usize, family: &Family) {
        let d = family.dimension();
        for mix in &family.mixes {
            let place = &self.shares[k][mix.place];
            for (i, &y) in place.iter().enumerate() {
                let mut terms = Terms::default();
                for &(f, a) in &mix.own {
                    let t = self.product(a, f, y);
                    terms.written.push(t);
                }
                for inflow in &mix.inflows {
                    let all = (inflow.plus.iter().map(|&(f, a)| (f, -a)))
                        .chain(inflow.minus.iter().copied());
                    match inflow.from {
                        From::Place(p) if family.ends[p][i].1 > 0.0 => {
                            for (f, a) in all {
                                let t = self.product(a, f, self.shares[k][p][i]);
                                terms.written.push(t);
                            }
                            debug_assert_eq!(inflow.fixed, 0.0);
                        }
                        From::Place(_) => {}
                        From::Supply(s) => {
                            let share = family.shares[s][i];
                            for (f, a) in all.filter(|_| share != 0.0) {
                                *terms.linear.entry(f).or_default() += a * share;
                            }
                            terms.number -= inflow.fixed * share;
                        }
                    }
                }
                self.write(terms, ConstraintSense::Eq, 0.0);
            }
            if d > 1 {
                let sum = place.iter().map(|&y| self.w.times(1.0, y)).collect();
                self.w.row(sum, ConstraintSense::Le, 1.0);
            }
        }
        if d > 1 {
            // And so for each product with a flow.
            let mut met: BTreeSet<(usize, usize)> = BTreeSet::new();
            for r in &self.net.rows {
                for &(f, c, _) in &r.products {
                    let (of, q, p) = self.place[&c];
                    if of == k && q == 0 && !self.net.is_zero(f) {
                        met.insert((p, f));
                    }
                }
            }
            for (p, f) in met {
                let mut terms = Terms::default();
                for &y in &self.shares[k][p] {
                    let t = self.product(1.0, f, y);
                    terms.written.push(t);
                }
                terms.linear.insert(f, -1.0);
                self.write(terms, ConstraintSense::Le, 0.0);
            }
        }
    }
}

/// The left side of a row that is being written.
#[derive(Default)]
struct Terms {
    written: Vec<ExprId>,
    linear: BTreeMap<usize, f64>,
    number: f64,
}
