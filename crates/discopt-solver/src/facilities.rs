//! Facilities to open, and customers who share out what they want among them at a cost that is a square.
//!
//! ```text
//! min  sum_i f_i y_i + sum_ij (q_ij x_ij^2 + p_ij x_ij)
//! s.t. sum_i a_ij x_ij = d_j,   0 <= x_ij <= u_ij y_i,   y_i in {0, 1}
//! ```
//!
//! The models have a column for each pair, thousands of them, and few 0/1 columns. But once the open
//! facilities are known every customer is alone, and what it does best follows from one price `m_j`: it takes
//! `r_ij = (m_j - p_ij) / 2 q_ij`, within 0 and `u_ij`, of each. So the model is one in `y` alone,
//!
//! ```text
//! min  f y + sum_j F_j(y),      F_j(y) = max_m  m d_j - sum_i y_i g_ij(m),     g_ij(m) = max_r (m - p_ij) r - q_ij r^2
//! ```
//!
//! and each `F_j` is convex: it is the perspective relaxation (Frangioni and Gentile 2006; Guenluek and Linderoth
//! 2010) with the shares taken out, as Fischetti, Ljubic and Sinnl (2017) do with cuts. Here `F_j` and its
//! derivatives are worked out as they are, in the time it takes to read the costs.
//!
//! *The bound*: any prices at all give one,
//!
//! ```text
//! sum_j m_j d_j + sum_i min_y y (f_i - sum_j g_ij(m_j)),
//! ```
//!
//! with a price for each row on `y` alone as well, so nothing has to be exact but this sum, whose rounding is
//! counted. The prices come from Newton steps with a
//! barrier on the bounds of `y`. What `f_i - sum_j g_ij` says a facility costs or saves settles most of them.
//!
//! *The tree*: on `y`, best bound first, with the same parts for any number of threads.

use crate::linear::gap_closed;
use crate::strips::spread;
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, ModelRepr, ObjectiveSense, UnOp, VarType,
};
use discopt_core::parallel::threads_available;
use std::collections::BTreeMap;

/// Fewest and most facilities.
const FEWEST: usize = 2;
const MOST: usize = 500;
/// Nodes of a round, and most numbers of all that are open.
const ROUND: usize = 16;
const HELD: usize = 50_000_000;
/// Most steps for one node, and the factor of the barrier from one to the next.
const STEPS: usize = 60;
const COOL: f64 = 0.2;
/// A free facility starts this far from its ends.
const EDGE: f64 = 0.02;
/// A node is done when its bound is this part of the gap below its value.
const DONE: f64 = 0.05;
/// Most costs read by the search for a point from the first node.
const LOOK: usize = 300_000_000;
/// What a customer gets may miss what it wants by this share.
const TOL: f64 = 1e-9;

/// The price of no customer that gets what it wants.
const NEVER: f64 = f64::INFINITY;

/// What a customer may take from a facility while it is open: from 0 to `most`, at `bend r^2 + slope r`.
#[derive(Clone, Copy, Debug)]
struct Share {
    at: usize,
    bend: f64,
    slope: f64,
    most: f64,
    column: usize,
    /// How much of what the customer wants one of the column is.
    weight: f64,
}

impl Share {
    /// What is taken at a price.
    fn take(&self, price: f64) -> f64 {
        ((price - self.slope) / (2.0 * self.bend)).clamp(0.0, self.most)
    }

    /// What is saved by it.
    fn gain(&self, price: f64) -> f64 {
        let r = self.take(price);
        r * (price - self.slope - self.bend * r)
    }
}

struct Customer {
    wants: f64,
    shares: Vec<Share>,
}

/// A row on the 0/1 columns alone.
struct Rule {
    of: Vec<(usize, f64)>,
    low: f64,
    high: f64,
}

struct Problem {
    /// The column of each facility; one that is always open, if there is any, is last and has none.
    facilities: Vec<Option<usize>>,
    fixed: Vec<f64>,
    number: f64,
    customers: Vec<Customer>,
    rules: Vec<Rule>,
    /// Columns that are at least a multiple of the square of another.
    squares: Vec<(usize, f64, usize)>,
    /// Costs in all.
    size: usize,
}

/// Products of at most two columns.
type Product = (f64, Vec<usize>);

/// The products that `root` is a sum of, and its number. `None` if it is no such sum.
fn products(model: &ModelRepr, root: ExprId) -> Option<(Vec<Product>, f64)> {
    let (mut out, mut number, mut open) = (Vec::new(), 0.0, vec![(root, 1.0)]);
    let value = |id: ExprId| match model.arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        _ => None,
    };
    while let Some((id, w)) = open.pop() {
        match model.arena.get(id) {
            ExprNode::Constant(v) => number += w * v,
            ExprNode::SumOver { terms } => open.extend(terms.iter().rev().map(|&t| (t, w))),
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => open.push((*operand, -w)),
            &ExprNode::BinaryOp { op, left, right } => match (op, value(left), value(right)) {
                (BinOp::Add, ..) => open.extend([(right, w), (left, w)]),
                (BinOp::Sub, ..) => open.extend([(right, -w), (left, w)]),
                (BinOp::Mul, Some(a), _) => open.push((right, w * a)),
                (BinOp::Mul, _, Some(a)) => open.push((left, w * a)),
                (BinOp::Div, _, Some(a)) if a != 0.0 => open.push((left, w / a)),
                (BinOp::Mul, ..) => {
                    let (a, j) = factor(model, left)?;
                    let (b, k) = factor(model, right)?;
                    out.push((w * a * b, vec![j.min(k), j.max(k)]));
                }
                (BinOp::Pow, _, Some(2.0)) => {
                    let (a, j) = factor(model, left)?;
                    out.push((w * a * a, vec![j, j]));
                }
                _ => return None,
            },
            ExprNode::Variable { index, .. } => out.push((w, vec![*index])),
            _ => return None,
        }
    }
    // One entry for each product.
    let mut all: BTreeMap<Vec<usize>, f64> = BTreeMap::new();
    for (w, of) in out {
        *all.entry(of).or_default() += w;
    }
    let out = all.into_iter().filter(|t| t.1 != 0.0);
    Some((out.map(|(of, w)| (w, of)).collect(), number))
}

/// A column times a number.
fn factor(model: &ModelRepr, id: ExprId) -> Option<(f64, usize)> {
    crate::whole_rows::line(model, (id, 1.0)).map(|(j, w)| (w, j))
}

/// What is known of a column that is no facility.
#[derive(Clone, Default)]
struct Known {
    /// The customer that it is for, and its weight there.
    of: Option<(usize, f64)>,
    /// The facility that has to be open, and the most then.
    needs: Option<(usize, f64)>,
    bend: f64,
    /// It is at least a multiple of a square, as a column that stands for a cost.
    square: bool,
}

impl Problem {
    /// The problem that `model` is; `None` if it is another one.
    fn of(model: &ModelRepr) -> Option<Self> {
        let n = model.n_vars;
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let binary = |j: usize| {
            let v = &model.variables[j];
            v.var_type != VarType::Continuous && v.lb[0] >= 0.0 && v.ub[0] <= 1.0
        };
        let ys: Vec<usize> = (0..n).filter(|&j| binary(j)).collect();
        let plain = |j: usize| model.variables[j].var_type == VarType::Continuous;
        if !(FEWEST..=MOST).contains(&ys.len()) || !(0..n).all(|j| binary(j) || plain(j)) {
            return None;
        }
        let mut at = vec![usize::MAX; n];
        ys.iter().enumerate().for_each(|(k, &j)| at[j] = k);
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let mut known: Vec<Known> = vec![Known::default(); n];
        let (goal, number) = products(model, model.objective)?;
        let mut fixed = vec![0.0; ys.len()];
        let mut line = vec![0.0; n];
        for (w, of) in goal {
            let w = sign * w;
            match of[..] {
                [j] if binary(j) => fixed[at[j]] += w,
                [j] => line[j] += w,
                [j, k] if j == k && binary(j) => fixed[at[j]] += w,
                [j, k] if j == k && w > 0.0 => known[j].bend += w,
                _ => return None,
            }
        }
        let (mut rules, mut wants, mut squares) = (Vec::new(), Vec::new(), Vec::new());
        for (k, v) in ys.iter().map(|&j| &model.variables[j]).enumerate() {
            if v.lb[0] > 0.0 || v.ub[0] < 1.0 {
                rules.push(Rule {
                    of: vec![(k, 1.0)],
                    low: v.lb[0].ceil(),
                    high: v.ub[0].floor(),
                });
            }
        }
        for c in &model.constraints {
            let (mut of, number) = products(model, c.body)?;
            let (mut side, mut sense) = (c.rhs - number, c.sense);
            // With a positive factor in front.
            if of.first().is_some_and(|t| t.0 < 0.0) {
                of.iter_mut().for_each(|t| t.0 = -t.0);
                (side, sense) = match sense {
                    ConstraintSense::Eq => (-side, ConstraintSense::Eq),
                    ConstraintSense::Le => (-side, ConstraintSense::Ge),
                    ConstraintSense::Ge => (-side, ConstraintSense::Le),
                };
            }
            let turn = if sense == ConstraintSense::Ge {
                -1.0
            } else {
                1.0
            };
            if of.iter().all(|t| t.1.len() == 1 && binary(t.1[0])) {
                let (low, high) = match sense {
                    ConstraintSense::Eq => (side, side),
                    ConstraintSense::Le => (f64::NEG_INFINITY, side),
                    ConstraintSense::Ge => (side, f64::INFINITY),
                };
                rules.push(Rule {
                    of: of.iter().map(|t| (at[t.1[0]], t.0)).collect(),
                    low,
                    high,
                });
                continue;
            }
            // What a customer gets in all.
            if sense != ConstraintSense::Le && of.iter().all(|t| t.1.len() == 1 && plain(t.1[0])) {
                if of.iter().any(|t| t.0 <= 0.0) || side <= 0.0 {
                    return None;
                }
                for (w, j) in of.iter().map(|t| (t.0, t.1[0])) {
                    if known[j].of.replace((wants.len(), w)).is_some() {
                        return None;
                    }
                }
                wants.push((side, sense));
                continue;
            }
            if sense == ConstraintSense::Eq || side != 0.0 || of.len() != 2 {
                return None;
            }
            let up = of.iter().find(|t| turn * t.0 > 0.0)?;
            let down = of.iter().find(|t| turn * t.0 < 0.0)?;
            let ratio = -up.0 / down.0;
            match (&up.1[..], &down.1[..]) {
                // No more than the facility gives.
                (&[x], &[y]) if plain(x) && binary(y) => {
                    let most = 1.0 / ratio;
                    let was = known[x].needs.replace((at[y], most));
                    if was.is_some_and(|w| w.0 != at[y]) {
                        return None;
                    }
                    if let Some(w) = was {
                        known[x].needs = Some((at[y], most.min(w.1)));
                    }
                }
                // A cost above a square, with the facility or without.
                (&[x, other], rest) if x == other && plain(x) => {
                    let (t, y) = match *rest {
                        [t] if plain(t) => (t, None),
                        [a, b] if plain(a) && binary(b) => (a, Some(at[b])),
                        [a, b] if binary(a) && plain(b) => (b, Some(at[a])),
                        _ => return None,
                    };
                    if t == x || known[t].square {
                        return None;
                    }
                    known[t].square = true;
                    squares.push((t, ratio, x));
                    if let Some(y) = y {
                        match known[x].needs {
                            Some((has, _)) if has != y => return None,
                            Some(_) => {}
                            None => known[x].needs = Some((y, f64::INFINITY)),
                        }
                    }
                }
                _ => return None,
            }
        }
        for &(t, ratio, x) in &squares {
            let v = &model.variables[t];
            let own = known[t].of.is_none() && known[t].needs.is_none() && known[t].bend == 0.0;
            if !own || known[x].square || v.lb[0] > 0.0 || line[t] <= 0.0 {
                return None;
            }
            known[x].bend += line[t] * ratio;
        }
        let mut facilities: Vec<Option<usize>> = ys.iter().map(|&j| Some(j)).collect();
        let mut customers: Vec<Customer> = (wants.iter())
            .map(|w| Customer {
                wants: w.0,
                shares: Vec::new(),
            })
            .collect();
        for j in (0..n).filter(|&j| plain(j) && !known[j].square) {
            let (v, k) = (&model.variables[j], &known[j]);
            let (customer, weight) = k.of?;
            if k.bend <= 0.0 || v.lb[0] != 0.0 {
                return None;
            }
            // More than it wants is of no use where more costs more.
            if wants[customer].1 == ConstraintSense::Ge && line[j] < 0.0 {
                return None;
            }
            let (at, most) = match k.needs {
                Some(needs) => needs,
                None => {
                    if facilities.len() == ys.len() {
                        facilities.push(None);
                        fixed.push(0.0);
                    }
                    (ys.len(), f64::INFINITY)
                }
            };
            let most = (weight * most.min(v.ub[0])).min(wants[customer].0);
            customers[customer].shares.push(Share {
                at,
                bend: k.bend / (weight * weight),
                slope: line[j] / weight,
                most,
                column: j,
                weight,
            });
        }
        let size = customers.iter().map(|c| c.shares.len()).sum();
        let good = |c: &Customer| c.shares.iter().all(|s| s.bend.is_finite() && s.most >= 0.0);
        (!customers.is_empty() && customers.iter().all(good)).then_some(Problem {
            facilities,
            fixed,
            number: sign * number,
            customers,
            rules,
            squares,
            size,
        })
    }

    /// The price at which a customer gets what it wants if facility `i` counts `y_i` times, from a guess;
    /// [`NEVER`] if it does not get it at any. With it, what that is a unit of the price.
    fn price(c: &Customer, y: &[f64], guess: f64) -> (f64, f64) {
        let (mut low, mut high, mut all) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
        for s in c.shares.iter().filter(|s| y[s.at] > 0.0) {
            low = low.min(s.slope);
            high = high.max(s.slope + 2.0 * s.bend * s.most);
            all += y[s.at] * s.most;
        }
        if all < c.wants * (1.0 - TOL) {
            return (NEVER, 0.0);
        }
        let mut m = if guess > low && guess < high {
            guess
        } else {
            0.5 * (low + high)
        };
        let mut by = 0.0;
        for _ in 0..80 {
            let mut sum = 0.0;
            by = 0.0;
            for s in c.shares.iter().filter(|s| y[s.at] > 0.0) {
                let r = s.take(m);
                sum += y[s.at] * r;
                if r > 0.0 && r < s.most {
                    by += y[s.at] / (2.0 * s.bend);
                }
            }
            let miss = c.wants - sum;
            if miss.abs() <= 1e-14 * c.wants {
                break;
            }
            if miss > 0.0 {
                low = m;
            } else {
                high = m;
            }
            let next = m + miss / by;
            let next = if next > low && next < high {
                next
            } else {
                0.5 * (low + high)
            };
            if next == m || high - low <= 1e-15 * (low.abs() + high.abs()) {
                break;
            }
            m = next;
        }
        (m, by)
    }

    /// What the open facilities and their customers cost; [`NEVER`] if some customer does not get what it wants or
    /// a rule is broken. `price` is for all customers, kept as a guess for the next time.
    fn cost(&self, open: &[f64], price: &mut [f64]) -> f64 {
        let broken = |r: &Rule| {
            let sum: f64 = r.of.iter().map(|&(i, w)| w * open[i]).sum();
            sum < r.low - TOL * (1.0 + r.low.abs()) || sum > r.high + TOL * (1.0 + r.high.abs())
        };
        if self.rules.iter().any(broken) {
            return NEVER;
        }
        let fixed: f64 = self.fixed.iter().zip(open).map(|(f, y)| f * y).sum();
        self.number + fixed + self.served(open, price)
    }

    /// What the customers cost, at each one's price.
    fn served(&self, y: &[f64], price: &mut [f64]) -> f64 {
        let mut sum = 0.0;
        for (c, m) in self.customers.iter().zip(price) {
            let (own, _) = Self::price(c, y, *m);
            if own == NEVER {
                return NEVER;
            }
            *m = own;
            let gain: f64 = c.shares.iter().map(|s| y[s.at] * s.gain(own)).sum();
            sum += own * c.wants - gain;
        }
        sum
    }

    /// The bound that prices give over a box, and what each facility costs by them. `held` has the prices of the
    /// rules, those of a side that is above with a plus.
    fn bound(&self, price: &[f64], held: &[f64], ends: &[Ends]) -> (f64, Vec<f64>) {
        let (mut sum, mut size) = (self.number, self.number.abs());
        let mut by = self.fixed.clone();
        let mut each: Vec<f64> = by.iter().map(|f| f.abs()).collect();
        let mut count = self.size + 2 * by.len() + 8;
        for (r, &p) in self.rules.iter().zip(held).filter(|t| *t.1 != 0.0) {
            let side = p * if p > 0.0 { r.high } else { r.low };
            sum -= side;
            size += side.abs();
            for &(i, w) in &r.of {
                by[i] += p * w;
                each[i] += (p * w).abs();
            }
            count += r.of.len();
        }
        for (c, &m) in self.customers.iter().zip(price) {
            sum += m * c.wants;
            size += (m * c.wants).abs();
            for s in &c.shares {
                let gain = s.gain(m);
                by[s.at] -= gain;
                each[s.at] += gain.abs();
            }
        }
        for ((&w, &a), e) in by.iter().zip(&each).zip(ends) {
            sum += w.max(0.0) * e.low() + w.min(0.0) * e.high();
            size += a * e.high();
        }
        let rounding = count as f64 * f64::EPSILON * size;
        (sum - 4.0 * rounding, by)
    }

    /// Facilities that have to be open for some customer, or closed or open by a rule. `false` if it cannot be.
    fn settle(&self, ends: &mut [Ends]) -> bool {
        loop {
            let was = ends.to_vec();
            for c in &self.customers {
                let all: f64 = c.shares.iter().map(|s| ends[s.at].high() * s.most).sum();
                if all < c.wants * (1.0 - TOL) {
                    return false;
                }
                for s in c
                    .shares
                    .iter()
                    .filter(|s| all - s.most < c.wants * (1.0 - TOL))
                {
                    if ends[s.at] == Ends::Free {
                        ends[s.at] = Ends::Open;
                    }
                }
            }
            for r in &self.rules {
                let (mut low, mut high) = (0.0, 0.0);
                for &(i, w) in &r.of {
                    low += (w * ends[i].low()).min(w * ends[i].high());
                    high += (w * ends[i].low()).max(w * ends[i].high());
                }
                let give = TOL * (1.0 + low.abs() + high.abs());
                if low > r.high + give || high < r.low - give {
                    return false;
                }
                for &(i, w) in r.of.iter().filter(|t| t.1 != 0.0) {
                    if ends[i] != Ends::Free {
                        continue;
                    }
                    // At the end that adds more, or less, than the other by `|w|`.
                    let (more, less) = match w > 0.0 {
                        true => (Ends::Open, Ends::Closed),
                        false => (Ends::Closed, Ends::Open),
                    };
                    if low + w.abs() > r.high + give {
                        ends[i] = less;
                    } else if high - w.abs() < r.low - give {
                        ends[i] = more;
                    }
                }
            }
            if was == ends {
                return true;
            }
        }
    }
}

/// What a node says of a facility.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ends {
    Closed,
    Open,
    Free,
}

impl Ends {
    fn low(self) -> f64 {
        f64::from(u8::from(self == Ends::Open))
    }

    fn high(self) -> f64 {
        f64::from(u8::from(self != Ends::Closed))
    }
}

/// A part of the box: its bound, where the relaxed model has its least value, and what each facility costs there.
#[derive(Clone)]
struct Node {
    ends: Vec<Ends>,
    bound: f64,
    y: Vec<f64>,
    by: Vec<f64>,
    price: Vec<f64>,
}

/// Solve `a x = b` for a symmetric positive definite `a`, kept by rows; it is overwritten.
fn solved(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let (upper, lower) = a.split_at_mut(i * n);
            let sum = match j < i {
                true => dot(&lower[..j], &upper[j * n..j * n + j]),
                false => dot(&lower[..i], &lower[..i]),
            };
            let v = lower[j] - sum;
            if j < i {
                lower[j] = v / upper[j * n + j];
            } else if v > 0.0 {
                lower[i] = v.sqrt();
            } else {
                return false;
            }
        }
    }
    for i in 0..n {
        b[i] = (b[i] - dot(&a[i * n..i * n + i], &b[..i])) / a[i * n + i];
    }
    for i in (0..n).rev() {
        b[i] /= a[i * n + i];
        let v = b[i];
        for (k, w) in b[..i].iter_mut().enumerate() {
            *w -= a[i * n + k] * v;
        }
    }
    b.iter().all(|v| v.is_finite())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Problem {
    /// By how much each rule is broken, above with a plus.
    fn broken(&self, y: &[f64]) -> Vec<f64> {
        let miss = |r: &Rule| {
            let sum: f64 = r.of.iter().map(|&(i, w)| w * y[i]).sum();
            (sum - r.high).max(0.0) - (r.low - sum).max(0.0)
        };
        self.rules.iter().map(miss).collect()
    }

    /// The bound of a box, from Newton steps that start at `node.y`. Stops when it reaches `cut`, or when it is
    /// clear that it does not. What comes back is never below the bound that the node had.
    fn relax(&self, node: &mut Node, cut: f64, scale: f64) {
        let m = self.fixed.len();
        let free: Vec<usize> = (0..m).filter(|&i| node.ends[i] == Ends::Free).collect();
        let mut y: Vec<f64> = (node.ends.iter().zip(&node.y))
            .map(|(e, &v)| match e {
                Ends::Free => v.clamp(EDGE, 1.0 - EDGE),
                _ => e.low(),
            })
            .collect();
        let mut price = node.price.clone();
        let fixed = |y: &[f64]| self.number + dot(&self.fixed, y);
        let mut value = NEVER;
        for start in [None, Some(1.0 - EDGE), Some(1.0 - 1e-5), Some(1.0)] {
            if let Some(v) = start {
                free.iter().for_each(|&i| y[i] = v);
            }
            value = fixed(&y) + self.served(&y, &mut price);
            if value < NEVER {
                break;
            }
        }
        if value == NEVER {
            return;
        }
        let mut take = |price: &[f64], held: &[f64], y: &[f64]| {
            let (bound, by) = self.bound(price, held, &node.ends);
            if bound > node.bound || node.by.is_empty() {
                node.bound = node.bound.max(bound);
                (node.y, node.by, node.price) = (y.to_vec(), by.clone(), price.to_vec());
            }
            (node.bound, by)
        };
        let k = free.len();
        let inside = free.iter().all(|&i| y[i] < 1.0);
        let mut slot = vec![usize::MAX; m];
        free.iter().enumerate().for_each(|(t, &i)| slot[i] = t);
        let mut weight = 0.05 * DONE * scale / k.max(1) as f64;
        for _ in 0..STEPS {
            // A rule may be broken at a cost of `miss^2 / 2 soft`, which makes `miss / soft` its price.
            let soft = weight / (scale * scale);
            let miss = self.broken(&y);
            let held: Vec<f64> = miss.iter().map(|v| v / soft).collect();
            let over = dot(&miss, &held);
            let (bound, by) = take(&price, &held, &y);
            let gap = (value - bound).max(0.0) + over;
            // Below `cut` for sure, and the bound is nearly as high as it can be.
            let close = match cut < NEVER {
                true => value < cut && gap <= DONE * (cut - bound),
                false => gap <= 1e-5 * scale,
            };
            if k == 0 || !inside || bound >= cut || gap <= 1e-9 * scale || close {
                break;
            }
            let mut slope: Vec<f64> = (free.iter())
                .map(|&i| by[i] - weight / y[i] + weight / (1.0 - y[i]))
                .collect();
            let mut bend = vec![0.0; k * k];
            for (c, &m) in self.customers.iter().zip(&price) {
                let (mut own, mut by) = (Vec::with_capacity(c.shares.len()), 0.0);
                for s in &c.shares {
                    let r = s.take(m);
                    if r > 0.0 && r < s.most {
                        by += y[s.at] / (2.0 * s.bend);
                    }
                    if r > 0.0 && slot[s.at] < k {
                        own.push((slot[s.at], r));
                    }
                }
                let by = by.max(1e-9 * c.wants / m.abs().max(1e-300));
                own.sort_unstable_by_key(|t| t.0);
                for (t, &(i, r)) in own.iter().enumerate() {
                    for &(j, q) in &own[..=t] {
                        bend[i * k + j] += r * q / by;
                    }
                }
            }
            for (t, &i) in free.iter().enumerate() {
                bend[t * k + t] += weight / (y[i] * y[i]) + weight / ((1.0 - y[i]) * (1.0 - y[i]));
            }
            for (r, _) in self.rules.iter().zip(&miss).filter(|t| *t.1 != 0.0) {
                let of = || r.of.iter().filter(|t| slot[t.0] < k);
                for (&(i, a), &(j, b)) in of().flat_map(|a| of().map(move |b| (a, b))) {
                    let (i, j) = (slot[i], slot[j]);
                    if j <= i {
                        bend[i * k + j] += a * b / soft;
                    }
                }
            }
            let falls: Vec<f64> = slope.clone();
            slope.iter_mut().for_each(|v| *v = -*v);
            if !solved(&mut bend, &mut slope) {
                break;
            }
            let step = slope;
            let mut far = 1.0f64;
            for (&i, &d) in free.iter().zip(&step) {
                let room = if d < 0.0 { y[i] / -d } else { (1.0 - y[i]) / d };
                far = far.min(0.95 * room);
            }
            let walls = |y: &[f64]| -> f64 {
                let each = free.iter().map(|&i| y[i].ln() + (1.0 - y[i]).ln());
                let miss = self.broken(y);
                weight * each.sum::<f64>() - 0.5 * dot(&miss, &miss) / soft
            };
            let (now, down) = (value - walls(&y), dot(&falls, &step));
            let mut went = false;
            while far > 1e-9 {
                let mut to = y.clone();
                free.iter().zip(&step).for_each(|(&i, &d)| to[i] += far * d);
                let mut there = price.clone();
                let v = fixed(&to) + self.served(&to, &mut there);
                if v < NEVER && v - walls(&to) <= now + 1e-4 * far * down + 1e-13 * now.abs() {
                    (y, price, value, went) = (to, there, v, true);
                    break;
                }
                far *= 0.5;
            }
            if !went {
                break;
            }
            if far > 0.5 {
                weight *= COOL;
            }
        }
    }
}

/// What comes of one node.
#[derive(Default)]
struct Split {
    open: Vec<Node>,
    /// The least bound of what was ruled out.
    low: f64,
    /// Facilities to open, and what that costs.
    found: Option<(f64, Vec<f64>)>,
    nodes: usize,
}

impl Problem {
    /// Split a node in two.
    fn split(&self, mut node: Node, cut: f64, scale: f64) -> Split {
        let mut out = Split {
            low: f64::INFINITY,
            ..Split::default()
        };
        for (e, &w) in node.ends.iter_mut().zip(&node.by) {
            if *e == Ends::Free && node.bound + w.abs() >= cut {
                out.low = out.low.min(node.bound + w.abs());
                *e = if w > 0.0 { Ends::Closed } else { Ends::Open };
            }
        }
        let free = (0..node.ends.len()).filter(|&i| node.ends[i] == Ends::Free);
        let middle = |i: &usize| (node.y[*i] - 0.5).abs();
        let at = free.min_by(|a, b| middle(a).total_cmp(&middle(b)));
        let ways: &[Ends] = match at {
            Some(_) => &[Ends::Closed, Ends::Open],
            None => &[Ends::Free],
        };
        for &way in ways {
            let mut child = node.clone();
            if let Some(at) = at {
                child.ends[at] = way;
            }
            if !self.settle(&mut child.ends) {
                continue;
            }
            out.nodes += 1;
            self.relax(&mut child, cut, scale);
            let all = child.ends.iter().all(|e| *e != Ends::Free);
            let open: Vec<f64> = match all {
                true => child.ends.iter().map(|e| e.low()).collect(),
                false => child
                    .y
                    .iter()
                    .map(|&y| f64::from(u8::from(y > 0.5)))
                    .collect(),
            };
            let cost = self.cost(&open, &mut child.price.clone());
            if cost < out.found.as_ref().map_or(cut, |f| f.0) {
                out.found = Some((cost, open));
            }
            if all || child.bound >= cut {
                out.low = out.low.min(child.bound);
            } else {
                out.open.push(child);
            }
        }
        out
    }

    /// Open, close or change facilities for as long as that saves something.
    fn better(
        &self,
        mut open: Vec<f64>,
        look: &mut usize,
        deadline: Option<Instant>,
    ) -> (f64, Vec<f64>) {
        let m = self.facilities.iter().filter(|f| f.is_some()).count();
        let mut price = vec![0.0; self.customers.len()];
        let mut best = self.cost(&open, &mut price);
        let mut pairs: Vec<(usize, usize)> = (0..m).map(|i| (i, i)).collect();
        pairs.extend((0..m).flat_map(|i| (0..i).map(move |k| (i, k))));
        let (mut at, mut since) = (0, 0);
        while since < pairs.len() && *look > self.size && !clock::over(deadline) {
            let (i, k) = pairs[at];
            (at, since) = ((at + 1) % pairs.len(), since + 1);
            if i != k && open[i] == open[k] {
                continue;
            }
            *look -= self.size;
            open[i] = 1.0 - open[i];
            open[k] = if i == k { open[k] } else { 1.0 - open[k] };
            let cost = self.cost(&open, &mut price);
            if cost < best - 1e-12 * best.abs() {
                (best, since) = (cost, 0);
            } else {
                open[i] = 1.0 - open[i];
                open[k] = if i == k { open[k] } else { 1.0 - open[k] };
            }
        }
        (best, open)
    }

    /// The point of the model for open facilities.
    fn point(&self, n: usize, open: &[f64]) -> Option<Vec<f64>> {
        let mut x = vec![0.0; n];
        for (f, &y) in self.facilities.iter().zip(open) {
            if let Some(j) = f {
                x[*j] = y;
            }
        }
        for c in &self.customers {
            let (price, _) = Self::price(c, open, 0.0);
            if price == NEVER {
                return None;
            }
            let of: Vec<&Share> = c.shares.iter().filter(|s| open[s.at] > 0.0).collect();
            let mut each: Vec<f64> = of.iter().map(|s| s.take(price)).collect();
            // What rounding left over goes where there is most room.
            let miss = c.wants - each.iter().sum::<f64>();
            let room = |k: &usize| (of[*k].most - each[*k]).min(each[*k]);
            let to = (0..of.len()).max_by(|a, b| room(a).total_cmp(&room(b)))?;
            each[to] = (each[to] + miss).clamp(0.0, of[to].most);
            (of.iter().zip(each)).for_each(|(s, r)| x[s.column] = r / s.weight);
        }
        for &(t, ratio, j) in &self.squares {
            x[t] = ratio * x[j] * x[j] * (1.0 + 4.0 * f64::EPSILON);
        }
        Some(x)
    }
}

/// Solve `model` if it is such a problem. What is not closed in time comes back with its bound.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.facilities || hooked {
        return None;
    }
    let started = Instant::now();
    let of = Problem::of(model)?;
    let limit = opts.time_limit.map(clock::budget);
    let deadline = limit.and_then(|t| started.checked_add(t));
    let threads = match threads_available() {
        true => opts.tree_threads(),
        false => 1,
    };
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let mut check = PointCheck::new(model).ok()?;
    let mut out = crate::unstarted(model, opts);
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    let mut refused = false;
    let mut offer = |open: &[f64], out: &mut Solution| {
        let p = of
            .point(model.n_vars, open)
            .and_then(|x| check.check(&x).ok());
        match p {
            Some(p) if out.objective.is_none_or(|v| sign * p.objective < sign * v) => {
                (out.x, out.objective) = (Some(p.x), Some(p.objective));
                out.solutions += 1;
            }
            Some(_) => {}
            None => refused = true,
        }
    };
    // What costs as much as this is no better, or not by more than the gap.
    let cut = |out: &Solution| match out.objective {
        Some(v) => sign * v - 0.5 * opts.abs_gap.max(opts.rel_gap * v.abs()),
        None => NEVER,
    };

    let m = of.facilities.len();
    let mut ends: Vec<Ends> = (of.facilities.iter())
        .map(|f| if f.is_some() { Ends::Free } else { Ends::Open })
        .collect();
    let mut parts: Vec<Node> = Vec::new();
    let mut low = f64::INFINITY;
    let mut nodes = 1;
    if of.settle(&mut ends) {
        let mut root = Node {
            ends,
            bound: f64::NEG_INFINITY,
            y: vec![0.5; m],
            by: Vec::new(),
            price: vec![0.0; of.customers.len()],
        };
        let all = of.cost(
            &root.ends.iter().map(|e| e.high()).collect::<Vec<_>>(),
            &mut root.price.clone(),
        );
        let scale = if all < NEVER {
            all.abs().max(1e-6)
        } else {
            1.0
        };
        of.relax(&mut root, NEVER, scale);
        let mut look = LOOK;
        let starts = [0.3, 0.5, 0.7].map(|h| {
            let open = root.y.iter().map(|&y| f64::from(u8::from(y > h))).collect();
            of.better(open, &mut look, deadline)
        });
        let best = starts.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, open)) = best.filter(|b| b.0 < NEVER) {
            offer(&open, &mut out);
        }
        parts.push(root);
    }
    if let Some(log) = &opts.log {
        let root = parts.first().map_or(f64::NAN, |p| p.bound);
        log.line(&format!(
            "{} facilities, {} customers: objective {:.9e}, bound {:.9e} without the shares",
            m,
            of.customers.len(),
            out.objective.unwrap_or(f64::NAN),
            sign * root,
        ));
    }
    out.root_bound = parts.first().map(|p| sign * p.bound);
    let most = (HELD / (4 * m + of.customers.len())).max(ROUND);
    while !parts.is_empty() && nodes < opts.max_nodes && !(clock::over(deadline) || clock::raised())
    {
        if parts.len() > most {
            break;
        }
        // The best ones last.
        parts.sort_by(|a, b| b.bound.total_cmp(&a.bound));
        let limit = cut(&out);
        let count = ROUND
            .min(parts.len())
            .min((opts.max_nodes - nodes).div_ceil(2));
        let jobs = parts.split_off(parts.len() - count);
        let scale = if limit < NEVER {
            limit.abs().max(1e-6)
        } else {
            1.0
        };
        let found = spread(threads, jobs.len(), |k, _: &mut ()| {
            of.split(jobs[k].clone(), limit, scale)
        });
        for split in found {
            nodes += split.nodes;
            low = low.min(split.low);
            if let Some((_, open)) = split.found {
                offer(&open, &mut out);
            }
            parts.extend(split.open);
        }
        let limit = cut(&out);
        parts.retain(|p| {
            if p.bound >= limit {
                low = low.min(p.bound);
            }
            p.bound < limit
        });
    }
    out.nodes = nodes;
    let open = parts.iter().map(|p| p.bound).fold(low, f64::min);
    if open == f64::INFINITY && out.objective.is_none() {
        if !refused {
            out.status = SolveStatus::Infeasible;
        }
        return Some(out);
    }
    let bound = out.objective.map_or(open, |v| open.min(sign * v));
    out.bound = bound.is_finite().then_some(sign * bound);
    if let (Some(v), Some(b)) = (out.objective, out.bound) {
        if gap_closed(v, b, opts) {
            out.status = SolveStatus::Optimal;
        }
    }
    Some(out)
}

#[cfg(test)]
#[path = "facilities_tests.rs"]
mod tests;
