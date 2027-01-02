//! Nonlinear parts in whole numbers that meet only in sums, each as the list of its points.
//!
//! ```text
//! min  sum_k f_k(x_k) + c z    s.t.  sum_k g_k(x_k) + A z <= b,   x_k in X_k
//! ```
//!
//! Each `X_k` holds few points, and what one of them means for the rest is what it adds to the cost and to
//! the rows. So the model is a linear one with a column for each point of each part (the discretization of
//! Dantzig and Wolfe; Vanderbeck 2000), and no product is left. Cutting stock with a cost for each new
//! pattern is the example: a part is a pattern and how often it is run, the products of the two are what it
//! makes, and of all patterns only those count that waste little.
//!
//! *Lines*: a pattern that is run once, twice, and so on is not many columns but two, how many parts take
//! it and how often it is run in all. So points whose sums lie on a line with even steps are found, and a
//! line gets these two. That is exact: whatever the two are, parts with such points exist.
//!
//! *Parts that are alike* share their columns. They are alike too if one costs more than the other by
//! the same number for all points but the idle one, such as the second pattern and the third. And if a part has
//! fewer points than another it gets those of that one, which keeps the bound but may leave no point:
//! then the search goes on with the bound.
//!
//! The step is for models with such parts, whose order does not matter and is no longer there. Where all
//! differ it took longer than the search for the model as it is, and is left out.
//!
//! *What no part needs*: a point that is no better in any row, as far as the row can use it, and costs
//! no less than another is left out. That is what stops a pattern from being run more often than needed,
//! and makes the share of its fixed cost as large as it can be.

use crate::blocks::{columns, terms, Term, Writer};
use crate::linear::{gap_closed, solve_linear};
use crate::{Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::SolveMethod;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{
    ConstraintSense, ExprId, ExprNode, ModelRepr, ObjectiveSense, VarInfo, VarType,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Fewest parts.
const PARTS: usize = 2;
/// Most points of a part, most numbers for the points of all, and most steps to list them.
const POINTS: usize = 20_000;
const NUMBERS: usize = 20_000_000;
const STEPS: usize = 5_000_000;
/// Most lines of all parts.
const LINES: usize = 4_000;
/// Work of the search for points that no part needs.
const WORK: usize = 2_000_000_000;
/// Two numbers are the same if they differ by less than this share.
const SAME: f64 = 1e-9;
/// By how much a point may miss a row. It is what the check of a point allows.
const GIVE: f64 = 1e-6;
/// A whole column with that many values is not tried if an equation says what it is.
const MANY: f64 = 2.0;
/// Points after one that are tried as the next on its line.
const NEXT: usize = 24;
/// Part of the time to read the model.
const SHARE: u32 = 4;

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME * (1.0 + a.abs().max(b.abs()))
}

/// A number as a key: two that are the same have one key, but for bad luck, which costs a column.
fn key(v: f64) -> i64 {
    let fine = (v * 1e6).round();
    if fine.abs() < 1e15 {
        fine as i64
    } else {
        v.to_bits() as i64
    }
}

/// A point of a part: what it adds to each row, what it costs, and the values of its columns.
#[derive(Clone)]
struct Point {
    adds: Vec<f64>,
    cost: f64,
    x: Vec<f64>,
}

/// A part: its columns, the rows that read no other one, and its terms in the rows between parts.
#[derive(Default)]
struct Part {
    own: Vec<usize>,
    rows: Vec<usize>,
    goal: Vec<Term>,
    terms: Vec<(usize, Term)>,
}

/// The model in parts.
struct Split {
    parts: Vec<Part>,
    /// Rows between parts, and for each the terms that read no part.
    rows: Vec<(usize, Vec<Term>)>,
    goal: Vec<Term>,
    /// Columns in no part.
    free: Vec<usize>,
}

fn root_of(parent: &mut [usize], mut j: usize) -> usize {
    while parent[j] != j {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

impl Split {
    /// A part is what nonlinear terms join, and then what rows add to it that read no other part.
    fn of(model: &ModelRepr) -> Option<Self> {
        let n = model.n_vars;
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let whole = |j: usize| model.variables[j].var_type != VarType::Continuous;
        type Read = Vec<(Term, BTreeSet<usize>, bool)>;
        let read = |id: ExprId| -> Option<Read> {
            let all = terms(&model.arena, id).into_iter();
            all.map(|t| Some((t, columns(&model.arena, t.1)?, model.arena.is_linear(t.1))))
                .collect()
        };
        let mut goal = read(model.objective)?;
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        goal.iter_mut().for_each(|t| t.0 .0 *= sign);
        let rows: Vec<Read> = (model.constraints.iter())
            .map(|c| read(c.body))
            .collect::<Option<_>>()?;
        let mut parent: Vec<usize> = (0..n).collect();
        let mut core = vec![false; n];
        for (_, on, linear) in rows.iter().flatten().chain(&goal) {
            let Some(&first) = on.iter().next().filter(|_| !linear) else {
                continue;
            };
            for &j in on {
                let (a, b) = (root_of(&mut parent, first), root_of(&mut parent, j));
                core[a] |= core[b];
                parent[b] = a;
            }
            let at = root_of(&mut parent, first);
            core[at] = true;
        }
        let of_row: Vec<BTreeSet<usize>> = (rows.iter())
            .map(|r| r.iter().flat_map(|t| &t.1).copied().collect())
            .collect();
        let mut inside = vec![false; rows.len()];
        let mut more = true;
        while std::mem::take(&mut more) {
            for (i, on) in of_row.iter().enumerate().filter(|(_, on)| !on.is_empty()) {
                if inside[i] {
                    continue;
                }
                let roots: BTreeSet<usize> = on.iter().map(|&j| root_of(&mut parent, j)).collect();
                let cores: Vec<usize> = roots.iter().copied().filter(|&r| core[r]).collect();
                // A column without a part that is not whole has no list.
                let good = |r: &usize| core[*r] || whole(*r);
                if cores.len() == 1 && roots.iter().all(good) {
                    roots.iter().for_each(|&r| parent[r] = cores[0]);
                    (inside[i], more) = (true, true);
                }
            }
        }
        let mut number: BTreeMap<usize, usize> = BTreeMap::new();
        let mut out = Split {
            parts: Vec::new(),
            rows: Vec::new(),
            goal: Vec::new(),
            free: Vec::new(),
        };
        let mut part = vec![None; n];
        for (j, part) in part.iter_mut().enumerate() {
            let r = root_of(&mut parent, j);
            if !core[r] {
                out.free.push(j);
                continue;
            }
            let k = *number.entry(r).or_insert_with(|| {
                out.parts.push(Part::default());
                out.parts.len() - 1
            });
            out.parts[k].own.push(j);
            *part = Some(k);
        }
        let of = |on: &BTreeSet<usize>| on.iter().next().and_then(|&j| part[j]);
        // A linear term may read more than one part, and then it is not one.
        let whole_term = |on: &BTreeSet<usize>| on.iter().all(|&j| part[j] == of(on));
        for (t, on, _) in goal {
            match of(&on) {
                _ if !whole_term(&on) => return None,
                Some(k) => out.parts[k].goal.push(t),
                None => out.goal.push(t),
            }
        }
        for (i, row) in rows.into_iter().enumerate() {
            if let Some(k) = of(&of_row[i]).filter(|_| inside[i]) {
                out.parts[k].rows.push(i);
                continue;
            }
            let (here, mut rest) = (out.rows.len(), Vec::new());
            for (t, on, _) in row {
                match of(&on) {
                    _ if !whole_term(&on) => return None,
                    Some(k) => out.parts[k].terms.push((here, t)),
                    None => rest.push(t),
                }
            }
            out.rows.push((i, rest));
        }
        Some(out)
    }
}

/// A linear row of a part, over its columns: `low <= sum w x <= high`.
struct Line {
    of: Vec<(usize, f64)>,
    low: f64,
    high: f64,
}

/// All points of a part, by trying the values of one whole column after the other.
struct Listing<'a> {
    model: &'a ModelRepr,
    part: &'a Part,
    lines: Vec<Line>,
    /// Of each column here, its rows and factors.
    on: Vec<Vec<(usize, f64)>>,
    /// Rows that are not linear.
    bent: Vec<usize>,
    /// Columns that are not tried, each with the row that says what it is from others before it.
    defined: Vec<(usize, usize)>,
    whole: Vec<usize>,
    /// What the open columns of each row add at least and at most.
    ends: Vec<(f64, f64)>,
    steps: usize,
    rows: usize,
    x: Vec<f64>,
    out: BTreeMap<Vec<i64>, Point>,
}

/// The ends of a column, whole ones if it is.
fn ends_of(v: &VarInfo) -> (f64, f64) {
    match v.var_type {
        VarType::Continuous => (v.lb[0], v.ub[0]),
        _ => (v.lb[0].ceil(), v.ub[0].floor()),
    }
}

impl<'a> Listing<'a> {
    fn new(model: &'a ModelRepr, part: &'a Part, rows: usize) -> Option<Self> {
        let at: HashMap<usize, usize> = part.own.iter().enumerate().map(|(k, &j)| (j, k)).collect();
        let (mut lines, mut bent) = (Vec::new(), Vec::new());
        for &i in &part.rows {
            let c = &model.constraints[i];
            let (nodes, number) = crate::whole_rows::terms(model, c.body);
            let of: Option<Vec<(usize, f64)>> = (nodes.into_iter())
                .map(|t| crate::whole_rows::line(model, t))
                .collect();
            let Some(of) = of else {
                bent.push(i);
                continue;
            };
            let mut sums: BTreeMap<usize, f64> = BTreeMap::new();
            for (j, w) in of {
                *sums.entry(at[&j]).or_default() += w;
            }
            let side = c.rhs - number;
            let give = GIVE + SAME * side.abs();
            let (low, high) = match c.sense {
                ConstraintSense::Eq => (side - give, side + give),
                ConstraintSense::Le => (f64::NEG_INFINITY, side + give),
                ConstraintSense::Ge => (side - give, f64::INFINITY),
            };
            lines.push(Line {
                of: sums.into_iter().filter(|t| t.1 != 0.0).collect(),
                low,
                high,
            });
        }
        let var = |k: usize| &model.variables[part.own[k]];
        let all = 0..part.own.len();
        let (whole, mut open): (Vec<usize>, Vec<usize>) =
            all.partition(|&k| var(k).var_type != VarType::Continuous);
        // A column that is not whole has to follow from the others.
        let mut defined: Vec<(usize, usize)> = Vec::new();
        while !open.is_empty() {
            let (k, r) = open.iter().find_map(|&k| {
                let says = |l: &Line| {
                    let equal = l.low.is_finite() && l.high.is_finite();
                    let mut others = l.of.iter().filter(|t| t.0 != k);
                    equal && l.of.iter().any(|t| t.0 == k) && others.all(|t| !open.contains(&t.0))
                };
                Some((k, lines.iter().position(says)?))
            })?;
            open.retain(|&o| o != k);
            defined.push((k, r));
        }
        // So may a whole one with many values that no other one follows from.
        let mut used: BTreeSet<usize> = (defined.iter())
            .flat_map(|&(_, r)| lines[r].of.iter().map(|t| t.0))
            .collect();
        let mut first = Vec::new();
        for &k in &whole {
            let (lo, hi) = ends_of(var(k));
            if hi - lo < MANY || used.contains(&k) {
                continue;
            }
            let says = |l: &Line| {
                let equal = l.low.is_finite() && l.high.is_finite();
                let others = |&j: &usize| {
                    l.of.iter().any(|t| t.0 == j)
                        && (j == k || !first.iter().any(|f: &(usize, usize)| f.0 == j))
                };
                let whole_only = l.of.iter().all(|t| whole.contains(&t.0) && others(&t.0));
                equal && l.of.iter().any(|t| t.0 == k) && whole_only
            };
            if let Some(r) = lines.iter().position(says) {
                used.extend(lines[r].of.iter().map(|t| t.0));
                first.push((k, r));
            }
        }
        let whole: Vec<usize> = (whole.into_iter())
            .filter(|&k| !first.iter().any(|f| f.0 == k))
            .collect();
        first.extend(defined);
        let defined = first;
        let mut on = vec![Vec::new(); part.own.len()];
        let mut ends = Vec::new();
        for (r, l) in lines.iter().enumerate() {
            let (mut low, mut high) = (0.0, 0.0);
            for &(k, w) in &l.of {
                on[k].push((r, w));
                let (lo, hi) = ends_of(var(k));
                let (a, b) = (w * lo, w * hi);
                (low, high) = (low + a.min(b), high + a.max(b));
            }
            ends.push((low, high));
        }
        let finite = |k: &usize| (var(*k).ub[0] - var(*k).lb[0]) < 1e6;
        whole.iter().all(finite).then(|| Listing {
            model,
            part,
            lines,
            on,
            bent,
            defined,
            whole,
            ends,
            steps: 0,
            rows,
            x: vec![0.0; model.n_vars],
            out: BTreeMap::new(),
        })
    }

    /// Go on from the whole column `at`. `None` if there is too much to list.
    fn go(&mut self, at: usize, deadline: Option<Instant>) -> Option<()> {
        let Some(&k) = self.whole.get(at) else {
            self.take();
            let size = self.out.len() * (self.rows + self.part.own.len());
            return (self.out.len() <= POINTS && size <= NUMBERS).then_some(());
        };
        let (lo, hi) = ends_of(&self.model.variables[self.part.own[k]]);
        let on = std::mem::take(&mut self.on[k]);
        let was: Vec<(f64, f64)> = on.iter().map(|t| self.ends[t.0]).collect();
        let mut v = lo;
        let mut out = Some(());
        while v <= hi {
            self.steps += 1;
            if self.steps > STEPS || (self.steps.is_multiple_of(4096) && clock::over(deadline)) {
                out = None;
                break;
            }
            let mut good = true;
            for (&(r, w), &(low, high)) in on.iter().zip(&was) {
                let (a, b) = (w * lo, w * hi);
                self.ends[r] = (low - a.min(b) + w * v, high - a.max(b) + w * v);
                good &= self.ends[r].0 <= self.lines[r].high && self.ends[r].1 >= self.lines[r].low;
            }
            if good {
                self.x[self.part.own[k]] = v;
                out = self.go(at + 1, deadline);
                if out.is_none() {
                    break;
                }
            }
            v += 1.0;
        }
        for (t, was) in on.iter().zip(was) {
            self.ends[t.0] = was;
        }
        self.on[k] = on;
        out
    }

    /// The point of the values so far, if it is one.
    fn take(&mut self) {
        for &(k, r) in &self.defined {
            let line = &self.lines[r];
            let (mut rest, mut own) = (0.5 * (line.low + line.high), 1.0);
            for &(j, w) in &line.of {
                if j == k {
                    own = w;
                } else {
                    rest -= w * self.x[self.part.own[j]];
                }
            }
            let v = &self.model.variables[self.part.own[k]];
            let value = rest / own;
            let give = GIVE + SAME * value.abs();
            if value < v.lb[0] - give || value > v.ub[0] + give {
                return;
            }
            let mut value = value.clamp(v.lb[0], v.ub[0]);
            if v.var_type != VarType::Continuous {
                if (value - value.round()).abs() > give {
                    return;
                }
                value = value.round();
            }
            self.x[self.part.own[k]] = value;
        }
        let held = |l: &Line| {
            let sum: f64 = (l.of.iter())
                .map(|t| t.1 * self.x[self.part.own[t.0]])
                .sum();
            let give = SAME * sum.abs();
            sum >= l.low - give && sum <= l.high + give
        };
        let arena = &self.model.arena;
        let bent = |&i: &usize| {
            let c = &self.model.constraints[i];
            let v = arena.evaluate(c.body, &self.x);
            let give = GIVE + SAME * c.rhs.abs();
            match c.sense {
                ConstraintSense::Eq => (v - c.rhs).abs() <= give,
                ConstraintSense::Le => v <= c.rhs + give,
                ConstraintSense::Ge => v >= c.rhs - give,
            }
        };
        if !self.defined.is_empty() && !self.lines.iter().all(held) || !self.bent.iter().all(bent) {
            return;
        }
        let value = |t: &Term| t.0 * arena.evaluate(t.1, &self.x);
        let mut adds = vec![0.0; self.rows];
        for (i, t) in &self.part.terms {
            adds[*i] += value(t);
        }
        let cost: f64 = self.part.goal.iter().map(value).sum();
        // One that is not a number is no value of a function here.
        if !cost.is_finite() || adds.iter().any(|a| !a.is_finite()) {
            return;
        }
        let name: Vec<i64> = adds.iter().map(|&a| key(a)).collect();
        let better = |p: &Point| cost < p.cost;
        if self.out.get(&name).is_none_or(better) {
            let x = self.part.own.iter().map(|&j| self.x[j]).collect();
            self.out.insert(name, Point { adds, cost, x });
        }
    }
}

type Points = BTreeMap<Vec<i64>, Point>;

/// Points whose sums lie on a line with even steps: the first one, and how many steps there are.
struct Run {
    points: Vec<usize>,
}

/// Parts that take their points from one list.
struct Kind {
    /// The parts, each with what it costs more than the first list says, whatever its point is, and
    /// what it costs on top of that if it is not idle. Least of the latter first.
    parts: Vec<(usize, f64, f64)>,
    points: Vec<Point>,
    names: Vec<Vec<i64>>,
    /// The point that adds least to every row, if there is such a one.
    idle: Option<usize>,
    runs: Vec<Run>,
}

/// A sum of decimal numbers as it was meant.
fn clean(v: f64) -> f64 {
    let near = (v * 1e6).round() / 1e6;
    if (near - v).abs() <= 1e-12 * (1.0 + v.abs()) {
        near
    } else {
        v
    }
}

/// The least of `sum t` over the ends of its columns; each has to be linear in one column.
fn least(model: &ModelRepr, of: &[Term], sign: f64) -> f64 {
    let one = |t: &Term| -> Option<f64> {
        if let ExprNode::Constant(v) = model.arena.get(t.1) {
            return Some(sign * t.0 * v);
        }
        let (j, w) = crate::whole_rows::line(model, (t.1, sign * t.0))?;
        let (lo, hi) = ends_of(&model.variables[j]);
        Some((w * lo).min(w * hi))
    };
    let sum: Option<f64> = of.iter().map(one).sum();
    sum.filter(|s| !s.is_nan()).unwrap_or(f64::NEG_INFINITY)
}

/// The kinds of parts. `senses` has for each row its factor to read "at least", 0 for an equation.
fn kinds(lists: &[Points], senses: &[f64]) -> Vec<Kind> {
    let least = |of: &Points| -> Vec<f64> {
        let low = |i: usize| {
            let each = of.values().map(|p| senses[i] * p.adds[i]);
            each.fold(f64::INFINITY, f64::min)
        };
        (0..senses.len()).map(low).collect()
    };
    let idle = |of: &Points| -> Option<Vec<i64>> {
        let low = least(of);
        let is = |p: &Point| {
            let mut each = senses.iter().zip(&p.adds).zip(&low);
            each.all(|((&s, &a), &l)| s != 0.0 && same(s * a, l) || s == 0.0 && a == 0.0)
        };
        of.iter().find(|t| is(t.1)).map(|t| t.0.clone())
    };
    let mut order: Vec<usize> = (0..lists.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(lists[k].len()));
    let mut out: Vec<(Kind, usize)> = Vec::new();
    for k in order {
        let own = idle(&lists[k]);
        // By how much more than the list of `first` it costs, idle and not.
        let more = |first: usize| -> Option<(f64, f64)> {
            let (mut still, mut busy) = (None, None);
            for (name, p) in &lists[k] {
                let by = clean(p.cost - lists[first].get(name)?.cost);
                let to = match own.as_ref() == Some(name) {
                    true => &mut still,
                    false => &mut busy,
                };
                if !same(*to.get_or_insert(by), by) {
                    return None;
                }
            }
            let busy = busy?;
            Some((still.unwrap_or(busy), busy))
        };
        let found = out.iter_mut().find_map(|(kind, first)| {
            let alike = idle(&lists[*first]) == own;
            alike.then(|| more(*first)).flatten().map(|m| (kind, m))
        });
        if let Some((kind, (still, busy))) = found {
            kind.parts.push((k, still, clean(busy - still)));
            continue;
        }
        let names: Vec<Vec<i64>> = lists[k].keys().cloned().collect();
        let kind = Kind {
            parts: vec![(k, 0.0, 0.0)],
            points: lists[k].values().cloned().collect(),
            idle: own.and_then(|o| names.iter().position(|n| *n == o)),
            names,
            runs: Vec::new(),
        };
        out.push((kind, k));
    }
    let mut out: Vec<Kind> = out.into_iter().map(|t| t.0).collect();
    for kind in &mut out {
        kind.parts
            .sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
    }
    out
}

impl Kind {
    /// Points that some part may need: no other one costs no more and adds as much to every row, as far
    /// as a row can use it. `need` is what a row can use of one part.
    fn needed(&self, senses: &[f64], need: &[f64]) -> Vec<bool> {
        let n = self.points.len();
        let mut out = vec![true; n];
        if n * n * (1 + senses.len()) > WORK {
            return out;
        }
        let used: Vec<Vec<f64>> = (self.points.iter())
            .map(|p| {
                let each = p.adds.iter().zip(senses).zip(need);
                each.map(|((&a, &s), &n)| if s == 0.0 { a } else { (s * a).min(n) })
                    .collect()
            })
            .collect();
        // What an idle part saves at least.
        let fixed = self.parts.iter().map(|p| p.2).fold(f64::INFINITY, f64::min);
        // One that is left out is no reason to leave out another, so that no two do it to each other.
        for a in (0..n).filter(|&a| Some(a) != self.idle) {
            out[a] = !(0..n).any(|b| {
                let by = if Some(b) == self.idle { fixed } else { 0.0 };
                let (one, two) = (&used[a], &used[b]);
                let as_much = || {
                    let mut each = one.iter().zip(two).zip(senses);
                    each.all(|((&x, &y), &s)| s != 0.0 && y >= x || same(x, y))
                };
                let cheap = self.points[b].cost - self.points[a].cost - by <= 0.0;
                b != a && out[b] && cheap && as_much()
            });
        }
        out
    }

    /// The points that are needed, in runs.
    fn run(&mut self, senses: &[f64], need: &[f64]) {
        let needed = self.needed(senses, need);
        let zero = match self.idle {
            Some(i) => self.points[i].adds.clone(),
            None => vec![0.0; senses.len()],
        };
        // By direction: how far each point is, and which one it is.
        let mut ways: BTreeMap<Vec<i64>, Vec<(f64, usize)>> = BTreeMap::new();
        for (a, p) in self.points.iter().enumerate() {
            if Some(a) == self.idle {
                continue;
            }
            let by: Vec<f64> = p.adds.iter().zip(&zero).map(|(x, z)| x - z).collect();
            let first = by.iter().copied().find(|v| v.abs() > SAME).unwrap_or(1.0);
            let way = by.iter().map(|v| key(v / first.abs())).collect();
            ways.entry(way).or_default().push((first.abs(), a));
        }
        for mut of in ways.into_values() {
            of.sort_by(|a, b| a.0.total_cmp(&b.0));
            let far: BTreeMap<i64, usize> = (of.iter().enumerate())
                .map(|(t, p)| (key(p.0), t))
                .collect();
            let mut taken = vec![false; of.len()];
            let point = |t: usize| &self.points[of[t].1];
            for t in 0..of.len() {
                if taken[t] {
                    continue;
                }
                let mut best = vec![t];
                for next in t + 1..of.len().min(t + 1 + NEXT) {
                    let step = of[next].0 - of[t].0;
                    if step < GIVE {
                        continue;
                    }
                    let (a, b) = (point(t), point(next));
                    let on = |c: &Point, k: f64| {
                        let mut each = c.adds.iter().zip(a.adds.iter().zip(&b.adds));
                        same(c.cost, a.cost + k * (b.cost - a.cost))
                            && each.all(|(&c, (&a, &b))| same(c, a + k * (b - a)))
                    };
                    let mut run = vec![t];
                    for k in 1..of.len() {
                        let at = far.get(&key(of[t].0 + k as f64 * step));
                        let good = |at: usize| {
                            run.last() < Some(&at) && !taken[at] && on(point(at), k as f64)
                        };
                        match at.filter(|&&at| good(at)) {
                            Some(&at) => run.push(at),
                            None => break,
                        }
                    }
                    if run.len() > best.len().max(2) {
                        best = run;
                    }
                }
                best.iter().for_each(|&t| taken[t] = true);
                // From the first to the last one that is needed.
                let points: Vec<usize> = best.into_iter().map(|t| of[t].1).collect();
                let first = points.iter().position(|&a| needed[a]);
                let last = points.iter().rposition(|&a| needed[a]);
                if let (Some(first), Some(last)) = (first, last) {
                    self.runs.push(Run {
                        points: points[first..=last].to_vec(),
                    });
                }
            }
        }
    }
}

/// The columns of a kind in the linear model: of each run how many parts take it, and their steps.
struct Columns {
    takes: Vec<usize>,
    steps: Vec<Option<usize>>,
}

/// The model over the lists.
struct Linear {
    model: ModelRepr,
    at: BTreeMap<usize, usize>,
    columns: Vec<Columns>,
}

/// The linear model. The cost of it is that of the model, to be made least.
fn written(model: &ModelRepr, split: &Split, kinds: &[Kind]) -> Linear {
    let mut w = Writer::new(model, split.free.iter().copied());
    for &t in &split.goal {
        let t = w.term(t);
        w.aim(t);
    }
    let mut rows: Vec<Vec<ExprId>> = (split.rows.iter())
        .map(|(_, rest)| rest.iter().map(|&t| w.term(t)).collect())
        .collect();
    let mut fixed: Vec<f64> = vec![0.0; rows.len()];
    let (mut number, mut out) = (0.0, Vec::new());
    for kind in kinds {
        let most = kind.parts.len() as f64;
        number += kind.parts.iter().map(|p| p.1).sum::<f64>();
        let zero = kind.idle.map(|i| kind.points[i].clone());
        if let Some(z) = &zero {
            number += most * z.cost;
            fixed
                .iter_mut()
                .zip(&z.adds)
                .for_each(|(f, a)| *f += most * a);
        }
        let even = kind.parts.iter().all(|p| p.2 == kind.parts[0].2);
        let (mut takes, mut steps) = (Vec::new(), Vec::new());
        for run in &kind.runs {
            let first = &kind.points[run.points[0]];
            let y = w.variable(VarType::Integer, 0.0, most);
            let far = run.points.len() - 1;
            let next = run.points.get(1).map(|&a| &kind.points[a]);
            let v = next.map(|next| {
                let v = w.variable(VarType::Integer, 0.0, most * far as f64);
                let row = vec![w.times(1.0, v), w.times(-(far as f64), y)];
                w.row(row, ConstraintSense::Le, 0.0);
                (v, next)
            });
            let more = |a: f64, z: Option<f64>| clean(a - z.unwrap_or(0.0));
            let own = more(first.cost, zero.as_ref().map(|z| z.cost));
            let own = own + if even { kind.parts[0].2 } else { 0.0 };
            let mut aims = vec![(clean(own), y)];
            aims.extend(v.map(|(v, next)| (clean(next.cost - first.cost), v)));
            for (a, j) in aims.into_iter().filter(|t| t.0 != 0.0) {
                let t = w.times(a, j);
                w.aim(t);
            }
            for (i, row) in rows.iter_mut().enumerate() {
                let a = more(first.adds[i], zero.as_ref().map(|z| z.adds[i]));
                let b = v.map(|(v, next)| (clean(next.adds[i] - first.adds[i]), v));
                for (a, j) in [Some((a, y)), b]
                    .into_iter()
                    .flatten()
                    .filter(|t| t.0 != 0.0)
                {
                    row.push(w.times(a, j));
                }
            }
            takes.push(y);
            steps.push(v.map(|t| t.0));
        }
        let mut count: Vec<ExprId> = takes.iter().map(|&y| w.times(1.0, y)).collect();
        match zero {
            None => w.row(count, ConstraintSense::Eq, most),
            Some(_) if even => w.row(count, ConstraintSense::Le, most),
            // The parts that are not idle are those for which that costs least.
            Some(_) => {
                let busy: Vec<usize> = (kind.parts.iter())
                    .map(|p| {
                        let u = w.variable(VarType::Binary, 0.0, 1.0);
                        let t = w.times(p.2, u);
                        w.aim(t);
                        u
                    })
                    .collect();
                count.extend(busy.iter().map(|&u| w.times(-1.0, u)));
                w.row(count, ConstraintSense::Eq, 0.0);
                for two in busy.windows(2) {
                    let row = vec![w.times(1.0, two[0]), w.times(-1.0, two[1])];
                    w.row(row, ConstraintSense::Ge, 0.0);
                }
            }
        }
        out.push(Columns { takes, steps });
    }
    for (((i, _), row), fixed) in split.rows.iter().zip(rows).zip(fixed) {
        let c = &model.constraints[*i];
        w.row(row, c.sense, clean(c.rhs - fixed));
    }
    let number = w.out.arena.add(ExprNode::Constant(clean(number)));
    w.aim(number);
    let at = w.at.clone();
    Linear {
        model: w.finish(),
        at,
        columns: out,
    }
}

impl Linear {
    /// The point of `model` for one of the linear model, if the parts have the points that are asked for.
    fn whole(
        &self,
        n: usize,
        parts: &[Part],
        lists: &[Points],
        kinds: &[Kind],
        x: &[f64],
    ) -> Option<Vec<f64>> {
        let mut out = vec![0.0; n];
        self.at.iter().for_each(|(&j, &here)| out[j] = x[here]);
        for (kind, of) in kinds.iter().zip(&self.columns) {
            let mut items: Vec<usize> = Vec::new();
            for (run, (&y, v)) in kind.runs.iter().zip(of.takes.iter().zip(&of.steps)) {
                let many = x[y].round().max(0.0) as usize;
                let all = v.map_or(0, |v| x[v].round().max(0.0) as usize);
                for k in 0..many {
                    // As even as it goes.
                    let steps = all / many + usize::from(k < all % many);
                    items.push(*run.points.get(steps)?);
                }
            }
            // Each to a part that has it, those first for which that costs least.
            let mut taken: Vec<Option<usize>> = vec![None; items.len()];
            let has = |part: usize, item: usize| {
                lists[kind.parts[part].0].contains_key(&kind.names[items[item]])
            };
            for part in 0..kind.parts.len() {
                give(part, &has, &mut taken, &mut vec![false; items.len()]);
            }
            let mut point: Vec<Option<usize>> = vec![kind.idle; kind.parts.len()];
            for (item, part) in taken.into_iter().enumerate() {
                point[part?] = Some(items[item]);
            }
            for (p, at) in kind.parts.iter().zip(point) {
                let own = lists[p.0].get(&kind.names[at?])?;
                (parts[p.0].own.iter().zip(&own.x)).for_each(|(&j, &v)| out[j] = v);
            }
        }
        Some(out)
    }
}

/// Find an item for `part`, if need be by a change for others.
fn give(
    part: usize,
    has: &dyn Fn(usize, usize) -> bool,
    taken: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for item in 0..taken.len() {
        if seen[item] || !has(part, item) {
            continue;
        }
        seen[item] = true;
        let free = match taken[item] {
            None => true,
            Some(other) => give(other, has, taken, seen),
        };
        if free {
            taken[item] = Some(part);
            return true;
        }
    }
    false
}

/// A model by the lists of its parts.
struct Lists {
    split: Split,
    lists: Vec<Points>,
    kinds: Vec<Kind>,
}

/// The lists of `model`; `None` where it is no such model.
fn read(model: &ModelRepr, deadline: Option<Instant>) -> Option<Lists> {
    let split = Split::of(model)?;
    if split.parts.len() < PARTS {
        return None;
    }
    let mut lists = Vec::new();
    for part in &split.parts {
        let mut of = Listing::new(model, part, split.rows.len())?;
        of.go(0, deadline)?;
        if of.out.is_empty() {
            return None;
        }
        lists.push(of.out);
    }
    let senses: Vec<f64> = (split.rows.iter())
        .map(|(i, _)| match model.constraints[*i].sense {
            ConstraintSense::Ge => 1.0,
            ConstraintSense::Le => -1.0,
            ConstraintSense::Eq => 0.0,
        })
        .collect();
    let mut kinds = kinds(&lists, &senses);
    // What a row can use of one part: what the others and the rest may leave open at most.
    let lows: Vec<Vec<f64>> = (lists.iter())
        .map(|of| {
            let low = |i: usize| {
                of.values()
                    .map(|p| senses[i] * p.adds[i])
                    .fold(f64::INFINITY, f64::min)
            };
            (0..senses.len()).map(low).collect()
        })
        .collect();
    for kind in &mut kinds {
        let one = kind.parts[0].0;
        let need: Vec<f64> = (split.rows.iter().enumerate())
            .map(|(r, (i, rest))| {
                let others: f64 = (0..lists.len())
                    .filter(|&k| k != one)
                    .map(|k| lows[k][r])
                    .sum();
                let side = senses[r] * model.constraints[*i].rhs;
                let need = side - others - least(model, rest, senses[r]);
                // A part with fewer points may add more at least. And none may come to add less
                // than it does at least, even if the row is met without it: others count on that.
                let own = kind.parts.iter().map(|p| lows[p.0][r]);
                let own = own.fold(f64::NEG_INFINITY, f64::max);
                own + (need - lows[one][r]).max(0.0) + GIVE
            })
            .collect();
        kind.run(&senses, &need);
    }
    let lines: usize = kinds.iter().map(|k| k.runs.len()).sum();
    (lines <= LINES).then_some(Lists {
        split,
        lists,
        kinds,
    })
}

/// Solve `model` by the lists of its parts. What is not closed in time comes back with its bound.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.lists || hooked {
        return None;
    }
    let started = Instant::now();
    let reading = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let of = read(model, reading.and_then(|t| started.checked_add(t)))?;
    // Where no two are alike a list only takes the place of a product, which is no gain.
    if of.kinds.iter().all(|k| k.parts.len() == 1) {
        return None;
    }
    of.solve(model, opts, started)
}

impl Lists {
    fn solve(&self, model: &ModelRepr, opts: &SolveOptions, started: Instant) -> Option<Solution> {
        let Lists {
            split,
            lists,
            kinds,
        } = self;
        let linear = written(model, split, kinds);
        if let Some(log) = &opts.log {
            log.line(&format!(
            "{} parts with {} points in all, {} kinds: a linear model with {} columns and {} rows",
            split.parts.len(),
            lists.iter().map(BTreeMap::len).sum::<usize>(),
            kinds.len(),
            linear.model.n_vars,
            linear.model.constraints.len(),
        ));
        }
        let mut own = crate::remaining(opts, started);
        (own.start, own.finder) = (None, None);
        let found = solve_linear(&linear.model, &own)?.ok()?;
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
        let point = found
            .x
            .and_then(|x| linear.whole(model.n_vars, &split.parts, lists, kinds, &x));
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
}

#[cfg(test)]
#[path = "lists_tests.rs"]
mod tests;
