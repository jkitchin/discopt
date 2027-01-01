//! A cost that weighs a running sum by what one row adds up.
//!
//! States `x_0 .. x_n` with `x_i - x_(i-1) = d_i(u)`, a cost `sum_v g_v(u_v) x_(k(v))` and a row
//! `sum_v g_v(u_v) = L`: the height of a hanging chain times its length, for a chain of the length
//! `L`. The states are as free as the controls `u`, and a product of a state with a function of a
//! control is in no way convex. But a sum of products of one sum's steps with the other sum can
//! be summed by the steps of that other one,
//!
//! `sum_v g_v x_(k(v)) = x_0 L + sum_i d_i (L - s_i)`,
//!
//! with `s_i` what the row has added up before the step `i`. So the states are gone, and the only
//! number that is handed from one control to the next is `s`. What is left of the states is where
//! they end, and that gets a price.
//!
//! The least cost is then a table over one number, from the last control to the first. That the row ends
//! at `L` gets a price `l (s - L) + r/2 (s - L)^2`. For given controls the cost is linear in `s`
//! but for that square, so the least cost minus the square is concave in `s`, and a line between
//! two of its values is below it. Without the square the bound of the chain is 82 % short; with
//! the `r` that outweighs the steps, `r g >= |d|`, no gap is left but that of the grid, which falls
//! with its square (`docs/dev/performance/3049-running-sums.md`).
//!
//! Every value is a lower bound: between two values of a control by the largest second derivative
//! there, in interval arithmetic, and each rounding is taken off.

use crate::linear::gap_closed;
use crate::timestep::{number, power_of, reads, Read, Reader, Term};
use crate::{PounceLocal, Solution, SolveOptions, SolveStatus};
use discopt_core::bnb::curvature::Along;
use discopt_core::bnb::spatial_solve::{first_point, root_box, SolveMethod};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, ObjectiveSense, VarInfo, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;
use std::rc::Rc;
use std::time::Duration;

type Q = BigRational;

/// Of the time, the part that this may take.
const SHARE: u32 = 2;
/// Steps of the table at first and at most.
const STEPS: usize = 500;
const FINEST: usize = 32_000;
/// Of the gap, what the steps of the controls may cost.
const FOR_CONTROLS: f64 = 0.25;
/// Most values of one control, and most tries for them.
const VALUES: usize = 20_000;
const TRIED: usize = 4 * VALUES;
/// How far beyond `L` the values of `g` may go that are looked at, as a part of it. The table is as
/// long as that.
const BEYOND: f64 = 2.0;
/// Of the gap, what may be left.
const CLOSED: f64 = 0.9;
/// Most parts of the box.
const PARTED: usize = 200;
/// Parts of the table, each with its own slopes.
const PARTS: usize = 48;
/// More than all roundings of one value are off, as a part of the numbers in it.
const ROUND: f64 = 64.0 * f64::EPSILON;
/// Most nodes of the expressions, and most rows beside that of `L` that have a price.
const LARGEST: usize = 2_000_000;
const PRICED: usize = 8;

/// A function of one control: for each product of functions of it, how often it stands there. The
/// products go by how they are spelled, with any control as `x`.
type Fun = BTreeMap<String, (Q, Vec<ExprId>)>;

fn add(f: &mut Fun, key: &str, of: &[ExprId], by: Q) {
    let own = f
        .entry(key.to_string())
        .or_insert_with(|| (Q::zero(), of.to_vec()));
    own.0 += by;
    if own.0.is_zero() {
        f.remove(key);
    }
}

fn add_all(f: &mut Fun, other: &Fun, by: &Q) {
    for (key, (c, of)) in other {
        add(f, key, of, c * by);
    }
}

/// How often `g` is in `f`: `f = by g`.
fn times_of(f: &Fun, g: &Fun) -> Option<Q> {
    let (key, (c, _)) = f.iter().next()?;
    let by = c / &g.get(key)?.0;
    let same = |(key, (c, _)): (&String, &(Q, _))| {
        g.get(key).is_some_and(|(own, _): &(Q, _)| *c == own * &by)
    };
    (f.len() == g.len() && f.iter().all(same)).then_some(by)
}

fn spell(arena: &ExprArena, id: ExprId, into: &mut String) -> Option<()> {
    if let Some(v) = number(arena, id) {
        write!(into, "{v:e}").ok()?;
        return Some(());
    }
    match arena.get(id) {
        ExprNode::Variable { size: 1, .. } => into.push('x'),
        ExprNode::UnaryOp { op, operand } => {
            write!(into, "{op:?}(").ok()?;
            spell(arena, *operand, into)?;
            into.push(')');
        }
        ExprNode::BinaryOp { op, left, right } => {
            write!(into, "{op:?}(").ok()?;
            spell(arena, *left, into)?;
            into.push(',');
            spell(arena, *right, into)?;
            into.push(')');
        }
        ExprNode::FunctionCall { func, args } => {
            write!(into, "{func:?}(").ok()?;
            for &a in args {
                spell(arena, a, into)?;
                into.push(',');
            }
            into.push(')');
        }
        ExprNode::SumOver { terms } => {
            into.push_str("sum(");
            for &t in terms {
                spell(arena, t, into)?;
                into.push(',');
            }
            into.push(')');
        }
        _ => return None,
    }
    Some(())
}

fn exact(v: f64) -> Option<Q> {
    Q::from_float(v)
}

/// The number before the functions of a term.
fn factor(t: &Term) -> Option<Q> {
    let all = |of: &[f64]| {
        of.iter()
            .try_fold(Q::one(), |all, &v| Some(all * exact(v)?))
    };
    let below = all(&t.den)?;
    (!below.is_zero()).then(|| all(&t.num).map(|v| v / below))?
}

/// For each control, how often its function weighs each state.
type Shares = BTreeMap<usize, BTreeMap<usize, Q>>;

/// What a term says: a number times a state, if there is one, times functions of one control.
struct Said {
    by: Q,
    state: Option<usize>,
    control: Option<(usize, String, Vec<ExprId>)>,
}

fn said(arena: &ExprArena, (t, on): &Read, state: &[bool]) -> Option<Said> {
    let (mut own, mut rest) = (None, Vec::new());
    for (&f, on) in t.of.iter().zip(on) {
        match power_of(arena, f) {
            Some((j, 1.0)) if state[j] => {
                if own.replace(j).is_some() {
                    return None;
                }
            }
            _ if on.iter().any(|&j| state[j]) => return None,
            _ => rest.push(f),
        }
    }
    let of: BTreeSet<usize> = reads(on).into_iter().filter(|&j| !state[j]).collect();
    let control = match of.into_iter().collect::<Vec<_>>()[..] {
        [] if rest.is_empty() => None,
        [v] => {
            let spelled = |&f: &ExprId| {
                let mut s = String::new();
                spell(arena, f, &mut s).map(|()| (s, f))
            };
            let mut all = rest.iter().map(spelled).collect::<Option<Vec<_>>>()?;
            all.sort_by(|a, b| a.0.cmp(&b.0));
            let key: Vec<&str> = all.iter().map(|a| a.0.as_str()).collect();
            Some((v, key.join("*"), all.iter().map(|a| a.1).collect()))
        }
        _ => return None,
    };
    let by = factor(t)?;
    Some(Said {
        by,
        state: own,
        control,
    })
}

/// A row: its states, the functions of its controls, and what they add up to.
#[derive(Default)]
struct Row {
    states: BTreeMap<usize, Q>,
    controls: BTreeMap<usize, Fun>,
    equals: Q,
}

/// What one control does.
#[derive(Default, Clone)]
struct Stage {
    /// The control.
    j: usize,
    /// What it adds to the row of `L`.
    g: Fun,
    /// What it adds to the last state.
    d: Fun,
    /// Its own cost.
    cost: Fun,
    /// A cost is `g` times this.
    beside: Fun,
    /// What it adds to the other rows.
    rows: Vec<Fun>,
}

/// The model without its states, to be minimised.
struct Sums {
    stages: Vec<Stage>,
    /// What the first row adds up to.
    length: Q,
    /// How often `g x` is in the cost.
    often: Q,
    /// The other rows' sides.
    sides: Vec<Q>,
    /// The first and the last state, and what the last one is without controls if the first is 0.
    ends: [usize; 2],
    drift: Q,
    /// How often the first state is in the cost beside `often L`.
    first: Q,
    constant: Q,
}

impl Sums {
    /// `None` if the model is of another kind.
    fn of(model: &ModelRepr) -> Option<Sums> {
        let arena = &model.arena;
        let plain = |v: &VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
        let equal = |c: ConstraintSense| c == ConstraintSense::Eq;
        if arena.len() > LARGEST
            || !model.variables.iter().all(plain)
            || !model.constraints.iter().all(|c| equal(c.sense))
        {
            return None;
        }
        // The cost has products of two variables, and each row is a sum of functions of one.
        let mut reader = Reader::new(arena);
        let goal = reader.read(model.objective)?;
        let most = goal.iter().map(|(_, on)| reads(on).len()).max();
        if most != Some(2) {
            return None;
        }
        let mut bodies = Vec::with_capacity(model.constraints.len());
        for c in &model.constraints {
            let terms = reader.read(c.body)?;
            if terms.iter().any(|(_, on)| reads(on).len() > 1) {
                return None;
            }
            bodies.push(terms);
        }
        // A state is never within a function.
        let mut state = vec![true; model.n_vars];
        for (t, on) in bodies.iter().flatten().chain(&goal) {
            for (&f, on) in t.of.iter().zip(on) {
                if power_of(arena, f).is_none_or(|(_, p)| p != 1.0) {
                    on.iter().for_each(|&j| state[j] = false);
                }
            }
        }
        let mut rows = Vec::with_capacity(bodies.len());
        for (body, c) in bodies.iter().zip(&model.constraints) {
            let mut row = Row {
                equals: exact(c.rhs)?,
                ..Row::default()
            };
            for t in body {
                let t = said(arena, t, &state)?;
                match (t.state, t.control) {
                    (None, None) => row.equals -= t.by,
                    (Some(x), None) => *row.states.entry(x).or_default() += t.by,
                    (None, Some((v, key, of))) => {
                        add(row.controls.entry(v).or_default(), &key, &of, t.by)
                    }
                    _ => return None,
                }
            }
            row.states.retain(|_, c| !c.is_zero());
            row.controls.retain(|_, f| !f.is_empty());
            rows.push(row);
        }
        let (steps, sums): (Vec<Row>, Vec<Row>) =
            rows.into_iter().partition(|r| !r.states.is_empty());
        // What adds up is positive.
        let turned = |mut r: Row| {
            if r.equals.is_negative() {
                r.equals = -r.equals;
                let all = r.controls.values_mut().flat_map(|f| f.values_mut());
                all.for_each(|(c, _)| *c = -std::mem::take(c));
            }
            r
        };
        let sums: Vec<Row> = sums.into_iter().map(turned).collect();
        let (order, steps) = in_a_line(model, steps)?;
        let place: HashMap<usize, usize> = order.iter().enumerate().map(|(k, &x)| (x, k)).collect();

        // The cost: numbers of states, functions of controls, and products of the two.
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => Q::one(),
            ObjectiveSense::Maximize => -Q::one(),
        };
        let mut constant = Q::zero();
        let mut alone = vec![Q::zero(); order.len()];
        let mut own: BTreeMap<usize, Fun> = BTreeMap::new();
        let mut beside: BTreeMap<usize, BTreeMap<usize, Fun>> = BTreeMap::new();
        for t in &goal {
            let t = said(arena, t, &state)?;
            let by = t.by * &sign;
            let at = match t.state {
                Some(x) => Some(*place.get(&x)?),
                None => None,
            };
            match (at, t.control) {
                (None, None) => constant += by,
                (Some(k), None) => alone[k] += by,
                (None, Some((v, key, of))) => add(own.entry(v).or_default(), &key, &of, by),
                (Some(k), Some((v, key, of))) => {
                    let all = beside.entry(v).or_default();
                    add(all.entry(k).or_default(), &key, &of, by);
                }
            }
        }
        for all in beside.values_mut() {
            all.retain(|_, f| !f.is_empty());
        }
        beside.retain(|_, all| !all.is_empty());
        if beside.is_empty() {
            return None;
        }
        // The row that adds up what the states are weighed by, and how often each state has it.
        let shares = |row: &Row| -> Option<(Q, Shares)> {
            if row.controls.len() != beside.len() {
                return None;
            }
            let (mut often, mut all) = (None, BTreeMap::new());
            for (v, by_state) in &beside {
                let g = row.controls.get(v)?;
                let of = |(&k, f): (&usize, &Fun)| Some((k, times_of(f, g)?));
                let own = by_state
                    .iter()
                    .map(of)
                    .collect::<Option<BTreeMap<_, _>>>()?;
                let sum: Q = own.values().sum();
                if *often.get_or_insert_with(|| sum.clone()) != sum {
                    return None;
                }
                all.insert(*v, own);
            }
            often.filter(|o| !o.is_zero()).map(|o| (o, all))
        };
        let (which, (often, shares)) =
            (sums.iter().enumerate()).find_map(|(i, r)| Some((i, shares(r)?)))?;
        let length = &sums[which];
        let others: Vec<&Row> = (sums.iter().enumerate())
            .filter(|&(i, _)| i != which)
            .map(|(_, r)| r)
            .collect();
        let reads_others = |v: &usize| shares.contains_key(v);
        let known = (steps.iter().chain(others.iter().copied()))
            .all(|r| r.controls.keys().all(reads_others))
            && own.keys().all(reads_others);
        if !known || others.len() > PRICED {
            return None;
        }

        // In which steps each control is, `1` for that from the first state to the second.
        let mut of_control: BTreeMap<usize, Vec<(usize, &Fun)>> = BTreeMap::new();
        for (i, r) in steps.iter().enumerate() {
            for (v, f) in &r.controls {
                of_control.entry(*v).or_default().push((i + 1, f));
            }
        }
        let mut line: Vec<(usize, usize, usize)> = (shares.iter())
            .map(|(&v, s)| (*s.keys().next().unwrap(), *s.keys().last().unwrap(), v))
            .collect();
        line.sort_unstable();
        // All before a control have ended where it makes a step, and all behind it have not begun.
        let n = line.len();
        let (mut ended, mut begins) = (vec![0; n + 1], vec![usize::MAX; n + 1]);
        for k in 0..n {
            ended[k + 1] = ended[k].max(line[k].1 + 1);
            begins[n - 1 - k] = begins[n - k].min(line[n - 1 - k].0);
        }
        for (k, (_, _, v)) in line.iter().enumerate() {
            let steps = of_control.get(v).map_or(&[][..], |s| s);
            if !(steps.iter()).all(|&(i, _)| ended[k] <= i && i <= begins[k + 1]) {
                return None;
            }
        }
        // A state is the first one, what the controls add, and a number.
        let mut drift = vec![Q::zero()];
        for r in &steps {
            let last = drift.last()? + &r.equals;
            drift.push(last);
        }
        constant += alone.iter().zip(&drift).map(|(c, d)| c * d).sum::<Q>();
        // From each step on, how often the states behind it are in the cost by themselves.
        let mut behind = vec![Q::zero(); order.len() + 1];
        for k in (0..order.len()).rev() {
            behind[k] = &behind[k + 1] + &alone[k];
        }
        let stage = |&(_, _, v): &(usize, usize, usize)| {
            let g = length.controls[&v].clone();
            let mut s = Stage {
                j: v,
                cost: own.get(&v).cloned().unwrap_or_default(),
                rows: (others.iter())
                    .map(|r| r.controls.get(&v).cloned().unwrap_or_default())
                    .collect(),
                ..Stage::default()
            };
            let moved: Q = shares[&v].iter().map(|(&k, by)| by * &drift[k]).sum();
            add_all(&mut s.cost, &g, &moved);
            for &(i, f) in of_control.get(&v).into_iter().flatten() {
                let minus = -Q::one();
                add_all(&mut s.d, f, &minus);
                add_all(&mut s.cost, f, &-&behind[i]);
                let part: Q = shares[&v].range(i..).map(|(_, by)| by).sum();
                add_all(&mut s.beside, f, &(&often - part));
            }
            s.g = g;
            s
        };
        Some(Sums {
            stages: line.iter().map(stage).collect(),
            length: length.equals.clone(),
            often,
            sides: others.iter().map(|r| r.equals.clone()).collect(),
            ends: [order[0], *order.last()?],
            drift: drift.pop()?,
            first: behind[0].clone(),
            constant,
        })
    }
}

/// The states in the order in which the rows lead from one to the next, from one with two ends, and
/// the rows for that: `x_i - x_(i-1) + controls = equals`.
fn in_a_line(model: &ModelRepr, mut steps: Vec<Row>) -> Option<(Vec<usize>, Vec<Row>)> {
    let mut next: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, r) in steps.iter().enumerate() {
        let two: Vec<(&usize, &Q)> = r.states.iter().collect();
        let [(a, c), (b, d)] = two[..] else {
            return None;
        };
        if !(c + d).is_zero() {
            return None;
        }
        next.entry(*a).or_default().push(i);
        next.entry(*b).or_default().push(i);
    }
    let ends: Vec<usize> = (next.iter())
        .filter(|(_, rows)| rows.len() == 1)
        .map(|(&x, _)| x)
        .collect();
    let [a, b] = ends[..] else {
        return None;
    };
    let wide = |x: usize| model.variables[x].ub[0] - model.variables[x].lb[0];
    let mut at = if wide(b) < wide(a) { b } else { a };
    let (mut order, mut rows, mut from) = (vec![at], Vec::new(), None);
    while let Some(&i) = next[&at].iter().find(|&&i| Some(i) != from) {
        let row = &mut steps[i];
        let to = *row.states.keys().find(|&&x| x != at)?;
        let by = Q::one() / &row.states[&to];
        let mut own = Row {
            equals: &row.equals * &by,
            ..Row::default()
        };
        for (v, f) in &row.controls {
            add_all(own.controls.entry(*v).or_default(), f, &by);
        }
        rows.push(own);
        (at, from) = (to, Some(i));
        order.push(at);
        if order.len() > next.len() {
            return None;
        }
    }
    (order.len() == next.len()).then_some((order, rows))
}

/// An interval around `v`.
fn around(v: &Q) -> Option<(f64, f64)> {
    let near = v.to_f64().filter(|v| v.is_finite())?;
    if exact(near).as_ref() == Some(v) {
        return Some((near, near));
    }
    Some((near.next_down(), near.next_up()))
}

fn constant(v: (f64, f64)) -> Along {
    Along {
        v,
        ..Along::number(0.0)
    }
}

/// [`Fun`] with its numbers as intervals.
type Ready = Vec<((f64, f64), Vec<ExprId>)>;

fn ready(f: &Fun) -> Option<Ready> {
    f.values()
        .map(|(c, of)| Some((around(c)?, of.clone())))
        .collect()
}

fn along(arena: &ExprArena, f: &Ready, j: usize, x: &Along) -> Option<Along> {
    let mut all = Along::number(0.0);
    for (c, of) in f {
        let mut own = constant(*c);
        for &f in of {
            own = own.times(&Along::expression(arena, f, j, x)?);
        }
        all = all.plus(&own);
    }
    Some(all)
}

/// A price for where the last state ends, for the row of `L`, half of that for its square, and for each other row.
#[derive(Clone, Debug, Default)]
struct Prices {
    end: f64,
    line: f64,
    square: f64,
    rows: Vec<f64>,
}

/// What a control does to the cost: `a (L - s) + own` and `g`, for the price of the square apart.
struct Parts {
    a: Along,
    own: Along,
    g: Along,
}

struct Prepared {
    j: usize,
    often: (f64, f64),
    g: Ready,
    d: Ready,
    cost: Ready,
    beside: Ready,
    rows: Vec<Ready>,
    /// The same for two controls that do the same.
    kind: String,
}

impl Prepared {
    fn of(s: &Stage, often: &Q, ends: (f64, f64)) -> Option<Prepared> {
        let mut kind = format!("{ends:?}");
        for f in [&s.g, &s.d, &s.cost, &s.beside].into_iter().chain(&s.rows) {
            kind.push('|');
            for (key, (c, _)) in f {
                write!(kind, "{c} {key};").ok()?;
            }
        }
        Some(Prepared {
            j: s.j,
            often: around(often)?,
            g: ready(&s.g)?,
            d: ready(&s.d)?,
            cost: ready(&s.cost)?,
            beside: ready(&s.beside)?,
            rows: s.rows.iter().map(ready).collect::<Option<_>>()?,
            kind,
        })
    }

    fn at(&self, arena: &ExprArena, x: &Along, p: &Prices) -> Option<Parts> {
        let of = |f: &Ready| along(arena, f, self.j, x);
        let (g, d) = (of(&self.g)?, of(&self.d)?);
        let priced = |f: &Along, by: f64| f.times(&Along::number(by));
        let mut own = of(&self.cost)?.plus(&g.times(&of(&self.beside)?));
        own = own.plus(&priced(&d, p.end)).plus(&priced(&g, p.line));
        for (f, &by) in self.rows.iter().zip(&p.rows) {
            own = own.plus(&priced(&of(f)?, by));
        }
        let a = d.times(&constant(self.often));
        Some(Parts { a, own, g })
    }
}

/// The values of a control that are tried, and what is between them. There are none where each has
/// more of `g` than any point.
#[derive(Default)]
struct Grid {
    /// For each value: of `p (L - s) + q + E(s + g)`, the three numbers, and how far they may be off.
    p: Vec<f64>,
    q: Vec<f64>,
    g: Vec<f64>,
    off: Vec<[f64; 3]>,
    u: Vec<f64>,
    between: Vec<Between>,
    /// The least of `g`, and the most.
    least: f64,
    most: f64,
}

/// Between two values of a control.
struct Between {
    /// An eighth of the square of its length.
    eighth: f64,
    /// The second derivatives of `a` and of `g`, and the most of all else that is bent.
    a: (f64, f64),
    g: (f64, f64),
    rest: f64,
    /// The values of `g`.
    values: (f64, f64),
}

fn most_of(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 * b.0).max(a.0 * b.1).max(a.1 * b.0).max(a.1 * b.1)
}

impl Between {
    /// The most that the cost is below the lower one of the two ends, for `L - s` and the slope of
    /// what is behind within these.
    fn off(&self, left: (f64, f64), slope: (f64, f64)) -> f64 {
        let bent = most_of(self.a, left) + self.rest + most_of(self.g, slope);
        let size = |v: (f64, f64)| v.0.abs().max(v.1.abs());
        let all = size(self.a) * size(left) + self.rest.abs() + size(self.g) * size(slope);
        self.eighth * (bent + ROUND * all).max(0.0)
    }
}

/// What a grid is made for.
struct Want<'a> {
    prices: &'a Prices,
    length: f64,
    /// For one value of the control, and for all that the row of `L` adds up.
    each: f64,
    all: f64,
    /// Slopes of the least cost, as they were so far.
    slopes: (f64, f64),
    /// More of `g` than this no point has.
    top: f64,
    deadline: Option<Instant>,
}

impl Grid {
    fn of(arena: &ExprArena, s: &Prepared, (lo, hi): (f64, f64), w: &Want) -> Option<Grid> {
        let mut grid = Grid {
            least: f64::INFINITY,
            most: f64::NEG_INFINITY,
            ..Grid::default()
        };
        let square = w.prices.square;
        if lo >= hi {
            let only = s.at(arena, &Along::variable(lo, hi), w.prices)?;
            (grid.least, grid.most) = only.g.v;
            if only.g.v.0 <= w.top {
                grid.push(lo, only, square);
            }
            return (grid.least >= 0.0).then_some(grid);
        }
        let (mut u, mut step) = (lo, (hi - lo) / 64.0);
        // The last value and its numbers, if it is in the grid.
        let (mut last, mut tried) = (false, 0);
        while u < hi {
            if grid.between.len() > VALUES {
                return None;
            }
            let least = ROUND * (1.0 + u.abs());
            let (to, b) = loop {
                tried += 1;
                if tried > TRIED || clock::over(w.deadline) {
                    return None;
                }
                let to = if u + 1.01 * step >= hi { hi } else { u + step };
                let parts = s.at(arena, &Along::variable(u, to), w.prices);
                if let Some(parts) = parts {
                    let own = parts.g.d;
                    let most = own.0.abs().max(own.1.abs());
                    let rest = parts.own.dd.1 + square * most * most;
                    let wide = to - u;
                    let b = Between {
                        eighth: wide * wide * (0.125 * (1.0 + ROUND)),
                        a: parts.a.dd,
                        g: parts.g.dd,
                        rest: rest + ROUND * (rest.abs() + square * most * most),
                        values: parts.g.v,
                    };
                    if b.values.0 > w.top {
                        step *= 2.0; // no point is here, so that nothing has to be close
                        break (to, b);
                    }
                    let may = w.each + w.all * b.values.0.max(0.0);
                    let off = b.off((0.0, w.length), w.slopes);
                    let far = b.values.1 > BEYOND * w.top;
                    if off <= may && !far {
                        step *= (0.9 * (may / off.max(1e-300)).sqrt()).clamp(0.5, 2.0);
                        break (to, b);
                    }
                    let by = match far {
                        true => 0.5,
                        false => (0.9 * (may / off).sqrt()).clamp(0.1, 0.9),
                    };
                    step = (to - u) * by;
                } else {
                    step = 0.25 * (to - u);
                }
                if step < least {
                    return None;
                }
            };
            if b.values.0.is_nan() || b.values.0 < 0.0 {
                return None;
            }
            grid.least = grid.least.min(b.values.0);
            if b.values.0 <= w.top {
                if !b.rest.is_finite() {
                    return None;
                }
                if !last {
                    grid.push(u, s.at(arena, &Along::variable(u, u), w.prices)?, square);
                }
                grid.push(to, s.at(arena, &Along::variable(to, to), w.prices)?, square);
                grid.most = grid.most.max(b.values.1);
                grid.between.push(b);
                last = true;
            } else if last {
                // A gap in the grid: what is between its two sides is not there.
                grid.between.push(Between {
                    eighth: 0.0,
                    a: (0.0, 0.0),
                    g: (0.0, 0.0),
                    rest: 0.0,
                    values: (0.0, 0.0),
                });
                last = false;
            }
            u = to;
        }
        grid.between.truncate(grid.p.len().saturating_sub(1));
        Some(grid)
    }

    fn push(&mut self, u: f64, at: Parts, square: f64) {
        self.u.push(u);
        let middle = |v: (f64, f64)| 0.5 * v.0 + 0.5 * v.1;
        let wide = |v: (f64, f64)| v.1 - v.0;
        let g = middle(at.g.v);
        let (a, own) = (middle(at.a.v), middle(at.own.v));
        self.p.push(a - square * g);
        self.q.push(own + 0.5 * square * g * g);
        self.g.push(g);
        let (wg, size) = (wide(at.g.v), a.abs() + square * g.abs());
        let half = 0.5 * square * g * g;
        self.off.push([
            wide(at.a.v) + square * wg + ROUND * size,
            wide(at.own.v) + square * g.abs() * wg + ROUND * (own.abs() + half),
            wg + ROUND * g.abs(),
        ]);
    }
}

/// A concave function by its values at `0, step, 2 step, ..`, each with how much the next one is above it.
struct Table {
    values: Vec<[f64; 2]>,
    /// The largest of the values and of the slopes.
    size: f64,
    steep: f64,
}

impl Table {
    fn zero(n: usize) -> Table {
        Table {
            values: vec![[0.0; 2]; n],
            size: 0.0,
            steep: 0.0,
        }
    }

    /// The least concave function above `own`, which are values of a concave one at the places from
    /// `from` on, and on in lines up to `n` places.
    fn above(own: &[f64], from: usize, n: usize, step: f64) -> Table {
        let mut hull: Vec<usize> = Vec::with_capacity(own.len());
        for k in 0..own.len() {
            while let [.., a, b] = hull[..] {
                let (left, right) = ((b - a) as f64, (k - b) as f64);
                if (own[b] - own[a]) * right > (own[k] - own[b]) * left {
                    break;
                }
                hull.pop();
            }
            hull.push(k);
        }
        let mut values = vec![[0.0; 2]; n];
        for two in hull.windows(2) {
            let (a, b) = (two[0], two[1]);
            let up = (own[b] - own[a]) / (b - a) as f64;
            for k in a..b {
                values[from + k] = [own[a] + up * (k - a) as f64, up];
            }
        }
        let first = values[from];
        for (k, v) in values[..from].iter_mut().enumerate() {
            *v = [first[0] - first[1] * (from - k) as f64, first[1]];
        }
        let end = from + own.len() - 1;
        let up = values[end - 1][1];
        for (k, v) in values[end..].iter_mut().enumerate() {
            *v = [own[own.len() - 1] + up * k as f64, up];
        }
        let size = own.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        Table {
            values,
            size,
            steep: first[1].abs().max(up.abs()) / step,
        }
    }
}

/// What a sweep has found.
struct Swept {
    bound: f64,
    /// The slopes of the least cost.
    slopes: (f64, f64),
    /// What is behind each control, if they are kept.
    tables: Vec<Table>,
}

/// The model with its prices, for tables.
struct Sweep<'a> {
    sums: &'a Sums,
    length: f64,
    /// The first and the last state's ends.
    ends: [(f64, f64); 2],
    prices: Prices,
}

impl Sweep<'_> {
    /// At most the cost of any point of the model; `None` where time is over or a number is none.
    fn bound(
        &self,
        grids: &[Rc<Grid>],
        steps: usize,
        keep: bool,
        deadline: Option<Instant>,
    ) -> Option<Swept> {
        let (length, square) = (self.length, self.prices.square);
        let step = length / steps as f64;
        let top = grids
            .iter()
            .flat_map(|g| &g.g)
            .fold(0.0f64, |m, &g| m.max(g));
        if top.is_nan() || top > 2.0 * BEYOND * length {
            return None; // no grid of `Grid::of` has this, and the table would have no end
        }
        let n = steps + 8 + (top / step).ceil() as usize;
        // What the row adds up before each control and from it on, at least and at most.
        let count = grids.len();
        let (mut before, mut behind) = (vec![(0.0, 0.0); count + 1], vec![(0.0, 0.0); count + 1]);
        let add = |a: (f64, f64), g: &Grid| (a.0 + g.least, a.1 + g.most);
        for (k, grid) in grids.iter().enumerate() {
            before[k + 1] = add(before[k], grid);
            behind[count - 1 - k] = add(behind[count - k], &grids[count - 1 - k]);
        }
        let slack = ROUND * count as f64 * length;
        let range = |k: usize| {
            let lo = before[k].0.max(length - behind[k].1) - slack;
            let hi = before[k].1.min(length - behind[k].0) + slack;
            let from = ((lo / step).floor().max(0.0) as usize).min(steps - 1);
            let to = ((hi / step).ceil().max(0.0) as usize + 1).min(steps + 2);
            (from, to.max(from + 1))
        };
        let mut table = Table::zero(n);
        let mut tables = Vec::new();
        let mut slopes = (f64::INFINITY, f64::NEG_INFINITY);
        for (k, grid) in grids.iter().enumerate().rev() {
            if clock::over(deadline) {
                return None;
            }
            let (from, to) = if k == 0 { (0, 0) } else { range(k) };
            let mut best = vec![f64::INFINITY; to + 1 - from];
            let parts = PARTS.min(best.len());
            let wide = best.len().div_ceil(parts);
            let mut costs = vec![0.0; grid.p.len()];
            for (part, best) in best.chunks_mut(wide).enumerate() {
                if clock::over(deadline) {
                    return None;
                }
                let first = from + part * wide;
                let s = (first as f64 * step, (first + best.len() - 1) as f64 * step);
                self.costs(grid, &table, s, step, &mut costs)?;
                let left: Vec<f64> = (0..best.len())
                    .map(|i| length - (first + i) as f64 * step)
                    .collect();
                for (j, &c) in costs.iter().enumerate() {
                    let on = grid.g[j] / step;
                    let (whole, p) = (on as usize, grid.p[j]);
                    let part = on - whole as f64;
                    let next = &table.values[first + whole..][..best.len()];
                    for ((b, v), l) in best.iter_mut().zip(next).zip(&left) {
                        let own = p * l + c + (v[0] + part * v[1]);
                        *b = if own < *b { own } else { *b };
                    }
                }
            }
            if !best.iter().all(|v| v.is_finite()) {
                return None;
            }
            if k == 0 {
                let bound = self.whole(best[0])?;
                tables.push(table);
                tables.reverse();
                return Some(Swept {
                    bound,
                    slopes,
                    tables,
                });
            }
            let new = Table::above(&best, from, n, step);
            let old = std::mem::replace(&mut table, new);
            if keep {
                tables.push(old);
            }
            for (i, v) in table.values[from..to].iter().enumerate() {
                let s = ((from + i) as f64 + 0.5) * step;
                let slope = v[1] / step + square * (s - length);
                slopes = (slopes.0.min(slope), slopes.1.max(slope));
            }
        }
        None
    }

    /// For each value of the control, `q` less all that it may be off for `s` within these.
    fn costs(
        &self,
        grid: &Grid,
        next: &Table,
        s: (f64, f64),
        step: f64,
        into: &mut [f64],
    ) -> Option<()> {
        let (length, square) = (self.length, self.prices.square);
        let left = (length - s.1, length - s.0);
        let (last, per) = (next.values.len() - 2, 1.0 / step);
        let round = ROUND * (next.size + next.steep * length) * per;
        let off = |b: &Between| {
            let to = (s.0 + b.values.0, s.1 + b.values.1);
            let first = ((to.0 * per) as usize).saturating_sub(1).min(last);
            let end = ((to.1 * per) as usize + 2).min(last);
            let slope = (
                next.values[end][1] * per - round + square * (to.0 - length),
                next.values[first][1] * per + round + square * (to.1 - length),
            );
            b.off(left, slope)
        };
        let mut before = 0.0f64;
        for (j, into) in into.iter_mut().enumerate() {
            let here = grid.between.get(j).map_or(0.0, off);
            let [p, q, g] = grid.off[j];
            let on = grid.g[j] * per;
            let size = next.size + next.steep * (grid.g[j] + length) + grid.p[j].abs() * length;
            let rounded = ROUND * (size + grid.q[j].abs() + next.size * on) + p * 2.0 * length;
            *into = grid.q[j] - before.max(here) - (q + g * next.steep + rounded);
            before = here;
        }
        into.iter().all(|v| v.is_finite()).then_some(())
    }

    /// The bound of the model for the least of all that has a price.
    fn whole(&self, least: f64) -> Option<f64> {
        let (sums, p, l) = (self.sums, &self.prices, self.length);
        let near = |v: &Q| v.to_f64().filter(|v| v.is_finite());
        let (a, z) = (self.ends[0], self.ends[1]);
        let first = near(&sums.often)? * l + near(&sums.first)? + p.end;
        let mut parts = vec![
            least,
            0.5 * p.square * l * l,
            -p.line * l,
            near(&sums.constant)?,
            p.end * near(&sums.drift)?,
            (first * a.0).min(first * a.1),
            (-p.end * z.0).min(-p.end * z.1),
        ];
        for (by, side) in p.rows.iter().zip(&sums.sides) {
            parts.push(-by * near(side)?);
        }
        let size: f64 = parts.iter().map(|v| v.abs()).sum();
        let ends = (near(&sums.often)?.abs() * l + near(&sums.first)?.abs() + p.end.abs())
            * (a.0.abs().max(a.1.abs()));
        let all = parts.iter().sum::<f64>() - ROUND * (size + ends);
        all.is_finite().then_some(all)
    }
}

/// Prices for which the cost is flat at the controls `x`, by least squares, but for that of the
/// square.
fn prices(
    sums: &Sums,
    stages: &[Prepared],
    arena: &ExprArena,
    (x, lo, hi): (&[f64], &[f64], &[f64]),
) -> Option<Prices> {
    let middle = |v: (f64, f64)| 0.5 * v.0 + 0.5 * v.1;
    let length = sums.length.to_f64()?;
    let none = Prices {
        rows: vec![0.0; sums.sides.len()],
        ..Prices::default()
    };
    let inside = |j: usize| {
        let near = 1e-7 * (1.0 + x[j].abs());
        x[j] > lo[j] + near && x[j] < hi[j] - near
    };
    let of = |j: usize| x[j].clamp(lo[j], hi[j]);
    let parts = (stages.iter())
        .map(|s| {
            let at = Along::variable(of(s.j), of(s.j));
            let slope = |f: &Ready| Some(middle(along(arena, f, s.j, &at)?.d));
            let mut all = vec![slope(&s.d)?, slope(&s.g)?];
            for r in &s.rows {
                all.push(slope(r)?);
            }
            Some((s.at(arena, &at, &none)?, all))
        })
        .collect::<Option<Vec<_>>>()?;
    let count = 2 + sums.sides.len();
    // The last state's price is 0 where it can go on for ever.
    let open = !(lo[sums.ends[1]].is_finite() && hi[sums.ends[1]].is_finite());
    let mut square = vec![vec![0.0; count + 1]; count];
    let mut behind: f64 = parts.iter().map(|p| middle(p.0.a.v)).sum();
    let mut so_far = 0.0;
    let mut take = |mut row: Vec<f64>, side: f64| {
        if open {
            row[0] = 0.0;
        }
        row.push(side);
        for i in 0..count {
            for k in 0..=count {
                square[i][k] += row[i] * row[k];
            }
        }
    };
    for (s, (p, slopes)) in stages.iter().zip(&parts) {
        behind -= middle(p.a.v);
        let g = middle(p.g.d);
        let own = middle(p.a.d) * (length - so_far) + middle(p.own.d) - g * behind;
        if inside(s.j) {
            take(slopes.clone(), -own);
        }
        so_far += middle(p.g.v);
    }
    let unit = |by: f64| {
        let mut row = vec![0.0; count];
        row[0] = by;
        row
    };
    if inside(sums.ends[0]) {
        let first = sums.often.to_f64()? * length + sums.first.to_f64()?;
        take(unit(1.0), -first);
    }
    if inside(sums.ends[1]) {
        take(unit(1.0), 0.0);
    }
    let found = least_squares(square);
    Some(Prices {
        end: found[0],
        line: found[1],
        square: 0.0,
        rows: found[2..].to_vec(),
    })
}

/// The solution of these equations, each with its side at the end; 0 for what they leave free.
fn least_squares(mut a: Vec<Vec<f64>>) -> Vec<f64> {
    let n = a.len();
    let size = (0..n).fold(0.0f64, |m, i| m.max(a[i][i].abs()));
    let (mut left, mut found): (Vec<usize>, _) = ((0..n).collect(), vec![0.0; n]);
    let mut done = Vec::new();
    while let Some(&i) = left.iter().max_by(|&&i, &&k| a[i][i].total_cmp(&a[k][k])) {
        if a[i][i] <= 1e-13 * size || a[i][i].is_nan() {
            break;
        }
        left.retain(|&k| k != i);
        let row = a[i].clone();
        for &k in &left {
            let by = a[k][i] / row[i];
            a[k].iter_mut().zip(&row).for_each(|(v, r)| *v -= by * r);
        }
        done.push(i);
    }
    for (at, &i) in done.iter().enumerate().rev() {
        let rest: f64 = done[at + 1..].iter().map(|&k| a[i][k] * found[k]).sum();
        found[i] = (a[i][n] - rest) / a[i][i];
    }
    found
}

/// `model` by a table over what one row adds up; `None` where it is of another kind or no point was
/// found. The status is `Unresolved` where a gap is left, and the bound holds.
pub(crate) fn solve(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.running_sums || hooked {
        return None;
    }
    let started = Instant::now();
    let sums = Sums::of(model)?;
    let _part = within("a table over a running sum");
    let time = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let deadline = time.and_then(|t| started.checked_add(t));
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let (mut lo, mut hi) = root_box(model, deadline)?;
    for (l, u) in lo.iter_mut().zip(&mut hi) {
        if *l > *u {
            std::mem::swap(l, u); // by rounding, or `root_box` would have none
        }
    }
    let mut local = PounceLocal::new(model).ok()?;
    local = local.with_options(&crate::briefly(opts)).ok()?;
    let inner = SolveOptions {
        time_limit: time,
        ..opts.clone()
    };
    let mut out = first_point(model, &inner, &mut local).ok()?;
    (out.method, out.status) = (SolveMethod::Decomposition, SolveStatus::Unresolved);
    out.bound = None;
    let (Some(x), Some(value)) = (out.x.clone(), out.objective.map(|v| sign * v)) else {
        return Some(out);
    };
    let (bound, parts, whole) = proved(
        model,
        &sums,
        (&x, &lo, &hi),
        value,
        &mut local,
        (opts, deadline),
    );
    out.nodes = parts;
    if let Some((bound, at)) = whole {
        (out.root_bound, out.root_at) = (Some(sign * bound.min(value)), Some(at));
    }
    if let Some(bound) = bound {
        let gap = (opts.rel_gap * value.abs()).max(opts.abs_gap);
        // A point that misses a row by the tolerance can be a little better than all that do not.
        if bound <= value + gap {
            let bound = bound.min(value);
            out.bound = Some(sign * bound);
            if gap_closed(value, bound, opts) {
                out.status = SolveStatus::Optimal;
            }
        }
    }
    if let Some(log) = &opts.log {
        log.line(&format!(
            "a table over a running sum for {} controls: bound {}, point {:.9e}",
            sums.stages.len(),
            crate::shown(out.bound),
            sign * value
        ));
    }
    Some(out)
}

/// A part of the box, and the point whose prices are for it.
struct Part {
    lo: Vec<f64>,
    hi: Vec<f64>,
    x: Vec<f64>,
    bound: f64,
}

/// The parts of the box, each with prices of its own.
struct Search<'a> {
    arena: &'a ExprArena,
    sums: &'a Sums,
    length: f64,
    /// The value of the best point, and what of it may be left.
    value: f64,
    gap: f64,
    deadline: Option<Instant>,
}

/// What came of a part: its bound, and the control to split with the place, if it is open.
struct Tried {
    bound: f64,
    split: Option<(usize, f64)>,
}

impl Search<'_> {
    /// At most the cost of any point in `part`, by prices for its own point.
    fn part(&self, part: &Part) -> Option<Tried> {
        let (arena, sums, length) = (self.arena, self.sums, self.length);
        let (x, lo, hi) = (&part.x, &part.lo, &part.hi);
        let ends = |j: usize| (lo[j], hi[j]);
        let stages = (sums.stages.iter())
            .map(|s| Prepared::of(s, &sums.often, ends(s.j)))
            .collect::<Option<Vec<_>>>()?;
        let mut prices = prices(sums, &stages, arena, (x, lo, hi))?;
        prices.square = outweighs(arena, &stages, &prices, ends);
        // The slopes of the least cost along the point.
        let (mut slopes, mut behind) = ((0.0f64, 0.0f64), 0.0);
        for s in stages.iter().rev() {
            let u = x[s.j].clamp(lo[s.j], hi[s.j]);
            let a = s.at(arena, &Along::variable(u, u), &prices)?.a.v;
            behind -= 0.5 * a.0 + 0.5 * a.1;
            slopes = (slopes.0.min(behind), slopes.1.max(behind));
        }
        let free = prices.end == 0.0;
        let last = if free { (0.0, 0.0) } else { ends(sums.ends[1]) };
        let sweep = Sweep {
            sums,
            length,
            ends: [ends(sums.ends[0]), last],
            prices,
        };
        let (mut steps, mut before) = (STEPS / 2, None::<f64>);
        let mut out = Tried {
            bound: part.bound,
            split: None,
        };
        loop {
            let grids = self.grids(&stages, &sweep.prices, slopes, ends)?;
            let least: f64 = grids.iter().map(|g| g.least).sum();
            if least > length * (1.0 + 1e-9) || grids.iter().any(|g| g.p.is_empty()) {
                out.bound = f64::INFINITY; // no point is here
                break;
            }
            let rough = steps <= STEPS;
            let Some(found) = sweep.bound(&grids, steps, rough, self.deadline) else {
                break;
            };
            slopes = found.slopes;
            out.bound = out.bound.max(found.bound);
            let left = self.value - found.bound;
            if left <= CLOSED * self.gap {
                break;
            }
            // What the steps of the table cost falls with the square of their number.
            let more = before.map(|b: f64| ((found.bound - b) / 3.0).max(0.0));
            let open = more.is_some_and(|m| left - 1.5 * m > CLOSED * self.gap);
            if open {
                if rough {
                    out.split = self.split(&grids, &sweep, &found.tables, steps, part);
                }
                break;
            }
            before = Some(found.bound);
            let by = match more {
                None => 2.0,
                Some(m) => (1.5 * m / (CLOSED * self.gap - (left - m).max(0.0)).max(1e-300))
                    .sqrt()
                    .clamp(1.5, 8.0),
            };
            steps = (steps as f64 * by) as usize;
            if steps > FINEST {
                break;
            }
        }
        Some(out)
    }

    fn grids(
        &self,
        stages: &[Prepared],
        prices: &Prices,
        slopes: (f64, f64),
        ends: impl Fn(usize) -> (f64, f64),
    ) -> Option<Vec<Rc<Grid>>> {
        let want = Want {
            prices,
            length: self.length,
            each: 0.5 * FOR_CONTROLS * self.gap / stages.len() as f64,
            all: 0.5 * FOR_CONTROLS * self.gap / self.length,
            slopes,
            top: self.length,
            deadline: self.deadline,
        };
        let mut made: HashMap<&str, Rc<Grid>> = HashMap::new();
        let mut grids = Vec::with_capacity(stages.len());
        for s in stages {
            if clock::over(self.deadline) {
                return None;
            }
            if !made.contains_key(s.kind.as_str()) {
                let grid = Grid::of(self.arena, s, ends(s.j), &want)?;
                made.insert(&s.kind, Rc::new(grid));
            }
            grids.push(made[s.kind.as_str()].clone());
        }
        Some(grids)
    }

    /// The control that is best by the tables where it is furthest from the point's, and a place
    /// between the two.
    fn split(
        &self,
        grids: &[Rc<Grid>],
        sweep: &Sweep,
        tables: &[Table],
        steps: usize,
        part: &Part,
    ) -> Option<(usize, f64)> {
        let (mut s, step) = (0.0, self.length / steps as f64);
        let mut far = (1e-3, None);
        for ((grid, next), stage) in grids.iter().zip(tables).zip(&self.sums.stages) {
            let of = |j: usize| {
                let on = ((s + grid.g[j]) / step).max(0.0);
                let at = (on as usize).min(next.values.len() - 1);
                let v = next.values[at];
                let own = grid.p[j] * (sweep.length - s) + grid.q[j];
                own + v[0] + (on - at as f64) * v[1]
            };
            let values = (0..grid.u.len()).map(|j| (of(j), j));
            let (_, j) = values.min_by(|a, b| a.0.total_cmp(&b.0))?;
            let (lo, hi) = (part.lo[stage.j], part.hi[stage.j]);
            let (u, x) = (grid.u[j], part.x[stage.j].clamp(lo, hi));
            let (off, at) = ((u - x).abs() / (hi - lo), 0.5 * u + 0.5 * x);
            if off > far.0 && lo < at && at < hi {
                far = (off, Some((stage.j, at)));
            }
            s += grid.g[j];
        }
        far.1
    }
}

/// The square that outweighs each step: past `L` there is nothing to gain then.
fn outweighs(
    arena: &ExprArena,
    stages: &[Prepared],
    prices: &Prices,
    ends: impl Fn(usize) -> (f64, f64),
) -> f64 {
    let mut most = 0.0f64;
    for s in stages {
        let (l, u) = ends(s.j);
        for k in 0..=64 {
            let t = k as f64 / 32.0 - 1.0;
            let u = (0.5 * (l + u) + 0.5 * (u - l) * t * t * t).clamp(l, u);
            if let Some(p) = s.at(arena, &Along::variable(u, u), prices) {
                if p.g.v.0 > 0.0 {
                    most = most.max(p.a.v.0.abs().max(p.a.v.1.abs()) / p.g.v.0);
                }
            }
        }
    }
    most
}

/// The best bound in the time for a point `x` with this value, and the parts of the box that were
/// tried; the model is to be minimised.
fn proved(
    model: &ModelRepr,
    sums: &Sums,
    (x, lo, hi): (&[f64], &[f64], &[f64]),
    value: f64,
    local: &mut PounceLocal,
    (opts, deadline): (&SolveOptions, Option<Instant>),
) -> (Option<f64>, usize, Option<(f64, Instant)>) {
    let finite = |j: usize| lo[j] > -1e20 && hi[j] < 1e20;
    if !finite(sums.ends[0]) || !sums.stages.iter().all(|s| finite(s.j)) {
        return (None, 0, None);
    }
    let Some(length) = sums.length.to_f64().filter(|l| *l > 0.0) else {
        return (None, 0, None);
    };
    let search = Search {
        arena: &model.arena,
        sums,
        length,
        value,
        gap: (opts.rel_gap * value.abs()).max(opts.abs_gap),
        deadline,
    };
    let mut open = vec![Part {
        lo: lo.to_vec(),
        hi: hi.to_vec(),
        x: x.to_vec(),
        bound: f64::NEG_INFINITY,
    }];
    // The least bound of the parts that are done with.
    let (mut done, mut parts) = (f64::INFINITY, 0);
    let mut whole = None;
    while parts < PARTED {
        let least = (0..open.len()).min_by(|&i, &k| open[i].bound.total_cmp(&open[k].bound));
        let Some(mut part) = least.map(|i| open.swap_remove(i)) else {
            break;
        };
        parts += 1;
        let tried = search.part(&part);
        part.bound = tried.as_ref().map_or(part.bound, |t| t.bound);
        if parts == 1 && part.bound.is_finite() {
            whole = Some((part.bound, Instant::now()));
        }
        let closed = value - part.bound <= CLOSED * search.gap;
        let split = tried.and_then(|t| t.split).filter(|_| !closed);
        let Some((j, at)) = split else {
            done = done.min(part.bound);
            if !closed {
                break; // the rest cannot make up for it
            }
            continue;
        };
        for up in [false, true] {
            let mut half = Part {
                lo: part.lo.clone(),
                hi: part.hi.clone(),
                x: part.x.clone(),
                bound: part.bound,
            };
            let end = if up { &mut half.lo } else { &mut half.hi };
            end[j] = at;
            if (part.x[j] >= at) != up {
                // Its own best point, as far as there is one.
                half.x[j] = at;
                let left = deadline.map_or(Duration::MAX, |d| {
                    d.saturating_duration_since(Instant::now())
                });
                if let Some((x, _)) = local.solve_dual(&half.x, &half.lo, &half.hi, left) {
                    half.x = x;
                }
            }
            open.push(half);
        }
    }
    let all = open.iter().fold(done, |b, p| b.min(p.bound));
    (Some(all).filter(|b| b.is_finite()), parts, whole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use discopt_core::bnb::point_check::PointCheck;

    struct Random(u64);

    impl Random {
        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.within(0.0, n as f64) as usize).min(n - 1)
        }
    }

    fn opts(on: bool) -> SolveOptions {
        let mut o = SolveOptions {
            threads: 1,
            ..SolveOptions::default()
        };
        o.extra.running_sums = on;
        o
    }

    /// Chains of four rules for the steps and the cost, of three lengths, with and without each
    /// of the other things that can be there, and a point of the model.
    fn chain(case: usize, r: &mut Random) -> (Model, Vec<f64>) {
        let has = |bit: usize| case >> (2 + bit) & 1 == 1;
        let (rule, c) = (case % 4, VarType::Continuous);
        let n = 2 + r.below(3);
        let controls = if rule == 0 { n + 1 } else { n };
        let u: Vec<f64> = (0..controls).map(|_| r.within(-1.5, 1.5)).collect();
        let (kind, h) = (r.below(3), 1.0 / n as f64);
        let weight: Vec<f64> = (0..controls)
            .map(|k| match rule {
                0 if k == 0 || k == n => 0.5 * h,
                _ => h,
            })
            .collect();
        let length = |k: usize, u: f64| {
            weight[k]
                * match kind {
                    0 => (1.0 + u * u).sqrt(),
                    1 => 1.0 + u * u,
                    _ => (0.5 * u).exp(),
                }
        };
        let of_length = |k: usize, u: Var| -> Expr {
            weight[k]
                * match kind {
                    0 => (1.0 + u.pow(2.0)).sqrt(),
                    1 => 1.0 + u.pow(2.0),
                    _ => (0.5 * u).exp(),
                }
        };
        // What the controls add to the state `i + 1`.
        let parts = |i: usize| match rule {
            0 => vec![(i, 0.5 * h), (i + 1, 0.5 * h)],
            _ => vec![(i, h)],
        };
        let bent = has(0) && rule > 0;
        let pushed: Vec<f64> = (0..n).map(|_| r.within(-0.2, 0.2)).collect();
        let push = |i: usize| if has(1) { pushed[i] } else { 0.0 };
        let mut x = vec![r.within(0.5, 1.5)];
        for i in 0..n {
            let add = |(k, by): &(usize, f64)| by * if bent { u[*k].sin() } else { u[*k] };
            x.push(x[i] + push(i) + parts(i).iter().map(add).sum::<f64>());
        }

        let mut m = Model::new();
        let free = has(2);
        let states: Vec<Var> = (x.iter().enumerate())
            .map(|(i, &v)| match i {
                0 => m.add_var(c, v, v),
                _ if i == n && !free => m.add_var(c, v, v),
                _ => m.add_var(c, -9.0, 9.0),
            })
            .map(Result::unwrap)
            .collect();
        let us: Vec<Var> = (0..controls)
            .map(|_| m.add_var(c, -2.0, 2.0).unwrap())
            .collect();
        for i in 0..n {
            let mut row = states[i + 1] - states[i] - push(i);
            for (k, by) in parts(i) {
                let f = if bent { us[k].sin() } else { us[k].into() };
                row = row - by * f;
            }
            let by = if i % 2 == 0 { 1.0 } else { -3.0 };
            m.add_constraint(0.0, by * row, 0.0).unwrap();
        }
        let all: Expr = (0..controls).map(|k| of_length(k, us[k])).sum();
        let l: f64 = (0..controls).map(|k| length(k, u[k])).sum();
        m.add_constraint(l, all, l).unwrap();
        if has(3) {
            let all: Expr = us.iter().map(|u| u.pow(2.0)).sum();
            let side: f64 = u.iter().map(|u| u * u).sum();
            m.add_constraint(side, all, side).unwrap();
        }
        let mut cost = Expr::from(0.3);
        for k in 0..controls {
            let g = of_length(k, us[k]);
            cost = match rule {
                0 | 1 => cost + 2.0 * g * states[k],
                2 => cost + 2.0 * g * states[k + 1],
                _ => cost + g.clone() * states[k] + g * states[k + 1],
            };
            if has(4) {
                cost = cost + r.within(-0.1, 0.1) * us[k].pow(2.0) + 0.1 * states[k];
            }
        }
        let (sense, cost) = match has(5) {
            true => (ObjectiveSense::Maximize, -cost),
            false => (ObjectiveSense::Minimize, cost),
        };
        m.set_objective(sense, cost).unwrap();
        x.extend(u);
        (m, x)
    }

    /// The cost by the controls alone is that of the model.
    #[test]
    fn the_same_cost_without_the_states() {
        let mut r = Random(88172645463325252);
        for case in 0..512 {
            let (m, x) = chain(case, &mut r);
            let model = whole(&m);
            let sums = Sums::of(&model).expect("of this kind");
            let sign = match model.objective_sense {
                ObjectiveSense::Minimize => 1.0,
                ObjectiveSense::Maximize => -1.0,
            };
            let length = sums.length.to_f64().unwrap();
            let prices = Prices {
                rows: vec![0.0; sums.sides.len()],
                ..Prices::default()
            };
            let first = sums.often.to_f64().unwrap() * length + sums.first.to_f64().unwrap();
            let mut cost = sums.constant.to_f64().unwrap() + first * x[sums.ends[0]];
            let (mut s, mut last) = (0.0, x[sums.ends[0]] + sums.drift.to_f64().unwrap());
            for stage in &sums.stages {
                let at = Prepared::of(stage, &sums.often, (0.0, 0.0)).unwrap();
                let u = Along::variable(x[stage.j], x[stage.j]);
                let p = at.at(&model.arena, &u, &prices).unwrap();
                cost += p.a.v.0 * (length - s) + p.own.v.0;
                s += p.g.v.0;
                last += along(&model.arena, &at.d, at.j, &u).unwrap().v.0;
            }
            let given = sign * model.arena.evaluate(model.objective, &x);
            assert!((cost - given).abs() < 1e-10, "{case}: {cost} {given}");
            assert!((s - length).abs() < 1e-10 && (last - x[sums.ends[1]]).abs() < 1e-10);
        }
    }

    /// No point of a model is better than the bound, and the answer is that of the tree.
    #[test]
    fn bounds_of_short_chains() {
        let mut r = Random(1234567890123);
        let (mut closed, mut compared, mut cases) = (0, 0, 0);
        for case in (0..256).step_by(11) {
            let (m, x) = chain(case, &mut r);
            let model = whole(&m);
            let sign = match model.objective_sense {
                ObjectiveSense::Minimize => 1.0,
                ObjectiveSense::Maximize => -1.0,
            };
            let found = solve(&model, &opts(true)).expect("of this kind");
            let (value, bound) = (sign * found.objective.unwrap(), found.bound);
            cases += 1;
            let Some(bound) = bound.map(|b| sign * b) else {
                continue;
            };
            let point = PointCheck::new(&model).unwrap().check(&x).unwrap();
            assert!(bound <= sign * point.objective + 1e-7, "{case}");
            if found.status != SolveStatus::Optimal {
                continue;
            }
            closed += 1;
            if case % 3 == 0 {
                let mut other = opts(false);
                other.max_nodes = 3000;
                let tree = crate::solve(&model, &other).unwrap();
                let best = sign * tree.objective.unwrap();
                assert!(value <= best + 2e-4 * (1.0 + best.abs()), "{value} {best}");
                assert!(bound <= best + 1e-6, "{case}: {bound} {best}");
                compared += 1;
            }
        }
        eprintln!("{closed} of {cases}, {compared}");
        assert!(closed * 2 > cases && compared > 3, "{closed} of {cases}");
    }

    /// A hanging chain: where the first step could go up by all of its length, one price for the
    /// last state is not enough, and the parts of that control have their own.
    #[test]
    fn a_hanging_chain() {
        let (n, c) = (20, VarType::Continuous);
        let (mut m, h) = (Model::new(), 1.0 / 20.0);
        let open = f64::INFINITY;
        let x: Vec<Var> = (0..=n)
            .map(|k| match k {
                0 => m.add_var(c, 1.0, 1.0).unwrap(),
                _ if k == n => m.add_var(c, 3.0, 3.0).unwrap(),
                _ => m.add_var(c, -open, open).unwrap(),
            })
            .collect();
        let u: Vec<Var> = (0..=n)
            .map(|_| m.add_var(c, -open, open).unwrap())
            .collect();
        let long = |k: usize| (1.0 + u[k].pow(2.0)).sqrt();
        let (mut cost, mut all) = (Expr::from(0.0), Expr::from(0.0));
        for k in 0..n {
            let row = x[k + 1] - x[k] - 0.5 * h * (u[k] + u[k + 1]);
            m.add_constraint(0.0, row, 0.0).unwrap();
            cost = cost + 0.5 * h * (x[k] * long(k) + x[k + 1] * long(k + 1));
            all = all + 0.5 * h * (long(k) + long(k + 1));
        }
        m.add_constraint(4.0, all, 4.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        let found = solve(&whole(&m), &opts(true)).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        assert!(found.nodes > 1);
        let (value, bound) = (found.objective.unwrap(), found.bound.unwrap());
        assert!((value - 5.0834).abs() < 1e-3, "{value}");
        assert!(bound <= value && value - bound < 1e-4 * value);
        let root = found.root_bound.expect("the bound of the whole box");
        assert!(root <= bound && found.root_at.is_some());
    }

    /// The smallest concave function above some values, and on beyond both sides.
    #[test]
    fn a_table_is_concave() {
        let own = [0.0, 3.0, 2.0, 5.0, 5.5, 4.0];
        let t = Table::above(&own, 2, 12, 1.0);
        let values: Vec<f64> = t.values.iter().map(|v| v[0]).collect();
        let want = [
            -6.0, -3.0, 0.0, 3.0, 4.0, 5.0, 5.5, 4.0, 2.5, 1.0, -0.5, -2.0,
        ];
        for (a, b) in values.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{values:?}");
        }
        assert!(t.values.windows(2).all(|w| w[1][1] <= w[0][1]));
        assert_eq!((t.size, t.steep), (5.5, 3.0));
    }

    /// Not for this: a cost that weighs by something else than the row adds up, a state within a
    /// function, and a step whose control has its turn at another place.
    #[test]
    fn other_models() {
        let of = |by: f64, place: usize, square: bool| {
            let (c, mut m) = (VarType::Continuous, Model::new());
            let x: Vec<Var> = (0..4)
                .map(|k| match k {
                    0 => m.add_var(c, 1.0, 1.0).unwrap(),
                    _ => m.add_var(c, -5.0, 5.0).unwrap(),
                })
                .collect();
            let u: Vec<Var> = (0..3).map(|_| m.add_var(c, -1.0, 1.0).unwrap()).collect();
            let mut cost = Expr::from(0.0);
            for k in 0..3 {
                let from = if k == 0 { place } else { k };
                let from = if place > 0 && k == place { 0 } else { from };
                m.add_constraint(0.0, x[k + 1] - x[k] - u[from], 0.0)
                    .unwrap();
                let g = if k == 1 { by } else { 1.0 } * u[k].exp();
                cost = cost + g * if square { x[k].pow(2.0) } else { x[k].into() };
            }
            let all: Expr = u.iter().map(|u| u.exp()).sum();
            m.add_constraint(3.0, all, 3.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            solve(&whole(&m), &opts(true))
        };
        assert!(of(1.0, 0, false).is_some());
        assert!(of(2.0, 0, false).is_none());
        assert!(of(1.0, 2, false).is_none());
        assert!(of(1.0, 0, true).is_none());
    }

    /// `g = u^2 exp(-u)` is far above what its row adds up to in most of the box. Nothing there has
    /// to be close, no table has to go that far, and no value that a point may have is left out.
    #[test]
    fn values_that_no_point_has() {
        let mut checked = 0;
        for (w, l, moves) in [(12.0, 1.0, 0.1), (14.0, 1.0, 0.1), (200.0, 1e-3, 0.0)] {
            let (c, mut m) = (VarType::Continuous, Model::new());
            let u: Vec<Var> = (0..3).map(|_| m.add_var(c, -w, w).unwrap()).collect();
            let x: Vec<Var> = (0..4)
                .map(|k| match k {
                    0 => m.add_var(c, 1.0, 1.0).unwrap(),
                    _ => m.add_var(c, -5.0, 5.0).unwrap(),
                })
                .collect();
            let g = |u: Var| u.pow(2.0) * (-1.0 * u).exp();
            for k in 0..3 {
                let row = x[k + 1] - x[k] - moves * u[k];
                m.add_constraint(moves, row, moves).unwrap();
            }
            let all: Expr = u.iter().map(|&u| g(u)).sum();
            m.add_constraint(l, all, l).unwrap();
            let cost: Expr = (0..3).map(|k| g(u[k]) * x[k]).sum();
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let model = whole(&m);

            let sums = Sums::of(&model).expect("a model of this kind");
            let stage = &sums.stages[0];
            let stage = Prepared::of(stage, &sums.often, (-w, w)).expect("numbers");
            let prices = Prices::default();
            let want = |deadline| Want {
                prices: &prices,
                length: l,
                each: 1e-5 * l,
                all: 1e-5,
                slopes: (-5.0, 5.0),
                top: l,
                deadline,
            };
            let grid = Grid::of(&model.arena, &stage, (-w, w), &want(None)).expect("a grid");
            assert!(grid.g.iter().all(|&g| g <= BEYOND * l), "{w}");
            assert!(grid.u.len() < 2_000, "{w}: {}", grid.u.len());
            for k in 0..=100_000 {
                let u = w * (f64::from(k) / 50_000.0 - 1.0);
                if u * u * (-u).exp() <= l {
                    let next = grid.u.partition_point(|&v| v < u).max(1);
                    assert!(grid.u[next - 1] <= u && u <= grid.u[next], "{w}: {u}");
                    assert!(grid.between[next - 1].eighth > 0.0, "{w}: {u} is in a gap");
                    checked += 1;
                }
            }
            let over = Some(Instant::now());
            assert!(Grid::of(&model.arena, &stage, (-w, w), &want(over)).is_none());

            let s = crate::solve(&model, &opts(true)).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{w}");
            let without = crate::solve(&model, &opts(false)).unwrap();
            let (a, b) = (s.objective.unwrap(), without.objective.unwrap());
            assert!((a - b).abs() < 1e-3 * (1e-3 + b.abs()), "{w}: {a} {b}");
            assert!(s.bound.unwrap() <= b + 1e-6, "{w}");
        }
        assert!(checked > 10_000);
    }
}
