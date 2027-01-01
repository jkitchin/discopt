//! A variable that only sets the scale of the others, such as a time step, divided out.
//!
//! In a model of the least time the step `h` multiplies every rate:
//!
//! ```text
//! min N h   with   v_(k+1) = v_k + h a cos(u_k),   y_(k+1) = y_k + h v_k,   v_N = 45,   y_N = 5
//! ```
//!
//! With `v = s v'`, `y = s^2 y'` and `s = h / H` for a number `H` each row is a power of `s` times
//! the same row at `h = H`:
//!
//! ```text
//! v'_(k+1) = v'_k + H a cos(u_k),   y'_(k+1) = y'_k + H v'_k,   v'_N = 45 / s,   y'_N = 5 / s^2
//! ```
//!
//! so no product of `h` with a state is left, and only the ends still know of it. That is the same
//! model for every `h > 0`, and no number in a row was rounded for it. With `H` the step of the best
//! point, this is the same point in both. Where every term then reads
//! one variable only, the rows are priced at the multipliers of the best point and each variable
//! goes to its least value by itself, as in [`crate::linked`]: with many stages and few ends the
//! gap of that is small (Aubin and Ekeland 1976).
//!
//! A search of the model as it is given splits `h` and every state, and the product of the two has
//! a gap in each stage (`docs/dev/performance/3042-time-step.md`).

use crate::blocks::columns;
use crate::linked::{alone, at_most};
use crate::pounce_local::PounceLocal;
use crate::pricing::{At, How};
use crate::DantzigWolfeOptions;
use discopt_core::bnb::spatial_solve::{
    first_point, root_box, Solution, SolveMethod, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr,
    ObjectiveSense, UnOp, VarInfo, VarType,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Of the time, the part that this may take.
const SHARE: u32 = 2;
/// Most terms of a model once its products are multiplied out, for each that it is written with.
const GROWTH: usize = 8;
/// How many times the value at the best point is halved for a lower end of the scale.
const HALVINGS: i32 = 12;
/// Most nodes for all the functions of one variable.
const NODES: usize = 100_000;
/// Of the gap that the whole may have, the part for these.
const GAP: f64 = 0.8;
/// How far from the best point the multipliers are looked for, of its value or of 1 if that is
/// more. For the variable that is divided out, always of its value.
const NEAR: f64 = 0.1;
/// How near the best point is to an end that holds it, of its value or of 1 if that is more.
const AT_END: f64 = 1e-4;
/// Most rows for multipliers by least squares, which takes their number to the third power.
const ROWS: usize = 1_000;
/// Of the value of the best point, the gap with which a bound is still worth its time.
const FAIR: f64 = 0.05;

/// `num[0] num[1] .. of[0] of[1] .. / (den[0] den[1] ..)`. Numbers are not multiplied with each
/// other, as that may round.
#[derive(Clone, Default)]
pub(crate) struct Term {
    pub(crate) num: Vec<f64>,
    pub(crate) den: Vec<f64>,
    pub(crate) of: Vec<ExprId>,
}

pub(crate) fn number(arena: &ExprArena, id: ExprId) -> Option<f64> {
    match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::Parameter { value, .. } if value.len() == 1 => Some(value[0]),
        _ => None,
    }
}

/// The terms of `root`, its products of sums multiplied out; `None` with more than `room`.
fn expand(arena: &ExprArena, root: ExprId, room: usize) -> Option<Vec<Term>> {
    let (mut out, mut stack) = (Vec::new(), vec![(false, root)]);
    while let Some((minus, id)) = stack.pop() {
        let terms = match arena.get(id) {
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => {
                stack.push((!minus, *operand));
                continue;
            }
            ExprNode::SumOver { terms } => {
                stack.extend(terms.iter().rev().map(|&t| (minus, t)));
                continue;
            }
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add | BinOp::Sub => {
                    stack.extend([(minus ^ (*op == BinOp::Sub), *right), (minus, *left)]);
                    continue;
                }
                BinOp::Mul => {
                    let (a, b) = (expand(arena, *left, room)?, expand(arena, *right, room)?);
                    if a.len().saturating_mul(b.len()) > room {
                        return None;
                    }
                    let both = |a: &Term, b: &Term| Term {
                        num: [&a.num[..], &b.num].concat(),
                        den: [&a.den[..], &b.den].concat(),
                        of: [&a.of[..], &b.of].concat(),
                    };
                    (a.iter().flat_map(|a| b.iter().map(move |b| both(a, b)))).collect()
                }
                BinOp::Div if number(arena, *right).is_some_and(|v| v != 0.0) => {
                    let mut a = expand(arena, *left, room)?;
                    let by = number(arena, *right)?;
                    a.iter_mut().for_each(|t| t.den.push(by));
                    a
                }
                _ => vec![Term {
                    of: vec![id],
                    ..Term::default()
                }],
            },
            _ => vec![match number(arena, id) {
                Some(0.0) => continue,
                Some(v) => Term {
                    num: vec![v],
                    ..Term::default()
                },
                None => Term {
                    of: vec![id],
                    ..Term::default()
                },
            }],
        };
        if out.len() + terms.len() > room {
            return None;
        }
        out.extend(terms.into_iter().map(|mut t| {
            if minus {
                t.num.push(-1.0);
            }
            t
        }));
    }
    Some(out)
}

/// `sum_j c_j d_j` in the degrees `d` of the variables.
type Degree = BTreeMap<usize, f64>;

fn plus(mut a: Degree, b: &Degree, by: f64) -> Degree {
    for (&j, &v) in b {
        *a.entry(j).or_insert(0.0) += by * v;
    }
    a.retain(|_, v| *v != 0.0);
    a
}

/// The degree of `id`, if what is added to `zero` is 0; `None` where it has none in any way.
fn degree(
    arena: &ExprArena,
    id: ExprId,
    zero: &mut Vec<Degree>,
    memo: &mut HashMap<usize, Degree>,
) -> Option<Degree> {
    if let Some(known) = memo.get(&id.0) {
        return Some(known.clone());
    }
    let mut of = |id: ExprId| degree(arena, id, zero, memo);
    let found = match arena.get(id) {
        ExprNode::Constant(_) => Degree::new(),
        ExprNode::Parameter { value, .. } if value.len() == 1 => Degree::new(),
        ExprNode::Variable { index, size: 1, .. } => Degree::from([(*index, 1.0)]),
        ExprNode::UnaryOp { operand, .. } => of(*operand)?,
        ExprNode::SumOver { terms } => {
            let all = terms.iter().map(|&t| of(t)).collect::<Option<Vec<_>>>()?;
            let first = all.first().cloned().unwrap_or_default();
            zero.extend(all.iter().skip(1).map(|d| plus(d.clone(), &first, -1.0)));
            first
        }
        ExprNode::BinaryOp { op, left, right } => match op {
            BinOp::Add | BinOp::Sub => {
                let (a, b) = (of(*left)?, of(*right)?);
                zero.push(plus(b, &a, -1.0));
                a
            }
            BinOp::Mul => plus(of(*left)?, &of(*right)?, 1.0),
            BinOp::Div => plus(of(*left)?, &of(*right)?, -1.0),
            BinOp::Pow => match number(arena, *right) {
                Some(p) if quarters(p) => plus(Degree::new(), &of(*left)?, p),
                _ => {
                    let both = [of(*left)?, of(*right)?];
                    zero.extend(both);
                    Degree::new()
                }
            },
        },
        ExprNode::FunctionCall { func, args } => {
            let all = args.iter().map(|&t| of(t)).collect::<Option<Vec<_>>>()?;
            match (func, &all[..]) {
                (MathFunc::Sqrt, [a]) => plus(Degree::new(), a, 0.5),
                (MathFunc::Abs, [a]) => a.clone(),
                _ => {
                    zero.extend(all);
                    Degree::new()
                }
            }
        }
        _ => return None,
    };
    memo.insert(id.0, found.clone());
    Some(found)
}

/// Degrees are such numbers, so that sums and products of them are not rounded.
fn quarters(v: f64) -> bool {
    v.abs() <= 64.0 && (v * 4.0).fract() == 0.0
}

/// The degrees of `n` variables with `h` of degree 1 at which all of `zero` is 0, by what follows
/// from those that are known. Where nothing does, one is called `t`, and what comes back to it
/// says what `t` is. If nothing does, it is the one with which most of the `ends` stay numbers,
/// of which there are so many for each variable.
fn degrees(ends: &[usize], h: usize, zero: &[Degree]) -> Option<Vec<f64>> {
    let n = ends.len();
    // `(p, q)` for `p + q t`, and the variables with a `q`.
    let mut known: Vec<Option<(f64, f64)>> = vec![None; n];
    let mut with_t: Vec<usize> = Vec::new();
    let mut on: HashMap<usize, Vec<usize>> = HashMap::new();
    for (k, e) in zero.iter().enumerate() {
        e.keys().for_each(|&j| on.entry(j).or_default().push(k));
    }
    let mut open: Vec<usize> = zero.iter().map(BTreeMap::len).collect();
    let mut ready: Vec<usize> = (0..zero.len()).filter(|&k| open[k] <= 1).collect();
    let set = |known: &mut Vec<Option<(f64, f64)>>, with_t: &mut Vec<usize>, t: f64| {
        for j in with_t.drain(..) {
            known[j] = known[j].map(|(p, q)| (p + q * t, 0.0));
        }
    };
    let free = |known: &[Option<(f64, f64)>], with_t: &[usize]| {
        let mut count: Vec<(f64, usize)> = Vec::new();
        for &j in with_t.iter().filter(|&&j| ends[j] > 0) {
            let Some(t) = known[j].map(|(p, q)| -p / q) else {
                continue;
            };
            match count.iter_mut().find(|c| c.0 == t) {
                Some(c) => c.1 += ends[j],
                None => count.push((t, ends[j])),
            }
        }
        let most = count.iter().map(|c| c.1).max();
        (count.iter().find(|c| Some(c.1) == most)).map_or(0.0, |c| c.0)
    };
    let mut next = Some((h, (1.0, 0.0)));
    let mut guess = (0..n).filter(|j| on.contains_key(j));
    loop {
        if let Some((j, d)) = next.take() {
            known[j] = Some(d);
            if d.1 != 0.0 {
                with_t.push(j);
            }
            for &k in on.get(&j).into_iter().flatten() {
                open[k] -= 1;
                if open[k] <= 1 {
                    ready.push(k);
                }
            }
        }
        if let Some(k) = ready.pop() {
            let (mut p, mut q, mut last) = (0.0, 0.0, None);
            for (&j, &c) in &zero[k] {
                match known[j] {
                    Some(d) => (p, q) = (p + c * d.0, q + c * d.1),
                    None => last = Some((j, c)),
                }
            }
            match last {
                Some((j, c)) => next = Some((j, (-p / c, -q / c))),
                None if q != 0.0 => set(&mut known, &mut with_t, -p / q),
                None => {}
            }
        } else if let Some(j) = guess.find(|&j| known[j].is_none()) {
            let t = free(&known, &with_t);
            set(&mut known, &mut with_t, t);
            next = Some((j, (0.0, 1.0)));
        } else {
            break;
        }
    }
    let t = free(&known, &with_t);
    set(&mut known, &mut with_t, t);
    let d: Vec<f64> = known.into_iter().map(|d| d.map_or(0.0, |d| d.0)).collect();
    // With quarters, nothing here is rounded.
    let holds = |e: &Degree| {
        e.values().all(|&c| quarters(c)) && e.iter().map(|(&j, c)| c * d[j]).sum::<f64>() == 0.0
    };
    (d.iter().all(|&d| quarters(d)) && zero.iter().all(holds)).then_some(d)
}

/// A term, and the variables that each of its factors reads.
pub(crate) type Read = (Term, Vec<BTreeSet<usize>>);

pub(crate) fn reads(on: &[BTreeSet<usize>]) -> BTreeSet<usize> {
    on.iter().flatten().copied().collect()
}

/// Reads terms, as long as there are not too many in all.
pub(crate) struct Reader<'a> {
    arena: &'a ExprArena,
    left: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(arena: &'a ExprArena) -> Self {
        let left = GROWTH * arena.len();
        Reader { arena, left }
    }

    /// The terms of `id`, its products of sums multiplied out; `None` if there are too many or one
    /// reads an array.
    pub(crate) fn read(&mut self, id: ExprId) -> Option<Vec<Read>> {
        let arena = self.arena;
        let terms = expand(arena, id, self.left)?;
        self.left -= terms.len();
        let on = |t: Term| {
            let each = t.of.iter().map(|&f| columns(arena, f));
            let all = each.collect::<Option<Vec<_>>>()?;
            Some((t, all))
        };
        terms.into_iter().map(on).collect()
    }
}

/// The terms of the objective and of each row, by [`Reader`].
pub(crate) fn read(model: &ModelRepr) -> Option<(Vec<Read>, Vec<Vec<Read>>)> {
    let mut reader = Reader::new(&model.arena);
    let goal = reader.read(model.objective)?;
    let rows = (model.constraints.iter())
        .map(|c| reader.read(c.body))
        .collect::<Option<Vec<_>>>()?;
    Some((goal, rows))
}

/// How a model changes with `x_j = (h / H)^degree[j] z_j`.
struct Divided {
    h: usize,
    degree: Vec<f64>,
    goal: Vec<Read>,
    rows: Vec<Vec<Read>>,
    row_degree: Vec<f64>,
}

impl Divided {
    fn of(model: &ModelRepr) -> Option<Divided> {
        let arena = &model.arena;
        if !(model.variables.iter()).all(|v| v.size == 1 && v.var_type == VarType::Continuous) {
            return None;
        }
        let (goal, rows) = read(model)?;
        // The variable that stands beside another one most often, if it does in every such term.
        let mut beside: BTreeMap<usize, usize> = BTreeMap::new();
        let mut mixed = 0;
        for (t, on) in rows.iter().flatten() {
            if reads(on).len() < 2 {
                continue;
            }
            mixed += 1;
            let bare = (t.of.iter().zip(on)).filter(|(f, _)| power_of(arena, **f).is_some());
            for j in bare.flat_map(|(_, on)| on).collect::<BTreeSet<_>>() {
                *beside.entry(*j).or_insert(0) += 1;
            }
        }
        let every = beside
            .iter()
            .filter(|(_, count)| mixed > 0 && **count == mixed);
        every
            .take(2)
            .find_map(|(&h, _)| Divided::by(model, h, goal.clone(), rows.clone()))
    }

    /// By column `h`.
    fn by(model: &ModelRepr, h: usize, goal: Vec<Read>, rows: Vec<Vec<Read>>) -> Option<Divided> {
        let arena = &model.arena;
        let alone = |(t, on): &Read| {
            let bare = |f: ExprId| power_of(arena, f).is_some_and(|(j, _)| j == h);
            let rest = (t.of.iter().zip(on)).filter(|(f, _)| !bare(**f));
            let rest: BTreeSet<usize> = rest.flat_map(|(_, on)| on).copied().collect();
            rest.len() < 2 && (!rest.contains(&h) || rest.len() == reads(on).len())
        };
        if !rows.iter().flatten().chain(&goal).all(alone) {
            return None;
        }
        // Of each row, what reads another variable has one degree, and of the objective 0.
        let (mut zero, mut memo) = (Vec::new(), HashMap::new());
        let mut row_degree = vec![Degree::new(); rows.len()];
        for (i, terms) in std::iter::once(&goal).chain(&rows).enumerate() {
            let mut first: Option<Degree> = (i == 0).then(Degree::new);
            for (t, on) in terms {
                if reads(on).iter().all(|&j| j == h) {
                    continue;
                }
                let mut all = Degree::new();
                for &f in &t.of {
                    all = plus(all, &degree(arena, f, &mut zero, &mut memo)?, 1.0);
                }
                match &first {
                    Some(first) => zero.push(plus(all, first, -1.0)),
                    None => first = Some(all),
                }
            }
            if i > 0 {
                row_degree[i - 1] = first.unwrap_or_default();
            }
        }
        zero.retain(|e| !e.is_empty());
        let ends = |v: &VarInfo| {
            let is = |e: f64| e.is_finite() && e != 0.0;
            // A variable that is fixed takes one row.
            usize::from(is(v.lb[0])) + usize::from(is(v.ub[0]) && v.ub[0] != v.lb[0])
        };
        let ends: Vec<usize> = model.variables.iter().map(ends).collect();
        let degree = degrees(&ends, h, &zero)?;
        let value = |e: &Degree| e.iter().map(|(&j, c)| c * degree[j]).sum::<f64>();
        Some(Divided {
            h,
            row_degree: row_degree.iter().map(value).collect(),
            degree,
            goal,
            rows,
        })
    }

    /// The model in `z`, for `H = at`. Column `h` stays as it is.
    fn model(&self, model: &ModelRepr, at: f64) -> ModelRepr {
        let Divided { h, degree, .. } = self;
        let h = *h;
        let mut new = model.clone();
        let a = &mut new.arena;
        let (step, by) = (a.add(variable(model, h)), a.add(ExprNode::Constant(at)));
        let scale = a.add(ExprNode::BinaryOp {
            op: BinOp::Div,
            left: step,
            right: by,
        });
        let sum = |a: &mut ExprArena, terms: &[Read], power: f64| {
            let mut all = Vec::with_capacity(terms.len());
            for (t, on) in terms {
                let own = reads(on).iter().all(|&j| j == h);
                let mut t = t.clone();
                if own {
                    t.of.extend(to_the(a, scale, -power));
                } else {
                    for f in std::mem::take(&mut t.of) {
                        match power_of(a, f) {
                            Some((j, p)) if j == h => {
                                let side = if p > 0.0 { &mut t.num } else { &mut t.den };
                                side.extend(vec![at; p.abs() as usize]);
                            }
                            _ => t.of.push(f),
                        }
                    }
                }
                all.push(product(a, &t));
            }
            all
        };
        let terms = sum(a, &self.goal, 0.0);
        new.objective = a.add(ExprNode::SumOver { terms });
        for (i, c) in new.constraints.iter_mut().enumerate() {
            let power = self.row_degree[i];
            let mut terms = sum(a, &self.rows[i], power);
            if power != 0.0 && c.rhs != 0.0 {
                let of = to_the(a, scale, -power).into_iter().collect();
                let num = vec![c.rhs, -1.0];
                terms.push(product(
                    a,
                    &Term {
                        num,
                        of,
                        ..Term::default()
                    },
                ));
                c.rhs = 0.0;
            }
            c.body = a.add(ExprNode::SumOver { terms });
        }
        // An end of `x_j` is one of `z_j` at each `h`.
        for (j, v) in new.variables.iter_mut().enumerate() {
            if degree[j] == 0.0 || j == h {
                continue;
            }
            let (lo, hi) = (v.lb[0], v.ub[0]);
            let mut row = |end: f64, sense: ConstraintSense| {
                let one = a.add(variable(model, j));
                let of = to_the(a, scale, -degree[j]).into_iter().collect();
                let num = vec![end, -1.0];
                let other = product(
                    a,
                    &Term {
                        num,
                        of,
                        ..Term::default()
                    },
                );
                let terms = vec![one, other];
                new.constraints.push(ConstraintRepr {
                    body: a.add(ExprNode::SumOver { terms }),
                    sense,
                    rhs: 0.0,
                    name: None,
                });
            };
            if lo == hi && lo != 0.0 {
                row(lo, ConstraintSense::Eq);
            } else {
                if lo.is_finite() && lo != 0.0 {
                    row(lo, ConstraintSense::Ge);
                }
                if hi.is_finite() && hi != 0.0 {
                    row(hi, ConstraintSense::Le);
                }
            }
            v.lb[0] = if lo >= 0.0 { 0.0 } else { f64::NEG_INFINITY };
            v.ub[0] = if hi <= 0.0 { 0.0 } else { f64::INFINITY };
        }
        new
    }
}

/// `(j, p)` where `f` is `x_j^p` with a whole number `p` other than 0.
pub(crate) fn power_of(arena: &ExprArena, f: ExprId) -> Option<(usize, f64)> {
    match arena.get(f) {
        ExprNode::Variable { index, size: 1, .. } => Some((*index, 1.0)),
        ExprNode::BinaryOp {
            op: BinOp::Pow,
            left,
            right,
        } => match arena.get(*left) {
            ExprNode::Variable { index, size: 1, .. } => {
                let p = number(arena, *right)?;
                (p != 0.0 && p.fract() == 0.0 && p.abs() <= 8.0).then_some((*index, p))
            }
            _ => None,
        },
        _ => None,
    }
}

fn variable(model: &ModelRepr, j: usize) -> ExprNode {
    ExprNode::Variable {
        name: model.variables[j].name.clone(),
        index: j,
        size: 1,
        shape: Vec::new(),
    }
}

/// `base^power`, and nothing for a power of 0.
fn to_the(a: &mut ExprArena, base: ExprId, power: f64) -> Option<ExprId> {
    if power == 0.0 {
        return None;
    }
    let right = a.add(ExprNode::Constant(power));
    Some(a.add(ExprNode::BinaryOp {
        op: BinOp::Pow,
        left: base,
        right,
    }))
}

fn product(a: &mut ExprArena, t: &Term) -> ExprId {
    let mut of = t.of.iter().copied();
    let mut all = match of.next() {
        Some(first) => first,
        None => a.add(ExprNode::Constant(1.0)),
    };
    let binary = |a: &mut ExprArena, op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
    for f in of {
        all = binary(a, BinOp::Mul, all, f);
    }
    for &v in &t.num {
        let by = a.add(ExprNode::Constant(v));
        all = binary(a, BinOp::Mul, by, all);
    }
    for &v in &t.den {
        let by = a.add(ExprNode::Constant(v));
        all = binary(a, BinOp::Div, all, by);
    }
    all
}

/// The slope of each row in the columns that are linear wherever they stand, and `None` for the
/// others. With the slope of the objective as it is minimised.
struct Slopes {
    goal: Vec<Option<f64>>,
    rows: Vec<Vec<(usize, f64)>>,
}

impl Slopes {
    fn of(model: &ModelRepr) -> Option<Slopes> {
        let n = model.n_vars;
        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let mut linear = vec![true; n];
        let mut read = |id: ExprId, by: f64| {
            let mut out: BTreeMap<usize, f64> = BTreeMap::new();
            for t in expand(&model.arena, id, model.arena.len())? {
                let factor = by * t.num.iter().product::<f64>() / t.den.iter().product::<f64>();
                match t.of[..] {
                    [] => {}
                    [f] if matches!(model.arena.get(f), ExprNode::Variable { .. }) => {
                        let (j, _) = power_of(&model.arena, f)?;
                        *out.entry(j).or_insert(0.0) += factor;
                    }
                    _ => {
                        for f in t.of {
                            for j in columns(&model.arena, f)? {
                                linear[j] = false;
                            }
                        }
                    }
                }
            }
            Some(out)
        };
        let goal = read(model.objective, sign)?;
        let rows = (model.constraints.iter())
            .map(|c| read(c.body, 1.0))
            .collect::<Option<Vec<_>>>()?;
        let own = |r: BTreeMap<usize, f64>| r.into_iter().filter(|e| linear[e.0]).collect();
        Some(Slopes {
            goal: (0..n)
                .map(|j| linear[j].then(|| goal.get(&j).copied().unwrap_or(0.0)))
                .collect(),
            rows: rows.into_iter().map(own).collect(),
        })
    }

    /// Move the prices `u` of some rows so that the linear columns between their ends at `x` have
    /// the slope 0 but for rounding. What a local solver leaves of it counts for the whole range of
    /// the column. A row may serve one column, if the others in it are dealt with before it.
    fn balance(&self, model: &ModelRepr, x: &[f64], u: &mut [f64]) {
        let inside = |j: usize| {
            let v = &model.variables[j];
            let near = 1e-6 * x[j].abs().max(1.0);
            x[j] - v.lb[0] > near && v.ub[0] - x[j] > near
        };
        let mut open: Vec<bool> = (0..x.len())
            .map(|j| self.goal[j].is_some() && inside(j))
            .collect();
        let mut on: Vec<f64> = self.goal.iter().map(|g| g.unwrap_or(0.0)).collect();
        let mut rows_of: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut left = vec![0usize; self.rows.len()];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, a) in row {
                on[j] += u[i] * a;
                if open[j] && a != 0.0 {
                    rows_of.entry(j).or_default().push(i);
                    left[i] += 1;
                }
            }
        }
        let serves = |i: usize| model.constraints[i].sense == ConstraintSense::Eq;
        let mut ready: Vec<usize> = (0..left.len())
            .filter(|&i| left[i] == 1 && serves(i))
            .collect();
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        while let Some(i) = ready.pop() {
            let Some(&(j, a)) = self.rows[i].iter().find(|(j, a)| open[*j] && *a != 0.0) else {
                continue;
            };
            pairs.push((j, i, a));
            open[j] = false;
            for &r in &rows_of[&j] {
                left[r] -= 1;
                if left[r] == 1 && serves(r) {
                    ready.push(r);
                }
            }
        }
        for (j, i, a) in pairs.into_iter().rev() {
            let by = -on[j] / a;
            u[i] += by;
            for &(c, v) in &self.rows[i] {
                on[c] += by * v;
            }
        }
    }
}

/// `model` with a variable divided out, by the multipliers of its best point; `None` where there is
/// no such variable or another product is left. The status is `Unresolved` where a gap is left, and
/// the bound holds, if there is one.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.timestep || hooked || opts.max_nodes == 0 {
        return None;
    }
    let started = Instant::now();
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let divided = Divided::of(model)?;
    let _part = within("a variable divided out");
    let share = opts.time_limit.map(|t| clock::budget(t / SHARE));
    let left = || share.map(|t| t.saturating_sub(started.elapsed()));
    let inner = SolveOptions {
        time_limit: share,
        ..opts.clone()
    };
    let mut found = first_point(model, &inner, local).ok()?;
    found.status = SolveStatus::Unresolved;
    let (Some(x), Some(value)) = (found.x.clone(), found.objective) else {
        return Some(found);
    };
    // Below some `low > 0` there is no point, 0 and less included.
    let (h, v) = (divided.h, &model.variables[divided.h]);
    let none_below = |low: f64| {
        let mut part = model.clone();
        part.variables[h].ub[0] = low;
        root_box(&part, deadline).is_none() && deadline.is_none_or(|d| Instant::now() < d)
    };
    let low = match v.lb[0] {
        lb if lb > 0.0 => Some(lb),
        _ if x[h] > 0.0 => (1..=HALVINGS)
            .map(|k| x[h] * 0.5f64.powi(k))
            .find(|&low| none_below(low)),
        _ => None,
    };
    let Some(low) = low else {
        return Some(found);
    };
    let mut new = divided.model(model, x[h]);
    new.variables[h].lb[0] = low;
    let boxed = |m: &ModelRepr| {
        let (lo, hi) = root_box(m, deadline)?;
        let mut boxed = m.clone();
        for (v, (lo, hi)) in boxed.variables.iter_mut().zip(lo.iter().zip(&hi)) {
            (v.lb[0], v.ub[0]) = (*lo, *hi);
        }
        Some(boxed)
    };
    // Only what is better than the best point can spoil the bound. Without this the variable that
    // is divided out may have no upper end.
    let mut better = new.clone();
    better.constraints.push(ConstraintRepr {
        body: new.objective,
        sense: match model.objective_sense {
            ObjectiveSense::Minimize => ConstraintSense::Le,
            ObjectiveSense::Maximize => ConstraintSense::Ge,
        },
        rhs: value,
        name: None,
    });
    let (Some(mut new), Some(better)) = (boxed(&new), boxed(&better)) else {
        return Some(found);
    };
    // The end of a variable has a price only where the best point is at it. One far away, from
    // the bounds of other variables, reads the variable that is divided out for nothing.
    let arena = &new.arena;
    let at_end = |c: &ConstraintRepr| {
        let j = columns(arena, c.body)
            .into_iter()
            .flatten()
            .find(|&j| j != h);
        let miss = (arena.evaluate(c.body, &x) - c.rhs).abs();
        j.is_some_and(|j| miss <= AT_END * x[j].abs().max(1.0))
    };
    let mut row = 0;
    new.constraints.retain(|c| {
        row += 1;
        row <= model.constraints.len() || at_end(c)
    });
    let (rows, _) = alone(&new)?;
    let prices = || {
        let own = PounceLocal::new(&new).ok()?;
        let mut own = own.with_options(&opts.local_options).ok()?;
        let time = left().unwrap_or(std::time::Duration::MAX);
        // The best point has the same columns in both models. A local solver that is free to leave
        // it may end at another one.
        let by = |j: usize| NEAR * if j == h { x[j] } else { x[j].abs().max(1.0) };
        let below = |(j, v): (usize, &VarInfo)| v.lb[0].max(x[j] - by(j));
        let above = |(j, v): (usize, &VarInfo)| v.ub[0].min(x[j] + by(j));
        let below: Vec<f64> = new.variables.iter().enumerate().map(below).collect();
        let above: Vec<f64> = new.variables.iter().enumerate().map(above).collect();
        let (z, mut u) = own.solve_dual(&x, &below, &above, time)?;
        if u.is_none() && new.constraints.len() <= ROWS {
            u = own.multipliers_by_distance(&z, &new);
        }
        let mut u = u?;
        Slopes::of(&new)?.balance(&new, &z, &mut u);
        Some((z, u))
    };
    let Some((z, u)) = prices() else {
        return Some(found);
    };
    new.variables = better.variables;
    let gap = (opts.rel_gap * value.abs()).max(opts.abs_gap);
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let fair = sign * value - gap.max(FAIR * value.abs());
    if at_most(&new, &u, &z).is_none_or(|(most, _)| most < fair) {
        return Some(found);
    }
    let options = DantzigWolfeOptions::default();
    let how = How {
        branch: false,
        at: Some(At {
            u,
            gap: GAP * gap / new.n_vars as f64,
        }),
        ..How::plain(&options, new.n_vars)
    };
    let inner = SolveOptions {
        time_limit: left(),
        max_nodes: opts.max_nodes.min(NODES),
        start: Some(z),
        log: None,
        first_point: None,
        memory: None,
        ..opts.clone()
    };
    let other = crate::columns::solve(&new, &inner, &rows, &how).ok()?;
    found.nodes += other.nodes;
    found.local_calls += other.local_calls;
    // A point that misses a row by the tolerance can be a little better than all that do not.
    found.bound = other.bound.map(|b| match model.objective_sense {
        ObjectiveSense::Minimize => b.min(value),
        ObjectiveSense::Maximize => b.max(value),
    });
    if let Some(log) = &opts.log {
        log.line(&format!(
            "without {} as a factor, at the multipliers of the best point: bound {:.9e}, best point {value:.9e}",
            v.name,
            found.bound.unwrap_or(f64::NAN)
        ));
    }
    if (found.bound).is_some_and(|b| crate::linear::gap_closed(value, b, opts)) {
        found.status = SolveStatus::Optimal;
        found.method = SolveMethod::Decomposition;
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use ObjectiveSense::{Maximize, Minimize};

    fn opts(timestep: bool, nodes: usize) -> SolveOptions {
        let mut o = SolveOptions {
            max_nodes: nodes,
            ..SolveOptions::default()
        };
        o.extra.timestep = timestep;
        o
    }

    struct Random(u64);

    impl Random {
        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = (self.0)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (self.0 >> 12) as f64 / (1u64 << 52) as f64
        }
    }

    /// The least time in which a push `a` in any direction, against a weight `g`, brings a body
    /// from rest to the height `up` with the speed `fast` along the ground and none upwards
    /// (Bryson and Ho 1975, section 2.4). `n` steps of the length `h`, and states up to `far`.
    fn flight(
        n: usize,
        (a, g): (f64, f64),
        (fast, up): (f64, f64),
        far: f64,
        sense: ObjectiveSense,
    ) -> Model {
        let mut m = Model::new();
        let h = m.add_var(VarType::Continuous, 0.0, f64::INFINITY).unwrap();
        let mut state = |end: Option<f64>| {
            let (lo, hi) = end.map_or((-far, far), |e| (e, e));
            m.add_var(VarType::Continuous, lo, hi).unwrap()
        };
        let ends = [fast, 0.0, up];
        let at = |k: usize| move |e: f64| (k == 0).then_some(0.0).or((k == n).then_some(e));
        let states: Vec<[Var; 3]> = (0..=n).map(|k| ends.map(|e| state(at(k)(e)))).collect();
        let side = std::f64::consts::FRAC_PI_2;
        for s in states.windows(2) {
            let u = m.add_var(VarType::Continuous, -side, side).unwrap();
            let [v, w, y] = s[0];
            let rows = [
                s[1][0] - v - a * h * u.cos(),
                s[1][1] - w - h * (a * u.sin() - g),
                s[1][2] - y - 0.5 * h * (w + s[1][1]),
            ];
            for row in rows {
                m.add_constraint(0.0, row, 0.0).unwrap();
            }
        }
        let sign = if sense == Minimize { 1.0 } else { -1.0 };
        m.set_objective(sense, sign * n as f64 * h).unwrap();
        m
    }

    #[test]
    fn the_least_time_is_found_without_the_step_as_a_factor() {
        // An end far away is not for the multipliers to hold.
        for (sense, far) in [
            (Minimize, f64::INFINITY),
            (Maximize, f64::INFINITY),
            (Minimize, 1e5),
        ] {
            let m = whole(&flight(12, (3.0, 1.0), (4.0, 2.0), far, sense));
            let s = crate::solve(&m, &opts(true, 1_000)).unwrap();
            assert_eq!(
                s.status,
                SolveStatus::Optimal,
                "{:?} {:?}",
                s.objective,
                s.bound
            );
            assert_eq!(s.method, SolveMethod::Decomposition);
            let without = crate::solve(&m, &opts(false, 1_000)).unwrap();
            assert_ne!(
                without.status,
                SolveStatus::Optimal,
                "no test: the tree does it"
            );
            assert!((s.objective.unwrap() - without.objective.unwrap()).abs() < 1e-5);
        }
    }

    #[test]
    fn it_agrees_with_the_tree() {
        let (mut random, mut closed, mut none, mut checks) = (Random(5), 0, 0, 0);
        for _ in 0..8 {
            let push = (random.within(2.0, 5.0), random.within(0.0, 1.0));
            let end = (random.within(0.5, 6.0), random.within(0.2, 4.0));
            let m = whole(&flight(3, push, end, f64::INFINITY, Minimize));
            let a = crate::solve(&m, &opts(true, 2_000)).unwrap();
            let b = crate::solve(&m, &opts(false, 300)).unwrap();
            if b.status == SolveStatus::Infeasible {
                assert_eq!(a.status, b.status);
                none += 1;
                continue;
            }
            assert!(a.bound.unwrap() <= b.objective.unwrap() + 1e-6);
            assert!(b.bound.unwrap() <= a.objective.unwrap() + 1e-6);
            closed += usize::from(a.method == SolveMethod::Decomposition);
            checks += 1;
        }
        assert!(
            checks >= 5 && checks + none == 8,
            "{checks}, and {none} without a point"
        );
        assert!(closed + 1 >= checks, "{closed} of {checks}");
    }

    /// At every `h` and every `H` each row of the new model is the old one over a power of `h / H`,
    /// and its point is in the box where the old one is.
    #[test]
    fn a_divided_model_is_the_same_model() {
        let mut random = Random(23);
        let mut m = Model::new();
        let ends = |lo, hi| (VarType::Continuous, lo, hi);
        let [h, p, q, r, u, w] = [
            ends(-1.0, 9.0),
            ends(-3.0, 5.0),
            ends(1.5, 1.5),
            ends(f64::NEG_INFINITY, 2.0),
            ends(-1.0, 1.0),
            ends(0.0, 4.0),
        ]
        .map(|(t, lo, hi)| m.add_var(t, lo, hi).unwrap());
        // p, q and w have the degree 1, r the degree 2, and u has none.
        let rows: [(f64, Expr, f64); 7] = [
            (0.0, p - q - h * (u.sin() - 0.25) / 3.0, 0.5),
            (-2.0, r - 0.5 * (h.pow(2.0) * u) - h * (p - 2.0 * q), 7.0),
            (1.0, w * h.pow(-1.0) + (1.0 + u.pow(2.0)).log(), 1.0),
            (-4.0, r / 7.0 + h * 3.0 - h.exp() + w.pow(2.0), 4.0),
            (f64::NEG_INFINITY, r.abs().sqrt() + 2.0 * p - h * 4.0, 3.0),
            (f64::NEG_INFINITY, h * h * h + u * 1.0, 3.0),
            (0.5, (p / 2.0) * h + r, f64::INFINITY),
        ];
        for (lo, row, hi) in rows {
            m.add_constraint(lo, row, hi).unwrap();
        }
        m.set_objective(Minimize, h.pow(2.0) - 2.0 * h * 3.0 + u.cos())
            .unwrap();
        let old = whole(&m);
        let divided = Divided::of(&old).expect("one variable scales the others");
        assert_eq!(divided.h, 0);
        assert_eq!(divided.degree, [1.0, 1.0, 1.0, 2.0, 0.0, 1.0]);
        let mut checks = 0;
        for at in [0.01, 1.0, 3.7] {
            let new = divided.model(&old, at);
            assert!(alone(&new).is_some(), "each term reads one variable");
            let mut ends_of = 0;
            for _ in 0..200 {
                let wide = [
                    (0.001, 9.0),
                    (-3.5, 5.5),
                    (1.5, 1.5),
                    (-6.0, 2.5),
                    (-1.1, 1.1),
                    (-0.3, 4.3),
                ];
                let x = wide.map(|(lo, hi)| random.within(lo, hi));
                let s = x[0] / at;
                let mut z: Vec<f64> = (x.iter().zip(&divided.degree))
                    .map(|(v, d)| v / s.powf(*d))
                    .collect();
                z[0] = x[0];
                let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()));
                let goal = |m: &ModelRepr, x: &[f64]| m.arena.evaluate(m.objective, x);
                assert!(near(goal(&old, &x), goal(&new, &z)));
                let miss = |m: &ModelRepr, i: usize, x: &[f64]| {
                    m.arena.evaluate(m.constraints[i].body, x) - m.constraints[i].rhs
                };
                for i in 0..old.constraints.len() {
                    let by = s.powf(divided.row_degree[i]);
                    let (a, b) = (miss(&old, i, &x), miss(&new, i, &z) * by);
                    // What cancels is not counted.
                    assert!(
                        (a - b).abs() <= 1e-9 * (1.0 + by + a.abs()) * 1e3,
                        "row {i}: {a} {b}"
                    );
                    assert_eq!(old.constraints[i].sense, new.constraints[i].sense);
                    checks += 1;
                }
                let holds = |m: &ModelRepr, x: &[f64], from: usize| {
                    (m.variables.iter().zip(x)).all(|(v, x)| v.lb[0] <= *x && *x <= v.ub[0])
                        && (from..m.constraints.len()).all(|i| {
                            let v = miss(m, i, x);
                            match m.constraints[i].sense {
                                ConstraintSense::Le => v <= 1e-9,
                                ConstraintSense::Ge => v >= -1e-9,
                                ConstraintSense::Eq => v.abs() <= 1e-9,
                            }
                        })
                };
                let inside = holds(&old, &x, usize::MAX);
                assert_eq!(inside, holds(&new, &z, old.constraints.len()), "{x:?}");
                ends_of += usize::from(inside);
            }
            assert!((10..190).contains(&ends_of), "{ends_of} of 200 in the box");
        }
        assert!(checks > 4_000, "{checks}");
    }

    /// `v' = a - c v^2` has the degree -1, and `v' = a - b v - c v^2` none. Products without a
    /// common factor are left, and a whole number of something is no multiple of a step.
    #[test]
    fn what_does_not_scale_is_left_alone() {
        let build = |drag: [f64; 2], other: bool, whole_number: bool| {
            let mut m = Model::new();
            let h = m.add_var(VarType::Continuous, 0.0, 5.0).unwrap();
            let kind = if whole_number {
                VarType::Integer
            } else {
                VarType::Continuous
            };
            let [v, y, z] = [(); 3].map(|()| m.add_var(kind, 0.0, 9.0).unwrap());
            m.add_constraint(
                0.0,
                y - v - h * (3.0 - drag[0] * v - drag[1] * v.pow(2.0)),
                0.0,
            )
            .unwrap();
            let product = if other { v * y + z * h } else { v * h };
            m.add_constraint(4.0, z + product, f64::INFINITY).unwrap();
            m.set_objective(Minimize, 1.0 * h).unwrap();
            whole(&m)
        };
        let degree = |drag| Divided::of(&build(drag, false, false)).map(|d| d.degree);
        assert_eq!(degree([0.0, 0.1]), Some(vec![1.0, -1.0, -1.0, 0.0]));
        // `v = h u`, `y = h v`: of the degrees 0, 1, 2 and -1, 0, 1 the first leave the two ends
        // of `u`.
        let mut m = Model::new();
        let [h, v, y, u] = [(0.0, 5.0), (0.0, 0.0), (3.0, 3.0), (-2.0, 1.0)]
            .map(|(lo, hi)| m.add_var(VarType::Continuous, lo, hi).unwrap());
        let w = m
            .add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY)
            .unwrap();
        m.add_constraint(0.0, w - v - h * u, 0.0).unwrap();
        m.add_constraint(0.0, y - h * w, 0.0).unwrap();
        m.set_objective(Minimize, 1.0 * h).unwrap();
        let d = Divided::of(&whole(&m)).map(|d| d.degree);
        assert_eq!(d, Some(vec![1.0, 1.0, 2.0, 0.0, 1.0]));
        assert!(degree([0.0, 0.0]).is_some() && degree([0.1, 0.1]).is_none());
        assert!(Divided::of(&build([0.0, 0.0], true, false)).is_none());
        assert!(Divided::of(&build([0.0, 0.0], false, true)).is_none());
    }

    /// Where the step may be 0, or as good as 0, there is nothing to divide by.
    #[test]
    fn a_step_of_zero_makes_no_bound() {
        let mut m = Model::new();
        let h = m.add_var(VarType::Continuous, 0.0, 5.0).unwrap();
        let [v, y] = [(); 2].map(|()| m.add_var(VarType::Continuous, 0.0, 9.0).unwrap());
        let u = m.add_var(VarType::Continuous, 0.0, 3.0).unwrap();
        m.add_constraint(0.0, v - h * u.sin(), 0.0).unwrap();
        m.add_constraint(0.0, y - h * v, 0.0).unwrap();
        m.set_objective(Minimize, (h - 1.0).pow(2.0) + u.cos())
            .unwrap();
        let m = whole(&m);
        assert!(Divided::of(&m).is_some());
        let mut local = PounceLocal::new(&m).unwrap();
        let s = solve(&m, &opts(true, 1_000), &mut local).unwrap();
        assert!(s.objective.is_some() && s.bound.is_none() && s.status == SolveStatus::Unresolved);
        // The tree goes on from there.
        let all = crate::solve(&m, &opts(true, 10_000)).unwrap();
        assert!(all.bound.unwrap() <= all.objective.unwrap());
        assert!((all.objective.unwrap() - 3.0f64.cos()).abs() < 1e-6);
    }
}
