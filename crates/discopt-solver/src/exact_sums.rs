//! Sums whose numbers cancel, added up without rounding.
//!
//! Every method folds the numbers of a sum, and the coefficients of one term, in floating
//! point. `x^3 + 2^53 + 1 - 2^53` is then `x^3`, and `1.000001 - 1e-16 z` for `z = 1e16`
//! misses its value by one part in 1e10: a search on either proves things of another model.
//! Where the rounding can be more than [`REL`] of what is left, the sum is written with the
//! exact total rounded once; all other sums stay as they are. A column whose bounds are equal
//! is a number here, as it is one to every method.
//!
//! `1e16 x + x` has a factor that is no floating-point number. Where rounding it can move a row
//! by more than [`COARSE`], the row is written with its side that much further out, an equation
//! as two rows: what is proven of it holds for the row as given, by which a point is judged in
//! the end. Less than that is not accounted for: a point may miss a row by ten times as much.
//! The bound of an objective is moved out by as much. A sum within a function has no
//! side: a column of its own, between that much below 0 and above, is added to it ([`FINE`]).
//! A continuous column in no other term of the sum meets its rounded factor by a rounding of
//! its own value.

use crate::poly::exact;
use crate::rewrite::moved;
use discopt_core::bnb::point_check::{is_decimal, operands};
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp,
    VarInfo, VarType,
};
use discopt_core::presolve::directed::{next_down, next_up};
use discopt_core::presolve::fbbt::{fbbt_until, forward_propagate_into, FwdScratch, Interval};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The part of a total that rounding may take.
const REL: f64 = 1e-13;
/// What a total made of rounding only may be worth: decimal data that was to cancel, as
/// `8.9 + 1.5 - 10.4`, is left to the rules for that.
const DUST: f64 = 1e-12;
/// Most that the factors of a row may move it by unseen, far below what a point may miss it by.
const COARSE: f64 = 1e-7;
/// The same for a sum within a function, whose slope makes more of it.
const FINE: f64 = 1e-9;
/// The LP layer's infinity.
const LP_INF: f64 = 1e20;
/// Sweeps over the rows for the range of a column without a bound.
const SWEEPS: usize = 3;
/// Terms read per node of the arena before a model is left as it is. One shared sum in
/// another, many deep, has more terms than can be written.
const MAX_TERMS_PER_NODE: usize = 50;
/// Factors past which a product is a term of its own.
const MAX_FACTORS: usize = 32;
/// Nodes of a sum past which it is not read for [`Reader::line`].
const MAX_LINE: usize = 64;
/// How far past a row a point may be that counts, relative to its numbers.
const ROOM: f64 = 1e-6;

/// `model` written so that no sum cancels in floating point.
#[derive(Default)]
pub(crate) struct Folded {
    /// `None` where nothing changes.
    pub(crate) model: Option<ModelRepr>,
    /// A function of numbers is part of a sum that cancels. Its rounding stays, unless a
    /// number of it is a fixed column ([`with_columns`]).
    pub(crate) inexact: bool,
    /// How far the objective of `model` may be from the given one on the box.
    pub(crate) off: f64,
    /// Whether a row of `model` lets points in that the given one does not.
    pub(crate) loose: bool,
    /// Columns of `model` after the given ones: what rounding takes from a sum in a function.
    pub(crate) added: usize,
}

/// A factor as the search has it and as it is.
#[derive(Clone)]
struct Factor {
    v: f64,
    /// Roundings in `v`.
    ops: u32,
    /// The numbers it is the product of, or by the second kind the quotient.
    parts: Vec<(f64, bool)>,
}

impl Factor {
    fn one() -> Self {
        Factor {
            v: 1.0,
            ops: 0,
            parts: Vec::new(),
        }
    }

    fn times(mut self, by: f64, divide: bool) -> Self {
        let (v, same) = if divide {
            let q = self.v / by;
            (q, q.mul_add(by, -self.v) == 0.0)
        } else {
            let p = self.v * by;
            (p, self.v.mul_add(by, -p) == 0.0)
        };
        self.v = v;
        self.ops += u32::from(!same);
        if by != 1.0 {
            self.parts.push((by, divide));
        }
        self
    }

    fn exact(&self) -> Option<BigRational> {
        let mut out = exact(1.0)?;
        for &(v, divide) in &self.parts {
            let v = exact(v)?;
            if divide && v.is_zero() {
                return None;
            }
            out = if divide { out / v } else { out * v };
        }
        Some(out)
    }
}

/// What a term is but for its factor: base and exponent of each part of a product, by the
/// number of the first node that looks the same.
type Key = Vec<(usize, u64)>;

/// The terms of a sum that are the same but for their factors.
struct Group {
    /// A term, and the factor within it.
    leaf: ExprId,
    inner: Factor,
    factors: Vec<Factor>,
    /// Has a value for all values of the variables, as `x^2 y` and not `ln x`.
    everywhere: bool,
}

fn number(arena: &ExprArena, id: ExprId) -> Option<f64> {
    match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            Some(v[0])
        }
        _ => None,
    }
}

fn is_sum(node: &ExprNode) -> bool {
    matches!(
        node,
        ExprNode::SumOver { .. }
            | ExprNode::BinaryOp {
                op: BinOp::Add | BinOp::Sub,
                ..
            }
    )
}

/// The operands, none for a variable. `None` for a node that no search covers.
fn parts(node: &ExprNode) -> Option<Vec<ExprId>> {
    match node {
        ExprNode::Variable { .. } => Some(Vec::new()),
        _ => operands(node).ok(),
    }
}

/// What nodes that look the same share.
#[derive(PartialEq, Eq, Hash)]
enum Look {
    Number(u64),
    Column(usize),
    Two(BinOp, usize, usize),
    One(UnOp, usize),
    Call(MathFunc, Vec<usize>),
}

/// `constant + sum factor * column`, exactly.
type Line = (BigRational, BTreeMap<usize, BigRational>);

/// `x <= at + slope z`, or `>=` where it is not `above`, for a column `x` and another one `z`.
struct Side {
    z: usize,
    at: BigRational,
    slope: BigRational,
    above: bool,
}

struct Reader<'a> {
    model: &'a ModelRepr,
    /// The nodes that the model reads.
    read: Vec<bool>,
    /// The first node that looks the same as each one.
    like: Vec<usize>,
    /// Nodes that read no variable.
    fixed: Vec<bool>,
    /// Nodes that read a continuous variable with room.
    moves: Vec<bool>,
    /// The numbers: constants and columns whose bounds are equal.
    number: Vec<Option<f64>>,
    left: usize,
    /// The columns' bounds as given, and by the rows too.
    bounds: Vec<Interval>,
    tight: OnceCell<Vec<Interval>>,
    /// The sides of each column that the rows over it and one other set.
    sides: OnceCell<HashMap<usize, Vec<Side>>>,
    scratch: RefCell<FwdScratch>,
}

impl<'a> Reader<'a> {
    fn new(model: &'a ModelRepr) -> Option<Self> {
        let arena = &model.arena;
        let n = arena.len();
        let mut read = vec![false; n];
        for id in model
            .constraints
            .iter()
            .map(|c| c.body)
            .chain([model.objective])
        {
            read[id.0] = true;
        }
        for k in (0..n).rev() {
            if !read[k] {
                continue;
            }
            for part in parts(arena.get(ExprId(k)))? {
                // Operands stand before what uses them.
                if part.0 >= k {
                    return None;
                }
                read[part.0] = true;
            }
        }
        let mut like: Vec<usize> = (0..n).collect();
        let (mut fixed, mut values) = (vec![false; n], vec![None; n]);
        let mut moves = vec![false; n];
        let mut first: HashMap<Look, usize> = HashMap::new();
        for k in (0..n).filter(|&k| read[k]) {
            let node = arena.get(ExprId(k));
            let own = parts(node)?;
            fixed[k] = !matches!(node, ExprNode::Variable { .. }) && own.iter().all(|p| fixed[p.0]);
            moves[k] = match node {
                ExprNode::Variable { index, .. } => {
                    let v = &model.variables[*index];
                    v.var_type == VarType::Continuous && v.lb[0] != v.ub[0]
                }
                _ => own.iter().any(|p| moves[p.0]),
            };
            values[k] = match node {
                ExprNode::Variable { index, .. } => {
                    let v = &model.variables[*index];
                    (v.lb[0] == v.ub[0] && v.lb[0].is_finite()).then_some(v.lb[0])
                }
                _ => number(arena, ExprId(k)),
            };
            let look = match node {
                ExprNode::Constant(v) => Look::Number(v.to_bits()),
                ExprNode::Variable { index, .. } => Look::Column(*index),
                ExprNode::BinaryOp { op, left, right } => {
                    Look::Two(*op, like[left.0], like[right.0])
                }
                ExprNode::UnaryOp { op, operand } => Look::One(*op, like[operand.0]),
                ExprNode::FunctionCall { func, args } => {
                    Look::Call(*func, args.iter().map(|a| like[a.0]).collect())
                }
                _ => continue,
            };
            like[k] = *first.entry(look).or_insert(k);
        }
        Some(Reader {
            model,
            read,
            like,
            fixed,
            moves,
            number: values,
            left: MAX_TERMS_PER_NODE * n.max(100),
            bounds: (model.variables.iter())
                .map(|v| Interval::new(v.lb[0], v.ub[0]))
                .collect(),
            tight: OnceCell::new(),
            sides: OnceCell::new(),
            scratch: RefCell::default(),
        })
    }

    /// `scale * x` or `x / scale` as `(scale, divide, x)`.
    fn scaled_part(&self, node: &ExprNode) -> Option<(f64, bool, ExprId)> {
        match node {
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => Some((-1.0, false, *operand)),
            ExprNode::BinaryOp { op, left, right } => {
                match (op, self.number[left.0], self.number[right.0]) {
                    (BinOp::Mul, Some(c), _) => Some((c, false, *right)),
                    (BinOp::Mul, None, Some(c)) => Some((c, false, *left)),
                    (BinOp::Div, _, Some(c)) if c != 0.0 => Some((c, true, *left)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The parts of a product, its numbers taken into `scale`.
    fn key(&self, id: ExprId, scale: &mut Factor) -> Key {
        let arena = &self.model.arena;
        let mut parts: Vec<(usize, f64)> = Vec::new();
        let mut open = vec![id];
        while let Some(at) = open.pop() {
            if parts.len() + open.len() > MAX_FACTORS {
                *scale = Factor::one();
                return vec![(self.like[id.0], 1f64.to_bits())];
            }
            let node = arena.get(at);
            if let Some(v) = self.number[at.0] {
                *scale = scale.clone().times(v, false);
                continue;
            }
            if let Some((c, divide, rest)) = self.scaled_part(node) {
                *scale = scale.clone().times(c, divide);
                open.push(rest);
                continue;
            }
            match node {
                ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left,
                    right,
                } => open.extend([*right, *left]),
                ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    left,
                    right,
                } if number(arena, *right).is_some_and(|p| p > 0.0) => {
                    parts.push((self.like[left.0], number(arena, *right).expect("checked")));
                }
                _ => parts.push((self.like[at.0], 1.0)),
            }
        }
        parts.sort_by_key(|p| p.0);
        let mut out: Vec<(usize, f64)> = Vec::new();
        for (base, p) in parts {
            match out.last_mut() {
                Some(last) if last.0 == base => last.1 += p,
                _ => out.push((base, p)),
            }
        }
        out.into_iter().map(|(b, p)| (b, p.to_bits())).collect()
    }

    /// The numbers and the terms of the sum at `root`. `None` when there are too many.
    fn read(&mut self, root: ExprId) -> Option<(Vec<Factor>, Vec<Group>)> {
        let arena = &self.model.arena;
        let mut numbers = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        let mut at: HashMap<Key, usize> = HashMap::new();
        let mut open = vec![(Factor::one(), root)];
        while let Some((by, id)) = open.pop() {
            self.left = self.left.checked_sub(1)?;
            let node = arena.get(id);
            if let Some(v) = self.number[id.0] {
                numbers.push(by.times(v, false));
                continue;
            }
            if let Some((c, divide, rest)) = self.scaled_part(node) {
                open.push((by.times(c, divide), rest));
                continue;
            }
            match node {
                ExprNode::SumOver { terms } => {
                    open.extend(terms.iter().rev().map(|&t| (by.clone(), t)));
                }
                ExprNode::BinaryOp {
                    op: op @ (BinOp::Add | BinOp::Sub),
                    left,
                    right,
                } => {
                    let sign = if *op == BinOp::Sub { -1.0 } else { 1.0 };
                    open.push((by.clone().times(sign, false), *right));
                    open.push((by, *left));
                }
                _ => {
                    let mut inner = Factor::one();
                    let key = self.key(id, &mut inner);
                    let whole = (inner.parts.iter()).fold(by, |f, &(v, d)| f.times(v, d));
                    let everywhere = key.iter().all(|&(base, p)| {
                        matches!(arena.get(ExprId(base)), ExprNode::Variable { .. })
                            && f64::from_bits(p).fract() == 0.0
                    });
                    let k = *at.entry(key).or_insert_with(|| {
                        groups.push(Group {
                            leaf: id,
                            inner: inner.clone(),
                            factors: Vec::new(),
                            everywhere,
                        });
                        groups.len() - 1
                    });
                    let group = &mut groups[k];
                    if group.inner.v == 0.0 {
                        // `0 x` cannot stand for `x`.
                        (group.leaf, group.inner) = (id, inner);
                    }
                    group.factors.push(whole);
                }
            }
        }
        Some((numbers, groups))
    }

    /// How far `number` and the [`terms`] of `groups`, all of them rounded, may be from the exact
    /// sum of `numbers` and `groups` on the box, and 0 where that is not worth a look. A term
    /// without a largest value is left out.
    fn moved(&self, numbers: &[Factor], groups: &[Group], unseen: f64) -> Option<f64> {
        let quick = |g: &Group| match rounding(&g.factors) {
            0.0 => 0.0,
            by => by * self.size(g.leaf),
        };
        if rounding(numbers) + groups.iter().map(quick).sum::<f64>() <= unseen {
            return Some(0.0);
        }
        let shared = self.shared(groups);
        // A column with room makes up for what the decimal numbers leave open. A row over
        // integers alone holds or does not.
        let eased = groups.iter().any(|g| self.moves[g.leaf.0]);
        let mut all = 0.0;
        for g in groups {
            let whole = total(&g.factors)?;
            if whole.is_zero() || self.own_column(g).is_some_and(|j| !shared.contains(&j)) {
                continue;
            }
            let (by, inner) = (&whole / g.inner.exact()?, g.inner.v.abs());
            let v = rounded(&by)?;
            let mut miss = apart(&by, v)? * inner;
            if inner != 1.0 {
                // The two factors are multiplied where the term is read.
                miss += f64::EPSILON * v.abs() * inner;
            }
            if miss > 0.0 && !(eased && miss <= open(&g.factors)) {
                let most = miss * self.size(g.leaf);
                all += if most.is_finite() { most } else { 0.0 };
            }
        }
        let number = total(numbers)?;
        let miss = apart(&number, rounded(&number)?)?;
        if !(eased && miss <= open(numbers)) {
            all += miss;
        }
        Some(1.000001 * all)
    }

    /// The continuous column with room that the term of `g` is.
    fn own_column(&self, g: &Group) -> Option<usize> {
        let mut unused = Factor::one();
        match self.key(g.leaf, &mut unused)[..] {
            [(base, p)] if self.moves[base] && f64::from_bits(p) == 1.0 => {
                match self.model.arena.get(ExprId(base)) {
                    ExprNode::Variable { index, .. } => Some(*index),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The columns with room that a term reads which is not one of them alone.
    fn shared(&self, groups: &[Group]) -> HashSet<usize> {
        let arena = &self.model.arena;
        let mut open: Vec<ExprId> = (groups.iter())
            .filter(|g| self.moves[g.leaf.0] && self.own_column(g).is_none())
            .map(|g| g.leaf)
            .collect();
        let (mut seen, mut out) = (HashSet::new(), HashSet::new());
        while let Some(id) = open.pop() {
            if !self.moves[id.0] || !seen.insert(id.0) {
                continue;
            }
            match arena.get(id) {
                ExprNode::Variable { index, .. } => {
                    out.insert(*index);
                }
                node => open.extend(parts(node).into_iter().flatten()),
            }
        }
        out
    }

    /// The largest `|term|` over the box, without its factor.
    fn size(&self, id: ExprId) -> f64 {
        let mut unused = Factor::one();
        let key = self.key(id, &mut unused);
        let over = |bounds: &[Interval]| {
            let part = |&(base, p): &(usize, u64)| {
                let node = self.model.arena.get(ExprId(base));
                let most = match node {
                    ExprNode::Variable { index, .. } => ends(&bounds[*index]),
                    _ => {
                        let mut scratch = self.scratch.borrow_mut();
                        let arena = &self.model.arena;
                        ends(
                            &forward_propagate_into(arena, ExprId(base), bounds, &mut scratch)
                                [base],
                        )
                    }
                };
                let most = match node {
                    ExprNode::BinaryOp {
                        op: BinOp::Div,
                        left,
                        right,
                    } if most > 1.0 => self.quotient(*left, *right).map_or(most, |q| q.min(most)),
                    _ => most,
                };
                most.powf(f64::from_bits(p))
            };
            let size: f64 = key.iter().map(part).product();
            // 0 times infinity.
            if size.is_nan() {
                f64::INFINITY
            } else {
                size
            }
        };
        let size = over(&self.bounds);
        if size.is_finite() {
            return size;
        }
        // Bounds of the points that keep the rows, which are those that count.
        over(self.tight.get_or_init(|| {
            let found = fbbt_until(self.model, SWEEPS, 1e-6, None);
            let room = |v: f64| 1e-6 * v.abs().max(1.0);
            (self.bounds.iter().zip(&found))
                .map(|(b, t)| {
                    Interval::new(b.lo.max(t.lo - room(t.lo)), b.hi.min(t.hi + room(t.hi)))
                })
                .collect()
        }))
    }

    /// `id` as a [`Line`] over at most two columns.
    fn line(&self, id: ExprId) -> Option<Line> {
        let (mut constant, mut slopes) = (BigRational::zero(), BTreeMap::new());
        let mut open = vec![(exact(1.0)?, id)];
        for _ in 0..MAX_LINE {
            let Some((by, id)) = open.pop() else {
                slopes.retain(|_, c: &mut BigRational| !c.is_zero());
                return Some((constant, slopes));
            };
            let node = self.model.arena.get(id);
            if let Some(v) = self.number[id.0] {
                constant += by * exact(v)?;
            } else if let Some((c, divide, rest)) = self.scaled_part(node) {
                let c = exact(c)?;
                open.push((if divide { by / c } else { by * c }, rest));
            } else {
                match node {
                    ExprNode::Variable { index, .. } => {
                        *slopes.entry(*index).or_insert_with(BigRational::zero) += by;
                        if slopes.len() > 2 {
                            return None;
                        }
                    }
                    ExprNode::SumOver { terms } => {
                        open.extend(terms.iter().map(|&t| (by.clone(), t)));
                    }
                    ExprNode::BinaryOp {
                        op: op @ (BinOp::Add | BinOp::Sub),
                        left,
                        right,
                    } => {
                        let other = if *op == BinOp::Sub { -&by } else { by.clone() };
                        open.extend([(by, *left), (other, *right)]);
                    }
                    _ => return None,
                }
            }
        }
        None
    }

    /// The rows over two columns, as sides of either.
    fn sides(&self) -> &HashMap<usize, Vec<Side>> {
        self.sides.get_or_init(|| {
            let mut out: HashMap<usize, Vec<Side>> = HashMap::new();
            for c in &self.model.constraints {
                let Some((constant, slopes)) = self.line(c.body) else {
                    continue;
                };
                let (Some(rhs), 2) = (exact(c.rhs), slopes.len()) else {
                    continue;
                };
                let of: Vec<(&usize, &BigRational)> = slopes.iter().collect();
                for ((&x, a), (&z, b)) in [(of[0], of[1]), (of[1], of[0])] {
                    for up in [true, false] {
                        let not = if up {
                            ConstraintSense::Ge
                        } else {
                            ConstraintSense::Le
                        };
                        if c.sense != not {
                            out.entry(x).or_default().push(Side {
                                z,
                                at: (&rhs - &constant) / a,
                                slope: -b / a,
                                above: up == a.is_positive(),
                            });
                        }
                    }
                }
            }
            out
        })
    }

    /// The largest `|over / under|` at the points that keep the rows, for `under` a line in one
    /// column `z`, positive over its range, and `over` one in another column `x`, and `z` if need
    /// be. `None` where that has no such form.
    ///
    /// The interval of a quotient does not see what the rows say of the two together. A hull
    /// reformulation writes a function of `x` as one of `x / (z + 1e-8)` beside `x <= 100 z`:
    /// that is 100 at most, and 1e10 by the ranges of `x` and `z`. With `x` at one of its sides
    /// the quotient is that of two lines in `z`, which is monotone.
    fn quotient(&self, over: ExprId, under: ExprId) -> Option<f64> {
        let (at, slopes) = self.line(under)?;
        let (&z, slope) = slopes.iter().next().filter(|_| slopes.len() == 1)?;
        let (start, mut own) = self.line(over)?;
        let along = own.remove(&z).unwrap_or_else(BigRational::zero);
        let (&x, by) = own.iter().next().filter(|_| own.len() == 1)?;
        let mut ends = Vec::new();
        for z in [self.bounds[z].lo, self.bounds[z].hi] {
            let z = exact(z)?;
            let under = &at + slope * &z;
            if !under.is_positive() {
                return None;
            }
            ends.push((z, under));
        }
        // Each side bounds the quotient, from above or below: the closest of them count.
        let (mut most, mut least): (Option<BigRational>, Option<BigRational>) = (None, None);
        let mut take = |at: &BigRational, slope: &BigRational, above: bool| -> Option<()> {
            let room = exact(ROOM * at.abs().to_f64()?.max(1.0))?;
            let at = if above { at + room } else { at - room };
            let value = |(z, under): &(BigRational, BigRational)| {
                (&start + &along * z + by * (&at + slope * z)) / under
            };
            let (a, b) = (value(&ends[0]), value(&ends[1]));
            if above == by.is_positive() {
                let v = a.max(b);
                most = Some(most.take().map_or(v.clone(), |m| m.min(v)));
            } else {
                let v = a.min(b);
                least = Some(least.take().map_or(v.clone(), |m| m.max(v)));
            }
            Some(())
        };
        for side in self.sides().get(&x)?.iter().filter(|s| s.z == z) {
            take(&side.at, &side.slope, side.above)?;
        }
        let box_of = self.bounds[x];
        for (end, above) in [(box_of.lo, false), (box_of.hi, true)] {
            if end.abs() < LP_INF {
                take(&exact(end)?, &BigRational::zero(), above)?;
            }
        }
        let size = most?.abs().max(least?.abs()).to_f64()?;
        Some(next_up(size)).filter(|v| v.is_finite())
    }
}

/// The largest `|v|` in `i`, infinite where nothing is known.
fn ends(i: &Interval) -> f64 {
    match i.lo.abs().max(i.hi.abs()) {
        most if i.lo <= i.hi && most < LP_INF => most,
        _ => f64::INFINITY,
    }
}

/// How far the sum of `all` in floating point, in any order, may be from the exact one, if
/// that is more than [`REL`] of it.
fn loss(all: &[Factor]) -> Option<f64> {
    // One addition is rounded in the last place of its own result.
    if all.len() < 2 || (all.len() == 2 && all.iter().all(|f| f.ops == 0)) {
        return None;
    }
    let count = all.len() as f64;
    let of = |f: &Factor| (f64::from(f.ops) + count) * f.v.abs();
    let loss = f64::EPSILON * all.iter().map(of).sum::<f64>();
    let total = all.iter().map(|f| f.v).sum::<f64>().abs();
    let kept = total - loss;
    let small = kept > 0.0 && loss <= REL * kept;
    (!small && !on_one_grid(all)).then_some(loss)
}

/// How far the sum of `all` in floating point, in any order, may be from the exact one.
fn rounding(all: &[Factor]) -> f64 {
    if on_one_grid(all) || (all.len() < 2 && all.iter().all(|f| f.ops == 0)) {
        return 0.0;
    }
    let count = all.len() as f64;
    let of = |f: &Factor| (f64::from(f.ops) + count) * f.v.abs();
    f64::EPSILON * all.iter().map(of).sum::<f64>()
}

/// Whether all sums of `all` are exact: multiples of one power of two, not too many.
fn on_one_grid(all: &[Factor]) -> bool {
    let mut unit = f64::INFINITY;
    for f in all.iter().filter(|f| f.v != 0.0) {
        if f.ops > 0 || !f.v.is_normal() {
            return false;
        }
        let bits = f.v.to_bits();
        let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
        unit = unit.min(2f64.powi(exponent + mantissa.trailing_zeros() as i32));
    }
    all.iter().map(|f| f.v.abs()).sum::<f64>() < unit * 2f64.powi(53)
}

fn total(all: &[Factor]) -> Option<BigRational> {
    all.iter()
        .try_fold(BigRational::zero(), |sum, f| Some(sum + f.exact()?))
}

/// The exact total of `all` where floating point loses it, for a term of at most `size`.
fn lost(all: &[Factor], size: impl Fn() -> f64) -> Option<BigRational> {
    let loss = loss(all)?;
    let sum = total(all)?;
    let v = sum.abs().to_f64()?;
    // Not by `v` alone: a total of 0 may be 3 in floating point.
    let dust = v <= loss && (v + loss) * size() <= DUST;
    (!dust).then_some(sum)
}

/// What the decimal numbers in `all` leave open of its sum: a few roundings of each one, the
/// same wherever it stands. `100000.1 x - 100000.1 y` leaves nothing open at `x = y`.
fn open(all: &[Factor]) -> f64 {
    let mut slope: HashMap<u64, f64> = HashMap::new();
    for f in all {
        for &(v, divide) in f.parts.iter().filter(|p| is_decimal(p.0)) {
            // Times the number, its slope is the term itself.
            *slope.entry(v.abs().to_bits()).or_default() += if divide { -f.v } else { f.v };
        }
    }
    4.0 * f64::EPSILON / 2.0 * slope.values().map(|v| v.abs()).sum::<f64>()
}

/// Whether `sum`, the exact total of a row's numbers, is no more than what they leave open:
/// `100000.1 + 200000.2 - 300000.3` is `2.9e-11` as the machine has the three. The row says 0.
/// It is left as it is, for `PointCheck` allows for the rounding of the numbers in a row.
fn noise(all: &[Factor], sum: &BigRational) -> bool {
    (sum.abs().to_f64()).is_some_and(|v| v <= open(all))
}

/// `q` in floating point, if it has a value there.
fn rounded(q: &BigRational) -> Option<f64> {
    let v = q.to_f64()?;
    (v.is_finite() && (v != 0.0 || q.is_zero())).then_some(v)
}

/// `model`, whose arrays are written out, with every sum that cancels added up exactly.
pub(crate) fn exact_sums(model: &ModelRepr) -> Folded {
    written(model).unwrap_or_default()
}

/// The terms of a sum: each group's exact factor and what it multiplies.
type Terms = Vec<(BigRational, ExprId)>;

fn written(model: &ModelRepr) -> Option<Folded> {
    let old = &model.arena;
    let mut reader = Reader::new(model)?;
    // Sums that are not part of another one everywhere.
    let mut top = vec![false; old.len()];
    for k in (0..old.len()).filter(|&k| reader.read[k]) {
        let node = old.get(ExprId(k));
        if !is_sum(node) && reader.scaled_part(node).is_none() {
            parts(node)?.iter().for_each(|id| top[id.0] = true);
        }
    }
    top[model.objective.0] = true;
    let mut inexact = false;
    // The numbers of a sum that are functions of numbers, and the others.
    let mut constant = |reader: &Reader, numbers: &[Factor], groups: &[Group]| {
        let mut all = numbers.to_vec();
        for g in groups.iter().filter(|g| reader.fixed[g.leaf.0]) {
            let v = old.evaluate(g.leaf, &[]);
            for f in &g.factors {
                let rest = f.v / g.inner.v;
                all.push(Factor {
                    v: rest * v,
                    ops: f.ops + 8,
                    parts: Vec::new(),
                });
            }
        }
        if all.len() == numbers.len() {
            return lost(numbers, || 1.0);
        }
        inexact |= loss(&all).is_some();
        lost(numbers, || 1.0)
    };
    let mut off = 0.0;
    // The terms of each sum, its number, and how far they may be from it.
    let mut new: HashMap<usize, (Terms, BigRational, f64)> = HashMap::new();
    for k in (0..old.len()).filter(|&k| top[k]) {
        if !is_sum(old.get(ExprId(k))) && reader.scaled_part(old.get(ExprId(k))).is_none() {
            continue;
        }
        let (numbers, groups) = reader.read(ExprId(k))?;
        let cancels = constant(&reader, &numbers, &groups).is_some()
            || (groups.iter()).any(|g| lost(&g.factors, || reader.size(g.leaf)).is_some());
        let whole = k == model.objective.0;
        let unseen = if whole { COARSE } else { FINE };
        let by = reader.moved(&numbers, &groups, unseen)?;
        if whole {
            off = if by > unseen { by } else { 0.0 };
        }
        if cancels || by > unseen {
            let by = if whole || by <= unseen { 0.0 } else { by };
            new.insert(k, (terms(&groups)?, total(&numbers)?, by));
        }
    }
    // A row with its right-hand side, which is one more number.
    let mut rows = HashMap::new();
    for (i, c) in model.constraints.iter().enumerate() {
        let (mut numbers, groups) = reader.read(c.body)?;
        numbers.push(Factor::one().times(-c.rhs, false));
        // A column with room meets the exact number. Integers and fixed ones cannot.
        let moves = groups.iter().any(|g| reader.moves[g.leaf.0]);
        let sum = total(&numbers)?;
        let as_given = !moves && !sum.is_zero() && noise(&numbers, &sum);
        let number = constant(&reader, &numbers, &groups).is_some() && !as_given;
        let by = match as_given {
            true => 0.0,
            false => reader.moved(&numbers, &groups, COARSE)?,
        };
        if number
            || by > COARSE
            || (groups.iter()).any(|g| lost(&g.factors, || reader.size(g.leaf)).is_some())
        {
            rows.insert(i, (terms(&groups)?, sum, by));
        }
    }
    if new.is_empty() && rows.is_empty() {
        return Some(Folded {
            inexact,
            ..Folded::default()
        });
    }
    let mut variables = model.variables.clone();
    let mut arena = ExprArena::new();
    let mut at: Vec<ExprId> = Vec::with_capacity(old.len());
    for (k, &read) in reader.read.iter().enumerate() {
        at.push(match new.get(&k) {
            Some((terms, number, by)) => {
                let own = sum(&mut arena, terms, rounded(number)?, &at)?;
                match *by {
                    0.0 => own,
                    by => {
                        let index = variables.len();
                        let name = format!("rounding {index}");
                        variables.push(VarInfo {
                            name: name.clone(),
                            var_type: VarType::Continuous,
                            offset: index,
                            size: 1,
                            shape: vec![],
                            lb: vec![-by],
                            ub: vec![by],
                        });
                        let open = arena.add(ExprNode::Variable {
                            name,
                            index,
                            size: 1,
                            shape: vec![],
                        });
                        crate::model::sum_of(&mut arena, vec![own, open])
                    }
                }
            }
            None if read => arena.add(moved(old.get(ExprId(k)).clone(), &at)),
            None => ExprId(usize::MAX),
        });
    }
    let added = variables.len() - model.variables.len();
    let mut loose = added > 0;
    let mut constraints = Vec::with_capacity(model.constraints.len());
    for (i, c) in model.constraints.iter().enumerate() {
        let mut c = c.clone();
        let Some((terms, number, by)) = rows.get(&i) else {
            c.body = at[c.body.0];
            constraints.push(c);
            continue;
        };
        let side = -number;
        let v = rounded(&side)?;
        c.body = sum(&mut arena, terms, 0.0, &at)?;
        if *by > COARSE {
            loose = true;
            let (low, high) = (next_down(v - by), next_up(v + by));
            for (sense, rhs, not) in [
                (ConstraintSense::Ge, low, ConstraintSense::Le),
                (ConstraintSense::Le, high, ConstraintSense::Ge),
            ] {
                if c.sense != not {
                    let row = c.clone();
                    constraints.push(ConstraintRepr { sense, rhs, ..row });
                }
            }
            continue;
        }
        // No point is lost to the last rounding. An equation has no such side.
        let near = exact(v)?;
        c.rhs = match c.sense {
            ConstraintSense::Le if near < side => next_up(v),
            ConstraintSense::Ge if near > side => next_down(v),
            _ => v,
        };
        constraints.push(c);
    }
    let out = ModelRepr {
        objective: at[model.objective.0],
        arena,
        constraints,
        n_vars: model.n_vars + added,
        variables,
        ..model.clone()
    };
    Some(Folded {
        model: Some(out),
        inexact,
        off,
        loose,
        added,
    })
}

/// `|q - v|`, rounded up.
fn apart(q: &BigRational, v: f64) -> Option<f64> {
    let miss = (q - exact(v)?).abs();
    Some(if miss.is_zero() {
        0.0
    } else {
        next_up(miss.to_f64()?)
    })
}

/// `model` with a number of each function of numbers as a fixed column, and the values of
/// these columns, which come last. The relaxations enclose a function of a column.
pub(crate) fn with_columns(model: &ModelRepr) -> Option<(ModelRepr, Vec<f64>)> {
    let old = &model.arena;
    let reader = Reader::new(model)?;
    // Nodes whose first operand is a number that becomes a column.
    let mut reads = vec![false; old.len()];
    for k in (0..old.len()).filter(|&k| reader.read[k] && reader.fixed[k]) {
        let node = old.get(ExprId(k));
        let function = matches!(
            node,
            ExprNode::FunctionCall { .. }
                | ExprNode::UnaryOp { op: UnOp::Abs, .. }
                | ExprNode::BinaryOp { op: BinOp::Pow, .. }
        );
        let mut at = k;
        while let Some(&first) = parts(old.get(ExprId(at)))?.first().filter(|_| function) {
            if number(old, first).is_some() {
                reads[at] = true;
            }
            at = first.0;
        }
    }
    let mut out = model.clone();
    let mut arena = ExprArena::new();
    let mut at: Vec<ExprId> = Vec::with_capacity(old.len());
    let mut column: HashMap<u64, usize> = HashMap::new();
    let mut values = Vec::new();
    for k in 0..old.len() {
        if !reader.read[k] {
            at.push(ExprId(usize::MAX));
            continue;
        }
        let mut node = moved(old.get(ExprId(k)).clone(), &at);
        if reads[k] {
            let v = number(old, *parts(old.get(ExprId(k)))?.first()?)?;
            let index = *column.entry(v.to_bits()).or_insert_with(|| {
                values.push(v);
                out.variables.push(VarInfo {
                    name: format!("number {v}"),
                    var_type: VarType::Continuous,
                    offset: out.n_vars,
                    size: 1,
                    shape: vec![],
                    lb: vec![v],
                    ub: vec![v],
                });
                out.n_vars += 1;
                out.variables.len() - 1
            });
            let own = arena.add(ExprNode::Variable {
                name: out.variables[index].name.clone(),
                index,
                size: 1,
                shape: vec![],
            });
            match &mut node {
                ExprNode::BinaryOp { left, .. } => *left = own,
                ExprNode::UnaryOp { operand, .. } => *operand = own,
                ExprNode::SumOver { terms: all } | ExprNode::FunctionCall { args: all, .. } => {
                    all[0] = own;
                }
                _ => return None,
            }
        }
        at.push(arena.add(node));
    }
    for c in &mut out.constraints {
        c.body = at[c.body.0];
    }
    (out.objective, out.arena) = (at[model.objective.0], arena);
    (!values.is_empty()).then_some((out, values))
}

/// The groups as terms. One that cancels is left out, or times 0 if it says where it has a
/// value.
fn terms(groups: &[Group]) -> Option<Terms> {
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let whole = total(&g.factors)?;
        if !whole.is_zero() {
            out.push((whole / g.inner.exact()?, g.leaf));
        } else if !g.everywhere {
            out.push((whole, g.leaf));
        }
    }
    Some(out)
}

fn sum(
    arena: &mut ExprArena,
    terms: &[(BigRational, ExprId)],
    number: f64,
    at: &[ExprId],
) -> Option<ExprId> {
    let mut out = Vec::with_capacity(terms.len() + 1);
    for (by, id) in terms {
        out.push(crate::model::scaled(arena, rounded(by)?, at[id.0]));
    }
    if number != 0.0 || out.is_empty() {
        out.push(arena.add(ExprNode::Constant(number)));
    }
    Some(crate::model::sum_of(arena, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{solve, Expr, Model, SolveOptions, SolveStatus, Var, VarType::Continuous};
    use discopt_core::expr::ObjectiveSense::{Maximize, Minimize};

    const M: f64 = 9007199254740992.0; // 2^53

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    /// The least `x` in `[-5, 5]` with `row >= 0`.
    fn least(row: impl Fn(&mut Model, Var) -> Expr) -> f64 {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -5.0, 5.0).unwrap();
        let body = row(&mut m, x);
        m.add_constraint(0.0, body, f64::INFINITY).unwrap();
        m.set_objective(Minimize, x).unwrap();
        let found = solve(&repr(&m), &SolveOptions::default()).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        assert!(found.bound.unwrap() <= found.objective.unwrap());
        found.objective.unwrap()
    }

    fn fixed(m: &mut Model, v: f64) -> Var {
        m.add_var(Continuous, v, v).unwrap()
    }

    /// Each of these was solved to optimality at another value.
    #[test]
    fn numbers_and_coefficients_that_cancel_are_not_rounded() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} is not {b}");
        near(least(|_, x| x.pow(3.0) + M + 1.0 - M), -1.0);
        near(
            least(|_, x| M * x.pow(3.0) + x.pow(3.0) - M * x.pow(3.0) + 1.0),
            -1.0,
        );
        near(least(|m, x| x.pow(3.0) + fixed(m, M) + 1.0 - M), -1.0);
        // 3 (M / 3) is M - 1/2.
        near(
            least(|m, x| x.pow(3.0) + (M / 3.0) * fixed(m, 3.0) + 1.0 - M),
            -f64::cbrt(0.5),
        );
        // The nearest number to 0.1 is above it by 5.55e-18.
        let off = 0.5 + 0.00555111512312578;
        near(
            least(|m, x| x.pow(3.0) + 1e15 * fixed(m, 0.1) + 0.5 - 1e14),
            -f64::cbrt(off),
        );
        // Two columns that are the first.
        let copies = |m: &mut Model, x: Var| {
            let [y, z] = [(); 2].map(|()| m.add_var(Continuous, -5.0, 5.0).unwrap());
            m.add_constraint(0.0, y - x, 0.0).unwrap();
            m.add_constraint(0.0, z - x, 0.0).unwrap();
            x.pow(3.0) + M * y + x - M * z + 1.0
        };
        near(least(copies), -0.6823278038280193);
    }

    /// The numbers of a linear body, which the model adds up when it is given.
    #[test]
    fn a_linear_body_is_read_without_rounding() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} is not {b}");
        near(least(|_, x| x + M + 1.0 - M), -1.0);
        near(least(|_, x| M * x + x - M * x + 2.0), -2.0);
        near(least(|_, x| (Expr::from(M) + 1.0 - M) * x + 2.0), -2.0);
        near(least(|_, x| (x + 3.0) / (Expr::from(M) + 2.0 - M)), -3.0);
        near(least(|_, x| x + (Expr::from(M) + 1.0 - M).max(0.5)), -1.0);
        near(
            least(|_, x| x + (Expr::from(M) + 1.0 - M).exp()),
            -std::f64::consts::E,
        );
        near(
            least(|_, x| x * Expr::from(2.0).sqrt() + 0.1 + 0.2 - 0.3),
            0.0,
        );
        near(
            least(|_, x| x + Expr::from(2.0).sqrt() - Expr::from(2.0).sqrt()),
            0.0,
        );
    }

    /// A column with one value is a number in the sums too, also where that is 0.
    #[test]
    fn fixed_columns_are_added_up_with_the_numbers() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} is not {b}");
        near(least(|m, x| x + (M / 4.0) * fixed(m, 4.0) + 1.0 - M), -1.0);
        near(
            least(|m, x| x + (M / 16.0) * fixed(m, 4.0).pow(2.0) + 1.0 - M),
            -1.0,
        );
        near(
            least(|m, x| x.pow(3.0) + (M / 4.0) * fixed(m, 4.0) + 1.0 - M),
            -1.0,
        );
        let product = |m: &mut Model, x: Var| {
            let (y, z) = (m.add_var(Continuous, 1.0, 2.0).unwrap(), fixed(m, 0.0));
            z * x * y + M * (x * y) + x * y + 2.0 - M * (x * y)
        };
        near(least(product), -2.0);
        let product = |m: &mut Model, x: Var| {
            let (y, z) = (m.add_var(Continuous, 1.0, 2.0).unwrap(), fixed(m, 4.0));
            (M / 4.0) * (z * x) * y + x * y + 2.0 - M * (x * y)
        };
        near(least(product), -2.0);
    }

    /// `1e16 + 1` is no floating-point number, and rounded to one it is a different row.
    #[test]
    fn a_factor_that_is_rounded_costs_no_point() {
        let big = 1e16;
        let binary = |m: &mut Model| m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        // Squares, for the model keeps one factor of a variable as it adds them up.
        // (1e16 + 1) x^2 - (1e16 + 2) y^2 == -1 holds at (1, 1), and rounded at no point.
        let mut m = Model::new();
        let (x, y) = (binary(&mut m), binary(&mut m));
        let row = big * (x * x) + x * x - big * (y * y) - 2.0 * (y * y);
        m.add_constraint(-1.0, row, -1.0).unwrap();
        m.set_objective(Maximize, y).unwrap();
        let found = m.solve().unwrap();
        assert_eq!(found.status, SolveStatus::Optimal, "{found:?}");
        assert_eq!(found.objective, Some(1.0));
        assert_eq!([x, y].map(|v| found.value(v).unwrap()), [1.0, 1.0]);
        // The objective is 3 at (1, 1), the only point, and as rounded 4.
        let mut m = Model::new();
        let (x, y) = (binary(&mut m), binary(&mut m));
        m.add_constraint(2.0, x + y, 2.0).unwrap();
        m.set_objective(Minimize, big * (x * x) + 3.0 * (x * x) - big * (y * y))
            .unwrap();
        let found = m.solve().unwrap();
        assert_eq!(found.objective, Some(3.0), "{found:?}");
        assert!(found.bound.is_none_or(|b| b <= 3.0), "{found:?}");
        // Factors that a floating-point number holds leave the row as it was.
        let mut m = Model::new();
        let (x, y) = (binary(&mut m), binary(&mut m));
        m.add_constraint(0.0, 0.1 * x + 0.2 * x - 0.3 * y, 0.0)
            .unwrap();
        assert!(exact_sums(&repr(&m)).model.is_none());
    }

    /// `(1e16 + 1) x^p - (1e16 + 2) y^p`, -1 at (1, 1) and -2 as rounded.
    fn a_unit_lost(x: Var, y: Var, p: f64) -> Expr {
        let big = 1e16;
        big * x.pow(p) + x.pow(p) - big * y.pow(p) - 2.0 * y.pow(p)
    }

    /// The most `y - z` with `z` in `[0, room]` and the row `of` adds.
    fn most(room: f64, of: impl Fn(&mut Model, [Var; 3])) -> crate::Outcome {
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
        let z = m.add_var(Continuous, 0.0, room).unwrap();
        of(&mut m, [x, y, z]);
        m.set_objective(Maximize, y - z).unwrap();
        m.solve().unwrap()
    }

    /// Each of these was `Infeasible`, but for the last column with room for the whole unit:
    /// that was `Optimal` at -1.
    #[test]
    fn a_column_elsewhere_in_the_row_does_not_make_up_for_a_factor() {
        for p in [1.0, 2.0] {
            for room in [1e-3, 0.4, 3.0] {
                let found = most(room, |m, [x, y, z]| {
                    m.add_constraint(-1.0, a_unit_lost(x, y, p) - z, -1.0)
                        .unwrap();
                });
                assert_eq!(found.status, SolveStatus::Optimal, "{p} {room}");
                let v = found.objective.unwrap();
                assert!((v - 1.0).abs() < 1e-6, "{p} {room}: {v}");
            }
        }
        // `z` in the rounded terms is the same `z` in all of them.
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
        let z = m.add_var(Continuous, 1.0, 1.001).unwrap();
        let row = 1e16 * (x * z) + x * z - 1e16 * (y * z) - 2.0 * (y * z);
        m.add_constraint(-1.002, row, -0.5).unwrap();
        m.set_objective(Maximize, y).unwrap();
        let found = m.solve().unwrap();
        assert!(found.status != SolveStatus::Infeasible, "{found:?}");
        assert!(found.bound.is_none_or(|b| b >= 1.0), "{found:?}");
    }

    /// `exp(-1)` at (1, 1) and `exp(-2)` as rounded, which the row does not take.
    #[test]
    fn a_factor_that_is_rounded_costs_no_point_in_a_function() {
        for p in [1.0, 2.0] {
            // With and without numbers that cancel.
            for k in [0.0, M] {
                let row = |m: &mut Model, [x, y, z]: [Var; 3]| {
                    let sum = a_unit_lost(x, y, p) - z + k + 1.5 - k;
                    m.add_constraint(1.2, sum.exp(), f64::INFINITY).unwrap();
                    m.add_constraint(2.0, x + y, 2.0).unwrap();
                };
                let found = most(0.1, row);
                assert!(found.status != SolveStatus::Infeasible, "{p} {k}");
                assert!(found.bound.is_none_or(|b| b >= 1.0), "{found:?}");
                let v = found.objective.expect("the only point");
                assert!((v - 1.0).abs() < 1e-6, "{p} {k}: {v}");
            }
            // In the objective: exp(1/2) at the only point, and exp(-1/2) as rounded.
            let mut m = Model::new();
            let [x, y] = [(); 2].map(|()| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
            m.add_constraint(2.0, x + y, 2.0).unwrap();
            m.set_objective(Minimize, (a_unit_lost(x, y, p) + 1.5).exp())
                .unwrap();
            m.set_option("time_limit", 2.0).unwrap();
            let found = m.solve().unwrap();
            let best = 0.5f64.exp();
            assert!(found.bound.is_none_or(|b| b <= best + 1e-9), "{found:?}");
            assert!((found.objective.unwrap() - best).abs() < 1e-9, "{found:?}");
        }
        // Rounding that no search can see adds no column.
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Integer, 0.0, 1e4).unwrap());
        m.add_constraint(1.0, (x / 3.0 + 0.1 * y + 0.2 * y).exp(), 9.0)
            .unwrap();
        let folded = exact_sums(&repr(&m));
        assert!(folded.model.is_none() && !folded.loose);
    }

    /// `eps`-perspective of `ln(1 + x / 10)`, on a switch `z`, with the row that ties `x` to `z`
    /// (`x <= 100 z`), one that ties it to another column, or none.
    fn perspective(tied: Option<bool>) -> Model {
        let mut m = Model::new();
        let [z, w] = [(); 2].map(|()| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
        let [x, p] = [(); 2].map(|()| m.add_var(Continuous, 0.0, 100.0).unwrap());
        let on = || z * (1.0 - 1e-8) + 1e-8;
        let body = (p / on() - 22.0 * (1.0 + x / on() / 10.0).log()) * on();
        m.add_constraint(f64::NEG_INFINITY, body, 0.0).unwrap();
        if let Some(own) = tied {
            let by = if own { z } else { w };
            m.add_constraint(f64::NEG_INFINITY, x - 100.0 * by, 0.0)
                .unwrap();
        }
        m.set_objective(Maximize, 30.0 * p - 9.0 * x - 120.0 * z)
            .unwrap();
        m
    }

    /// The factor 0.1 of `x / (z + 1e-8)` is rounded by 5.6e-18, which is 5.6e-8 of the 1e10 that
    /// the ranges allow: more than [`FINE`], so the sum got a column, and with a column of its
    /// own in the function the row was no perspective and the model not proven convex (#3014).
    #[test]
    fn a_perspective_has_no_column_for_rounding() {
        let folded = exact_sums(&repr(&perspective(Some(true))));
        assert!(folded.model.is_none() && !folded.loose);
        for tied in [Some(false), None] {
            let folded = exact_sums(&repr(&perspective(tied)));
            assert_eq!((folded.added, folded.loose), (1, true), "{tied:?}");
        }
        let found = solve(&repr(&perspective(Some(true))), &SolveOptions::default()).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        assert_eq!(found.method, crate::SolveMethod::Convex);
        // `30 * 22 / (10 + x) = 9`.
        let x = 30.0 * 22.0 / 9.0 - 10.0;
        let best = 30.0 * 22.0 * f64::ln(1.0 + x / 10.0) - 9.0 * x - 120.0;
        assert!((found.objective.unwrap() - best).abs() < 1e-4, "{found:?}");
    }

    /// The size of a quotient holds at the points that keep the rows, and is taken by one.
    #[test]
    fn the_size_of_a_quotient_holds_where_the_rows_do() {
        let mut seed = 7u64;
        let mut draw = |lo: f64, hi: f64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((seed >> 11) as f64 / 2f64.powi(53))
        };
        let (mut sharper, mut checks) = (0, 0);
        for _ in 0..300 {
            let (zl, xl) = (draw(-2.0, 1.0), draw(-5.0, 1.0));
            let (zu, xu) = (zl + draw(0.1, 3.0), xl + draw(0.1, 9.0));
            // `under` is positive from `zl` on, and barely at one end.
            let slope = draw(-2.0, 2.0);
            let at = draw(1e-6, 0.1) - (slope * zl).min(slope * zu);
            let (s, along, by) = (draw(-1.0, 1.0), draw(-1.0, 1.0), draw(-3.0, 3.0));
            let rows: Vec<[f64; 3]> = (0..2)
                .map(|_| [draw(-2.0, 2.0), draw(-9.0, 9.0), draw(-2.0, 4.0)])
                .collect();
            let mut m = Model::new();
            let z = m.add_var(Continuous, zl, zu).unwrap();
            let x = m.add_var(Continuous, xl, xu).unwrap();
            for &[a, b, rhs] in &rows {
                m.add_constraint(f64::NEG_INFINITY, a * x + b * z, rhs)
                    .unwrap();
            }
            let quotient = (s + along * z + by * x) / (slope * z + at);
            m.add_constraint(f64::NEG_INFINITY, quotient.exp(), 1e9)
                .unwrap();
            let m = repr(&m);
            let reader = Reader::new(&m).unwrap();
            let (over, under) = (0..m.arena.len())
                .find_map(|k| match m.arena.get(ExprId(k)) {
                    ExprNode::BinaryOp {
                        op: BinOp::Div,
                        left,
                        right,
                    } => Some((*left, *right)),
                    _ => None,
                })
                .expect("the quotient");
            let size = reader.quotient(over, under).expect("lines in two columns");
            let value = |x: f64, z: f64| ((s + along * z + by * x) / (slope * z + at)).abs();
            let corners = [value(xl, zl), value(xl, zu), value(xu, zl), value(xu, zu)];
            sharper += usize::from(size < 0.9 * corners.into_iter().fold(0.0, f64::max));
            for _ in 0..200 {
                let (x, z) = (draw(xl, xu), draw(zl, zu));
                if rows.iter().all(|&[a, b, rhs]| a * x + b * z <= rhs) {
                    checks += 1;
                    let v = value(x, z);
                    assert!(v <= size * (1.0 + 1e-9), "{v} for {size} at {x} {z}");
                }
            }
        }
        assert!(sharper > 50 && checks > 10_000, "{sharper} {checks}");
    }

    /// Terms that are functions, and integers of any size.
    #[test]
    fn a_large_term_moves_its_row_by_what_it_is_worth() {
        for ub in [1.0, 1e5, 1e9] {
            let mut m = Model::new();
            let [x, y] = [(); 2].map(|()| m.add_var(VarType::Integer, 0.0, ub).unwrap());
            m.add_constraint(-1.0, a_unit_lost(x, y, 1.0), -1.0)
                .unwrap();
            m.add_constraint(1.0, x + y, f64::INFINITY).unwrap();
            m.set_objective(Minimize, x + y).unwrap();
            let found = m.solve().unwrap();
            assert_eq!(found.status, SolveStatus::Optimal, "{ub}");
            assert_eq!(found.objective, Some(2.0), "{ub}");
        }
        let reader_size = |m: &Model| {
            let model = repr(m);
            let reader = Reader::new(&model).unwrap();
            let (_, groups) = Reader::new(&model).unwrap().read(model.objective).unwrap();
            reader.size(groups[0].leaf)
        };
        let mut m = Model::new();
        let x = m.add_var(VarType::Integer, -2.0, f64::INFINITY).unwrap();
        m.set_objective(Minimize, 3.0 * x.pow(2.0).exp()).unwrap();
        assert_eq!(reader_size(&m), f64::INFINITY);
        // The row bounds it.
        m.add_constraint(-1.0, 2.0 * x, 6.0).unwrap();
        let size = reader_size(&m);
        assert!((9f64.exp()..9.1f64.exp()).contains(&size), "{size}");
    }

    /// `100000.1 x - 100000.1 y` leaves nothing open, whatever the number is short for.
    #[test]
    fn a_number_is_off_by_the_same_wherever_it_stands() {
        let times = |a: f64, b: f64| Factor::one().times(a, false).times(b, false);
        let c = 100000000000000.1;
        assert_eq!(open(&[times(c, 1.0), times(c, -1.0)]), 0.0);
        let two = open(&[times(c, 1.0), times(c, 1.0)]);
        assert_eq!(two, 2.0 * open(&[times(c, 1.0)]));
        assert!((0.08..0.1).contains(&two), "{two}");
        assert_eq!(open(&[times(1e14, 1.0), times(0.375, 1.0)]), 0.0);
    }

    /// Decimal data that says 0 is not a number of its own, whatever its size.
    #[test]
    fn a_row_that_is_its_own_rounding_holds() {
        for scale in [1.0, 1e3, 1e5, 1e7] {
            let [a, b, c] = [0.1, 0.2, 0.3].map(|v| v * scale);
            for off in [0.0, 1e-9] {
                let mut m = Model::new();
                let z = m.add_var(VarType::Integer, 0.0, 3.0).unwrap();
                m.set_objective(Minimize, z).unwrap();
                let (x, y) = (fixed(&mut m, a), fixed(&mut m, b));
                m.add_constraint(c * (1.0 + off), x + y, c * (1.0 + off))
                    .unwrap();
                let status = m.solve().unwrap().status;
                let holds = matches!(status, SolveStatus::Optimal);
                assert_eq!(holds, off == 0.0, "{scale} {off} {status:?}");
            }
        }
    }

    #[test]
    fn a_term_that_cancels_keeps_its_domain() {
        let found = least(|_, x| x + M * x.log() + M + 1.0 - M - M * x.log());
        assert!(found >= 0.0, "{found}");
        let root = |x: Var| M * (x - 1.0).sqrt();
        let found = least(|_, x| x.pow(3.0) + root(x) + M + 1.0 - M - root(x));
        assert!((found - 1.0).abs() < 1e-5, "{found}");
    }

    /// `e^z` for `z = 39.65625` is 15.97 above the nearest number, `E`. With that number in
    /// its place the least `x` would be -0.25, and -2.39 is a point.
    #[test]
    fn a_function_of_a_number_is_enclosed_in_a_sum_that_cancels() {
        const Z: f64 = 39.65625;
        const E: f64 = 166913147968807584.0;
        let column = |m: &mut Model| fixed(m, Z).exp();
        let number = |_: &mut Model| Expr::from(Z).exp();
        let inner = |_: &mut Model| (Expr::from(Z / 2.0) * 2.0).exp();
        for exp in [&column as &dyn Fn(&mut Model) -> Expr, &number, &inner] {
            let mut m = Model::new();
            let x = m.add_var(Continuous, -50.0, 50.0).unwrap();
            let body = x + x.pow(3.0) + exp(&mut m) - E;
            m.add_constraint(0.0, body, f64::INFINITY).unwrap();
            m.set_objective(Minimize, x).unwrap();
            let opts = SolveOptions {
                max_nodes: 200,
                ..SolveOptions::default()
            };
            let model = repr(&m);
            let found = solve(&model, &opts).unwrap();
            assert_ne!(found.status, SolveStatus::Infeasible);
            assert!(found.bound.is_none_or(|b| b <= -2.38), "{:?}", found.bound);
            assert!(found.x.is_none_or(|x| x.len() == model.n_vars));
        }
    }

    #[test]
    fn a_sum_without_cancellation_stays_as_it_is() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -5.0, 5.0).unwrap();
        let y = m.add_var(Continuous, -5.0, 5.0).unwrap();
        let body = 0.1 * x + 0.2 * x - 0.3 * x + 8.9 + 1.5 - 10.4 + y.exp() * x;
        m.add_constraint(0.0, body, 7.3).unwrap();
        m.add_constraint(0.0, 3.0 * x - x - 2.0 * x + y * x + 1e9, 3e9)
            .unwrap();
        m.set_objective(Maximize, 0.7 * x * y + 0.1 + 0.7 + x * y)
            .unwrap();
        assert!(exact_sums(&repr(&m)).model.is_none());
    }

    /// The value of the body at whole numbers, without rounding.
    fn value(arena: &ExprArena, id: ExprId, x: &[i64]) -> BigRational {
        let of = |id| value(arena, id, x);
        match arena.get(id) {
            ExprNode::Constant(v) => exact(*v).unwrap(),
            ExprNode::Variable { index, .. } => exact(x[*index] as f64).unwrap(),
            ExprNode::UnaryOp { operand, .. } => -of(*operand),
            ExprNode::SumOver { terms } => terms.iter().map(|&t| of(t)).sum(),
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add => of(*left) + of(*right),
                BinOp::Sub => of(*left) - of(*right),
                BinOp::Mul => of(*left) * of(*right),
                BinOp::Div => of(*left) / of(*right),
                BinOp::Pow => of(*left).pow(number(arena, *right).unwrap() as i32),
            },
            other => panic!("{other:?}"),
        }
    }

    /// Bodies of numbers of many sizes: the written ones differ by the rounding of a total.
    #[test]
    fn written_sums_have_the_exact_value() {
        let mut state = 7u64;
        let mut dice = move |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let big = [M, -M, M, -M, 1e15, -1e15, 1.0, 3.0, 0.1, -7.0, 1e-16, 1e8];
        let mut changed = 0;
        for _ in 0..6000 {
            let mut m = Model::new();
            for _ in 0..3 {
                m.add_var(Continuous, -9.0, 9.0).unwrap();
            }
            let mut old = repr(&m);
            let a = &mut old.arena;
            let v: Vec<ExprId> = (0..3)
                .map(|index| {
                    a.add(ExprNode::Variable {
                        name: format!("x{index}"),
                        index,
                        size: 1,
                        shape: vec![],
                    })
                })
                .collect();
            let numbers: Vec<ExprId> = (big.iter().chain([&2.0]))
                .map(|&c| a.add(ExprNode::Constant(c)))
                .collect();
            let mut two = |op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
            let mut body = v[0];
            for _ in 0..3 + dice(6) {
                let c = numbers[dice(12) as usize];
                let (i, j) = (v[dice(2) as usize], v[dice(2) as usize]);
                let term = match dice(6) {
                    0 | 1 => c,
                    2 => two(BinOp::Mul, c, i),
                    3 => {
                        let first = two(BinOp::Mul, c, i);
                        two(BinOp::Mul, first, j)
                    }
                    4 => {
                        let last = two(BinOp::Mul, i, c);
                        two(BinOp::Mul, j, last)
                    }
                    _ => {
                        let square = two(BinOp::Pow, i, numbers[12]);
                        let more = two(BinOp::Mul, c, square);
                        two(BinOp::Div, more, numbers[7])
                    }
                };
                let op = if dice(2) == 0 { BinOp::Add } else { BinOp::Sub };
                body = two(op, body, term);
            }
            crate::model::push_sides(&mut old.constraints, body, 0.0, f64::INFINITY, "c");
            let Some(new) = exact_sums(&old).model else {
                continue;
            };
            changed += 1;
            // No row is tighter, and none looser than by the rounding over the box.
            let sizes = |b: &ConstraintRepr, x: &[i64]| -> BigRational {
                match new.arena.get(b.body) {
                    ExprNode::SumOver { terms } => {
                        terms.iter().map(|&t| value(&new.arena, t, x).abs()).sum()
                    }
                    _ => value(&new.arena, b.body, x).abs(),
                }
            };
            for _ in 0..5 {
                let x: Vec<i64> = (0..3).map(|_| dice(19) as i64 - 9).collect();
                for (a, b) in old.constraints.iter().zip(&new.constraints) {
                    let a = value(&old.arena, a.body, &x) - exact(a.rhs).unwrap();
                    let got = value(&new.arena, b.body, &x) - exact(b.rhs).unwrap();
                    // Each total is rounded once, relative to itself.
                    let unit = exact(4.5e-16).unwrap();
                    let room = (sizes(b, &x) + exact(b.rhs).unwrap().abs()) * &unit;
                    let most = (sizes(b, &[9; 3]) + exact(b.rhs).unwrap().abs()) * &unit;
                    assert!(got >= &a - room, "tighter");
                    assert!(got <= a + most * exact(3.0).unwrap(), "too loose");
                }
            }
        }
        assert!(changed > 100, "{changed}");
    }
}
