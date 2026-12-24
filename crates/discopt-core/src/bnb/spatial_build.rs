//! Build the spatial kernel's input from a [`ModelRepr`], with no Python (#2610).
//!
//! The native spatial kernel ([`crate::bnb::spatial_tree`]) searches a
//! [`SpatialKernelSpec`]: the lifted columns, the box-independent rows and one
//! descriptor per nonlinear term. Until now only the Python relaxation builder
//! could produce one. This module is the Rust producer for the first families:
//! **products** and **positive integer powers** of affine expressions, nested to
//! any depth. Everything else is refused with a named [`RefusalKind`], never
//! approximated.
//!
//! The output is meant to be *identical* to what
//! `discopt/_relax/spatial_producer.py` builds for the same model and box (same
//! columns, same term order, same floats), so the Python solver is an oracle for
//! this one: `python/tests/test_2610_rust_spatial_build.py` compares the two. That
//! is why a few choices here look arbitrary (factors ordered by the text of their
//! key, interval sums folded left to right): each one fixes a column number or a
//! last bit. One field is only equal up to rounding, the objective floor, because
//! it expands the canonical objective rather than the declared one.
//!
//! What is simpler here. The Python producer builds the relaxation twice (on a
//! probe box and on the real one) and then works out from the row patterns which
//! rows are envelopes the kernel will regenerate. This builder knows which rows
//! those are because it is the code that would emit them, so it never forms them:
//! one pass, on the real box.
//!
//! Steps: canonicalise the expressions into a hash-consed sum/product/power DAG
//! ([`Canon`]); give every product and power node an auxiliary column whose bounds
//! are an outward-rounded interval enclosure; rewrite each constraint over the
//! lifted columns; add the level-1 RLT rows of the linear constraints over products
//! that already have a column (Sherali & Adams 1990).

use crate::bnb::mccormick_patch::{py_finite, Univariate, NO_FORM_RANGE};
use crate::bnb::obj_floor::ObjFloor;
use crate::bnb::spatial_kernel::{BlfTerm, EnvTerm, FixedRow, SpatialKernelSpec, UniTerm};
use crate::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, ModelRepr, ObjectiveSense, UnOp, VarType,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::rc::Rc;
use std::time::Instant;

/// The LP layer's infinity sentinel.
const LP_INF: f64 = 1e20;
/// Sums and products with more parts than this are enclosed as a balanced fold
/// (`canonical_expr._RECONSTRUCT_FOLD_WIDTH`).
const FOLD_WIDTH: usize = 128;
/// Largest integer power taken by repeated interval multiplication.
const POW_LOOP_MAX: i32 = 64;
/// Nesting depth past which an expression is refused rather than risk the stack.
const MAX_DEPTH: usize = 400;
/// Total bytes of ordering keys one build may write. A shared subexpression is
/// spelled out at every use, so a deeply shared DAG can grow exponentially.
const MAX_KEY_BYTES: usize = 64 << 20;
/// Terms past which the objective-floor expansion gives up (no floor is sound).
const MAX_FLOOR_TERMS: usize = 100_000;

/// Why [`build_spatial_spec`] did not build an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefusalKind {
    /// A function other than products and integer powers (`exp`, `sin`, `abs`, ...).
    Function,
    /// Division by an expression.
    Division,
    /// An exponent that is not a constant integer `>= 1`, or is above the limit.
    Exponent,
    /// An array-valued node.
    Array,
    /// A product of three or more positive variables, which takes log-space rows.
    PositiveProduct,
    /// A product of four or more distinct variables.
    WideProduct,
    /// A variable with an open bound is a factor of a nonlinear term.
    FreeFactor,
    /// A lifted column has no finite bounds over the box.
    OpenLiftedColumn,
    /// The relaxed objective has no finite bound over the box.
    OpenObjective,
    /// A row, cost or constant is not a usable number.
    NonFinite,
    /// A column's whole interval lies past the LP infinity sentinel.
    PastSentinel,
    /// The box is empty or has the wrong length.
    BadBox,
    /// The expressions are nested or shared too deeply.
    TooDeep,
    /// The deadline passed.
    Deadline,
}

impl RefusalKind {
    /// A stable identifier for reports.
    pub fn name(self) -> &'static str {
        match self {
            RefusalKind::Function => "function",
            RefusalKind::Division => "division",
            RefusalKind::Exponent => "exponent",
            RefusalKind::Array => "array",
            RefusalKind::PositiveProduct => "positive_product",
            RefusalKind::WideProduct => "wide_product",
            RefusalKind::FreeFactor => "free_factor",
            RefusalKind::OpenLiftedColumn => "open_lifted_column",
            RefusalKind::OpenObjective => "open_objective",
            RefusalKind::NonFinite => "non_finite",
            RefusalKind::PastSentinel => "past_sentinel",
            RefusalKind::BadBox => "bad_box",
            RefusalKind::TooDeep => "too_deep",
            RefusalKind::Deadline => "deadline",
        }
    }
}

/// A model [`build_spatial_spec`] does not cover, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct BuildRefusal {
    /// The reason.
    pub kind: RefusalKind,
    /// What was found, for a person.
    pub detail: String,
}

impl fmt::Display for BuildRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.detail)
    }
}

impl std::error::Error for BuildRefusal {}

fn refuse<T>(kind: RefusalKind, detail: impl Into<String>) -> Result<T, BuildRefusal> {
    Err(BuildRefusal {
        kind,
        detail: detail.into(),
    })
}

/// A kernel input and the map from its objective to the model's.
#[derive(Clone, Debug)]
pub struct SpatialBuild {
    /// The kernel input. Its first `n_orig` columns are the model's variables.
    pub spec: SpatialKernelSpec,
    /// `+1` to minimise, `-1` to maximise.
    pub sense_sign: f64,
    /// Model objective = `sense_sign * (kernel objective + offset)`.
    pub offset: f64,
}

// ---------------------------------------------------------------------------
// Insertion-ordered accumulator (a Python dict of floats)
// ---------------------------------------------------------------------------

/// Coefficients keyed by an index, in first-seen order.
#[derive(Clone, Debug, Default)]
struct Acc {
    items: Vec<(usize, f64)>,
    pos: HashMap<usize, usize>,
}

impl Acc {
    /// Entries past which lookups go through the map instead of a scan.
    const SCAN: usize = 12;

    fn add(&mut self, key: usize, v: f64) {
        let at = if self.items.len() <= Self::SCAN {
            self.items.iter().position(|&(k, _)| k == key)
        } else {
            self.pos.get(&key).copied()
        };
        match at {
            Some(p) => self.items[p].1 += v,
            None => {
                self.items.push((key, v));
                match self.items.len() {
                    n if n == Self::SCAN + 1 => {
                        self.pos = self
                            .items
                            .iter()
                            .enumerate()
                            .map(|(p, e)| (e.0, p))
                            .collect();
                    }
                    n if n > Self::SCAN => {
                        self.pos.insert(key, n - 1);
                    }
                    _ => {}
                }
            }
        }
    }

    fn nonzero(self) -> Vec<(usize, f64)> {
        let mut v = self.items;
        v.retain(|&(_, c)| c != 0.0);
        v
    }
}

// ---------------------------------------------------------------------------
// Canonical DAG
// ---------------------------------------------------------------------------

/// Index of a canonical node.
type NodeId = usize;

/// A canonical expression node. Children are interned, so equal expressions share
/// one id.
#[derive(Clone, Debug)]
enum Node {
    Var(usize),
    Const(f64),
    /// `base ^ p`, `p >= 2`.
    Pow(NodeId, i32),
    /// `constant + sum coeff * child`, no zero coefficient.
    Sum(Vec<(f64, NodeId)>, f64),
    /// `prod child ^ e`, two or more distinct children, `e >= 1`.
    Prod(Vec<(NodeId, i32)>),
}

#[derive(PartialEq, Eq, Hash)]
enum Key {
    Var(usize),
    Const(u64),
    Pow(NodeId, i32),
    Sum(Vec<(u64, NodeId)>, u64),
    Prod(Vec<(NodeId, i32)>),
}

/// Bits of `v` with both zeros equal.
fn bits(v: f64) -> u64 {
    (v + 0.0).to_bits()
}

/// Python's `repr(float)`: the shortest round-trip digits, fixed notation for
/// exponents in `-4..16`.
fn py_float(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sci = format!("{v:e}");
    let (mantissa, exp) = sci.split_once('e').expect("LowerExp prints an exponent");
    let exp: i32 = exp.parse().expect("LowerExp prints an integer exponent");
    if (-4..16).contains(&exp) {
        let s = format!("{v}");
        return if s.contains('.') { s } else { s + ".0" };
    }
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exp.abs())
}

struct Canon<'m> {
    model: &'m ModelRepr,
    nodes: Vec<Node>,
    intern: HashMap<Key, NodeId>,
    /// Arena id -> canonical node.
    memo: Vec<Option<NodeId>>,
    keys: Vec<Option<Rc<str>>>,
    key_bytes: usize,
    deadline: Option<Instant>,
    polls: u32,
}

/// The value of a scalar constant leaf.
fn const_leaf(node: &ExprNode) -> Option<f64> {
    match node {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            Some(v[0])
        }
        _ => None,
    }
}

/// The flat column a scalar variable reference names.
pub(crate) fn var_leaf(model: &ModelRepr, node: &ExprNode) -> Option<usize> {
    match node {
        ExprNode::Variable { index, size: 1, .. } => Some(model.variables[*index].offset),
        ExprNode::Index { base, index } => match model.arena.get(*base) {
            ExprNode::Variable { index: v, .. } => {
                let info = &model.variables[*v];
                match crate::expr::index_spec_collect_flat(index, &info.shape)[..] {
                    [k] if k < info.size => Some(info.offset + k),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

impl<'m> Canon<'m> {
    fn new(model: &'m ModelRepr, deadline: Option<Instant>) -> Self {
        Canon {
            model,
            nodes: Vec::new(),
            intern: HashMap::new(),
            memo: vec![None; model.arena.len()],
            keys: Vec::new(),
            key_bytes: 0,
            deadline,
            polls: 0,
        }
    }

    fn poll(&mut self) -> Result<(), BuildRefusal> {
        self.polls = self.polls.wrapping_add(1);
        if self.polls % 256 == 0 {
            check_deadline(self.deadline)?;
        }
        Ok(())
    }

    fn mk(&mut self, key: Key, node: Node) -> NodeId {
        if let Some(&id) = self.intern.get(&key) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(node);
        self.keys.push(None);
        self.intern.insert(key, id);
        id
    }

    fn constant(&mut self, v: f64) -> Result<NodeId, BuildRefusal> {
        if v.is_nan() {
            return refuse(RefusalKind::NonFinite, "a constant folds to nan");
        }
        Ok(self.mk(Key::Const(bits(v)), Node::Const(v)))
    }

    fn pow(&mut self, base: NodeId, p: i32) -> Result<NodeId, BuildRefusal> {
        if let Node::Const(v) = self.nodes[base] {
            return self.constant(v.powi(p));
        }
        Ok(match p {
            0 => self.constant(1.0)?,
            1 => base,
            _ => self.mk(Key::Pow(base, p), Node::Pow(base, p)),
        })
    }

    /// The text two nodes are ordered by: the Python canonicaliser sorts by the
    /// `repr` of a nested key tuple, so `x10` comes before `x2`.
    fn key(&mut self, id: NodeId) -> Result<Rc<str>, BuildRefusal> {
        if let Some(k) = &self.keys[id] {
            return Ok(k.clone());
        }
        let mut s = String::new();
        // `('sum', ((c, key), ...), const)`: a one-element tuple keeps its comma.
        let tail = |n: usize| if n == 1 { ",)" } else { ")" };
        match self.nodes[id].clone() {
            Node::Var(j) => s = format!("('var', {j})"),
            Node::Const(v) => s = format!("('const', {})", py_float(v)),
            Node::Pow(b, p) => {
                let k = self.key(b)?;
                s = format!("('pow', {k}, {p}.0)");
            }
            Node::Sum(terms, c) => {
                s.push_str("('sum', (");
                for (n, &(coef, ch)) in terms.iter().enumerate() {
                    let k = self.key(ch)?;
                    let sep = if n > 0 { ", " } else { "" };
                    s.push_str(&format!("{sep}({}, {k})", py_float(coef)));
                    self.check_key(s.len())?;
                }
                s.push_str(&format!("{}, {})", tail(terms.len()), py_float(c)));
            }
            Node::Prod(factors) => {
                s.push_str("('prod', (");
                for (n, &(ch, e)) in factors.iter().enumerate() {
                    let k = self.key(ch)?;
                    let sep = if n > 0 { ", " } else { "" };
                    s.push_str(&format!("{sep}({k}, {e}.0)"));
                    self.check_key(s.len())?;
                }
                s.push_str(&format!("{})", tail(factors.len())));
                s.push(')');
            }
        }
        self.key_bytes += s.len();
        self.check_key(0)?;
        let k: Rc<str> = s.into();
        self.keys[id] = Some(k.clone());
        Ok(k)
    }

    fn check_key(&self, extra: usize) -> Result<(), BuildRefusal> {
        if self.key_bytes + extra > MAX_KEY_BYTES {
            return refuse(RefusalKind::TooDeep, "shared subexpressions are too large");
        }
        Ok(())
    }

    /// The node `const + sum acc`, zero coefficients dropped.
    fn sum_node(&mut self, acc: Acc, konst: f64) -> Result<NodeId, BuildRefusal> {
        let mut terms = Vec::new();
        for (ch, c) in acc.nonzero() {
            terms.push((self.key(ch)?, c, ch));
        }
        terms.sort_by(|a, b| a.0.cmp(&b.0));
        if terms.is_empty() {
            return self.constant(konst);
        }
        if terms.len() == 1 && konst == 0.0 && terms[0].1 == 1.0 {
            return Ok(terms[0].2);
        }
        let terms: Vec<(f64, NodeId)> = terms.into_iter().map(|(_, c, ch)| (c, ch)).collect();
        let key = Key::Sum(
            terms.iter().map(|&(c, ch)| (bits(c), ch)).collect(),
            bits(konst),
        );
        Ok(self.mk(key, Node::Sum(terms, konst)))
    }

    /// `sum terms`, nested sums flattened.
    fn sum(&mut self, mut stack: Vec<(f64, NodeId)>) -> Result<NodeId, BuildRefusal> {
        let mut acc = Acc::default();
        let mut konst = 0.0;
        while let Some((coef, ch)) = stack.pop() {
            if coef == 0.0 {
                continue;
            }
            match &self.nodes[ch] {
                Node::Const(v) => konst += coef * v,
                Node::Sum(terms, c) => {
                    konst += coef * c;
                    stack.extend(terms.iter().map(|&(cc, g)| (coef * cc, g)));
                }
                _ => acc.add(ch, coef),
            }
        }
        self.sum_node(acc, konst)
    }

    /// `prod base ^ e`, nested products and powers flattened, equal bases merged,
    /// scalar multiples pulled out into a coefficient.
    fn prod(&mut self, mut stack: Vec<(NodeId, i32)>) -> Result<NodeId, BuildRefusal> {
        let mut coef = 1.0f64;
        let mut merged: Vec<(NodeId, i32)> = Vec::new();
        let mut at: HashMap<NodeId, usize> = HashMap::new();
        let times = |a: i32, b: i32| match a.checked_mul(b) {
            Some(e) => Ok(e),
            None => refuse(RefusalKind::Exponent, "an exponent overflows"),
        };
        while let Some((base, e)) = stack.pop() {
            match &self.nodes[base] {
                Node::Const(v) => coef *= v.powf(f64::from(e)),
                Node::Prod(factors) => {
                    for &(ch, q) in factors {
                        stack.push((ch, times(q, e)?));
                    }
                }
                Node::Pow(b, q) => stack.push((*b, times(*q, e)?)),
                Node::Sum(terms, c) if *c == 0.0 && terms.len() == 1 => {
                    coef *= terms[0].0.powf(f64::from(e));
                    stack.push((terms[0].1, e));
                }
                _ => match at.get(&base) {
                    Some(&p) => match merged[p].1.checked_add(e) {
                        Some(s) => merged[p].1 = s,
                        None => return refuse(RefusalKind::Exponent, "an exponent overflows"),
                    },
                    None => {
                        at.insert(base, merged.len());
                        merged.push((base, e));
                    }
                },
            }
        }
        if coef == 0.0 || merged.is_empty() {
            return self.constant(coef);
        }
        let mut keyed = Vec::with_capacity(merged.len());
        for (b, e) in merged {
            keyed.push((self.key(b)?, b, e));
        }
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        let factors: Vec<(NodeId, i32)> = keyed.into_iter().map(|(_, b, e)| (b, e)).collect();
        let node = if let [(b, e)] = factors[..] {
            self.pow(b, e)?
        } else {
            self.mk(Key::Prod(factors.clone()), Node::Prod(factors))
        };
        if coef == 1.0 {
            Ok(node)
        } else {
            self.sum(vec![(coef, node)])
        }
    }

    fn canon(&mut self, id: ExprId, depth: usize) -> Result<NodeId, BuildRefusal> {
        if let Some(n) = self.memo[id.0] {
            return Ok(n);
        }
        if depth > MAX_DEPTH {
            return refuse(RefusalKind::TooDeep, "an expression is nested too deeply");
        }
        self.poll()?;
        let model = self.model;
        let node = model.arena.get(id);
        let out = if let Some(v) = const_leaf(node) {
            self.constant(v)?
        } else if let Some(j) = var_leaf(model, node) {
            self.mk(Key::Var(j), Node::Var(j))
        } else {
            self.canon_op(id, node, depth + 1)?
        };
        self.memo[id.0] = Some(out);
        Ok(out)
    }

    fn canon_op(
        &mut self,
        id: ExprId,
        node: &ExprNode,
        depth: usize,
    ) -> Result<NodeId, BuildRefusal> {
        let konst = |e: ExprId| const_leaf(self.model.arena.get(e));
        match node {
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add | BinOp::Sub => self.chain(id, depth),
                BinOp::Mul => {
                    if let Some(c) = konst(*left) {
                        let r = self.canon(*right, depth)?;
                        return self.sum(vec![(c, r)]);
                    }
                    if let Some(c) = konst(*right) {
                        let l = self.canon(*left, depth)?;
                        return self.sum(vec![(c, l)]);
                    }
                    let l = self.canon(*left, depth)?;
                    let r = self.canon(*right, depth)?;
                    self.prod(vec![(l, 1), (r, 1)])
                }
                BinOp::Div => match konst(*right) {
                    Some(0.0) => refuse(RefusalKind::Division, "division by zero"),
                    Some(d) => {
                        let l = self.canon(*left, depth)?;
                        self.sum(vec![(1.0 / d, l)])
                    }
                    None => refuse(RefusalKind::Division, "division by an expression"),
                },
                BinOp::Pow => {
                    let Some(p) = konst(*right) else {
                        return refuse(RefusalKind::Exponent, "a variable exponent");
                    };
                    if p.fract() != 0.0 || !(0.0..=f64::from(POW_LOOP_MAX)).contains(&p) {
                        return refuse(RefusalKind::Exponent, format!("the exponent {p}"));
                    }
                    let b = self.canon(*left, depth)?;
                    self.pow(b, p as i32)
                }
            },
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => {
                let n = self.canon(*operand, depth)?;
                self.sum(vec![(-1.0, n)])
            }
            ExprNode::UnaryOp { op: UnOp::Abs, .. } => refuse(RefusalKind::Function, "abs"),
            ExprNode::FunctionCall { func, .. } => {
                refuse(RefusalKind::Function, format!("{func:?}").to_lowercase())
            }
            ExprNode::SumOver { terms } if !terms.is_empty() => self.chain(id, depth),
            _ => refuse(RefusalKind::Array, "an array-valued expression"),
        }
    }

    /// `a + b - c + ...`: the left spine is walked with a loop, so a constraint
    /// with a hundred thousand terms needs no recursion.
    fn chain(&mut self, id: ExprId, depth: usize) -> Result<NodeId, BuildRefusal> {
        let model = self.model;
        let mut spine: Vec<(f64, ExprId)> = Vec::new();
        let mut cur = id;
        loop {
            match model.arena.get(cur) {
                ExprNode::BinaryOp { op, left, right }
                    if matches!(op, BinOp::Add | BinOp::Sub) && self.memo[cur.0].is_none() =>
                {
                    spine.push((if *op == BinOp::Add { 1.0 } else { -1.0 }, *right));
                    cur = *left;
                }
                ExprNode::SumOver { terms } if !terms.is_empty() && self.memo[cur.0].is_none() => {
                    spine.extend(terms[1..].iter().rev().map(|&t| (1.0, t)));
                    cur = terms[0];
                }
                _ => break,
            }
        }
        spine.push((1.0, cur));
        let mut acc = Acc::default();
        let mut konst = 0.0;
        for (sign, e) in spine.into_iter().rev() {
            let n = self.canon(e, depth)?;
            match &self.nodes[n] {
                Node::Const(v) => konst += sign * v,
                Node::Sum(terms, c) => {
                    konst += sign * c;
                    for &(cc, ch) in terms {
                        acc.add(ch, sign * cc);
                    }
                }
                _ => acc.add(n, sign),
            }
        }
        self.sum_node(acc, konst)
    }
}

fn check_deadline(deadline: Option<Instant>) -> Result<(), BuildRefusal> {
    if deadline.is_some_and(|d| Instant::now() >= d) {
        return refuse(RefusalKind::Deadline, "the build passed its deadline");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Outward-rounded intervals (`_relax/convexity/interval.py`)
// ---------------------------------------------------------------------------

type Iv = (f64, f64);

/// One ulp outward, an exact zero left alone.
fn widen_exact0((lo, hi): Iv) -> Iv {
    (
        if lo == 0.0 { 0.0 } else { next_down(lo) },
        if hi == 0.0 { 0.0 } else { next_up(hi) },
    )
}

fn next_up(v: f64) -> f64 {
    if v == f64::INFINITY {
        v
    } else {
        crate::presolve::directed::next_up(v)
    }
}

fn next_down(v: f64) -> f64 {
    -next_up(-v)
}

fn iv_add(a: Iv, b: Iv) -> Iv {
    widen_exact0((a.0 + b.0, a.1 + b.1))
}

fn iv_mul(a: Iv, b: Iv) -> Iv {
    let pairs = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)];
    // `0 * inf` is 0 by the interval convention.
    let p = pairs.map(|(x, y)| if (x * y).is_nan() { 0.0 } else { x * y });
    let lo = p.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let underflowed = (lo == 0.0 || hi == 0.0)
        && pairs
            .iter()
            .zip(p)
            .any(|(&(x, y), v)| v == 0.0 && x != 0.0 && y != 0.0);
    if underflowed {
        (next_down(lo), next_up(hi))
    } else {
        widen_exact0((lo, hi))
    }
}

/// `a ^ n` for `1 <= n <= POW_LOOP_MAX`.
fn iv_pow(a: Iv, n: i32) -> Iv {
    if n != 2 {
        return (1..n).fold(a, |r, _| iv_mul(r, a));
    }
    let (l2, h2) = (a.0 * a.0, a.1 * a.1);
    let lo = if a.0 <= 0.0 && a.1 >= 0.0 {
        0.0
    } else {
        l2.min(h2)
    };
    let hi = l2.max(h2);
    let underflowed = (l2 == 0.0 && a.0 != 0.0) || (h2 == 0.0 && a.1 != 0.0);
    if (lo == 0.0 || hi == 0.0) && !underflowed {
        widen_exact0((lo, hi))
    } else {
        (next_down(lo).max(0.0), next_up(hi))
    }
}

/// Product range of two already-rounded enclosures, for a partial product's column.
fn plain_mul(a: Iv, b: Iv) -> Iv {
    let p = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
    if p.iter().all(|v| v.is_nan()) {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    // `f64::min`/`max` skip NaN operands.
    (
        p.iter().copied().fold(f64::INFINITY, f64::min),
        p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// Pairwise rounds, as `canonical_expr._balanced_fold`.
fn balanced(mut level: Vec<Iv>, op: fn(Iv, Iv) -> Iv) -> Iv {
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|p| if p.len() == 2 { op(p[0], p[1]) } else { p[0] })
            .collect();
    }
    level[0]
}

// ---------------------------------------------------------------------------
// Lifting
// ---------------------------------------------------------------------------

/// An affine form over the lifted columns, no zero coefficient.
#[derive(Clone, Debug, Default)]
struct Form {
    terms: Vec<(usize, f64)>,
    cst: f64,
}

impl Form {
    fn col(j: usize) -> Self {
        Form {
            terms: vec![(j, 1.0)],
            cst: 0.0,
        }
    }
    /// The column, when the form is exactly one column.
    fn bare(&self) -> Option<usize> {
        match self.terms[..] {
            [(j, c)] if c == 1.0 && self.cst == 0.0 => Some(j),
            _ => None,
        }
    }
    fn sorted(&self) -> (Vec<usize>, Vec<f64>) {
        let mut t = self.terms.clone();
        t.sort_by_key(|e| e.0);
        t.into_iter().unzip()
    }
}

struct Lift<'c, 'm> {
    canon: &'c Canon<'m>,
    n_orig: usize,
    /// The box the caller gave (`root`), and the same box with the variables a
    /// one-variable equality fixes collapsed (`lo`/`hi`, then one entry per aux).
    root: (&'c [f64], &'c [f64]),
    lo: Vec<f64>,
    hi: Vec<f64>,
    bounds: Vec<Option<Iv>>,
    forms: Vec<Option<Rc<Form>>>,
    blf: Vec<BlfTerm>,
    squares: Vec<(usize, Form)>,
    affine_squares: Vec<EnvTerm>,
    /// `(column, power, output)`: the latest output of each, in first-seen order.
    monomials: Vec<(usize, i32, usize)>,
    monomial_at: HashMap<(usize, i32), usize>,
    /// Every power term `(w, base, p)`, in build order; those not claimed by a
    /// more specific descriptor become [`UniTerm`]s.
    powers: Vec<(usize, Form, i32)>,
    /// Lifted product of two original columns `(i <= j)`.
    pairs: HashMap<(usize, usize), usize>,
    /// Original columns in any registered product.
    multipliers: BTreeSet<usize>,
    deadline: Option<Instant>,
}

impl Lift<'_, '_> {
    /// Enclosure of `node` over the box.
    fn bounds(&mut self, node: NodeId) -> Iv {
        if let Some(b) = self.bounds[node] {
            return b;
        }
        let canon = self.canon;
        let out = match &canon.nodes[node] {
            Node::Var(j) => (self.lo[*j], self.hi[*j]),
            Node::Const(v) => (*v, *v),
            Node::Pow(b, p) => {
                let b = self.bounds(*b);
                iv_pow(b, *p)
            }
            Node::Sum(terms, c) => {
                let parts: Vec<Iv> = terms
                    .iter()
                    .map(|&(k, ch)| {
                        let b = self.bounds(ch);
                        if k == 1.0 {
                            b
                        } else {
                            iv_mul((k, k), b)
                        }
                    })
                    .collect();
                if parts.len() > FOLD_WIDTH {
                    iv_add((*c, *c), balanced(parts, iv_add))
                } else {
                    parts.into_iter().fold((*c, *c), iv_add)
                }
            }
            Node::Prod(factors) => {
                let parts: Vec<Iv> = factors
                    .iter()
                    .map(|&(ch, e)| {
                        let b = self.bounds(ch);
                        iv_pow(b, e)
                    })
                    .collect();
                if parts.len() > FOLD_WIDTH {
                    balanced(parts, iv_mul)
                } else {
                    parts[1..].iter().fold(parts[0], |a, &b| iv_mul(a, b))
                }
            }
        };
        self.bounds[node] = Some(out);
        out
    }

    fn new_aux(&mut self, (lo, hi): Iv) -> usize {
        self.lo.push(lo);
        self.hi.push(hi);
        self.lo.len() - 1
    }

    /// `node` as an affine form over the columns, lifting what is not affine.
    fn form(&mut self, node: NodeId) -> Result<Rc<Form>, BuildRefusal> {
        if let Some(f) = &self.forms[node] {
            return Ok(f.clone());
        }
        let canon = self.canon;
        let out = match &canon.nodes[node] {
            Node::Var(j) => Form::col(*j),
            Node::Const(v) => Form {
                terms: vec![],
                cst: *v,
            },
            Node::Sum(terms, c) => {
                let mut acc = Acc::default();
                let mut cst = *c;
                for &(k, ch) in terms {
                    let f = self.form(ch)?;
                    cst += f.cst * k;
                    for &(j, v) in &f.terms {
                        acc.add(j, v * k);
                    }
                }
                Form {
                    terms: acc.nonzero(),
                    cst,
                }
            }
            Node::Pow(b, p) => {
                check_deadline(self.deadline)?;
                let bounds = self.bounds(node);
                let w = self.new_aux(bounds);
                let base = self.form(*b)?;
                self.power(w, &base, *p);
                Form::col(w)
            }
            Node::Prod(factors) => {
                check_deadline(self.deadline)?;
                let bounds = self.bounds(node);
                let w = self.new_aux(bounds);
                self.product(w, factors)?;
                Form::col(w)
            }
        };
        let out = Rc::new(out);
        self.forms[node] = Some(out.clone());
        Ok(out)
    }

    /// Record `w = base ^ p`.
    fn power(&mut self, w: usize, base: &Form, p: i32) {
        self.powers.push((w, base.clone(), p));
        match base.bare() {
            Some(i) if i < self.n_orig => self.register_power(i, p, w),
            _ if p == 2 => match base.terms[..] {
                [(j, coeff)] if j < self.n_orig => {
                    self.affine_squares.push(EnvTerm::AffineSquare {
                        j,
                        w,
                        coeff,
                        cst: base.cst,
                    })
                }
                [_, _, ..] if base.terms.iter().all(|e| e.0 < self.n_orig) => {
                    self.squares.push((w, base.clone()))
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn register_power(&mut self, i: usize, p: i32, w: usize) {
        match self.monomial_at.get(&(i, p)) {
            Some(&k) => self.monomials[k].2 = w,
            None => {
                self.monomial_at.insert((i, p), self.monomials.len());
                self.monomials.push((i, p, w));
            }
        }
        self.multipliers.insert(i);
        if p == 2 {
            self.pairs.insert((i, i), w);
        }
    }

    /// Record `w = prod factors` as a left fold of bilinear terms.
    fn product(&mut self, w: usize, factors: &[(NodeId, i32)]) -> Result<(), BuildRefusal> {
        let canon = self.canon;
        // Every factor is lifted first: the column numbers depend on the order.
        let mut forms = Vec::with_capacity(factors.len());
        for &(ch, _) in factors {
            forms.push(self.form(ch)?);
        }
        self.refuse_positive_product(factors)?;
        let is_var = |ch: NodeId| matches!(canon.nodes[ch], Node::Var(_));
        let mut parts: Vec<(Form, Iv)> = Vec::with_capacity(factors.len());
        for pass_vars in [true, false] {
            for (&(ch, e), f) in factors.iter().zip(&forms) {
                if is_var(ch) != pass_vars {
                    continue;
                }
                let b = self.bounds(ch);
                if e == 1 {
                    parts.push(((**f).clone(), b));
                } else {
                    let b = iv_pow(b, e);
                    let aux = self.new_aux(b);
                    self.power(aux, f, e);
                    parts.push((Form::col(aux), b));
                }
            }
        }
        let n = parts.len();
        let mut it = parts.into_iter();
        let (mut acc, mut acc_b) = it.next().expect("a product has two or more factors");
        let mut cols: Option<Vec<usize>> = acc.bare().filter(|&j| j < self.n_orig).map(|j| vec![j]);
        for (k, (f, fb)) in it.enumerate() {
            let b = plain_mul(acc_b, fb);
            let out = if k + 2 == n { w } else { self.new_aux(b) };
            let (a_cols, a_coeffs) = acc.sorted();
            let (b_cols, b_coeffs) = f.sorted();
            self.blf.push(BlfTerm {
                a_cols,
                a_coeffs,
                a_const: acc.cst,
                b_cols,
                b_coeffs,
                b_const: f.cst,
                w: out,
                square: false,
                form_ranges: [NO_FORM_RANGE; 2],
                clip_by_aux: false,
            });
            cols = match (cols, f.bare()) {
                (Some(mut c), Some(j)) if j < self.n_orig => {
                    c.push(j);
                    Some(c)
                }
                _ => None,
            };
            if let Some(c) = &cols {
                if c.len() > 3 {
                    return refuse(
                        RefusalKind::WideProduct,
                        "a product of four or more distinct variables",
                    );
                }
                self.multipliers.extend(c);
                if let [i, j] = c[..] {
                    self.pairs.insert((i.min(j), i.max(j)), out);
                }
            }
            (acc, acc_b) = (Form::col(out), b);
        }
        Ok(())
    }

    /// Three or more variables, all strictly positive over the root box, take extra
    /// `log`/`exp` rows in the Python build; those atoms are not covered here yet.
    fn refuse_positive_product(&self, factors: &[(NodeId, i32)]) -> Result<(), BuildRefusal> {
        let positive = |j: usize| {
            let (lo, hi) = (self.root.0[j], self.root.1[j]);
            lo > 1e-9 && hi.is_finite() && hi > lo * (1.0 + 1e-15)
        };
        let all = factors.iter().all(|&(ch, _)| match self.canon.nodes[ch] {
            Node::Var(j) => positive(j),
            _ => false,
        });
        if all && factors.len() >= 3 {
            return refuse(
                RefusalKind::PositiveProduct,
                "a product of three or more positive variables (log-space rows)",
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Linear forms of the declared constraints
// ---------------------------------------------------------------------------

/// Nonzero terms and constant of an affine body.
type Linear = (Vec<(usize, f64)>, f64);

/// `(terms, constant)` of `id` when it is affine as written, in reading order.
fn linear_form(model: &ModelRepr, id: ExprId) -> Option<Linear> {
    let mut acc = Acc::default();
    let mut cst = 0.0;
    let mut stack = vec![(id, 1.0f64)];
    let konst = |e: ExprId| const_leaf(model.arena.get(e));
    while let Some((e, s)) = stack.pop() {
        let node = model.arena.get(e);
        if let Some(v) = const_leaf(node) {
            cst += s * v;
            continue;
        }
        if let Some(j) = var_leaf(model, node) {
            acc.add(j, s);
            continue;
        }
        match node {
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((*operand, -s)),
            ExprNode::SumOver { terms } => stack.extend(terms.iter().rev().map(|&t| (t, s))),
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add => stack.extend([(*right, s), (*left, s)]),
                BinOp::Sub => stack.extend([(*right, -s), (*left, s)]),
                BinOp::Mul => match (konst(*left), konst(*right)) {
                    (Some(c), _) => stack.push((*right, s * c)),
                    (None, Some(c)) => stack.push((*left, s * c)),
                    _ => return None,
                },
                BinOp::Div => match konst(*right) {
                    Some(d) if d != 0.0 => stack.push((*left, s / d)),
                    _ => return None,
                },
                BinOp::Pow => match konst(*right) {
                    Some(1.0) => stack.push((*left, s)),
                    Some(0.0) => cst += s,
                    _ => return None,
                },
            },
            _ => return None,
        }
    }
    let ok = cst.is_finite() && acc.items.iter().all(|e| e.1.is_finite());
    ok.then(|| (acc.nonzero(), cst))
}

// ---------------------------------------------------------------------------
// Objective floor
// ---------------------------------------------------------------------------

/// Polynomial as `sorted variable list -> coefficient`; the constant is the empty
/// list.
type Poly = BTreeMap<Vec<usize>, f64>;

fn poly_mul(a: &Poly, b: &Poly) -> Option<Poly> {
    if a.len().saturating_mul(b.len()) > MAX_FLOOR_TERMS {
        return None;
    }
    let mut out = Poly::new();
    for (ma, ca) in a {
        for (mb, cb) in b {
            let mut m = [ma.as_slice(), mb.as_slice()].concat();
            m.sort_unstable();
            *out.entry(m).or_insert(0.0) += ca * cb;
        }
    }
    Some(out)
}

/// The expansion of `node`. A power above 2 is expanded only over a single
/// monomial, as the Python floor does.
fn poly(canon: &Canon<'_>, node: NodeId) -> Option<Poly> {
    let pow = |b: Poly, p: i32| {
        if p > 2 && b.len() != 1 {
            return None;
        }
        (1..p).try_fold(b.clone(), |acc, _| poly_mul(&acc, &b))
    };
    match &canon.nodes[node] {
        Node::Var(j) => Some(Poly::from([(vec![*j], 1.0)])),
        Node::Const(v) => Some(Poly::from([(vec![], *v)])),
        Node::Pow(b, p) => pow(poly(canon, *b)?, *p),
        Node::Prod(factors) => {
            let mut acc = Poly::from([(vec![], 1.0)]);
            for &(ch, e) in factors {
                acc = poly_mul(&acc, &pow(poly(canon, ch)?, e)?)?;
            }
            Some(acc)
        }
        Node::Sum(terms, c) => {
            let mut acc = Poly::new();
            if *c != 0.0 {
                acc.insert(vec![], *c);
            }
            for &(k, ch) in terms {
                for (m, v) in poly(canon, ch)? {
                    *acc.entry(m).or_insert(0.0) += k * v;
                }
                if acc.len() > MAX_FLOOR_TERMS {
                    return None;
                }
            }
            Some(acc)
        }
    }
}

/// The separable minorant of `sign * objective` (see [`crate::bnb::obj_floor`]), or
/// `None` when the objective is not a sum of one-variable monomials and bilinears.
fn objective_floor(canon: &Canon<'_>, obj: NodeId, sign: f64, offset: f64) -> Option<ObjFloor> {
    let mut constant = 0.0;
    let mut uni: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut add = |v: usize, p: usize, c: f64| {
        let row = uni.entry(v).or_default();
        if row.len() <= p {
            row.resize(p + 1, 0.0);
        }
        row[p] += c;
    };
    for (m, c) in poly(canon, obj)? {
        let c = sign * c;
        if !c.is_finite() {
            return None;
        }
        match m[..] {
            [] => constant += c,
            [i, .., j] if i != j => {
                if m.len() > 2 {
                    return None;
                }
                // c x y >= -(|c|/2)(x^2 + y^2)
                add(i, 2, -0.5 * c.abs());
                add(j, 2, -0.5 * c.abs());
            }
            [i, ..] => add(i, m.len(), c),
        }
    }
    (!uni.is_empty()).then(|| ObjFloor {
        constant,
        offset,
        terms: uni.into_iter().collect(),
    })
}

// ---------------------------------------------------------------------------
// The builder
// ---------------------------------------------------------------------------

/// A `<=` row, zero coefficients dropped and columns sorted.
fn push_row(
    rows: &mut Vec<FixedRow>,
    terms: impl IntoIterator<Item = (usize, f64)>,
    rhs: f64,
) -> Result<(), BuildRefusal> {
    let mut t: Vec<(usize, f64)> = terms.into_iter().collect();
    if !py_finite(rhs) || t.iter().any(|e| !py_finite(e.1)) {
        return refuse(
            RefusalKind::NonFinite,
            "a row holds a value of 1e19 or more",
        );
    }
    t.retain(|e| e.1 != 0.0);
    t.sort_by_key(|e| e.0);
    let (cols, coeffs) = t.into_iter().unzip();
    rows.push(FixedRow { cols, coeffs, rhs });
    Ok(())
}

fn neg(terms: &[(usize, f64)]) -> impl Iterator<Item = (usize, f64)> + '_ {
    terms.iter().map(|&(j, c)| (j, -c))
}

/// Collapse the box of a variable a one-variable equality fixes, when the value lies
/// in the box.
fn fix_single_var_equalities(
    model: &ModelRepr,
    linear: &[Option<Linear>],
    lo: &mut [f64],
    hi: &mut [f64],
) {
    for (con, form) in model.constraints.iter().zip(linear) {
        let (ConstraintSense::Eq, Some((terms, cst))) = (con.sense, form) else {
            continue;
        };
        let [(j, c)] = terms[..] else { continue };
        let val = (con.rhs - cst) / c;
        if c.abs() <= 1e-9 || !val.is_finite() {
            continue;
        }
        if lo[j] - 1e-9 <= val && val <= hi[j] + 1e-9 {
            let (a, b) = (lo[j].max(val), hi[j].min(val));
            (lo[j], hi[j]) = (a.min(b), a.max(b));
        }
    }
}

/// Build the spatial kernel's input for `model` over the box `[lo, hi]` (one entry
/// per scalar variable; an open side is infinite).
///
/// The box must contain every point the caller wants searched: a bound proved from
/// the result holds over that box. Refuses, naming the reason, on anything the
/// covered families do not express.
pub fn build_spatial_spec(
    model: &ModelRepr,
    lo: &[f64],
    hi: &[f64],
    deadline: Option<Instant>,
) -> Result<SpatialBuild, BuildRefusal> {
    let n = model.n_vars;
    if lo.len() != n || hi.len() != n {
        return refuse(
            RefusalKind::BadBox,
            format!("the box has {} columns, the model {n}", lo.len()),
        );
    }
    if let Some(j) = (0..n).find(|&j| lo[j].is_nan() || hi[j].is_nan() || lo[j] > hi[j]) {
        return refuse(RefusalKind::BadBox, format!("column {j} has an empty box"));
    }

    let mut canon = Canon::new(model, deadline);
    let obj = canon.canon(model.objective, 0)?;
    let mut bodies = Vec::with_capacity(model.constraints.len());
    for con in &model.constraints {
        if !con.rhs.is_finite() {
            return refuse(RefusalKind::NonFinite, "a constraint has no finite rhs");
        }
        bodies.push(canon.canon(con.body, 0)?);
    }

    let linear: Vec<_> = model
        .constraints
        .iter()
        .map(|c| linear_form(model, c.body))
        .collect();
    let (mut flo, mut fhi) = (lo.to_vec(), hi.to_vec());
    fix_single_var_equalities(model, &linear, &mut flo, &mut fhi);

    let mut lift = Lift {
        canon: &canon,
        n_orig: n,
        root: (lo, hi),
        lo: flo,
        hi: fhi,
        bounds: vec![None; canon.nodes.len()],
        forms: vec![None; canon.nodes.len()],
        blf: Vec::new(),
        squares: Vec::new(),
        affine_squares: Vec::new(),
        monomials: Vec::new(),
        monomial_at: HashMap::new(),
        powers: Vec::new(),
        pairs: HashMap::new(),
        multipliers: BTreeSet::new(),
        deadline,
    };

    let sense_sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let cost = lift.form(obj)?;
    let offset = sense_sign * cost.cst;
    if !offset.is_finite() || cost.terms.iter().any(|e| !e.1.is_finite()) {
        return refuse(RefusalKind::NonFinite, "the objective is not finite");
    }

    let mut rows = Vec::new();
    for (con, &body) in model.constraints.iter().zip(&bodies) {
        let f = lift.form(body)?;
        if con.sense != ConstraintSense::Ge {
            push_row(&mut rows, f.terms.iter().copied(), con.rhs - f.cst)?;
        }
        if con.sense != ConstraintSense::Le {
            push_row(&mut rows, neg(&f.terms), -con.rhs + f.cst)?;
        }
    }
    equality_rlt(model, &linear, &lift, &mut rows)?;
    inequality_rlt(model, &linear, &lift, &mut rows)?;

    finish(model, &canon, lift, rows, (obj, &cost, sense_sign, offset))
}

/// `(a'x + c - rhs) * x_j = 0` for each linear equality and each `x_j` whose products
/// with every `x_i` of the row already have a column.
fn equality_rlt(
    model: &ModelRepr,
    linear: &[Option<Linear>],
    lift: &Lift<'_, '_>,
    rows: &mut Vec<FixedRow>,
) -> Result<(), BuildRefusal> {
    for (con, form) in model.constraints.iter().zip(linear) {
        let (ConstraintSense::Eq, Some((terms, cst))) = (con.sense, form) else {
            continue;
        };
        if terms.is_empty() {
            continue;
        }
        check_deadline(lift.deadline)?;
        let cst = cst - con.rhs;
        for &j in &lift.multipliers {
            let Some(mut row) = times_var(terms, j, &lift.pairs) else {
                continue;
            };
            if cst != 0.0 {
                row.add(j, cst);
            }
            let row = row.nonzero();
            if !row.is_empty() {
                push_row(rows, row.iter().copied(), 0.0)?;
                push_row(rows, neg(&row), 0.0)?;
            }
        }
    }
    Ok(())
}

/// `x_j * sum terms` over the existing product columns.
fn times_var(
    terms: &[(usize, f64)],
    j: usize,
    pairs: &HashMap<(usize, usize), usize>,
) -> Option<Acc> {
    let mut row = Acc::default();
    for &(i, a) in terms {
        row.add(*pairs.get(&(i.min(j), i.max(j)))?, a);
    }
    Some(row)
}

/// `s(x) (x_j - l_j) >= 0` and `s(x) (u_j - x_j) >= 0` for each linear inequality
/// `s(x) >= 0`, over existing products. The bounds are the build box's, which every
/// node box lies inside.
fn inequality_rlt(
    model: &ModelRepr,
    linear: &[Option<Linear>],
    lift: &Lift<'_, '_>,
    rows: &mut Vec<FixedRow>,
) -> Result<(), BuildRefusal> {
    if lift.pairs.is_empty() {
        return Ok(());
    }
    let mut partners: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for &(p, q) in lift.pairs.keys() {
        partners.entry(p).or_default().insert(q);
        partners.entry(q).or_default().insert(p);
    }
    for (con, form) in model.constraints.iter().zip(linear) {
        let Some((terms, cst)) = form else { continue };
        let (sign, g) = match con.sense {
            ConstraintSense::Le => (-1.0, con.rhs - cst),
            ConstraintSense::Ge => (1.0, cst - con.rhs),
            ConstraintSense::Eq => continue,
        };
        let Some(candidates) = terms.first().and_then(|e| partners.get(&e.0)) else {
            continue;
        };
        check_deadline(lift.deadline)?;
        let a: Vec<(usize, f64)> = terms.iter().map(|&(i, c)| (i, sign * c)).collect();
        for &j in candidates {
            // `s(x) * x_j`, the constant's own column first.
            let Some(products) = times_var(&a, j, &lift.pairs) else {
                continue;
            };
            for (bound, sgn) in [(lift.lo[j], -1.0), (lift.hi[j], 1.0)] {
                if !bound.is_finite() {
                    continue;
                }
                let mut row = Acc::default();
                row.add(j, sgn * g);
                for &(col, v) in &products.items {
                    row.add(col, sgn * v);
                }
                for &(i, ai) in &a {
                    row.add(i, -(sgn * bound * ai));
                }
                push_row(rows, row.items, sgn * bound * g)?;
            }
        }
    }
    Ok(())
}

/// Assemble the spec and check what the kernel needs of the box.
fn finish(
    model: &ModelRepr,
    canon: &Canon<'_>,
    lift: Lift<'_, '_>,
    fixed_rows: Vec<FixedRow>,
    (obj, cost, sense_sign, offset): (NodeId, &Form, f64, f64),
) -> Result<SpatialBuild, BuildRefusal> {
    let n = lift.n_orig;
    let n_cols = lift.lo.len();
    let (lo, hi) = (&lift.lo, &lift.hi);

    let mut c = vec![0.0; n_cols];
    for &(j, k) in &cost.terms {
        c[j] += sense_sign * k;
        let edge = if c[j] > 0.0 { lo[j] } else { hi[j] };
        if !(c[j] * edge).is_finite() {
            return refuse(
                RefusalKind::OpenObjective,
                format!("the objective is unbounded along column {j}"),
            );
        }
    }

    // Terms, in the order the kernel's Python producer writes them. A power that
    // no more specific descriptor owns is carried by its base form.
    let mut owned = vec![false; n_cols];
    let mut blf_terms = lift.blf;
    for t in &blf_terms {
        owned[t.w] = true;
    }
    let mut terms: Vec<EnvTerm> = lift
        .monomials
        .iter()
        .map(|&(i, p, s)| EnvTerm::Monomial {
            i,
            s,
            p,
            hold_big: true,
        })
        .collect();
    terms.extend(lift.affine_squares);
    for t in &terms {
        owned[t.aux_col()] = true;
    }
    for (w, form) in &lift.squares {
        owned[*w] = true;
        let (cols, coeffs) = form.sorted();
        blf_terms.push(BlfTerm {
            a_cols: cols.clone(),
            a_coeffs: coeffs.clone(),
            a_const: form.cst,
            b_cols: cols,
            b_coeffs: coeffs,
            b_const: form.cst,
            w: *w,
            square: true,
            form_ranges: [NO_FORM_RANGE; 2],
            clip_by_aux: false,
        });
    }
    let uni_terms: Vec<UniTerm> = lift
        .powers
        .iter()
        .filter(|(w, ..)| !owned[*w])
        .map(|(w, form, p)| {
            let (cols, coeffs) = form.sorted();
            UniTerm {
                cols,
                coeffs,
                cst: form.cst,
                w: *w,
                atom: Univariate::Pow(f64::from(*p)),
                branch_through: true,
            }
        })
        .collect();

    let mut factor = vec![false; n_cols];
    for t in &blf_terms {
        for &j in t.a_cols.iter().chain(&t.b_cols) {
            factor[j] = true;
        }
    }
    for t in &uni_terms {
        for &j in &t.cols {
            factor[j] = true;
        }
    }
    for t in &terms {
        if let EnvTerm::Monomial { i: j, .. } | EnvTerm::AffineSquare { j, .. } = *t {
            factor[j] = true;
        }
    }

    // Columns. The originals take the caller's box; an open side becomes the LP
    // layer's sentinel, admitted only where no term reads the column.
    let mut global_lo = lo.clone();
    let mut global_hi = hi.clone();
    global_lo[..n].copy_from_slice(lift.root.0);
    global_hi[..n].copy_from_slice(lift.root.1);
    for j in 0..n_cols {
        if global_lo[j].is_finite() && global_hi[j].is_finite() {
            continue;
        }
        if factor[j] && j < n {
            return refuse(
                RefusalKind::FreeFactor,
                format!("column {j} has an open bound and is a factor of a term"),
            );
        }
        if j >= n {
            return refuse(
                RefusalKind::OpenLiftedColumn,
                format!("lifted column {j} has no finite bounds"),
            );
        }
        global_lo[j] = if global_lo[j].is_finite() {
            global_lo[j]
        } else {
            -LP_INF
        };
        global_hi[j] = if global_hi[j].is_finite() {
            global_hi[j]
        } else {
            LP_INF
        };
    }
    if let Some(j) = (0..n_cols).find(|&j| global_lo[j] >= LP_INF || global_hi[j] <= -LP_INF) {
        return refuse(
            RefusalKind::PastSentinel,
            format!("column {j} lies wholly past the LP infinity"),
        );
    }

    let mut integrality = vec![false; n_cols];
    for v in &model.variables {
        if v.var_type != VarType::Continuous {
            integrality[v.offset..v.offset + v.size].fill(true);
        }
    }
    let obbt_candidates = (0..n)
        .filter(|&j| lift.root.0[j].is_finite() && lift.root.1[j].is_finite())
        .collect();
    let open = (0..n).any(|j| global_lo[j].abs() >= LP_INF || global_hi[j].abs() >= LP_INF);
    let obj_floor = if open {
        objective_floor(canon, obj, sense_sign, offset)
    } else {
        None
    };

    Ok(SpatialBuild {
        spec: SpatialKernelSpec {
            n_cols,
            n_orig: n,
            c,
            integrality,
            global_lo,
            global_hi,
            fixed_rows,
            terms,
            blf_terms,
            uni_terms,
            norm_terms: Vec::new(),
            obbt_candidates,
            obj_floor,
        },
        sense_sign,
        offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintRepr, ExprArena, MathFunc, VarInfo};

    /// Three variables on `[-2, 3]`, an objective and rows written with `E`.
    struct E(ExprArena);

    impl E {
        fn new() -> Self {
            let mut a = ExprArena::new();
            for index in 0..3 {
                a.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                });
            }
            E(a)
        }
        fn c(&mut self, v: f64) -> ExprId {
            self.0.add(ExprNode::Constant(v))
        }
        fn op(&mut self, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
            self.0.add(ExprNode::BinaryOp { op, left, right })
        }
        fn mul(&mut self, a: ExprId, b: ExprId) -> ExprId {
            self.op(BinOp::Mul, a, b)
        }
        fn add(&mut self, a: ExprId, b: ExprId) -> ExprId {
            self.op(BinOp::Add, a, b)
        }
        fn pow(&mut self, a: ExprId, p: f64) -> ExprId {
            let p = self.c(p);
            self.op(BinOp::Pow, a, p)
        }
        fn model(self, objective: ExprId, rows: &[(ExprId, ConstraintSense, f64)]) -> ModelRepr {
            ModelRepr {
                arena: self.0,
                objective,
                objective_sense: ObjectiveSense::Minimize,
                constraints: rows
                    .iter()
                    .map(|&(body, sense, rhs)| ConstraintRepr {
                        body,
                        sense,
                        rhs,
                        name: None,
                    })
                    .collect(),
                variables: (0..3)
                    .map(|i| VarInfo {
                        name: format!("x{i}"),
                        var_type: VarType::Continuous,
                        offset: i,
                        size: 1,
                        shape: vec![],
                        lb: vec![-2.0],
                        ub: vec![3.0],
                    })
                    .collect(),
                n_vars: 3,
            }
        }
    }

    const X: ExprId = ExprId(0);
    const Y: ExprId = ExprId(1);
    const Z: ExprId = ExprId(2);

    fn build(m: &ModelRepr) -> Result<SpatialBuild, BuildRefusal> {
        build_spatial_spec(m, &[-2.0; 3], &[3.0; 3], None)
    }

    /// Fill in the lifted columns from the term descriptors alone.
    fn lift(s: &SpatialKernelSpec, x: &[f64]) -> Vec<f64> {
        let mut z = vec![f64::NAN; s.n_cols];
        z[..s.n_orig].copy_from_slice(x);
        let form = |z: &[f64], cols: &[usize], k: &[f64], c: f64| {
            cols.iter().zip(k).map(|(&j, k)| k * z[j]).sum::<f64>() + c
        };
        // Each sweep settles at least one more level of nesting.
        for _ in 0..s.n_cols {
            for t in &s.blf_terms {
                z[t.w] = form(&z, &t.a_cols, &t.a_coeffs, t.a_const)
                    * form(&z, &t.b_cols, &t.b_coeffs, t.b_const);
            }
            for t in &s.terms {
                match *t {
                    EnvTerm::Monomial { i, s, p, .. } => z[s] = z[i].powi(p),
                    EnvTerm::AffineSquare { j, w, coeff, cst } => {
                        z[w] = (coeff * z[j] + cst).powi(2)
                    }
                    ref t => panic!("unexpected {t:?}"),
                }
            }
            for t in &s.uni_terms {
                let Univariate::Pow(p) = t.atom else {
                    panic!("unexpected {:?}", t.atom)
                };
                z[t.w] = form(&z, &t.cols, &t.coeffs, t.cst).powf(p);
            }
        }
        z
    }

    #[test]
    fn floats_print_as_python_prints_them() {
        let cases = [
            (1.0, "1.0"),
            (-0.5, "-0.5"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.25e100, "1.25e+100"),
            (0.0, "0.0"),
        ];
        for (v, want) in cases {
            assert_eq!(py_float(v), want);
        }
    }

    /// The lifted model is the model: at any point, with the lifted columns set to
    /// what their descriptors say, the cost and every row take the declared values,
    /// and each lifted value lies in its column's box.
    #[test]
    fn the_lift_reproduces_the_model_at_random_points() {
        let mut e = E::new();
        // (x + 2y - 1)^2 + x*y*(z - 3) - (x*z)^3 + 4 x^2 y
        let two = e.c(2.0);
        let one = e.c(1.0);
        let three = e.c(3.0);
        let four = e.c(4.0);
        let y2 = e.mul(two, Y);
        let s = e.add(X, y2);
        let s = e.op(BinOp::Sub, s, one);
        let sq = e.pow(s, 2.0);
        let xy = e.mul(X, Y);
        let zm = e.op(BinOp::Sub, Z, three);
        let t = e.mul(xy, zm);
        let xz = e.mul(X, Z);
        let cube = e.pow(xz, 3.0);
        let x2 = e.pow(X, 2.0);
        let q = e.mul(x2, Y);
        let q = e.mul(four, q);
        let obj = e.add(sq, t);
        let obj = e.op(BinOp::Sub, obj, cube);
        let obj = e.add(obj, q);
        let z4 = e.pow(Z, 4.0);
        let z4 = e.op(BinOp::Div, z4, two);
        let row = e.add(z4, sq);
        // (x*y + z)^3: a power of a form with a lifted column in it.
        let xypz = e.add(xy, Z);
        let row2 = e.pow(xypz, 3.0);
        let m = e.model(
            obj,
            &[
                (row, ConstraintSense::Le, 5.0),
                (row2, ConstraintSense::Eq, 1.0),
            ],
        );
        let b = build(&m).unwrap();
        assert_eq!(b.spec.fixed_rows.len(), 3);
        assert!(!b.spec.uni_terms.is_empty());
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 5.0 - 2.0
        };
        for _ in 0..50 {
            let x = [next(), next(), next()];
            let z = lift(&b.spec, &x);
            let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{a} {b}");
            let cost: f64 = b.spec.c.iter().zip(&z).map(|(c, z)| c * z).sum();
            near(cost + b.offset, m.evaluate_objective(&x));
            let act = |r: &FixedRow| {
                r.cols
                    .iter()
                    .zip(&r.coeffs)
                    .map(|(&j, c)| c * z[j])
                    .sum::<f64>()
                    - r.rhs
            };
            let rows = &b.spec.fixed_rows;
            near(act(&rows[0]), m.evaluate_expr(row, &x) - 5.0);
            near(act(&rows[1]), m.evaluate_expr(row2, &x) - 1.0);
            near(act(&rows[2]), 1.0 - m.evaluate_expr(row2, &x));
            for (j, &v) in z.iter().enumerate() {
                let slack = 1e-9 * (1.0 + v.abs());
                assert!(b.spec.global_lo[j] - slack <= v && v <= b.spec.global_hi[j] + slack);
            }
        }
    }

    #[test]
    fn equal_subexpressions_share_a_column() {
        let mut e = E::new();
        let xy = e.mul(X, Y);
        let yx = e.mul(Y, X);
        let obj = e.add(xy, yx);
        let b = build(&e.model(obj, &[])).unwrap();
        assert_eq!(b.spec.n_cols, 4);
        assert_eq!(b.spec.c, vec![0.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn a_linear_row_is_multiplied_by_the_variables_it_has_products_with() {
        // x + y <= 1 with x^2, x*y present: s*(x - l) >= 0 and s*(u - x) >= 0.
        let mut e = E::new();
        let xy = e.mul(X, Y);
        let xx = e.pow(X, 2.0);
        let obj = e.add(xy, xx);
        let sum = e.add(X, Y);
        let m = e.model(obj, &[(sum, ConstraintSense::Le, 1.0)]);
        let b = build(&m).unwrap();
        assert_eq!(b.spec.fixed_rows.len(), 3);
        for x in [
            [0.5, 0.5, 0.0],
            [-2.0, 3.0, 1.0],
            [3.0, -2.0, 0.0],
            [0.0, -1.0, 0.0],
        ] {
            let z = lift(&b.spec, &x);
            for r in &b.spec.fixed_rows {
                let a: f64 = r.cols.iter().zip(&r.coeffs).map(|(&j, c)| c * z[j]).sum();
                assert!(a <= r.rhs + 1e-9, "{r:?} cuts the feasible point {x:?}");
            }
        }
    }

    #[test]
    fn what_is_not_covered_is_refused_by_name() {
        type Build = fn(&mut E) -> ExprId;
        let cases: [(Build, RefusalKind); 7] = [
            (
                |e| {
                    e.0.add(ExprNode::FunctionCall {
                        func: MathFunc::Exp,
                        args: vec![X],
                    })
                },
                RefusalKind::Function,
            ),
            (|e| e.op(BinOp::Div, X, Y), RefusalKind::Division),
            (|e| e.pow(X, 0.5), RefusalKind::Exponent),
            (|e| e.pow(X, -1.0), RefusalKind::Exponent),
            (|e| e.pow(X, 65.0), RefusalKind::Exponent),
            (|e| e.op(BinOp::Pow, X, Y), RefusalKind::Exponent),
            (
                |e| {
                    let c = e.c(f64::NAN);
                    e.add(X, c)
                },
                RefusalKind::NonFinite,
            ),
        ];
        for (f, kind) in cases {
            let mut e = E::new();
            let id = f(&mut e);
            assert_eq!(build(&e.model(id, &[])).unwrap_err().kind, kind);
        }
    }

    #[test]
    fn an_open_bound_is_kept_only_where_no_term_reads_it() {
        let inf = f64::INFINITY;
        let mut e = E::new();
        let xy = e.mul(X, Y);
        let m = e.model(xy, &[(Z, ConstraintSense::Ge, 0.0)]);
        let b = build_spatial_spec(&m, &[-2.0, -2.0, -inf], &[3.0, 3.0, inf], None).unwrap();
        assert_eq!(
            (b.spec.global_lo[2], b.spec.global_hi[2]),
            (-LP_INF, LP_INF)
        );
        let r = build_spatial_spec(&m, &[-2.0; 3], &[3.0, inf, 3.0], None).unwrap_err();
        assert!(matches!(
            r.kind,
            RefusalKind::FreeFactor | RefusalKind::OpenObjective
        ));
        let past = Some(Instant::now());
        let r = build_spatial_spec(&m, &[-2.0; 3], &[3.0; 3], past);
        // The first poll is after 256 nodes or at the first lifted term.
        assert_eq!(r.unwrap_err().kind, RefusalKind::Deadline);
    }

    /// `f(x) >= floor(x)`, on an objective whose expansion needs a bilinear split.
    #[test]
    fn the_objective_floor_is_below_the_objective() {
        let mut e = E::new();
        let two = e.c(2.0);
        let y2 = e.mul(two, Y);
        let d = e.op(BinOp::Sub, X, y2);
        let d = e.add(d, two);
        let sq = e.pow(d, 2.0);
        let obj = e.add(sq, Z);
        let m = e.model(obj, &[]);
        let mut canon = Canon::new(&m, None);
        let id = canon.canon(m.objective, 0).unwrap();
        let f = objective_floor(&canon, id, 1.0, 0.0).unwrap();
        for x in [
            [0.0, 0.0, 0.0],
            [1.0, -4.0, 2.0],
            [-3.0, 5.0, -1.0],
            [2.0, 2.0, 2.0],
        ] {
            let v: f64 = f
                .terms
                .iter()
                .map(|(j, q)| q.iter().rev().fold(0.0, |a, c| a * x[*j] + c))
                .sum();
            assert!(f.constant + v <= m.evaluate_objective(&x) + 1e-9);
        }
    }
}
