//! Build the spatial kernel's input from a [`ModelRepr`], with no Python (#2610).
//!
//! The native spatial kernel ([`crate::bnb::spatial_tree`]) searches a
//! [`SpatialKernelSpec`]: the lifted columns, the box-independent rows and one
//! descriptor per nonlinear term. Until now only the Python relaxation builder
//! could produce one. This module is the Rust producer. It covers **products**,
//! **quotients**, **powers** (integer or not, of either sign; a variable one of a
//! nonnegative base), the one-argument functions of [`Func`], `min` and `max`, nested to
//! any depth and over any box, open ones included. Everything else is refused with a named
//! [`RefusalKind`], never approximated.
//!
//! The output is meant to be *identical* to what
//! `discopt/_relax/spatial_producer.py` builds for the same model and box (same
//! columns, same term order, same floats), so the Python solver is an oracle for
//! this one: `python/tests/test_2610_rust_spatial_build.py` compares the two. That
//! is why a few choices here look arbitrary (factors ordered by the text of their
//! key, interval sums folded left to right): each one fixes a column number or a
//! last bit. Equal only up to rounding are the
//! objective floor, which expands the canonical objective rather than the declared
//! one, and the bounds of `log2`, `sin` and the like.
//!
//! Three choices are tighter than Python's on purpose. A root or fractional power whose
//! argument's interval reaches below 0 is enclosed over the part of it where the
//! function is defined, and a negative power whose base touches 0 is enclosed on the
//! one side it can take; Python leaves such a column open. `t ln t` is enclosed as one
//! function, not as a product. A Euclidean norm gets its tangent rows from its form
//! alone, with no convexity proof.
//!
//! What is simpler here. The Python producer builds the relaxation twice (on a
//! probe box and on the real one) and then works out from the row patterns which
//! rows are envelopes the kernel will regenerate. This builder knows which rows
//! those are because it is the code that would emit them, so it never forms them:
//! one pass, on the real box.
//!
//! Steps: canonicalise the expressions into a hash-consed DAG ([`Canon`]);
//! give every product, power and function node an auxiliary column whose bounds are an
//! outward-rounded interval enclosure; rewrite each constraint over the
//! lifted columns; add the level-1 RLT rows of the linear constraints over products
//! that already have a column (Sherali & Adams 1990).

use crate::bnb::complement::{self, Complement};
use crate::bnb::elementary::Elementary;
use crate::bnb::mccormick_patch::{entropy_forms_enabled, py_finite, Univariate, NO_FORM_RANGE};
use crate::bnb::obj_floor::ObjFloor;
use crate::bnb::spatial_kernel::{
    BlfTerm, EnvTerm, FixedRow, NormTerm, SpatialKernelSpec, UniTerm,
};
use crate::clock::Instant;
use crate::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense,
    UnOp, VarType,
};
use crate::operator::OperatorId;
use crate::presolve::directed::{
    add_down, add_up, div_down, div_up, lib_down, lib_up, mul_down, mul_up, sub_down, sub_up,
};
use crate::presolve::fbbt;
use crate::signed_power::SignedPower;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

/// The LP layer's infinity sentinel.
const LP_INF: f64 = 1e20;
/// Sums and products with more parts than this are enclosed as a balanced fold
/// (`canonical_expr._RECONSTRUCT_FOLD_WIDTH`).
const FOLD_WIDTH: usize = 128;
/// Largest integer power taken by repeated interval multiplication.
const POW_LOOP_MAX: i32 = 64;
/// A variable below this is not treated as positive for the log-space rows.
const POSITIVE_MIN: f64 = 1e-9;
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
    /// A function that is not in [`Func`] (`tan`, `min`, ...).
    Function,
    /// Division by a constant zero.
    Division,
    /// An exponent that is not a constant, or an integer one above the limit.
    Exponent,
    /// An array-valued node.
    Array,
    /// A row, cost or constant is not a usable number.
    NonFinite,
    /// The whole box of a variable lies past the LP infinity sentinel, or, with
    /// [`SolveOptions::others_follow`](crate::bnb::spatial_solve::SolveOptions), that of a
    /// lifted column.
    PastSentinel,
    /// The box is empty or has the wrong length.
    BadBox,
    /// The expressions are nested or shared too deeply.
    TooDeep,
    /// The deadline passed.
    Deadline,
    /// An option of the local solver that it does not take.
    Option,
    /// The answers of a caller's [`Operator`](crate::operator::Operator) contradict each
    /// other.
    Operator,
    /// A method for convex models was asked for and this one is not proven convex.
    NotConvex,
}

impl RefusalKind {
    /// A stable identifier for reports.
    pub fn name(self) -> &'static str {
        match self {
            RefusalKind::Function => "function",
            RefusalKind::Division => "division",
            RefusalKind::Exponent => "exponent",
            RefusalKind::Array => "array",
            RefusalKind::NonFinite => "non_finite",
            RefusalKind::PastSentinel => "past_sentinel",
            RefusalKind::BadBox => "bad_box",
            RefusalKind::TooDeep => "too_deep",
            RefusalKind::Deadline => "deadline",
            RefusalKind::Option => "option",
            RefusalKind::Operator => "operator",
            RefusalKind::NotConvex => "not_convex",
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
    /// A lifted column whose whole range lies past the LP infinity. It is open at every node,
    /// so nothing that reads it has an envelope there.
    pub past: Option<usize>,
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
pub(super) type NodeId = usize;

/// The functions the builder covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Func {
    /// `e^t`
    Exp,
    /// `e^t - 1`
    Expm1,
    /// `ln t`
    Log,
    /// `log2 t`
    Log2,
    /// `log10 t`
    Log10,
    /// `sqrt t`
    Sqrt,
    /// `sin t`
    Sin,
    /// `cos t`
    Cos,
    /// `tanh t`
    Tanh,
    /// the error function
    Erf,
    /// one the caller supplies
    Custom(OperatorId),
    /// `|t|`
    Abs,
    /// `t ln t`, 0 at 0
    Entropy,
    /// one of the functions relaxed by rule
    Elementary(Elementary),
    /// `sign(t) |t|^p`
    SignedPower(SignedPower),
}

impl Func {
    /// The covered function `f` is, if it is one.
    pub fn of(f: MathFunc) -> Option<Self> {
        Some(match f {
            MathFunc::Exp => Func::Exp,
            MathFunc::Expm1 => Func::Expm1,
            MathFunc::Log => Func::Log,
            MathFunc::Log2 => Func::Log2,
            MathFunc::Log10 => Func::Log10,
            MathFunc::Sqrt => Func::Sqrt,
            MathFunc::Sin => Func::Sin,
            MathFunc::Cos => Func::Cos,
            MathFunc::Tanh => Func::Tanh,
            MathFunc::Erf => Func::Erf,
            MathFunc::Custom(op) => Func::Custom(op),
            MathFunc::Abs => Func::Abs,
            MathFunc::Entropy => Func::Entropy,
            MathFunc::SignedPower(f) => Func::SignedPower(f),
            f => Func::Elementary(Elementary::of(f)?),
        })
    }

    /// The name in an ordering key.
    fn name(self) -> Cow<'static, str> {
        let name = match self {
            Func::Exp => "exp",
            Func::Expm1 => "expm1",
            Func::Log => "log",
            Func::Log2 => "log2",
            Func::Log10 => "log10",
            Func::Sqrt => "sqrt",
            Func::Sin => "sin",
            Func::Cos => "cos",
            Func::Tanh => "tanh",
            Func::Erf => "erf",
            Func::Custom(op) => return format!("{op:?}").into(),
            Func::Abs => "abs",
            Func::Entropy => "entropy",
            Func::Elementary(e) => e.name(),
            Func::SignedPower(f) => return format!("signpow {}", py_float(f.exponent())).into(),
        };
        name.into()
    }

    /// The kernel atom that relaxes it.
    pub fn atom(self) -> Univariate {
        match self {
            Func::Exp => Univariate::Exp,
            Func::Expm1 => Univariate::Expm1,
            Func::Log => Univariate::Log,
            Func::Log2 => Univariate::Log2,
            Func::Log10 => Univariate::Log10,
            Func::Sqrt => Univariate::Sqrt,
            Func::Sin => Univariate::Sin,
            Func::Cos => Univariate::Cos,
            Func::Tanh => Univariate::Tanh,
            Func::Erf => Univariate::Erf,
            Func::Custom(op) => Univariate::Custom(op),
            Func::Abs => Univariate::Abs,
            Func::Entropy => Univariate::XLogX,
            Func::Elementary(e) => Univariate::Elementary(e),
            Func::SignedPower(f) => Univariate::SignedPower(f),
        }
    }
}

/// `p` as an integer, when it is one.
pub(super) fn int_exp(p: f64) -> Option<i32> {
    (p.fract() == 0.0 && p.abs() <= f64::from(i32::MAX)).then_some(p as i32)
}

/// A canonical expression node. Children are interned, so equal expressions share
/// one id.
#[derive(Clone, Debug)]
pub(super) enum Node {
    Var(usize),
    Const(f64),
    /// `base ^ p`, `p` neither 0 nor 1.
    Pow(NodeId, f64),
    /// `constant + sum coeff * child`, no zero coefficient.
    Sum(Vec<(f64, NodeId)>, f64),
    /// `prod child ^ e`, two or more factors, no zero exponent. A base repeats only
    /// where one of its exponents is negative: `x / x` is not 1 at 0.
    Prod(Vec<(NodeId, f64)>),
    Call(Func, NodeId),
}

#[derive(PartialEq, Eq, Hash)]
enum Key {
    Var(usize),
    Const(u64),
    Pow(NodeId, u64),
    Sum(Vec<(u64, NodeId)>, u64),
    Prod(Vec<(NodeId, u64)>),
    Call(Func, NodeId),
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

pub(super) struct Canon<'m> {
    model: &'m ModelRepr,
    pub(super) nodes: Vec<Node>,
    intern: HashMap<Key, NodeId>,
    /// Arena id -> canonical node.
    memo: Vec<Option<NodeId>>,
    keys: Vec<Option<Rc<str>>>,
    key_bytes: usize,
    /// Bases of variable exponents: `a ^ b` is written as `e^(b ln a)`, which needs
    /// `a >= 0`.
    pub(super) power_bases: Vec<NodeId>,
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
    pub(super) fn new(model: &'m ModelRepr, deadline: Option<Instant>) -> Self {
        Canon {
            model,
            nodes: Vec::new(),
            intern: HashMap::new(),
            memo: vec![None; model.arena.len()],
            keys: Vec::new(),
            key_bytes: 0,
            power_bases: Vec::new(),
            deadline,
            polls: 0,
        }
    }

    fn poll(&mut self) -> Result<(), BuildRefusal> {
        self.polls = self.polls.wrapping_add(1);
        if self.polls.is_multiple_of(256) {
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

    /// `v ^ p`, refused where it has no finite real value.
    fn const_pow(v: f64, p: f64) -> Result<f64, BuildRefusal> {
        let out = v.powf(p);
        if out.is_finite() {
            return Ok(out);
        }
        if v == 0.0 {
            return refuse(RefusalKind::Division, "division by zero");
        }
        refuse(RefusalKind::NonFinite, format!("{v}^{p} is not finite"))
    }

    fn pow(&mut self, base: NodeId, p: f64) -> Result<NodeId, BuildRefusal> {
        if int_exp(p).is_some_and(|k| k.abs() > POW_LOOP_MAX) || !p.is_finite() {
            return refuse(RefusalKind::Exponent, format!("the exponent {p}"));
        }
        if p == 0.0 {
            return self.constant(1.0);
        }
        if let Node::Const(v) = self.nodes[base] {
            return self.constant(Self::const_pow(v, p)?);
        }
        Ok(if p == 1.0 {
            base
        } else {
            self.mk(Key::Pow(base, bits(p)), Node::Pow(base, p))
        })
    }

    fn call(&mut self, f: Func, arg: NodeId) -> Result<NodeId, BuildRefusal> {
        if let Node::Const(v) = self.nodes[arg] {
            let out = f.atom().f(v);
            if !out.is_finite() {
                let what = format!("{}({v}) is not finite", f.name());
                return refuse(RefusalKind::NonFinite, what);
            }
            return self.constant(out);
        }
        Ok(self.mk(Key::Call(f, arg), Node::Call(f, arg)))
    }

    /// The base that makes `(base ^ q) ^ e = base' ^ (q e)` an identity: `|base|`
    /// where the inner power hides a sign, as in `(x^2)^0.5`.
    fn unsigned(&mut self, base: NodeId, q: f64, e: f64) -> Result<NodeId, BuildRefusal> {
        if e.fract() == 0.0 || q.fract() != 0.0 || (q * e) % 2.0 == 0.0 {
            return Ok(base);
        }
        self.call(Func::Abs, base)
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
                s = format!("('pow', {k}, {})", py_float(p));
            }
            Node::Call(f, b) => {
                let k = self.key(b)?;
                s = format!("('call', '{}', {k})", f.name());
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
                    s.push_str(&format!("{sep}({k}, {})", py_float(e)));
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
        if !konst.is_finite() || terms.iter().any(|t| !t.1.is_finite()) {
            return refuse(
                RefusalKind::NonFinite,
                "a sum holds a value that is not finite",
            );
        }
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

    /// `prod base ^ e`, nested products and powers flattened, equal bases with
    /// positive exponents merged, scalar multiples pulled out into a coefficient.
    fn prod(&mut self, mut stack: Vec<(NodeId, f64)>) -> Result<NodeId, BuildRefusal> {
        let mut coef = 1.0f64;
        let mut merged: Vec<(NodeId, f64)> = Vec::new();
        let mut at: HashMap<NodeId, usize> = HashMap::new();
        let mut unmerged: Vec<(NodeId, f64)> = Vec::new();
        // `(2x) log(2x)` keeps its `2x`, so that `t ln t` is still visible.
        let keep_scale = stack
            .iter()
            .any(|&(b, _)| matches!(self.nodes[b], Node::Call(..)));
        while let Some((base, e)) = stack.pop() {
            match &self.nodes[base] {
                Node::Const(v) => coef *= Self::const_pow(*v, e)?,
                Node::Prod(factors) => {
                    for (ch, q) in factors.clone() {
                        stack.push((self.unsigned(ch, q, e)?, q * e));
                    }
                }
                Node::Pow(b, q) => {
                    let (b, q) = (*b, *q);
                    stack.push((self.unsigned(b, q, e)?, q * e));
                }
                Node::Sum(terms, c)
                    if !keep_scale
                        && *c == 0.0
                        && terms.len() == 1
                        && (e.fract() == 0.0 || terms[0].0 > 0.0) =>
                {
                    let (k, ch) = terms[0];
                    coef *= Self::const_pow(k, e)?;
                    stack.push((ch, e));
                }
                _ if e < 0.0 => unmerged.push((base, e)),
                _ => match at.get(&base) {
                    Some(&p) => merged[p].1 += e,
                    None => {
                        at.insert(base, merged.len());
                        merged.push((base, e));
                    }
                },
            }
        }
        merged.extend(unmerged);
        if let Some(c) = self.as_entropy(&mut merged) {
            coef *= c;
        }
        if coef == 0.0 || merged.is_empty() {
            return self.constant(coef);
        }
        let mut keyed = Vec::with_capacity(merged.len());
        for (b, e) in merged {
            if int_exp(e).is_some_and(|k| k.abs() > POW_LOOP_MAX) {
                return refuse(RefusalKind::Exponent, format!("the exponent {e}"));
            }
            keyed.push((self.key(b)?, b, e));
        }
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        let factors: Vec<(NodeId, f64)> = keyed.into_iter().map(|(_, b, e)| (b, e)).collect();
        let node = if let [(b, e)] = factors[..] {
            self.pow(b, e)?
        } else {
            let key = Key::Prod(factors.iter().map(|&(b, e)| (b, bits(e))).collect());
            self.mk(key, Node::Prod(factors))
        };
        if coef == 1.0 {
            Ok(node)
        } else {
            self.sum(vec![(coef, node)])
        }
    }

    /// `x_i x_j` for two columns.
    fn product_of(&mut self, i: usize, j: usize) -> Result<NodeId, BuildRefusal> {
        let [a, b] = [i, j].map(|j| self.mk(Key::Var(j), Node::Var(j)));
        self.prod(vec![(b, 1.0), (a, 1.0)])
    }

    /// `a ln u` with `a = c u` as `c` times `u ln u`: the other factor becomes `u` and `c` is
    /// returned. As a product of two factors it has no lower bound where `u` can be 0. The same
    /// where `u` is a product with such a factor: `2 x ln(x / s)`.
    fn as_entropy(&self, factors: &mut [(NodeId, f64)]) -> Option<f64> {
        let &mut [(f, 1.0), (g, 1.0)] = factors else {
            return None;
        };
        if !entropy_forms_enabled() {
            return None;
        }
        for (i, a, log) in [(0, f, g), (1, g, f)] {
            if let Node::Call(Func::Log | Func::Log2 | Func::Log10, u) = self.nodes[log] {
                let within: &[_] = match &self.nodes[u] {
                    Node::Prod(of) => of,
                    _ => &[],
                };
                for w in std::iter::once(u).chain(within.iter().map(|w| w.0)) {
                    if let Some(c) = self.multiple(a, w) {
                        factors[i].0 = w;
                        return Some(c);
                    }
                }
            }
        }
        None
    }

    /// `c` with `a = c u`. `None` for `a` itself.
    ///
    /// One of the two has to be the very node that [`Self::sum`] makes of the other times a
    /// number, bit for bit, so nothing is taken for a multiple that is only close to one: what a
    /// coefficient is off by would stand before a `ln u` without an end.
    fn multiple(&self, a: NodeId, u: NodeId) -> Option<f64> {
        if a == u {
            return None;
        }
        let parts = |id: NodeId| match &self.nodes[id] {
            Node::Sum(terms, c) => (terms.clone(), *c),
            _ => (vec![(1.0, id)], 0.0),
        };
        let ((of_a, ka), (of_u, ku)) = (parts(a), parts(u));
        let alike = of_a.len() == of_u.len() && of_a.iter().zip(&of_u).all(|(v, w)| v.1 == w.1);
        if !alike {
            return None;
        }
        let pairs: Vec<(f64, f64)> = (of_a.iter().zip(&of_u).map(|(v, w)| (v.0, w.0)))
            .chain([(ka, ku)])
            .collect();
        // `v = c w` and the quotient are rounded once each: `c` is within two steps of it.
        let factor = |pairs: &[(f64, f64)]| {
            let &(v, w) = pairs.first()?;
            let q = v / w;
            let (down, up) = (next_down(q), next_up(q));
            [q, down, up, next_down(down), next_up(up)]
                .into_iter()
                .find(|c| pairs.iter().all(|&(v, w)| c * w == v))
        };
        let swapped: Vec<(f64, f64)> = pairs.iter().map(|&(v, w)| (w, v)).collect();
        (factor(&pairs).or_else(|| Some(1.0 / factor(&swapped)?)))
            .filter(|c| c.is_finite() && *c != 0.0)
    }

    pub(super) fn canon(&mut self, id: ExprId, depth: usize) -> Result<NodeId, BuildRefusal> {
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

    /// The recursion of [`Self::canon`]. Its frame is on the stack once per level of
    /// nesting, so what does not recurse is done in functions of its own.
    fn canon_op(
        &mut self,
        id: ExprId,
        node: &ExprNode,
        depth: usize,
    ) -> Result<NodeId, BuildRefusal> {
        match node {
            ExprNode::BinaryOp {
                op: BinOp::Add | BinOp::Sub,
                ..
            } => self.chain(id, depth),
            ExprNode::BinaryOp { op, left, right } => {
                let konst = |e: ExprId| const_leaf(self.model.arena.get(e));
                let consts = (konst(*left), konst(*right));
                // A constant that `binary` reads as a number gets no node.
                let number = match (op, consts) {
                    (BinOp::Mul, (Some(_), _)) | (BinOp::Pow, (Some(_), None)) => (true, false),
                    (_, (_, Some(_))) => (false, true),
                    _ => (false, false),
                };
                let mut nodes = (None, None);
                if !number.0 {
                    nodes.0 = Some(self.canon(*left, depth)?);
                }
                if !number.1 {
                    nodes.1 = Some(self.canon(*right, depth)?);
                }
                self.binary(*op, consts, nodes)
            }
            ExprNode::UnaryOp { op, operand } => {
                let n = self.canon(*operand, depth)?;
                self.unary(*op, n)
            }
            ExprNode::FunctionCall { func, args } => match (Func::of(*func), &args[..]) {
                (Some(f), [arg]) => {
                    let a = self.canon(*arg, depth)?;
                    self.call(f, a)
                }
                (None, args) if matches!(func, MathFunc::Min | MathFunc::Max) => {
                    self.extreme(*func == MathFunc::Max, args, depth)
                }
                (None, [a, b]) if *func == MathFunc::Centropy => {
                    let a = self.canon(*a, depth)?;
                    let b = self.canon(*b, depth)?;
                    self.centropy(a, b)
                }
                _ => no_rule(*func),
            },
            ExprNode::SumOver { terms } if !terms.is_empty() => self.chain(id, depth),
            _ => refuse(RefusalKind::Array, "an array-valued expression"),
        }
    }

    /// `left op right`, each given as a number or, where `canon_op` made one, a node.
    #[inline(never)]
    fn binary(
        &mut self,
        op: BinOp,
        consts: (Option<f64>, Option<f64>),
        nodes: (Option<NodeId>, Option<NodeId>),
    ) -> Result<NodeId, BuildRefusal> {
        match (op, nodes, consts) {
            (BinOp::Mul, (Some(n), None), (_, Some(c)))
            | (BinOp::Mul, (None, Some(n)), (Some(c), _)) => self.sum(vec![(c, n)]),
            (BinOp::Mul, (Some(l), Some(r)), _) => self.prod(vec![(l, 1.0), (r, 1.0)]),
            (BinOp::Div, (Some(_), None), (_, Some(0.0))) => {
                refuse(RefusalKind::Division, "division by zero")
            }
            (BinOp::Div, (Some(l), None), (_, Some(d))) => self.sum(vec![(1.0 / d, l)]),
            (BinOp::Div, (Some(l), Some(r)), _) => self.prod(vec![(l, 1.0), (r, -1.0)]),
            (BinOp::Pow, (Some(b), None), (_, Some(p))) => self.pow(b, p),
            // `b^e = exp(e ln b)`
            (BinOp::Pow, (None, Some(e)), (Some(b), _)) if b > 0.0 => {
                let e = self.sum(vec![(b.ln(), e)])?;
                self.call(Func::Exp, e)
            }
            (BinOp::Pow, (None, Some(_)), _) => refuse(
                RefusalKind::Exponent,
                "a variable exponent of a number that is not positive",
            ),
            // `a^b = exp(b ln a)` for a nonnegative `a`, checked later.
            (BinOp::Pow, (Some(a), Some(e)), _) => {
                if let Node::Const(p) = self.nodes[e] {
                    return self.pow(a, p);
                }
                self.power_bases.push(a);
                let log = self.call(Func::Log, a)?;
                let t = self.prod(vec![(e, 1.0), (log, 1.0)])?;
                self.call(Func::Exp, t)
            }
            _ => unreachable!("`canon_op` leaves out one operand at most, and no sum"),
        }
    }

    #[inline(never)]
    fn unary(&mut self, op: UnOp, n: NodeId) -> Result<NodeId, BuildRefusal> {
        match op {
            UnOp::Neg => self.sum(vec![(-1.0, n)]),
            UnOp::Abs => self.call(Func::Abs, n),
        }
    }

    /// `a ln(a / b) = a ln a - a ln b`, both 0 at `a = 0`.
    #[inline(never)]
    fn centropy(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, BuildRefusal> {
        let own = self.call(Func::Entropy, a)?;
        let log = self.call(Func::Log, b)?;
        let cross = self.prod(vec![(a, 1.0), (log, 1.0)])?;
        self.sum(vec![(-1.0, cross), (1.0, own)])
    }

    /// The largest or smallest of `args`: `max(a, b) = (a + b + |a - b|) / 2`.
    fn extreme(
        &mut self,
        largest: bool,
        args: &[ExprId],
        depth: usize,
    ) -> Result<NodeId, BuildRefusal> {
        let side = if largest { 0.5 } else { -0.5 };
        let mut best = None;
        for &arg in args {
            let b = self.canon(arg, depth)?;
            best = Some(match best {
                None => b,
                Some(a) => self.larger(side, a, b)?,
            });
        }
        match best {
            Some(node) => Ok(node),
            None => refuse(RefusalKind::Function, "the largest of nothing"),
        }
    }

    /// The larger of two for `side = 0.5`, the smaller for `-0.5`.
    #[inline(never)]
    fn larger(&mut self, side: f64, a: NodeId, b: NodeId) -> Result<NodeId, BuildRefusal> {
        let apart = self.sum(vec![(-1.0, b), (1.0, a)])?;
        let apart = self.call(Func::Abs, apart)?;
        self.sum(vec![(side, apart), (0.5, b), (0.5, a)])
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

#[inline(never)]
fn no_rule(func: MathFunc) -> Result<NodeId, BuildRefusal> {
    refuse(RefusalKind::Function, format!("{func:?}").to_lowercase())
}

pub(super) fn check_deadline(deadline: Option<Instant>) -> Result<(), BuildRefusal> {
    if crate::clock::over(deadline) {
        return refuse(RefusalKind::Deadline, "the build passed its deadline");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Outward-rounded intervals (`_relax/convexity/interval.py`)
// ---------------------------------------------------------------------------

pub(super) type Iv = (f64, f64);

/// One ulp outward, an exact zero left alone.
pub(super) fn widen_exact0((lo, hi): Iv) -> Iv {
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

pub(super) fn iv_add(a: Iv, b: Iv) -> Iv {
    let (lo, hi) = (a.0 + b.0, a.1 + b.1);
    if lo.is_nan() || hi.is_nan() {
        return EVERYTHING;
    }
    widen_exact0((lo, hi))
}

pub(super) fn iv_mul(a: Iv, b: Iv) -> Iv {
    let pairs = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)];
    if [a.0, a.1, b.0, b.1].iter().any(|v| v.is_nan()) {
        return EVERYTHING;
    }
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

/// `a ^ n` for `0 <= n <= POW_LOOP_MAX`.
fn iv_pow(a: Iv, n: i32) -> Iv {
    // Only where 0 is inside does it matter.
    let own = a.0 > 0.0 || a.1 < 0.0 || crate::bnb::mccormick_patch::power_range_enabled();
    iv_pow_of(a, n, own)
}

/// [`iv_pow`], for `own` the range of the power and not of the product of its factors.
fn iv_pow_of(a: Iv, n: i32, own: bool) -> Iv {
    if n == 0 {
        return (1.0, 1.0);
    }
    if n != 2 {
        if a.0.is_nan() || a.1.is_nan() {
            return EVERYTHING;
        }
        // Not the product of `n` intervals where 0 is inside, which has `[-3, 3]^4` in
        // `[-81, 81]`: a term over variables without bounds had no lower bound at all then.
        let of = |a: Iv| (1..n).fold(a, |r, _| iv_mul(r, a));
        if !own {
            return of(a);
        }
        if n % 2 == 1 {
            return (of((a.0, a.0)).0, of((a.1, a.1)).1);
        }
        let (lo, hi) = of(a);
        let holds_zero = a.0 <= 0.0 && a.1 >= 0.0;
        return (if holds_zero { 0.0 } else { lo.max(0.0) }, hi);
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

pub(super) const EVERYTHING: Iv = (f64::NEG_INFINITY, f64::INFINITY);

pub(super) fn iv_exp(a: Iv) -> Iv {
    (lib_down(a.0.exp()).max(0.0), lib_up(a.1.exp()))
}

/// `ln` over the part of `a` above 0.
pub(super) fn iv_log(a: Iv) -> Iv {
    if a.1 <= 0.0 {
        return EVERYTHING;
    }
    // `ln 1 = 0` is exact, and `lib_down` would make `ln 0` a number.
    let side = |v: f64, out: fn(f64) -> f64| if v.is_finite() && v != 0.0 { out(v) } else { v };
    (side(a.0.max(0.0).ln(), lib_down), side(a.1.ln(), lib_up))
}

/// `a / c` for a constant `c`.
fn iv_div(a: Iv, c: f64) -> Iv {
    iv_mul(a, widen_exact0((1.0 / c, 1.0 / c)))
}

/// `a ^ p` over the part of `a` where it is defined.
pub(super) fn iv_power(a: Iv, p: f64) -> Iv {
    let Some(n) = int_exp(p) else {
        if a.1 <= 0.0 {
            return if a.1 == 0.0 && p > 0.0 {
                (0.0, 0.0)
            } else {
                (0.0, f64::INFINITY)
            };
        }
        return iv_exp(iv_mul((p, p), iv_log(a)));
    };
    if n > 0 {
        return iv_pow(a, n);
    }
    let (lo, hi) = a;
    if lo > 0.0 || hi < 0.0 {
        let d = iv_pow(a, -n);
        if d.0 <= 0.0 && 0.0 <= d.1 {
            return EVERYTHING; // the power underflowed
        }
        return iv_mul((1.0, 1.0), widen_exact0((1.0 / d.1, 1.0 / d.0)));
    }
    // A pole on one closed edge leaves one side.
    let even = n % 2 == 0;
    match (lo == 0.0, hi == 0.0) {
        (true, false) => (iv_power((hi, hi), p).0.max(0.0), f64::INFINITY),
        (false, true) if even => (iv_power((lo, lo), p).0.max(0.0), f64::INFINITY),
        (false, true) => (f64::NEG_INFINITY, iv_power((lo, lo), p).1.min(0.0)),
        _ if even => (0.0, f64::INFINITY),
        _ => EVERYTHING,
    }
}

/// `f(a)` over the part of `a` where `f` is defined.
pub(super) fn iv_call(f: Func, a: Iv) -> Iv {
    let ends = |g: fn(f64) -> f64| (lib_down(g(a.0)), lib_up(g(a.1)));
    match f {
        Func::Exp => iv_exp(a),
        Func::Expm1 => ends(f64::exp_m1),
        Func::Tanh => ends(f64::tanh),
        Func::Erf => ends(libm::erf),
        Func::Custom(op) => op.range(a),
        Func::Elementary(e) => e.range(a.0, a.1),
        Func::SignedPower(f) => f.range(a.0, a.1),
        Func::Log => iv_log(a),
        Func::Log2 => iv_div(iv_log(a), std::f64::consts::LN_2),
        Func::Log10 => iv_div(iv_log(a), std::f64::consts::LN_10),
        Func::Sqrt if a.1 < 0.0 => (0.0, f64::INFINITY),
        Func::Sqrt => widen_exact0((a.0.max(0.0).sqrt(), a.1.sqrt())),
        Func::Abs => {
            let (l, h) = (a.0.abs(), a.1.abs());
            let inside = a.0 <= 0.0 && 0.0 <= a.1;
            widen_exact0((if inside { 0.0 } else { l.min(h) }, l.max(h)))
        }
        Func::Sin | Func::Cos => {
            if !(a.0.is_finite() && a.1.is_finite()) {
                return (-1.0, 1.0);
            }
            let a = fbbt::Interval::new(a.0, a.1);
            let e = if f == Func::Sin {
                fbbt::interval_sin(&a)
            } else {
                fbbt::interval_cos(&a)
            };
            (e.lo, e.hi)
        }
        Func::Entropy => {
            if a.1 < 0.0 {
                return EVERYTHING;
            }
            let t = |v: f64| Univariate::XLogX.f(v.max(0.0));
            let (l, h) = (t(a.0), t(a.1));
            let turn = (-1.0f64).exp();
            let low = if a.0 <= turn && turn <= a.1 {
                -turn
            } else {
                l.min(h)
            };
            (lib_down(low), lib_up(l.max(h)))
        }
    }
}

/// The values of `s^k e^(a s + b)` for `s` in `on`, with `k > 0` and `a` not 0.
///
/// It turns only at `s = 0` and `s = -k / a`, and goes to 0 where the exponent goes to `-inf`:
/// `x e^x` is at least `-1/e` for every `x`. The product of the two ranges has no lower end
/// there, and no split of `x` gives the open part one.
fn power_exp_range(on: Iv, k: i32, a: f64, b: f64) -> Iv {
    let value = |s: Iv, exponent: Iv| iv_mul(iv_pow_of(s, k, true), iv_exp(exponent));
    let at = |s: f64| match s.is_infinite() {
        true if a * s < 0.0 => (0.0, 0.0),
        true => iv_pow_of((s, s), k, true),
        false => value((s, s), iv_add(iv_mul((a, a), (s, s)), (b, b))),
    };
    let hull = |p: Iv, q: Iv| (p.0.min(q.0), p.1.max(q.1));
    let mut out = hull(at(on.0), at(on.1));
    if on.0 <= 0.0 && 0.0 <= on.1 {
        out = hull(out, (0.0, 0.0));
    }
    let k = f64::from(k);
    let turn = iv_div((-k, -k), a);
    if turn.0 <= on.1 && on.0 <= turn.1 {
        out = hull(out, value(turn, iv_add((-k, -k), (b, b))));
    }
    // An end that overflowed says no more than the largest number.
    (out.0.min(f64::MAX), out.1.max(-f64::MAX))
}

/// Enclosure of `atom` over the part of `a` in its domain. An end of `a` may be infinite.
pub(super) fn atom_range(atom: Univariate, a: Iv) -> Iv {
    let f = match atom {
        Univariate::Pow(p) => return iv_power(a, p),
        Univariate::ScaledExp(c) => return iv_mul((c, c), iv_exp(a)),
        Univariate::Sqrt => Func::Sqrt,
        Univariate::Exp => Func::Exp,
        Univariate::Expm1 => Func::Expm1,
        Univariate::Log => Func::Log,
        Univariate::Log2 => Func::Log2,
        Univariate::Log10 => Func::Log10,
        Univariate::Sin => Func::Sin,
        Univariate::Cos => Func::Cos,
        Univariate::Tanh => Func::Tanh,
        Univariate::Erf => Func::Erf,
        Univariate::Abs => Func::Abs,
        Univariate::XLogX => Func::Entropy,
        Univariate::Custom(op) => Func::Custom(op),
        Univariate::Elementary(e) => Func::Elementary(e),
        Univariate::SignedPower(f) => Func::SignedPower(f),
    };
    iv_call(f, a)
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

/// The ranges of `sum r_k x_k` that the model states, by the columns of the sum.
type FormRanges = HashMap<Vec<usize>, Vec<(Vec<f64>, Iv)>>;

/// Whether `atom` is infinite at a finite argument, 0.
fn has_pole(atom: Univariate) -> bool {
    match atom {
        Univariate::Pow(p) => p < 0.0,
        Univariate::Log | Univariate::Log2 | Univariate::Log10 => true,
        _ => false,
    }
}

struct Lift<'c, 'm> {
    canon: &'c Canon<'m>,
    /// The constraints' bodies that are affine.
    linear: &'c [Option<Linear>],
    /// Made when the first pole asks.
    ranges: Option<FormRanges>,
    /// The column of a form that [`Lift::off_the_pole`] gave one.
    ranged: HashMap<NodeId, usize>,
    /// The column of `base ^ e`, `e < 0`, by its base and the bits of `e`: every quotient
    /// over `base` and `1 / base` itself have the one ([`poles_share`]).
    reciprocals: HashMap<(NodeId, u64), usize>,
    /// The arguments of two or more different functions with a pole.
    met_twice: HashSet<NodeId>,
    n_orig: usize,
    /// 0 for a variable with two whole values, 1 for another integer, 2 for the rest.
    kind: Vec<u8>,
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
    /// `sqrt`, power and `|.|` terms over one column, each in build order.
    roots: Vec<EnvTerm>,
    factor_powers: Vec<EnvTerm>,
    real_powers: Vec<EnvTerm>,
    abs_terms: Vec<EnvTerm>,
    /// Every one-argument atom `(w, base, atom)`, in build order; those not claimed
    /// by a more specific descriptor become [`UniTerm`]s.
    atoms: Vec<(usize, Form, Univariate)>,
    norms: Vec<NormTerm>,
    rows: Vec<FixedRow>,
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
            Node::Pow(b, p) => iv_power(self.argument(*b, Univariate::Pow(*p)), *p),
            Node::Call(f, a) => iv_call(*f, self.argument(*a, f.atom())),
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
                if let Some(t) = entropy_argument(canon, factors) {
                    let out = iv_call(Func::Entropy, self.bounds(t));
                    self.bounds[node] = Some(out);
                    return out;
                }
                let parts: Vec<Iv> = factors
                    .iter()
                    .map(|&(ch, e)| iv_power(self.argument(ch, Univariate::Pow(e)), e))
                    .collect();
                let out = if parts.len() > FOLD_WIDTH {
                    balanced(parts, iv_mul)
                } else {
                    parts[1..].iter().fold(parts[0], |a, &b| iv_mul(a, b))
                };
                match self.power_exp(factors) {
                    Some((scale, own)) => {
                        let own = iv_mul(scale, own);
                        (out.0.max(own.0), out.1.min(own.1))
                    }
                    None => out,
                }
            }
        };
        self.bounds[node] = Some(out);
        out
    }

    /// `c^k` and the range of `s^k e^(a s + b)` for factors that are their product.
    fn power_exp(&mut self, factors: &[(NodeId, f64)]) -> Option<(Iv, Iv)> {
        let t = power_times_exp(self.canon, factors).filter(|_| open_side_terms())?;
        Some((t.scale, power_exp_range(self.bounds(t.s), t.k, t.a, t.b)))
    }

    /// The range of `node` as the argument of `atom`: its enclosure, or a smaller one that
    /// the model's rows prove, where the enclosure has the pole of `atom` in it and the
    /// smaller one bounds a side of `atom` that was open (#2925).
    ///
    /// `x / (y - z)` with the row `y - z >= 10` is the case: over the boxes of `y` and `z`
    /// alone the quotient has no bound, and no relaxation of it has one either.
    fn argument(&mut self, node: NodeId, atom: Univariate) -> Iv {
        let whole = self.bounds(node);
        self.narrowed(node, atom, whole).unwrap_or(whole)
    }

    fn narrowed(&mut self, node: NodeId, atom: Univariate, whole: Iv) -> Option<Iv> {
        if !has_pole(atom) || whole.0 > 0.0 || whole.1 < 0.0 {
            return None;
        }
        let canon = self.canon;
        let Node::Sum(terms, cst) = &canon.nodes[node] else {
            return None;
        };
        let mut form = (terms.iter())
            .map(|&(c, ch)| match canon.nodes[ch] {
                Node::Var(j) => Some((j, c)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .filter(|t| t.len() >= 2)?;
        form.sort_by_key(|e| e.0);
        let (cols, coeffs): (Vec<usize>, Vec<f64>) = form.into_iter().unzip();
        let ranges = (self.ranges).get_or_insert_with(|| form_ranges(canon.model, self.linear));
        let mut range = whole;
        for (own, sum) in ranges.get(&cols)? {
            // Only a multiple that is one exactly.
            let k = coeffs[0] / own[0];
            let multiple = |(&a, &r): (&f64, &f64)| exact_mul((k, k), (r, r)) == (a, a);
            if !k.is_finite() || !coeffs.iter().zip(own).all(multiple) {
                continue;
            }
            let (l, u) = exact_add((*cst, *cst), exact_mul((k, k), *sum));
            // Also leaves out a NaN.
            range = (range.0.max(l), range.1.min(u));
        }
        if range.0 > range.1 {
            return None; // no point; that is for the search to say
        }
        let open = |r: Iv| {
            let (l, u) = atom_range(atom, r);
            usize::from(l <= -LP_INF) + usize::from(u >= LP_INF)
        };
        (open(range) < open(whole)).then_some(range)
    }

    /// The argument `form` of `atom` with its range. Where only the model's rows keep it off
    /// the pole ([`Lift::argument`]) it becomes a column of its own with that range: the kernel
    /// bounds a form from the box of its columns alone.
    ///
    /// So does a sum that several functions with a pole have as argument (`x / u` with
    /// `log(u)`, or with `1 / u^2`), on every box as Python's columns must not depend on it:
    /// what one of them proves of the sign of `u` is lost to the others while no column holds
    /// it. That of one shifted variable is no exception: the pole of `3 x - 0.7` is no number, so
    /// no split of `x` has it at its end.
    fn off_the_pole(
        &mut self,
        node: NodeId,
        atom: Univariate,
        form: Rc<Form>,
    ) -> Result<(Rc<Form>, Iv), BuildRefusal> {
        let whole = self.bounds(node);
        let sum = form.terms.len() >= 2 || form.cst != 0.0;
        let own = has_pole(atom) && sum && self.met_twice.contains(&node);
        let range = match self.narrowed(node, atom, whole) {
            Some(range) => range,
            None if own => whole,
            None => return Ok((form, whole)),
        };
        let t = match self.ranged.get(&node) {
            Some(&t) => t,
            None => {
                let t = self.new_aux(range);
                let below = form.terms.iter().copied().chain([(t, -1.0)]);
                push_row(&mut self.rows, below, -form.cst)?;
                push_row(&mut self.rows, neg(&form.terms).chain([(t, 1.0)]), form.cst)?;
                self.ranged.insert(node, t);
                t
            }
        };
        Ok((Rc::new(Form::col(t)), range))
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
            Node::Pow(b, p) if self.reciprocals.contains_key(&(*b, p.to_bits())) => {
                let w = self.reciprocals[&(*b, p.to_bits())];
                self.log_space(w, node)?;
                Form::col(w)
            }
            Node::Pow(b, p) => {
                check_deadline(self.deadline)?;
                let bounds = self.bounds(node);
                let w = self.new_aux(bounds);
                let base = self.form(*b)?;
                let (base, _) = self.off_the_pole(*b, Univariate::Pow(*p), base)?;
                self.power(w, &base, *p);
                self.share(*b, *p, w);
                self.log_space(w, node)?;
                if *p == 0.5 {
                    self.norm(w, *b)?;
                }
                Form::col(w)
            }
            Node::Call(f, a) => {
                check_deadline(self.deadline)?;
                let bounds = self.bounds(node);
                let w = self.new_aux(bounds);
                let arg = self.form(*a)?;
                let (arg, _) = self.off_the_pole(*a, f.atom(), arg)?;
                self.call(w, &arg, *f)?;
                if *f == Func::Sqrt {
                    self.norm(w, *a)?;
                }
                Form::col(w)
            }
            Node::Prod(factors) => {
                check_deadline(self.deadline)?;
                let bounds = self.bounds(node);
                let w = self.new_aux(bounds);
                self.product(w, node, factors)?
            }
        };
        let out = Rc::new(out);
        self.forms[node] = Some(out.clone());
        Ok(out)
    }

    /// Record `w = f(arg)`.
    fn call(&mut self, w: usize, arg: &Form, f: Func) -> Result<(), BuildRefusal> {
        match (f, &arg.terms[..]) {
            (Func::Sqrt, &[(x, coeff)]) if x < self.n_orig => {
                let cst = arg.cst;
                self.roots.push(EnvTerm::Sqrt { x, w, coeff, cst });
            }
            (Func::Abs, terms) => {
                // `w >= t` and `w >= -t` hold on every box.
                let above = terms.iter().copied().chain([(w, -1.0)]);
                push_row(&mut self.rows, above, -arg.cst)?;
                push_row(&mut self.rows, neg(terms).chain([(w, -1.0)]), arg.cst)?;
                if let &[(x, coeff)] = terms {
                    let cst = arg.cst;
                    self.abs_terms.push(EnvTerm::AffineAbs { x, w, coeff, cst });
                }
            }
            _ => {}
        }
        self.atoms.push((w, arg.clone(), f.atom()));
        Ok(())
    }

    /// `base ^ p` over one original column.
    fn affine_power(&self, w: usize, base: &Form, p: f64) -> Option<EnvTerm> {
        match base.terms[..] {
            [(x, coeff)] if x < self.n_orig => Some(EnvTerm::AffinePow {
                x,
                w,
                coeff,
                cst: base.cst,
                p,
            }),
            _ => None,
        }
    }

    /// Record `w = base ^ p`.
    fn power(&mut self, w: usize, base: &Form, p: f64) {
        self.atoms.push((w, base.clone(), Univariate::Pow(p)));
        let Some(n) = int_exp(p).filter(|&n| n > 0) else {
            let term = self.affine_power(w, base, p);
            self.real_powers.extend(term);
            return;
        };
        match base.bare() {
            Some(i) if i < self.n_orig => self.register_power(i, n, w),
            _ if n == 2 => match base.terms[..] {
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

    /// `w = base ^ e` is there for whatever else has it.
    fn share(&mut self, base: NodeId, e: f64, w: usize) {
        if e < 0.0 && poles_share() {
            self.reciprocals.insert((base, e.to_bits()), w);
        }
    }

    /// `base ^ e` as a factor of a product, in a column of its own, with its range.
    fn factor(&mut self, base: &Form, b: Iv, e: f64) -> (usize, Iv) {
        let b = iv_power(b, e);
        let w = self.new_aux(b);
        self.atoms.push((w, base.clone(), Univariate::Pow(e)));
        match int_exp(e) {
            Some(n) if n < 0 => {
                let term = self.affine_power(w, base, e);
                self.factor_powers.extend(term);
            }
            Some(n) => {
                if let Some(i) = base.bare().filter(|&i| i < self.n_orig) {
                    self.register_power(i, n, w);
                }
            }
            None => {}
        }
        (w, b)
    }

    /// `w = sqrt(arg)` with `arg = sum c_i L_i^2 + c0`, no `c` negative, is a
    /// Euclidean norm.
    fn norm(&mut self, w: usize, arg: NodeId) -> Result<(), BuildRefusal> {
        let canon = self.canon;
        let Node::Sum(terms, c0) = &canon.nodes[arg] else {
            return Ok(());
        };
        let squared = |ch: NodeId| match canon.nodes[ch] {
            Node::Pow(l, 2.0) => Some(l),
            _ => None,
        };
        if *c0 < 0.0
            || !terms
                .iter()
                .all(|&(c, ch)| c > 0.0 && squared(ch).is_some())
        {
            return Ok(());
        }
        let mut forms = Vec::with_capacity(terms.len() + 1);
        for &(c, ch) in terms {
            let l = self.form(squared(ch).expect("just checked"))?;
            let (cols, mut coeffs) = l.sorted();
            coeffs.iter_mut().for_each(|v| *v *= c.sqrt());
            forms.push((cols, coeffs, l.cst * c.sqrt()));
        }
        if *c0 > 0.0 {
            forms.push((vec![], vec![], c0.sqrt()));
        }
        self.norms.push(NormTerm { w, forms });
        Ok(())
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

    /// `node = prod factors` as a left fold of bilinear terms ending in column `w`.
    /// Returns the node's form: `w`, or a multiple of it.
    fn product(
        &mut self,
        w: usize,
        node: NodeId,
        factors: &[(NodeId, f64)],
    ) -> Result<Form, BuildRefusal> {
        if let Some(t) = entropy_argument(self.canon, factors) {
            let arg = self.form(t)?;
            self.atoms.push((w, (*arg).clone(), Univariate::XLogX));
            return Ok(Form::col(w));
        }
        let quotient = factors.iter().any(|f| f.1 < 0.0);
        if let [(a, 1.0), (b, 1.0)] = *factors {
            // Python looks for `t ln t` by lifting both arguments, which settles
            // their column numbers.
            for (log, other) in [(a, b), (b, a)] {
                if let Node::Call(Func::Log, t) = self.canon.nodes[log] {
                    self.form(other)?;
                    self.form(t)?;
                }
            }
        }
        if quotient {
            self.log_space(w, node)?;
        }
        // Positive integer powers of one variable collect in `vars`, their scales in
        // `scale`; the rest stay factors. A quotient keeps every factor.
        let mut scale = 1.0;
        // What `scale` stands for, which it is rounded from.
        let mut taken: Iv = (1.0, 1.0);
        let mut vars: Vec<(usize, i32)> = Vec::new();
        let mut parts: Vec<(Form, Iv)> = Vec::with_capacity(factors.len());
        let mut general = Vec::new();
        for &(ch, e) in factors {
            // Every factor is lifted first: the column numbers depend on the order.
            let f = self.form(ch)?;
            if quotient {
                let (f, b) = self.off_the_pole(ch, Univariate::Pow(e), f)?;
                let made = self.reciprocals.get(&(ch, e.to_bits()));
                parts.push(if e == 1.0 {
                    ((*f).clone(), b)
                } else if let Some(&t) = made {
                    (Form::col(t), (self.lo[t], self.hi[t]))
                } else {
                    let (t, b) = self.factor(&f, b, e);
                    self.share(ch, e, t);
                    (Form::col(t), b)
                });
                continue;
            }
            match (f.terms[..].as_ref(), int_exp(e)) {
                (&[(j, c)], Some(n)) if f.cst == 0.0 && j < self.n_orig => {
                    scale *= c.powi(n);
                    taken = iv_mul(taken, iv_power((c, c), f64::from(n)));
                    match vars.iter_mut().find(|v| v.0 == j) {
                        Some(v) => v.1 += n,
                        None => vars.push((j, n)),
                    }
                }
                _ => general.push((ch, f, e)),
            }
        }
        if !quotient {
            if scale == 1.0 {
                // It writes the whole of `node`, and `w` would be less by the scale.
                self.log_space(w, node)?;
            }
            if vars.len() + general.len() > 2 && long_products_share() {
                vars.sort_by_key(|&(j, _)| (self.kind[j], j));
            }
            for (j, n) in vars {
                let b = (self.lo[j], self.hi[j]);
                parts.push(if n == 1 {
                    (Form::col(j), b)
                } else {
                    let (t, b) = self.factor(&Form::col(j), b, f64::from(n));
                    (Form::col(t), b)
                });
            }
            for (ch, f, e) in general {
                let b = self.bounds(ch);
                parts.push(if e == 1.0 {
                    ((*f).clone(), b)
                } else {
                    let (t, b) = self.factor(&f, b, e);
                    (Form::col(t), b)
                });
            }
        }
        if scale != 1.0 {
            // `w` is the product without its scale, which the form carries.
            let whole = parts.iter().map(|p| p.1).reduce(iv_mul);
            let (lo, hi) = whole.expect("a product has factors");
            // The range of the whole product, over what was taken out of `w`. How the product
            // is read (`power_times_exp`) says nothing on where its scale went: the range of
            // `(c x)^4 e^(-(c x)^2)` was once the box of `x^4 e^(-(c x)^2)`, and cut the
            // optimum off for `c < 1`.
            let own = match self.power_exp(factors) {
                Some((c, own)) => iv_mul(iv_mul(c, own), iv_power(taken, -1.0)),
                None => EVERYTHING,
            };
            (self.lo[w], self.hi[w]) = (lo.max(own.0), hi.min(own.1));
        }
        self.fold(w, parts)?;
        Ok(Form {
            terms: vec![(w, scale)],
            cst: 0.0,
        })
    }

    /// `w = prod parts`, one factor after the other. The caller has the integers first: a
    /// product of them is exact once they are fixed, and the next factor meets a column that
    /// branching pins instead of a relaxed product (`_relax/multilinear_split.py`, #1990). On
    /// `sfacloc2_3_95`, from its optimum, 5,000 nodes instead of 16,000 to 19,000 (#2925).
    fn fold(&mut self, w: usize, parts: Vec<(Form, Iv)>) -> Result<(), BuildRefusal> {
        let n = parts.len();
        let mut it = parts.into_iter();
        let (mut acc, mut acc_b) = it.next().expect("a product has factors");
        if n == 1 {
            // Repeated multiples of one variable: `w` is that power.
            let above = acc.terms.iter().copied().chain([(w, -1.0)]);
            push_row(&mut self.rows, above, -acc.cst)?;
            return push_row(&mut self.rows, neg(&acc.terms).chain([(w, 1.0)]), acc.cst);
        }
        let mut cols: Option<Vec<usize>> = acc.bare().filter(|&j| j < self.n_orig).map(|j| vec![j]);
        for (k, (f, fb)) in it.enumerate() {
            let last = k + 2 == n;
            let pair = if last { None } else { acc.bare().zip(f.bare()) };
            if let Some((i, j)) = pair.filter(|_| long_products_share()) {
                // A pair that begins several products has one column.
                if let Some(&out) = self.pairs.get(&(i.min(j), i.max(j))) {
                    (acc, acc_b) = (Form::col(out), (self.lo[out], self.hi[out]));
                    cols = Some(vec![i, j]);
                    continue;
                }
            }
            let b = iv_mul(acc_b, fb);
            let out = if last { w } else { self.new_aux(b) };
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
                (Some(mut c), Some(j)) if j < self.n_orig && !c.contains(&j) => {
                    c.push(j);
                    Some(c)
                }
                _ => None,
            };
            if let Some(c) = &cols {
                self.multipliers.extend(c);
                if let [i, j] = c[..] {
                    self.pairs.insert((i.min(j), i.max(j)), out);
                }
            }
            (acc, acc_b) = (Form::col(out), b);
        }
        Ok(())
    }

    /// `node = coef * prod x_j ^ a_j` with every `x_j` positive: the range of `coef`
    /// (one value where it is exact) and the exponents by column.
    fn positive_product(&self, node: NodeId) -> Option<(Iv, BTreeMap<usize, f64>)> {
        let times = |a: Iv, c: f64, p: f64| {
            let c = iv_power((c, c), p);
            if a == (1.0, 1.0) {
                c
            } else {
                exact_mul(a, c)
            }
        };
        let (mut coef, mut powers) = ((1.0, 1.0), BTreeMap::new());
        let mut stack = vec![(node, 1.0)];
        while let Some((id, p)) = stack.pop() {
            match &self.canon.nodes[id] {
                Node::Var(j) if self.lo[*j] > POSITIVE_MIN => *powers.entry(*j).or_insert(0.0) += p,
                Node::Const(v) if *v > 0.0 => coef = times(coef, *v, p),
                Node::Pow(b, q) => stack.push((*b, p * q)),
                Node::Prod(factors) => {
                    stack.extend(factors.iter().rev().map(|&(ch, e)| (ch, p * e)))
                }
                Node::Sum(terms, 0.0) => match terms[..] {
                    [(c, ch)] if c > 0.0 => {
                        coef = times(coef, c, p);
                        stack.push((ch, p));
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
        Some((coef, powers))
    }

    /// Second description of a product of positive variables, tighter than the
    /// bilinear fold on a wide box: `z_j = ln x_j`, `s = sum a_j z_j`,
    /// `w = coef e^s`. Two or fewer plain factors gain nothing from it.
    fn log_space(&mut self, w: usize, node: NodeId) -> Result<(), BuildRefusal> {
        let Some((coef, powers)) = self.positive_product(node) else {
            return Ok(());
        };
        let wide =
            |lo: f64, hi: f64| lo > POSITIVE_MIN && hi.is_finite() && hi > lo * (1.0 + 1e-15);
        let useful = powers.len() >= 3
            || powers.len() == 2 && powers.values().any(|&a| a < 0.0 || a.fract() != 0.0);
        let usable = powers
            .keys()
            .all(|&j| wide(self.lo[j], self.hi[j]) && wide(self.root.0[j], self.root.1[j]));
        if !(useful && usable && coef.1.is_finite() && coef.0 > 0.0) {
            return Ok(());
        }
        // One coefficient goes on: `s` takes up what the others would have added.
        let slack = if coef.0 == coef.1 {
            (0.0, 0.0)
        } else {
            let ratio = |c: f64| (div_down(c, coef.0), div_up(c, coef.0));
            (0.0, iv_log(ratio(coef.1)).1)
        };
        let coef = coef.0;
        let mut range = slack;
        let mut row = Vec::with_capacity(powers.len() + 1);
        for (j, a) in powers {
            let b = iv_log((self.lo[j], self.hi[j]));
            let z = self.new_aux(b);
            self.atoms.push((z, Form::col(j), Univariate::Log));
            range = iv_add(range, iv_mul((a, a), b));
            row.push((z, -a));
        }
        let s = self.new_aux(range);
        row.push((s, 1.0));
        push_row(&mut self.rows, row.iter().copied(), slack.1)?;
        push_row(&mut self.rows, neg(&row), 0.0)?;
        self.atoms
            .push((w, Form::col(s), Univariate::ScaledExp(coef)));
        Ok(())
    }
}

/// The nodes under `roots` that two or more different functions with a pole have as their
/// argument: `u` of `x / u` and `log(u)`, not of `x / u` and `y / u`, which have the one
/// reciprocal.
fn met_twice(canon: &Canon<'_>, roots: Vec<NodeId>) -> HashSet<NodeId> {
    let (mut first, mut out) = (HashMap::new(), HashSet::new());
    let mut meet = |node: NodeId, atom: Univariate| {
        if has_pole(atom) && *first.entry(node).or_insert(atom) != atom {
            out.insert(node);
        }
    };
    let (mut seen, mut stack) = (vec![false; canon.nodes.len()], roots);
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut seen[id], true) {
            continue;
        }
        match &canon.nodes[id] {
            Node::Var(_) | Node::Const(_) => {}
            Node::Sum(terms, _) => stack.extend(terms.iter().map(|t| t.1)),
            Node::Pow(b, p) => {
                meet(*b, Univariate::Pow(*p));
                stack.push(*b);
            }
            Node::Prod(factors) => {
                (factors.iter()).for_each(|&(b, e)| meet(b, Univariate::Pow(e)));
                stack.extend(factors.iter().map(|f| f.0));
            }
            Node::Call(f, a) => {
                meet(*a, f.atom());
                stack.push(*a);
            }
        }
    }
    out
}

/// `t` when the factors are `t ln t`.
fn entropy_argument(canon: &Canon<'_>, factors: &[(NodeId, f64)]) -> Option<NodeId> {
    let &[(a, 1.0), (b, 1.0)] = factors else {
        return None;
    };
    let log_of =
        |f: NodeId, t: NodeId| matches!(canon.nodes[f], Node::Call(Func::Log, u) if u == t);
    if log_of(a, b) {
        Some(b)
    } else {
        log_of(b, a).then_some(a)
    }
}

/// `c` and `t` of a node `c t + b`, with its `b`; `t` is the node itself where it is no such.
fn one_term(canon: &Canon<'_>, node: NodeId) -> (f64, NodeId, f64) {
    match &canon.nodes[node] {
        Node::Sum(terms, b) if terms.len() == 1 => (terms[0].0, terms[0].1, *b),
        _ => (1.0, node, 0.0),
    }
}

/// `c^k s^k e^(a s + b)` with a whole `k > 0`.
struct PowerExp {
    /// `c^k`, one value where it is exact.
    scale: Iv,
    s: NodeId,
    k: i32,
    a: f64,
    b: f64,
}

/// The factors as a [`PowerExp`]. `s` may be a power itself, as in `x^2 e^(-x^2)`.
fn power_times_exp(canon: &Canon<'_>, factors: &[(NodeId, f64)]) -> Option<PowerExp> {
    let &[first, second] = factors else {
        return None;
    };
    let read = |(base, p): (NodeId, f64), (f, e): (NodeId, f64)| {
        let Node::Call(Func::Exp, u) = canon.nodes[f] else {
            return None;
        };
        let (a, t, b) = one_term(canon, u);
        let (c, own, shift) = one_term(canon, base);
        let whole = |k: f64| int_exp(k).filter(|&k| k > 0);
        let found = |c: f64, s, k: i32, a, b| PowerExp {
            scale: iv_power((c, c), f64::from(k)),
            s,
            k,
            a,
            b,
        };
        let out = match canon.nodes[t] {
            _ if own == t && shift == 0.0 => found(c, t, whole(p)?, a, b),
            _ if base == u => found(1.0, base, whole(p)?, 1.0, 0.0),
            Node::Pow(under, m) if under == base && (p / m) * m == p => {
                found(1.0, t, whole(p / m)?, a, b)
            }
            _ => return None,
        };
        (e == 1.0 && out.a != 0.0 && out.a.is_finite() && out.b.is_finite()).then_some(out)
    };
    read(first, second).or_else(|| read(second, first))
}

// ---------------------------------------------------------------------------
// Linear forms of the declared constraints
// ---------------------------------------------------------------------------

/// Nonzero terms and constant of an affine body.
pub(super) type Linear = (Vec<(usize, f64)>, f64);

/// `(terms, constant)` of `id` when it is affine as written, in reading order.
pub(super) fn linear_form(model: &ModelRepr, id: ExprId) -> Option<Linear> {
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

/// Polynomial as `sorted variable list -> range of the coefficient`; the constant is
/// the empty list. A range is one value where the expansion was exact.
pub(super) type Poly = BTreeMap<Vec<usize>, Iv>;

/// `a + b`, one value where that is exact.
pub(super) fn exact_add(a: Iv, b: Iv) -> Iv {
    (add_down(a.0, b.0), add_up(a.1, b.1))
}

/// `a * b`, one value where that is exact; a NaN is kept.
pub(super) fn exact_mul(a: Iv, b: Iv) -> Iv {
    let pairs = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)];
    if pairs.iter().any(|&(x, y)| (x * y).is_nan()) {
        return (f64::NAN, f64::NAN);
    }
    let lo = pairs.iter().map(|&(x, y)| mul_down(x, y));
    let hi = pairs.iter().map(|&(x, y)| mul_up(x, y));
    (
        lo.fold(f64::INFINITY, f64::min),
        hi.fold(f64::NEG_INFINITY, f64::max),
    )
}

fn poly_add(out: &mut Poly, m: Vec<usize>, c: Iv) {
    let at = out.entry(m).or_insert((0.0, 0.0));
    *at = exact_add(*at, c);
}

fn poly_mul(a: &Poly, b: &Poly) -> Option<Poly> {
    if a.len().saturating_mul(b.len()) > MAX_FLOOR_TERMS {
        return None;
    }
    let mut out = Poly::new();
    for (ma, ca) in a {
        for (mb, cb) in b {
            let mut m = [ma.as_slice(), mb.as_slice()].concat();
            m.sort_unstable();
            poly_add(&mut out, m, exact_mul(*ca, *cb));
        }
    }
    Some(out)
}

/// The expansion of `node`. A power above 2 is expanded only over a single
/// monomial, as the Python floor does.
pub(super) fn poly(canon: &Canon<'_>, node: NodeId) -> Option<Poly> {
    let pow = |b: Poly, p: f64| {
        let p = int_exp(p).filter(|&p| p > 0)?;
        if p > 2 && b.len() != 1 {
            return None;
        }
        (1..p).try_fold(b.clone(), |acc, _| poly_mul(&acc, &b))
    };
    match &canon.nodes[node] {
        Node::Var(j) => Some(Poly::from([(vec![*j], (1.0, 1.0))])),
        Node::Const(v) => Some(Poly::from([(vec![], (*v, *v))])),
        Node::Pow(b, p) => pow(poly(canon, *b)?, *p),
        Node::Call(..) => None,
        Node::Prod(factors) => {
            let mut acc = Poly::from([(vec![], (1.0, 1.0))]);
            for &(ch, e) in factors {
                acc = poly_mul(&acc, &pow(poly(canon, ch)?, e)?)?;
            }
            Some(acc)
        }
        Node::Sum(terms, c) => {
            let mut acc = Poly::new();
            if *c != 0.0 {
                acc.insert(vec![], (*c, *c));
            }
            for &(k, ch) in terms {
                for (m, v) in poly(canon, ch)? {
                    poly_add(&mut acc, m, exact_mul((k, k), v));
                }
                if acc.len() > MAX_FLOOR_TERMS {
                    return None;
                }
            }
            Some(acc)
        }
    }
}

/// The polynomial part of `obj`, and its other terms with their factors.
fn goal_parts(canon: &Canon<'_>, obj: NodeId) -> Option<(Poly, Vec<(f64, NodeId)>)> {
    if let Some(all) = poly(canon, obj) {
        return Some((all, Vec::new()));
    }
    if !open_side_terms() {
        return None;
    }
    let Node::Sum(terms, c) = &canon.nodes[obj] else {
        return Some((Poly::new(), vec![(1.0, obj)]));
    };
    let mut acc = Poly::from([(vec![], (*c, *c))]);
    let mut others = Vec::new();
    for &(k, ch) in terms {
        let Some(own) = poly(canon, ch) else {
            others.push((k, ch));
            continue;
        };
        for (m, v) in own {
            poly_add(&mut acc, m, exact_mul((k, k), v));
        }
        if acc.len() > MAX_FLOOR_TERMS {
            return None;
        }
    }
    Some((acc, others))
}

/// The separable minorant of `sign * objective` over the box (see
/// [`crate::bnb::obj_floor`]), or `None` when the polynomial part of the objective is not a
/// sum of one-variable monomials and bilinears. `forms` has the columns of its other terms.
fn objective_floor(
    canon: &Canon<'_>,
    obj: NodeId,
    forms: &[Option<Rc<Form>>],
    (sign, offset): (f64, f64),
    (lo, hi): (&[f64], &[f64]),
) -> Option<ObjFloor> {
    let (polynomial, others) = goal_parts(canon, obj)?;
    let mut constant = 0.0;
    let mut columns = Vec::new();
    for (k, node) in others {
        let form = forms[node].as_ref()?;
        let k = (sign * k, sign * k);
        constant = add_down(constant, exact_mul(k, (form.cst, form.cst)).0);
        columns.extend((form.terms.iter()).map(|&(j, c)| (j, exact_mul(k, (c, c)))));
    }
    let mut uni: BTreeMap<usize, Vec<Iv>> = BTreeMap::new();
    let mut add = |v: usize, p: usize, c: Iv| {
        let row = uni.entry(v).or_default();
        if row.len() <= p {
            row.resize(p + 1, (0.0, 0.0));
        }
        row[p] = exact_add(row[p], c);
    };
    for (m, c) in polynomial {
        let c = if sign < 0.0 { (-c.1, -c.0) } else { c };
        if !(c.0.is_finite() && c.1.is_finite()) {
            return None;
        }
        match m[..] {
            [] => constant = add_down(constant, c.0),
            [i, .., j] if i != j => {
                if m.len() > 2 {
                    return None;
                }
                // c x y >= -(|c|/2)(x^2 + y^2)
                let half = -0.5 * c.0.abs().max(c.1.abs());
                add(i, 2, (half, half));
                add(j, 2, (half, half));
            }
            [i, ..] => add(i, m.len(), c),
        }
    }
    let mut terms = Vec::with_capacity(uni.len());
    for (v, row) in uni {
        let mut out = vec![0.0; row.len()];
        for (p, &(a, b)) in row.iter().enumerate() {
            if p % 2 == 0 || lo[v] >= 0.0 || a == b {
                out[p] = add_down(out[p], a);
            } else if hi[v] <= 0.0 {
                out[p] = b;
            } else {
                // c x^p >= a x^p - (b - a) |x|^p, and |x|^p <= (x^(p-1) + x^(p+1)) / 2
                out[p] = a;
                let half = -0.5 * sub_up(b, a);
                if p == 1 {
                    constant = add_down(constant, half);
                } else {
                    out[p - 1] = add_down(out[p - 1], half);
                }
                if out.len() == p + 1 {
                    out.push(0.0);
                }
                out[p + 1] = add_down(out[p + 1], half);
            }
        }
        terms.push((v, out));
    }
    let finite = constant.is_finite()
        && terms.iter().flat_map(|t| &t.1).all(|c| c.is_finite())
        && (columns.iter()).all(|(_, c): &(usize, Iv)| c.0.is_finite() && c.1.is_finite());
    (finite && !(terms.is_empty() && columns.is_empty())).then_some(ObjFloor {
        constant,
        offset,
        terms,
        columns,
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
            // One value where the division is exact, else the floats around it.
            let rhs = (sub_down(con.rhs, *cst), sub_up(con.rhs, *cst));
            let ends = [rhs.0, rhs.1].map(|r| (div_down(r, c), div_up(r, c)));
            let low = ends[0].0.min(ends[1].0);
            let high = ends[0].1.max(ends[1].1);
            let (a, b) = (lo[j].max(low), hi[j].min(high));
            (lo[j], hi[j]) = (a.min(b), a.max(b));
        }
    }
}

/// What the model's rows and the domains of its functions say about affine forms of several
/// variables. A point may miss a row by the tolerance the kernel propagates it with; a
/// domain it cannot leave.
fn form_ranges(model: &ModelRepr, linear: &[Option<Linear>]) -> FormRanges {
    let mut out = FormRanges::new();
    let mut add = |terms: &[(usize, f64)], range: Iv| {
        if terms.len() >= 2 && (range.0.is_finite() || range.1.is_finite()) {
            let mut terms = terms.to_vec();
            terms.sort_by_key(|e| e.0);
            let (cols, coeffs) = terms.into_iter().unzip();
            out.entry(cols).or_default().push((coeffs, range));
        }
    };
    let tol = crate::bnb::spatial_propagate::propagation_tol();
    for (con, form) in model.constraints.iter().zip(linear) {
        let Some((terms, cst)) = form else { continue };
        let slack = tol * con.rhs.abs().max(1.0);
        let side = exact_add((con.rhs, con.rhs), (-cst, -cst));
        let (least, most) = (sub_down(side.0, slack), add_up(side.1, slack));
        add(
            terms,
            match con.sense {
                ConstraintSense::Le => (f64::NEG_INFINITY, most),
                ConstraintSense::Ge => (least, f64::INFINITY),
                ConstraintSense::Eq => (least, most),
            },
        );
    }
    for (terms, cst) in domain_arguments(model) {
        add(&terms, (-cst, f64::INFINITY));
    }
    out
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
    // The next one is that of the next row that has one.
    let pairs = complement::pairs(model);
    let mut next = pairs.iter().peekable();
    for (k, con) in model.constraints.iter().enumerate() {
        if !con.rhs.is_finite() {
            return refuse(RefusalKind::NonFinite, "a constraint has no finite rhs");
        }
        bodies.push(match next.next_if(|p| p.row == k) {
            Some(p) => canon.product_of(p.i, p.j)?,
            None => canon.canon(con.body, 0)?,
        });
    }

    let linear: Vec<_> = model
        .constraints
        .iter()
        .map(|c| linear_form(model, c.body))
        .collect();
    let (mut flo, mut fhi) = (lo.to_vec(), hi.to_vec());
    fix_single_var_equalities(model, &linear, &mut flo, &mut fhi);

    let mut kind = vec![2; n];
    for v in &model.variables {
        for j in v.offset..v.offset + v.size {
            if v.var_type != VarType::Continuous {
                kind[j] = u8::from(fhi[j] - flo[j] > 1.0);
            }
        }
    }
    let mut lift = Lift {
        canon: &canon,
        linear: &linear,
        ranges: None,
        ranged: HashMap::new(),
        reciprocals: HashMap::new(),
        met_twice: if poles_share() {
            met_twice(&canon, bodies.iter().copied().chain([obj]).collect())
        } else {
            HashSet::new()
        },
        n_orig: n,
        kind,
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
        roots: Vec::new(),
        factor_powers: Vec::new(),
        real_powers: Vec::new(),
        abs_terms: Vec::new(),
        atoms: Vec::new(),
        norms: Vec::new(),
        rows: Vec::new(),
        pairs: HashMap::new(),
        multipliers: BTreeSet::new(),
        deadline,
    };

    if canon.power_bases.iter().any(|&b| lift.bounds(b).0 < 0.0) {
        return refuse(
            RefusalKind::Exponent,
            "a variable exponent of a base that can be negative",
        );
    }

    let sense_sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let cost = lift.form(obj)?;
    let offset = sense_sign * cost.cst;
    if !offset.is_finite() || cost.terms.iter().any(|e| !e.1.is_finite()) {
        return refuse(RefusalKind::NonFinite, "the objective is not finite");
    }

    let mut complements = Vec::with_capacity(pairs.len());
    let mut next = pairs.iter().peekable();
    for (k, (con, &body)) in model.constraints.iter().zip(&bodies).enumerate() {
        let f = lift.form(body)?;
        if let Some(p) = next.next_if(|p| p.row == k) {
            // It is not negative as it is.
            push_row(&mut lift.rows, f.terms.iter().copied(), -f.cst)?;
            complements.push(Complement {
                i: p.i,
                j: p.j,
                w: f.bare(),
            });
            continue;
        }
        if con.sense != ConstraintSense::Ge {
            push_row(&mut lift.rows, f.terms.iter().copied(), con.rhs - f.cst)?;
        }
        if con.sense != ConstraintSense::Le {
            push_row(&mut lift.rows, neg(&f.terms), -con.rhs + f.cst)?;
        }
    }
    let mut rows = std::mem::take(&mut lift.rows);
    domain_rows(model, &mut rows)?;
    equality_rlt(model, &linear, &lift, &mut rows)?;
    if rlt_lineq_forms_enabled() {
        equality_form_rlt(model, &linear, &lift, &mut rows)?;
    }
    inequality_rlt(model, &linear, &lift, &mut rows)?;

    let goal = (obj, &*cost, sense_sign, offset);
    finish(model, &canon, lift, rows, goal, complements)
}

/// `t >= 0` for each affine `t` over two or more variables whose logarithm, root or
/// fractional power the model takes: it is defined nowhere else. One variable's is in
/// its bounds, by [`domain_box`].
fn domain_rows(model: &ModelRepr, rows: &mut Vec<FixedRow>) -> Result<(), BuildRefusal> {
    let mut done: HashSet<(Vec<(usize, u64)>, u64)> = HashSet::new();
    for (mut terms, cst) in domain_arguments(model) {
        terms.sort_by_key(|e| e.0);
        let key = terms.iter().map(|&(j, a)| (j, bits(a))).collect();
        if terms.len() >= 2 && done.insert((key, bits(cst))) {
            push_row(rows, neg(&terms), cst)?;
        }
    }
    Ok(())
}

/// `model` with a row `t >= 0` for each affine `t` over two or more variables whose logarithm,
/// root or fractional power it takes and that its box lets fall below 0, and a column of each
/// of those rows, which are the last. The feasible points are the same: the rows say to a
/// local solve and to a proof where the model is defined. One variable's domain is in its
/// bounds, by [`domain_box`]. `None` without such a `t`, or with a variable that is an array.
pub fn with_domain_rows(model: &ModelRepr) -> Option<(ModelRepr, Vec<usize>)> {
    if model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let mut done: HashSet<(Vec<(usize, u64)>, u64)> = HashSet::new();
    let mut rows = Vec::new();
    for (mut terms, cst) in domain_arguments(model) {
        terms.sort_by_key(|e| e.0);
        let end = |&(j, a): &(usize, f64)| match (a > 0.0, &model.variables[j]) {
            (true, v) => a * v.lb[0],
            (false, v) => a * v.ub[0],
        };
        let below = terms.iter().map(end).sum::<f64>() + cst < 0.0;
        let key = terms.iter().map(|&(j, a)| (j, bits(a))).collect();
        if terms.len() >= 2 && below && done.insert((key, bits(cst))) {
            rows.push((terms, cst));
        }
    }
    let mut own = (!rows.is_empty()).then(|| model.clone())?;
    let mut columns = Vec::with_capacity(rows.len());
    for (terms, cst) in rows {
        columns.push(terms[0].0);
        let mut products = Vec::with_capacity(terms.len());
        for (index, a) in terms {
            let right = own.arena.add(ExprNode::Variable {
                name: own.variables[index].name.clone(),
                index,
                size: 1,
                shape: own.variables[index].shape.clone(),
            });
            let left = own.arena.add(ExprNode::Constant(a));
            let op = BinOp::Mul;
            products.push(own.arena.add(ExprNode::BinaryOp { op, left, right }));
        }
        own.constraints.push(ConstraintRepr {
            body: own.arena.add(ExprNode::SumOver { terms: products }),
            sense: ConstraintSense::Ge,
            rhs: -cst,
            name: None,
        });
    }
    Some((own, columns))
}

/// Tighten the box to where each one-variable affine argument is defined.
pub fn domain_box(model: &ModelRepr, lo: &mut [f64], hi: &mut [f64]) {
    for (terms, cst) in domain_arguments(model) {
        let [(j, a)] = terms[..] else { continue };
        // a x + c >= 0, rounded away from the side that is left
        if a > 0.0 {
            lo[j] = lo[j].max(div_down(-cst, a));
        } else if a < 0.0 {
            hi[j] = hi[j].min(div_up(-cst, a));
        }
    }
}

/// The affine forms that must not be negative where the model is defined: `t` where it
/// takes the logarithm, root or fractional power of `t` or of an odd power of it, which
/// has its sign; `t + 1` and `1 - t` for `asin t`, and so on.
fn domain_arguments(model: &ModelRepr) -> Vec<Linear> {
    let arena = &model.arena;
    let mut out = Vec::new();
    let mut seen = vec![false; arena.len()];
    let mut stack: Vec<ExprId> = model.constraints.iter().map(|c| c.body).collect();
    stack.push(model.objective);
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut seen[id.0], true) {
            continue;
        }
        let arg = match arena.get(id) {
            ExprNode::FunctionCall { func, args } => {
                stack.extend(args);
                if let (Some(e), [t]) = (Elementary::of(*func), &args[..]) {
                    let (least, most) = e.domain();
                    let form = linear_form(model, *t).filter(|_| least.is_finite());
                    if let Some((terms, cst)) = form {
                        // The constants are rounded up, away from the domain.
                        if most.is_finite() {
                            let less = terms.iter().map(|&(j, a)| (j, -a)).collect();
                            out.push((less, add_up(most, -cst)));
                        }
                        out.push((terms, add_up(cst, -least)));
                    }
                }
                match func {
                    MathFunc::Sqrt
                    | MathFunc::Log
                    | MathFunc::Log2
                    | MathFunc::Log10
                    | MathFunc::Entropy => args.first().copied(),
                    _ => None,
                }
            }
            ExprNode::BinaryOp { op, left, right } => {
                stack.extend([*left, *right]);
                let p = const_leaf(arena.get(*right)).filter(|_| *op == BinOp::Pow);
                p.filter(|p| (p - p.round()).abs() >= 1e-12).map(|_| *left)
            }
            ExprNode::UnaryOp { operand, .. } => {
                stack.push(*operand);
                None
            }
            ExprNode::SumOver { terms } => {
                stack.extend(terms);
                None
            }
            _ => None,
        };
        let Some(mut arg) = arg else { continue };
        while let ExprNode::BinaryOp {
            op: BinOp::Pow,
            left,
            right,
        } = arena.get(arg)
        {
            match const_leaf(arena.get(*right)) {
                Some(p) if (p % 2.0).abs() == 1.0 => arg = *left,
                _ => break,
            }
        }
        out.extend(linear_form(model, arg));
    }
    out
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

/// `DISCOPT_RLT_LINEQ_FORMS`: the rows of [`equality_form_rlt`]. Default ON, `0` opts out;
/// the same switch as in Python, where performance-plan section 231 (W9) has the measurement.
fn rlt_lineq_forms_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_RLT_LINEQ_FORMS") {
        Err(_) => true,
        Ok(v) => not_zero("DISCOPT_RLT_LINEQ_FORMS", &v),
    })
}

/// `DISCOPT_KERNEL_MULTILINEAR_SPLIT`: a product of three or more factors begins with its
/// integers ([`Lift::kind`]), and two that begin with the same pair have one column for it.
/// Default ON, `0` leaves the factors as they are written, each product with its own
/// columns. The same switch as in Python, whose pass has the same order (#1990);
/// performance-plan section 274 has the measurement of this one.
fn long_products_share() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_KERNEL_MULTILINEAR_SPLIT") {
        Err(_) => true,
        Ok(v) => not_zero("DISCOPT_KERNEL_MULTILINEAR_SPLIT", &v),
    })
}

/// `DISCOPT_SHARED_POLES`: `x / u`, `y / u` and `1 / u` have one column for `1 / u`,
/// and a sum `u` that several functions with a pole take has one for itself. Default ON, `0`
/// gives each quotient a reciprocal of its own. With their own columns a relaxation satisfies
/// `x / u <= 0.7` with `u > 0` and `y / u >= 0.1` with `u < 0` in one point, and no split of
/// `x`, `y` or either reciprocal ends that. The same switch as in Python (without the prefix
/// `DISCOPT_KERNEL_`, which keeps a solve from the crate); performance-plan section 281 has
/// the measurement.
fn poles_share() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_SHARED_POLES") {
        Err(_) => true,
        Ok(v) => not_zero("DISCOPT_SHARED_POLES", &v),
    })
}

/// `DISCOPT_OPEN_SIDE_TERMS`: what a term over a variable without a bound is worth.
/// `s^k e^(a s + b)` has its own range ([`power_exp_range`]), and an objective with other terms
/// beside a polynomial has the floor of the polynomial plus the ranges of their columns
/// ([`objective_floor`]). Default ON, `0` gives the product of the ranges and no floor:
/// `min x e^x` and `min e^x + x^4 - x^2 / 2` over all `x` then have no bound at any node.
/// Performance-plan section 298 has the measurement.
fn open_side_terms() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_OPEN_SIDE_TERMS") {
        Err(_) => true,
        Ok(v) => not_zero("DISCOPT_OPEN_SIDE_TERMS", &v),
    })
}

/// Whether `value`, that of the switch `name`, is empty or `1`, and not `0`.
pub(super) fn not_zero(name: &str, value: &str) -> bool {
    match value.trim() {
        "" | "1" => true,
        "0" => false,
        other => panic!("{name}={other:?} is not recognized (0|1)"),
    }
}

/// `w = scale * x_j * (form)` for a product column `w`.
struct FormProduct<'a> {
    cols: &'a [usize],
    coeffs: &'a [f64],
    cst: f64,
    w: usize,
    scale: f64,
}

/// The products of `x_j` for each variable `x_j`, with the longest forms first, less those
/// that [`Lift::pairs`] has.
fn form_products<'a>(lift: &'a Lift<'_, '_>) -> BTreeMap<usize, Vec<FormProduct<'a>>> {
    let mut out: BTreeMap<usize, Vec<FormProduct>> = BTreeMap::new();
    for t in lift.blf.iter().filter(|t| !t.square) {
        let a = (&t.a_cols[..], &t.a_coeffs[..], t.a_const);
        let b = (&t.b_cols[..], &t.b_coeffs[..], t.b_const);
        for (one, (cols, coeffs, cst)) in [(a, b), (b, a)] {
            let (&[j], &[scale], 0.0) = one else { continue };
            let known = match *cols {
                [] => true,
                [i] => lift.pairs.contains_key(&(i.min(j), i.max(j))),
                _ => false,
            };
            if j < lift.n_orig && !known {
                out.entry(j).or_default().push(FormProduct {
                    cols,
                    coeffs,
                    cst,
                    w: t.w,
                    scale,
                });
            }
        }
    }
    for group in out.values_mut() {
        group.sort_by_key(|f| std::cmp::Reverse(f.cols.len()));
    }
    out
}

/// `(a'x + c - rhs) * x_j = 0` for each linear equality where a product of `x_j` with a
/// whole sum has a column (#2925; `_emit_linear_equality_form_rlt` in Python, #2893).
///
/// A balance `y_1 + y_2 = f_1 + .. + f_n` usually meets its quality as `x_j * (sum f_i)`, one
/// column `w`: no pair `f_i x_j` has one and [`equality_rlt`] finds nothing. The row is then
/// `w = y_1 x_j + y_2 x_j`. A multiple of a form is taken out of the equality as long as one
/// matches; what is left must be pairs that have a column, or variables with an equality of
/// their own. No column is added. The row is an identity at every feasible point, in every box.
fn equality_form_rlt(
    model: &ModelRepr,
    linear: &[Option<Linear>],
    lift: &Lift<'_, '_>,
    rows: &mut Vec<FixedRow>,
) -> Result<(), BuildRefusal> {
    let products = form_products(lift);
    if products.is_empty() {
        return Ok(());
    }
    // An equality needs a look only at the variables with a form that starts in it.
    let mut starts: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for (&j, group) in &products {
        for f in group {
            starts.entry(f.cols[0]).or_default().insert(j);
        }
    }
    let equalities: Vec<(&[(usize, f64)], f64)> = (model.constraints.iter().zip(linear))
        .filter(|(con, _)| con.sense == ConstraintSense::Eq)
        .filter_map(|(con, form)| form.as_ref().map(|(t, cst)| (&t[..], cst - con.rhs)))
        .collect();
    // The variables an equality fixes at a value that solves it exactly.
    let mut fixed: HashMap<usize, f64> = HashMap::new();
    for &(terms, cst) in &equalities {
        if let [(i, a)] = *terms {
            if -cst / a * a == -cst {
                fixed.insert(i, -cst / a);
            }
        }
    }
    for (terms, cst) in equalities {
        check_deadline(lift.deadline)?;
        let tried: BTreeSet<usize> = (terms.iter())
            .filter_map(|(i, _)| starts.get(i))
            .flatten()
            .copied()
            .collect();
        for j in tried {
            let mut left: BTreeMap<usize, f64> = terms.iter().copied().collect();
            let mut own = cst;
            let mut row = Acc::default();
            for f in &products[&j] {
                let Some(first) = left.get(&f.cols[0]) else {
                    continue;
                };
                let t = first / f.coeffs[0];
                if (f.cols.iter().zip(f.coeffs)).any(|(i, a)| left.get(i) != Some(&(t * a))) {
                    continue;
                }
                left.retain(|i, _| f.cols.binary_search(i).is_err());
                row.add(f.w, t / f.scale);
                own -= t * f.cst;
            }
            if row.items.is_empty() {
                continue; // it is one of `equality_rlt`, or needs a new column
            }
            let whole = left.iter().all(|(&i, &a)| {
                match (lift.pairs.get(&(i.min(j), i.max(j))), fixed.get(&i)) {
                    (Some(&w), _) => row.add(w, a),
                    (None, Some(v)) => own += a * v,
                    (None, None) => return false,
                }
                true
            });
            row.add(j, own);
            let row = row.nonzero();
            if whole && !row.is_empty() && row.iter().all(|e| py_finite(e.1)) {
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
    complements: Vec<Complement>,
) -> Result<SpatialBuild, BuildRefusal> {
    let n = lift.n_orig;
    let n_cols = lift.lo.len();
    let (lo, hi) = (&lift.lo, &lift.hi);

    let mut c = vec![0.0; n_cols];
    for &(j, k) in &cost.terms {
        c[j] += sense_sign * k;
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
    for family in [
        lift.affine_squares,
        lift.roots,
        lift.factor_powers,
        lift.real_powers,
        lift.abs_terms,
    ] {
        terms.extend(family);
    }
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
    // The log-space rows are a second description of a column that has one.
    let uni_terms: Vec<UniTerm> = lift
        .atoms
        .iter()
        .filter(|(w, _, atom)| !owned[*w] || matches!(atom, Univariate::ScaledExp(_)))
        .map(|(w, form, atom)| {
            let (cols, coeffs) = form.sorted();
            UniTerm {
                cols,
                coeffs,
                cst: form.cst,
                w: *w,
                atom: *atom,
                branch_through: true,
            }
        })
        .collect();

    // Columns. The originals take the caller's box; an open side becomes the LP
    // layer's sentinel, which the kernel reads as infinite: it leaves out a row that
    // needs an end that is not there, and splits an open column at a finite point. A
    // lifted column may also be open at a pole or past the largest number.
    let mut global_lo = lo.clone();
    let mut global_hi = hi.clone();
    global_lo[..n].copy_from_slice(lift.root.0);
    global_hi[..n].copy_from_slice(lift.root.1);
    for j in 0..n_cols {
        if global_lo[j].is_finite() && global_hi[j].is_finite() {
            continue;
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
    // A lifted column past the sentinel, `1 / u` for `u <= 1e-21`, stops just short of it, as
    // its bounds do at every node (`assemble_node_lp`).
    let end = crate::presolve::directed::next_down(LP_INF);
    let past = (n..n_cols).find(|&j| global_lo[j] >= LP_INF || global_hi[j] <= -LP_INF);
    for j in n..n_cols {
        global_lo[j] = global_lo[j].min(end);
        global_hi[j] = global_hi[j].max(-end);
    }
    // So does a variable that is past it by the rows only, not as given: `x >= 3 + 2 exp(x)`.
    for v in &model.variables {
        for k in 0..v.size {
            let j = v.offset + k;
            if v.lb[k] < LP_INF {
                global_lo[j] = global_lo[j].min(end);
            }
            if v.ub[k] > -LP_INF {
                global_hi[j] = global_hi[j].max(-end);
            }
        }
    }
    if let Some(j) = (0..n).find(|&j| global_lo[j] >= LP_INF || global_hi[j] <= -LP_INF) {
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
        objective_floor(canon, obj, &lift.forms, (sense_sign, offset), (lo, hi))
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
            norm_terms: lift.norms,
            complements,
            zeros: Vec::new(),
            obbt_candidates,
            obj_floor,
        },
        sense_sign,
        offset,
        past,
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
        fn neg(&mut self, operand: ExprId) -> ExprId {
            let op = UnOp::Neg;
            self.0.add(ExprNode::UnaryOp { op, operand })
        }
        fn call(&mut self, func: MathFunc, arg: ExprId) -> ExprId {
            let args = vec![arg];
            self.0.add(ExprNode::FunctionCall { func, args })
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
                    EnvTerm::Sqrt { x, w, coeff, cst } => z[w] = (coeff * z[x] + cst).sqrt(),
                    EnvTerm::AffinePow {
                        x,
                        w,
                        coeff,
                        cst,
                        p,
                    } => z[w] = (coeff * z[x] + cst).powf(p),
                    EnvTerm::AffineAbs { x, w, coeff, cst } => z[w] = (coeff * z[x] + cst).abs(),
                    ref t => panic!("unexpected {t:?}"),
                }
            }
            for t in &s.uni_terms {
                if let Univariate::ScaledExp(_) = t.atom {
                    // `s = sum a_j z_j` is a pair of rows, not a term.
                    let j = t.cols[0];
                    let defines = |r: &&FixedRow| {
                        r.rhs == 0.0 && r.cols.last() == Some(&j) && r.coeffs.last() == Some(&1.0)
                    };
                    let r = s.fixed_rows.iter().find(defines).expect("a row defines it");
                    z[j] = 0.0;
                    z[j] = -form(&z, &r.cols, &r.coeffs, 0.0);
                }
                z[t.w] = t.atom.f(form(&z, &t.cols, &t.coeffs, t.cst));
            }
        }
        // A column may have several descriptions; they agree.
        let same = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{a} {b}");
        for t in &s.uni_terms {
            same(t.atom.f(form(&z, &t.cols, &t.coeffs, t.cst)), z[t.w]);
        }
        for t in &s.blf_terms {
            let a = form(&z, &t.a_cols, &t.a_coeffs, t.a_const);
            same(a * form(&z, &t.b_cols, &t.b_coeffs, t.b_const), z[t.w]);
        }
        for t in &s.norm_terms {
            let u = t.forms.iter().map(|(j, k, c)| form(&z, j, k, *c).powi(2));
            same(u.sum::<f64>().sqrt(), z[t.w]);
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

    /// The same for every other family, one row each, on a box where all are defined.
    #[test]
    fn roots_functions_and_quotients_take_the_models_values() {
        type Body = fn(&mut E) -> ExprId;
        let bodies: [Body; 22] = [
            |e| e.pow(X, 0.5),
            |e| e.pow(X, -1.5),
            |e| {
                let s = e.add(X, Y);
                e.pow(s, 1.7)
            },
            |e| e.op(BinOp::Div, X, Y),
            |e| {
                let yy = e.pow(Y, 3.0);
                let q = e.op(BinOp::Div, X, yy);
                e.op(BinOp::Div, q, Z)
            },
            |e| {
                let one = e.c(1.0);
                let d = e.op(BinOp::Sub, X, Y);
                let d = e.pow(d, 2.0);
                let d = e.add(d, one);
                let two_x = e.add(X, X);
                e.op(BinOp::Div, two_x, d)
            },
            // Three positive variables: the log-space rows.
            |e| {
                let xy = e.mul(X, Y);
                let k = e.c(-3.5);
                let kz = e.mul(k, Z);
                e.mul(xy, kz)
            },
            |e| {
                let y = e.pow(Y, 0.6);
                let xy = e.mul(X, y);
                e.pow(xy, 0.4)
            },
            |e| {
                let d = e.op(BinOp::Sub, X, Y);
                e.call(MathFunc::Exp, d)
            },
            |e| {
                let xy = e.mul(X, Y);
                let l = e.call(MathFunc::Log, xy);
                e.mul(Z, l)
            },
            |e| {
                let l = e.call(MathFunc::Log2, X);
                let m = e.call(MathFunc::Log10, Y);
                e.mul(l, m)
            },
            // `t ln t` over a multiple of one variable.
            |e| {
                let t = e.add(X, X);
                let l = e.call(MathFunc::Log, t);
                e.mul(t, l)
            },
            |e| {
                let half = e.c(0.5);
                e.op(BinOp::Pow, half, X)
            },
            |e| {
                let xx = e.pow(X, 2.0);
                let d = e.op(BinOp::Sub, Y, Z);
                let dd = e.mul(d, d);
                let s = e.add(xx, dd);
                e.call(MathFunc::Sqrt, s)
            },
            |e| e.call(MathFunc::Sqrt, Z),
            |e| {
                let d = e.op(BinOp::Sub, X, Y);
                e.call(MathFunc::Abs, d)
            },
            |e| {
                let one = e.c(1.0);
                let d = e.op(BinOp::Sub, X, one);
                e.0.add(ExprNode::UnaryOp {
                    op: UnOp::Abs,
                    operand: d,
                })
            },
            // `((x - y)^2)^0.5 * z`: the root of a square is an absolute value.
            |e| {
                let d = e.op(BinOp::Sub, X, Y);
                let dd = e.pow(d, 2.0);
                let r = e.pow(dd, 0.5);
                e.mul(r, Z)
            },
            |e| {
                let s = e.call(MathFunc::Sin, X);
                let c = e.call(MathFunc::Cos, Y);
                e.mul(s, c)
            },
            |e| {
                let t = e.call(MathFunc::Tanh, X);
                let m = e.call(MathFunc::Expm1, Y);
                e.op(BinOp::Div, t, m)
            },
            |e| {
                let d = e.op(BinOp::Sub, X, Y);
                let l = e.call(MathFunc::Entropy, X);
                e.add(d, l)
            },
            // `x / x` is not simplified away.
            |e| {
                let q = e.op(BinOp::Div, X, X);
                e.mul(q, Y)
            },
        ];
        let mut e = E::new();
        let rows: Vec<_> = bodies
            .iter()
            .map(|b| (b(&mut e), ConstraintSense::Le, 0.0))
            .collect();
        let m = e.model(X, &rows);
        let (lo, hi) = ([0.25; 3], [3.0; 3]);
        let b = build_spatial_spec(&m, &lo, &hi, None).unwrap();
        let s = &b.spec;
        assert_eq!(s.norm_terms.len(), 1);
        let has = |f: fn(&EnvTerm) -> bool| s.terms.iter().any(f);
        assert!(has(|t| matches!(t, EnvTerm::Sqrt { .. })));
        assert!(has(|t| matches!(t, EnvTerm::AffinePow { .. })));
        assert!(has(|t| matches!(t, EnvTerm::AffineAbs { .. })));
        let atom = |f: fn(Univariate) -> bool| s.uni_terms.iter().any(|t| f(t.atom));
        assert!(atom(|a| matches!(a, Univariate::ScaledExp(_))));
        assert!(atom(|a| matches!(a, Univariate::XLogX)));
        let mut seed = 11u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            0.25 + (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.75
        };
        for _ in 0..50 {
            let x = [next(), next(), next()];
            let z = lift(s, &x);
            let act: Vec<f64> = s
                .fixed_rows
                .iter()
                .map(|r| {
                    r.cols
                        .iter()
                        .zip(&r.coeffs)
                        .map(|(&j, c)| c * z[j])
                        .sum::<f64>()
                        - r.rhs
                })
                .collect();
            // Each body's own row is there, and no other row cuts the point.
            for (k, r) in rows.iter().enumerate() {
                let v = m.evaluate_expr(r.0, &x);
                let near = |a: &f64| (a - v).abs() <= 1e-9 * (1.0 + v.abs());
                assert!(act.iter().any(near), "body {k} at {x:?}");
            }
            let values: Vec<f64> = rows.iter().map(|r| m.evaluate_expr(r.0, &x)).collect();
            for a in &act {
                let own = values
                    .iter()
                    .any(|v| (a - v).abs() <= 1e-9 * (1.0 + v.abs()));
                assert!(own || *a <= 1e-9, "a row cuts {x:?} by {a}");
            }
            for (j, &v) in z.iter().enumerate() {
                let slack = 1e-9 * (1.0 + v.abs());
                assert!(
                    s.global_lo[j] - slack <= v && v <= s.global_hi[j] + slack,
                    "{j}"
                );
            }
        }
    }

    /// Enclosures of a power and of each function hold every value on boxes that
    /// touch, straddle and miss 0.
    #[test]
    fn enclosures_hold_the_values_the_model_can_take() {
        let inf = f64::INFINITY;
        let boxes = [
            (0.0, 2.0),
            (-2.0, 0.0),
            (-1.5, 2.5),
            (0.3, 0.9),
            (-3.0, -0.2),
            (0.0, inf),
            (-inf, inf),
            (-inf, -1.0),
            (1e-300, 1e200),
        ];
        let mut compared = 0;
        for (lo, hi) in boxes {
            let mut points = vec![lo, hi, 0.0, 0.5, -0.5, 1.0 / 3.0, -1.0, 1e-9, -1e-9, 1e100];
            points.extend((0..40).map(|k| f64::max(lo, -9.0) + 0.1 * f64::from(k)));
            points.retain(|t| t.is_finite() && lo <= *t && *t <= hi);
            let mut check = |(l, h): Iv, f: &dyn Fn(f64) -> f64, what: &str| {
                assert!(l <= h, "{what} on [{lo}, {hi}]: [{l}, {h}]");
                for &t in &points {
                    let v = f(t);
                    if v.is_finite() {
                        assert!(l <= v && v <= h, "{what}({t}) = {v} not in [{l}, {h}]");
                        compared += 1;
                    }
                }
            };
            for p in [0.5, 1.5, 0.3, -0.5, -1.0, -2.0, -3.0, 2.0, 3.0, 40.0, -40.0] {
                check(iv_power((lo, hi), p), &|t| t.powf(p), &format!("^{p}"));
            }
            for f in [
                Func::Exp,
                Func::Expm1,
                Func::Log,
                Func::Log2,
                Func::Log10,
                Func::Sqrt,
                Func::Sin,
                Func::Cos,
                Func::Tanh,
                Func::Erf,
                Func::Abs,
                Func::Entropy,
                Func::Elementary(Elementary::NormCdf),
                Func::Elementary(Elementary::LogNormCdf),
                Func::SignedPower(SignedPower::new(0.4).unwrap()),
                Func::SignedPower(SignedPower::new(1.852).unwrap()),
            ] {
                check(iv_call(f, (lo, hi)), &|t| f.atom().f(t), &f.name());
            }
        }
        assert!(compared > 3000, "{compared}");
    }

    /// The ends of a power are its values at an end of the box or at 0, up to rounding.
    #[test]
    fn a_whole_power_has_its_own_range() {
        let inf = f64::INFINITY;
        let boxes = [
            (-3.0, 3.0),
            (-2.0, 3.0),
            (-3.0, 0.5),
            (-inf, 2.0),
            (-inf, inf),
            (0.1, 7.0),
            (-7.0, -0.1),
            (0.0, 2.0),
            (-2.0, 0.0),
            (-1e-200, 1e-200),
            (-1e200, 1e-3),
        ];
        let mut compared = 0;
        for (lo, hi) in boxes {
            for n in [2, 3, 4, 5, 6, 7, 8, 40] {
                let (a, b) = (f64::powi(lo, n), f64::powi(hi, n));
                let holds_zero = n % 2 == 0 && lo <= 0.0 && hi >= 0.0;
                let least = if holds_zero { 0.0 } else { a.min(b) };
                let (l, h) = iv_power((lo, hi), f64::from(n));
                let near = |v: f64, w: f64| v == w || (v - w).abs() <= 1e-13 * w.abs() + 1e-300;
                let largest = |v: f64| v.clamp(-f64::MAX, f64::MAX); // rounded inwards of inf
                let told = format!("[{lo}, {hi}]^{n}: [{l}, {h}] for [{least}, {}]", a.max(b));
                assert!(l <= least && a.max(b) <= h, "{told}");
                assert!(near(largest(l), largest(least)), "{told}");
                assert!(near(largest(h), largest(a.max(b))), "{told}");
                compared += 1;
            }
        }
        assert_eq!(compared, 88);

        // `DISCOPT_POWER_RANGE=0`: that of the product.
        for (n, lo, hi) in [(3, -18.0, 27.0), (4, -54.0, 81.0), (2, 0.0, 9.0)] {
            let (l, h) = iv_pow_of((-2.0, 3.0), n, false);
            assert!(l <= lo && hi <= h && (l - lo).abs() + (h - hi).abs() < 1e-12);
        }
        for a in [(0.1, 7.0), (-7.0, -0.1)] {
            for n in 1..=8 {
                assert_eq!(iv_pow_of(a, n, false), iv_pow_of(a, n, true), "{a:?}^{n}");
            }
        }
    }

    #[test]
    fn a_domain_gives_a_row_for_an_argument_of_several_variables() {
        // log(x - y) needs x >= y; log(z) has its bound on z already.
        let mut e = E::new();
        let d = e.op(BinOp::Sub, X, Y);
        let l = e.call(MathFunc::Log, d);
        let r = e.pow(d, 1.5);
        let lz = e.call(MathFunc::Log, Z);
        let s = e.add(l, r);
        let obj = e.add(s, lz);
        let b = build(&e.model(obj, &[])).unwrap();
        let row = FixedRow {
            cols: vec![0, 1],
            coeffs: vec![-1.0, 1.0],
            rhs: 0.0,
        };
        assert_eq!(b.spec.fixed_rows, vec![row]);
    }

    /// `z / (x - y)` where a row keeps `x - y` off 0 (#2925): over the box of `x` and `y`
    /// the quotient has no bound, with the row's range in a column of its own it has. The
    /// columns still take the model's values, and every point of the rows lies in the box.
    #[test]
    fn a_row_keeps_a_quotient_off_its_pole() {
        type Row = fn(&mut E) -> (ExprId, ConstraintSense, f64);
        let above: [Row; 4] = [
            |e| (e.op(BinOp::Sub, X, Y), ConstraintSense::Ge, 0.5),
            |e| (e.op(BinOp::Sub, Y, X), ConstraintSense::Le, -0.5),
            // A multiple of the form, and a constant in the body.
            |e| {
                let (k, c) = (e.c(2.0), e.c(1.0));
                let (a, b) = (e.mul(k, Y), e.mul(k, X));
                let d = e.op(BinOp::Sub, a, b);
                (e.add(d, c), ConstraintSense::Le, 0.0)
            },
            |e| (e.op(BinOp::Sub, X, Y), ConstraintSense::Eq, 2.0),
        ];
        let mut seed = 3u64;
        let mut next = || {
            seed = (seed.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 5.0 - 2.0
        };
        let mut points = 0;
        for (k, row) in above.into_iter().enumerate() {
            let mut e = E::new();
            let row = row(&mut e);
            let d = e.op(BinOp::Sub, X, Y);
            let q = e.op(BinOp::Div, Z, d);
            let l = e.call(MathFunc::Log, d);
            let i = e.pow(d, -2.0);
            let s = e.add(q, l);
            let objective = e.add(s, i);
            let m = e.model(objective, &[row]);
            let s = build(&m).unwrap().spec;
            let open = (0..s.n_cols)
                .filter(|&j| s.global_lo[j] <= -LP_INF || s.global_hi[j] >= LP_INF)
                .count();
            assert_eq!(open, 0, "{k}: {:?} {:?}", s.global_lo, s.global_hi);
            // One column for `x - y`, whatever reads it.
            let reads = |t: &UniTerm| t.cols.len() == 1 && t.cols[0] >= 3;
            assert_eq!(s.uni_terms.iter().filter(|t| reads(t)).count(), 3);
            let ranged = s.uni_terms[0].cols[0];
            assert!(s.uni_terms.iter().all(|t| t.cols == [ranged]));
            for _ in 0..200 {
                let mut x = [next(), next(), next()];
                if row.1 == ConstraintSense::Eq {
                    x[1] = x[0] - 2.0;
                }
                let (value, side) = (m.evaluate_expr(row.0, &x), row.2);
                let kept = match row.1 {
                    ConstraintSense::Le => value <= side,
                    ConstraintSense::Ge => value >= side,
                    ConstraintSense::Eq => x[1] >= -2.0,
                };
                if !kept {
                    continue;
                }
                let at = |z: &[f64], j: usize| {
                    let slack = 1e-9 * (1.0 + z[j].abs());
                    s.global_lo[j] - slack <= z[j] && z[j] <= s.global_hi[j] + slack
                };
                // `lift` knows no column that only rows define: give it the value.
                let mut own = s.clone();
                own.terms.push(EnvTerm::AffinePow {
                    x: 0,
                    w: ranged,
                    coeff: 0.0,
                    cst: x[0] - x[1],
                    p: 1.0,
                });
                let z = lift(&own, &x);
                let cost: f64 = s.c.iter().zip(&z).map(|(c, z)| c * z).sum();
                let model = m.evaluate_objective(&x);
                assert!((cost - model).abs() <= 1e-8 * (1.0 + model.abs()));
                assert!((0..s.n_cols).all(|j| at(&z, j)), "{x:?} {z:?}");
                for r in &s.fixed_rows {
                    let sum: f64 = r.cols.iter().zip(&r.coeffs).map(|(&j, c)| c * z[j]).sum();
                    assert!(sum <= r.rhs + 1e-9 * (1.0 + r.rhs.abs()), "{r:?} {z:?}");
                }
                points += 1;
            }
        }
        assert!(points > 100, "{points}");
    }

    /// Without such a row, or with one that leaves the pole in, nothing is added.
    #[test]
    fn a_pole_that_no_row_excludes_stays() {
        let columns = |rhs: Option<f64>| {
            let mut e = E::new();
            let d = e.op(BinOp::Sub, X, Y);
            let q = e.op(BinOp::Div, Z, d);
            let rows: Vec<_> = rhs
                .map(|r| (d, ConstraintSense::Ge, r))
                .into_iter()
                .collect();
            build(&e.model(q, &rows)).unwrap().spec.n_cols
        };
        let plain = columns(None);
        // At 0 the tolerance of the row lets a point through to the other side.
        assert_eq!(columns(Some(0.0)), plain);
        assert_eq!(columns(Some(-1.0)), plain);
        assert_eq!(columns(Some(1.0)), plain + 1);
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

    /// `x / u`, `z / u` and `1 / u` read one reciprocal, whichever comes first, and a sum has
    /// a column where different functions with a pole take it.
    #[test]
    fn quotients_of_one_divisor_share_its_reciprocal() {
        // The columns of the reciprocals, and those of sums that a row defines.
        let spec = |parts: &[fn(&mut E, ExprId) -> ExprId]| {
            let mut e = E::new();
            let sum = e.add(X, Y);
            let parts: Vec<_> = parts.iter().map(|part| part(&mut e, sum)).collect();
            let rows: Vec<_> = (parts.into_iter())
                .map(|body| (body, ConstraintSense::Le, 7.0))
                .collect();
            build(&e.model(Z, &rows)).unwrap().spec
        };
        let powers = |s: &SpatialKernelSpec, e: f64| {
            let is = |t: &&UniTerm| t.atom == Univariate::Pow(e);
            s.uni_terms.iter().filter(is).count()
        };
        let x: fn(&mut E, ExprId) -> ExprId = |e, u| e.op(BinOp::Div, X, u);
        let z: fn(&mut E, ExprId) -> ExprId = |e, u| e.op(BinOp::Div, Z, u);
        let one: fn(&mut E, ExprId) -> ExprId = |e, u| e.pow(u, -1.0);
        let cube: fn(&mut E, ExprId) -> ExprId = |e, u| e.pow(u, -3.0);
        let log: fn(&mut E, ExprId) -> ExprId = |e, u| e.call(MathFunc::Log, u);
        // One reciprocal and the products: no column for `x + y`.
        for (parts, n_cols) in [
            (vec![x, z], 6),
            (vec![x, one], 5),
            (vec![one, x], 5),
            (vec![one, z, x], 6),
        ] {
            let s = spec(&parts);
            assert_eq!((s.n_cols, powers(&s, -1.0)), (n_cols, 1));
            assert!(s.uni_terms.iter().all(|t| t.cols == [0, 1]));
        }
        // With another function of `x + y`, a column for it that both read.
        for (other, cols) in [(cube, 7), (log, 7)] {
            for parts in [vec![x, one, other], vec![other, one, x]] {
                let s = spec(&parts);
                assert_eq!((s.n_cols, powers(&s, -1.0)), (cols, 1), "{s:?}");
                let own = s.uni_terms[0].cols[0];
                assert!(own >= 3 && s.uni_terms.iter().all(|t| t.cols == [own]));
                let defines = |r: &&FixedRow| r.cols.contains(&own);
                assert_eq!(s.fixed_rows.iter().filter(defines).count(), 2);
            }
        }
        // The square of `x + y` has no pole.
        assert_eq!(spec(&[x, |e, u| e.pow(u, 2.0)]).n_cols, 6);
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

    /// #2925: a product of three factors begins with its integers, binaries first, and a pair
    /// that begins two products has one column. A product of two stays as it is written.
    #[test]
    fn a_long_product_begins_with_its_integers_2925() {
        let mut e = E::new();
        let two = e.mul(X, Z);
        let (xy, xyz) = (e.mul(X, Y), e.mul(two, Y));
        let x2 = e.pow(X, 2.0);
        let (y2z, more) = (e.mul(Y, Z), e.add(xy, xyz));
        let again = e.mul(x2, y2z);
        let sum = e.add(more, again);
        let obj = e.add(sum, two);
        let mut m = e.model(obj, &[]);
        m.variables[1].var_type = VarType::Integer;
        m.variables[2].var_type = VarType::Binary;
        let (lo, hi) = ([-2.0, -2.0, 0.0], [3.0, 3.0, 1.0]);
        let s = build_spatial_spec(&m, &lo, &hi, None).unwrap().spec;
        let sides: Vec<_> = (s.blf_terms.iter())
            .map(|t| (t.a_cols.clone(), t.b_cols.clone()))
            .collect();
        let pair = |a, b| sides.iter().filter(|s| **s == (vec![a], vec![b])).count();
        assert_eq!((pair(2, 1), pair(1, 2)), (1, 0), "{sides:?}");
        assert_eq!((pair(0, 1), pair(0, 2)), (1, 1), "{sides:?}");
        assert_eq!(sides.len(), 5, "{sides:?}");
        for x in [[1.5, 2.0, 1.0], [-2.0, 3.0, 1.0], [0.7, -1.0, 0.0]] {
            let z = lift(&s, &x);
            let value: f64 = s.c.iter().zip(&z).map(|(c, z)| c * z).sum();
            let own = m.arena.evaluate(m.objective, &x);
            assert!((value - own).abs() <= 1e-9, "{value} {own}");
        }
    }

    /// #2925: an equality times a variable whose product with a whole sum has a column: the
    /// row holds wherever the equality does, and no column is added for it.
    #[test]
    fn a_linear_equality_is_multiplied_through_a_product_with_a_sum() {
        use ConstraintSense::Eq;
        // The model, how many equalities times a variable it has, and its points at (s, t).
        type Point = fn(f64, f64) -> [f64; 3];
        let mut cases: Vec<(ModelRepr, usize, Point)> = Vec::new();
        // z (x + y + 0.5), 3 x + 3 y = 4.5
        let mut e = E::new();
        let half = e.c(0.5);
        let sum = e.add(X, Y);
        let shifted = e.add(sum, half);
        let obj = e.mul(Z, shifted);
        let three = e.c(3.0);
        let row = e.mul(three, sum);
        cases.push((e.model(obj, &[(row, Eq, 4.5)]), 1, |s, t| [s, 1.5 - s, t]));
        // x (y + z) and x^2, x + y + z = 2: a pair is left of the equality
        let mut e = E::new();
        let sum = e.add(Y, Z);
        let (p, q) = (e.mul(X, sum), e.pow(X, 2.0));
        let obj = e.add(p, q);
        let row = e.add(X, sum);
        let pair: Point = |s, t| [2.0 - s - t, s, t];
        cases.push((e.model(obj, &[(row, Eq, 2.0)]), 1, pair));
        // x (x + y), x + y + z = 2, 2 z = 2: a fixed variable is left
        let mut e = E::new();
        let sum = e.add(X, Y);
        let obj = e.mul(X, sum);
        let row = e.add(sum, Z);
        let two = e.c(2.0);
        let fix = e.mul(two, Z);
        let rows = [(row, Eq, 2.0), (fix, Eq, 2.0)];
        cases.push((e.model(obj, &rows), 1, |s, _| [s, 1.0 - s, 1.0]));
        // z (x + y), x + 2 y = 1: no multiple of the sum is in it
        let mut e = E::new();
        let sum = e.add(X, Y);
        let obj = e.mul(Z, sum);
        let row = e.add(sum, Y);
        cases.push((e.model(obj, &[(row, Eq, 1.0)]), 0, |s, t| {
            [1.0 - 2.0 * s, s, t]
        }));

        for (k, (m, want, point)) in cases.iter().enumerate() {
            let s = build(m).unwrap().spec;
            let made: Vec<&FixedRow> = (s.fixed_rows.iter())
                .filter(|r| r.cols.iter().any(|&j| j >= s.n_orig))
                .collect();
            assert_eq!(made.len(), 2 * want, "{k}: {made:?}");
            assert_eq!(
                s.n_cols - s.n_orig,
                s.blf_terms.len() + s.terms.len(),
                "{k}"
            );
            for i in 0..100 {
                let x = point(f64::from(i % 10) * 0.1, f64::from(i / 10) * 0.3 - 1.0);
                let z = lift(&s, &x);
                for r in &made {
                    let a: f64 = r.cols.iter().zip(&r.coeffs).map(|(&j, c)| c * z[j]).sum();
                    assert!((a - r.rhs).abs() <= 1e-9, "{k}: {r:?} at {x:?}");
                }
            }
        }
    }

    /// A product of any number of variables is a chain of pairs, and the largest and the
    /// smallest of several numbers are written with `|a - b|`.
    #[test]
    fn wide_products_and_extremes_have_the_models_values() {
        let mut e = E::new();
        let xy = e.mul(X, Y);
        let xyz = e.mul(xy, Z);
        let sum = e.add(X, Y);
        let root = e.call(MathFunc::Cosh, sum);
        let wave = e.call(MathFunc::Atan, Z);
        let four = e.mul(xyz, root);
        let five = e.mul(four, wave);
        let pick =
            |e: &mut E, func, args: Vec<ExprId>| e.0.add(ExprNode::FunctionCall { func, args });
        let most = pick(&mut e, MathFunc::Max, vec![X, xy, Z]);
        let least = pick(&mut e, MathFunc::Min, vec![Y, Z, xy]);
        let both = e.add(most, least);
        let obj = e.add(five, both);
        let m = e.model(obj, &[]);
        let b = build(&m).unwrap();
        for x in [
            [0.5, 0.7, -1.0],
            [-2.0, 3.0, 1.0],
            [3.0, -2.0, 0.3],
            [0.0, -1.0, 2.0],
        ] {
            let z = lift(&b.spec, &x);
            let v: f64 = b.spec.c.iter().zip(&z).map(|(c, z)| c * z).sum::<f64>() + b.offset;
            let want = m.evaluate_expr(obj, &x);
            assert!((v - want).abs() <= 1e-9 * (1.0 + want.abs()), "{v} {want}");
        }
    }

    /// `x ^ y` where `x >= 0`, and `asin` with its domain as rows.
    #[test]
    fn a_variable_power_needs_a_nonnegative_base() {
        let mut e = E::new();
        let xy = e.op(BinOp::Pow, X, Y);
        let m = e.model(xy, &[]);
        assert_eq!(build(&m).unwrap_err().kind, RefusalKind::Exponent);
        let b = build_spatial_spec(&m, &[0.5, -2.0, 0.0], &[3.0; 3], None).unwrap();
        let v = 1.7f64.powf(-1.3);
        assert!(b.spec.uni_terms.iter().any(|t| t.atom == Univariate::Log));
        let z = lift(&b.spec, &[1.7, -1.3, 0.0]);
        let got: f64 = b.spec.c.iter().zip(&z).map(|(c, z)| c * z).sum();
        assert!((got - v).abs() <= 1e-12, "{got} {v}");

        let mut e = E::new();
        let d = e.op(BinOp::Sub, X, Y);
        let a = e.call(MathFunc::Asin, d);
        let b = build(&e.model(a, &[])).unwrap();
        for x in [[0.5, 0.6, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]] {
            for r in &b.spec.fixed_rows {
                let act: f64 = r.cols.iter().zip(&r.coeffs).map(|(&j, c)| c * x[j]).sum();
                assert!(act <= r.rhs, "{r:?} cuts {x:?}");
            }
        }
        let cuts = |x: [f64; 3]| {
            let act = |r: &FixedRow| -> f64 {
                r.cols.iter().zip(&r.coeffs).map(|(&j, c)| c * x[j]).sum()
            };
            b.spec.fixed_rows.iter().any(|r| act(r) > r.rhs + 1e-9)
        };
        assert!(cuts([2.0, 0.5, 0.0]) && cuts([0.5, 2.0, 0.0]));
    }

    #[test]
    fn what_is_not_covered_is_refused_by_name() {
        type Build = fn(&mut E) -> ExprId;
        let cases: [(Build, RefusalKind); 7] = [
            (|e| e.call(MathFunc::Norm1, X), RefusalKind::Function),
            (
                |e| {
                    let c = e.c(-1.0);
                    e.call(MathFunc::Log, c)
                },
                RefusalKind::NonFinite,
            ),
            (
                |e| {
                    let c = e.c(0.0);
                    e.op(BinOp::Div, X, c)
                },
                RefusalKind::Division,
            ),
            (|e| e.pow(X, -65.0), RefusalKind::Exponent),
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
    fn an_open_bound_is_kept_also_where_a_term_reads_it() {
        let inf = f64::INFINITY;
        let mut e = E::new();
        let xy = e.mul(X, Y);
        let m = e.model(xy, &[(Z, ConstraintSense::Ge, 0.0)]);
        let b = build_spatial_spec(&m, &[-2.0, -2.0, -inf], &[3.0, 3.0, inf], None).unwrap();
        assert_eq!(
            (b.spec.global_lo[2], b.spec.global_hi[2]),
            (-LP_INF, LP_INF)
        );
        let b = build_spatial_spec(&m, &[-2.0; 3], &[3.0, inf, 3.0], None).unwrap();
        assert_eq!((b.spec.global_lo[1], b.spec.global_hi[1]), (-2.0, LP_INF));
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
        let f = objective_floor(&canon, id, &[], (1.0, 0.0), (&[-9.0; 3], &[9.0; 3])).unwrap();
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

    /// `s^k e^(a s + b)` at many points of random intervals, open ones too: none is outside of
    /// the range, and where the interval is short the range has nothing beside them.
    #[test]
    fn a_power_times_an_exponential_has_its_own_range() {
        let mut state = 7u64;
        let mut draw = |scale: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / f64::from(1u32 << 30) - 1.0) * scale
        };
        let (mut held, mut open_ends) = (0, 0);
        for case in 0..600 {
            let k = 1 + case % 4;
            let (a, b) = (draw(3.0), draw(2.0));
            let (p, q) = (draw(6.0), draw(6.0));
            let mut on = (p.min(q), p.max(q));
            match case % 5 {
                3 => on.0 = f64::NEG_INFINITY,
                4 => on.1 = f64::INFINITY,
                _ => {}
            }
            let r = power_exp_range(on, k, a, b);
            let f = |s: f64| s.powi(k) * (a * s + b).exp();
            let ends = (on.0.max(-200.0), on.1.min(200.0));
            let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..=2000 {
                let v = f(ends.0 + (ends.1 - ends.0) * f64::from(i) / 2000.0);
                let off = 1e-13 * v.abs();
                assert!(
                    r.0 <= v + off && v - off <= r.1,
                    "{v} in {r:?}, {on:?} {k} {a} {b}"
                );
                (least, most) = (least.min(v), most.max(v));
                held += 1;
            }
            if on.0.is_finite() && on.1.is_finite() {
                let far = 1e-4 * (most - least) + 1e-12;
                assert!(
                    least - r.0 <= far && r.1 - most <= far,
                    "{r:?} {least} {most}"
                );
            } else {
                open_ends += usize::from(r.0.is_finite() || r.1.is_finite());
            }
        }
        assert!(held > 1_000_000 && open_ends == 240, "{held} {open_ends}");
        let whole = power_exp_range(EVERYTHING, 1, 1.0, 0.0);
        assert!((whole.0 + (-1.0f64).exp()).abs() < 1e-15 && whole.1 > 1e300);
        // Far out the factors leave the range of the numbers.
        let far = power_exp_range((-1e90, -1e80), 3, 1.0, 0.0);
        assert!(far.0 <= 0.0 && far.1 >= 0.0 && far.0 > -1e-30);
        let up = power_exp_range((1e4, f64::INFINITY), 1, 1.0, 0.0);
        assert!(up.0 > 1e300 && up.0.is_finite());
    }

    /// The ways to write such a product, each with the range of its values over all `x`.
    #[test]
    fn a_power_times_an_exponential_is_found_as_it_is_written() {
        let top = (-1.0f64).exp();
        type Write = fn(&mut E) -> ExprId;
        let forms: [(Write, Iv); 9] = [
            (
                |e| {
                    let f = e.call(MathFunc::Exp, X);
                    e.mul(f, X)
                },
                (-top, f64::INFINITY),
            ),
            (
                |e| {
                    let n = e.neg(X);
                    let f = e.call(MathFunc::Exp, n);
                    e.mul(n, f)
                },
                (-top, f64::INFINITY),
            ),
            (
                |e| {
                    let n = e.neg(X);
                    let f = e.call(MathFunc::Exp, n);
                    e.mul(X, f)
                },
                (f64::NEG_INFINITY, top),
            ),
            (
                |e| {
                    let n = e.neg(X);
                    let f = e.call(MathFunc::Exp, X);
                    e.mul(n, f)
                },
                (f64::NEG_INFINITY, top),
            ),
            (
                |e| {
                    let q = e.pow(X, 2.0);
                    let n = e.neg(q);
                    let f = e.call(MathFunc::Exp, n);
                    e.mul(q, f)
                },
                (0.0, top),
            ),
            (
                |e| {
                    let q = e.pow(X, 2.0);
                    let n = e.neg(q);
                    let f = e.call(MathFunc::Exp, n);
                    e.mul(n, f)
                },
                (-top, 0.0),
            ),
            (
                |e| {
                    let two = e.c(2.0);
                    let d = e.mul(two, X);
                    let f = e.call(MathFunc::Exp, d);
                    e.mul(d, f)
                },
                (-top, f64::INFINITY),
            ),
            (
                |e| {
                    let (n, one) = (e.neg(X), e.c(1.0));
                    let up = e.add(n, one);
                    let f = e.call(MathFunc::Exp, up);
                    e.mul(n, f)
                },
                (-1.0, f64::INFINITY),
            ),
            (
                |e| {
                    let one = e.c(1.0);
                    let up = e.add(X, one);
                    let f = e.call(MathFunc::Exp, up);
                    e.mul(up, f)
                },
                (-top, f64::INFINITY),
            ),
        ];
        for (k, (write, (lo, hi))) in forms.into_iter().enumerate() {
            let mut e = E::new();
            let node = write(&mut e);
            let m = e.model(node, &[]);
            let mut canon = Canon::new(&m, None);
            let id = canon.canon(m.objective, 0).unwrap();
            let (scale, id, _) = one_term(&canon, id);
            let Node::Prod(factors) = &canon.nodes[id] else {
                panic!("form {k} is no product");
            };
            let t = power_times_exp(&canon, factors).expect("found");
            let of_s = enclosed(&canon, t.s);
            let r = iv_mul(t.scale, power_exp_range(of_s, t.k, t.a, t.b));
            let r = iv_mul((scale, scale), r);
            let near = |x: f64, y: f64| {
                (x - y).abs() < 1e-14 || (y.is_infinite() && x * y.signum() > 1e300)
            };
            assert!(near(r.0, lo) && near(r.1, hi), "form {k}: {r:?}");
            // The kernel's columns have it too, whatever scale they are written with.
            let mut m = m.clone();
            (m.variables[0].lb[0], m.variables[0].ub[0]) = EVERYTHING;
            let spec = build_spatial_spec(&m, &[-1e20; 3], &[1e20; 3], None).unwrap();
            let floor = (spec.spec.obj_floor.as_ref()).expect("an open side");
            let least = floor.bound(&spec.spec.global_lo, &spec.spec.global_hi);
            assert!(near(least, lo) || lo.is_infinite(), "form {k}: {least}");
        }
    }

    /// `(c x)^p e^(a (d x)^m + b)` in all the ways its scales can be written: at points of the
    /// box each lifted column has its value in its box, each row holds, and the cost is the
    /// objective. The box of a column that holds the product without `c^p` was that of the
    /// product, so `min -(0.1 x)^4 e^(-(0.1 x)^2)` had the "optimum" 0 and not -1/e.
    #[test]
    fn a_scaled_power_times_an_exponential_is_in_the_box_of_its_column() {
        let scales = [0.1, 0.3, 0.5, 1.0, 3.0, -0.1, -0.7, -2.0, 1e-3, 40.0];
        let (mut checked, mut products) = (0, 0);
        for (case, &c) in scales.iter().cycle().take(1200).enumerate() {
            let d = match case % 4 {
                0 | 1 => c, // the base of the power and of the exponent are one node
                2 => -c,
                _ => scales[(case / 7) % scales.len()],
            };
            let p = [1.0, 2.0, 3.0, 4.0, 6.0][(case / 3) % 5];
            let m = [1.0, 2.0, 3.0][(case / 11) % 3];
            let a = [-1.0, 0.5, -0.02, 1.0][(case / 13) % 4];
            let shift = [0.0, 0.0, 1.5][(case / 17) % 3];
            let mut e = E::new();
            let (kc, kd, ka, kb) = (e.c(c), e.c(d), e.c(a), e.c(shift));
            let base = e.mul(kc, X);
            let inner = e.mul(kd, X);
            let inner = e.pow(inner, m);
            let up = e.mul(ka, inner);
            let up = e.add(up, kb);
            let (f, q) = (e.call(MathFunc::Exp, up), e.pow(base, p));
            let node = if case % 2 == 0 {
                e.mul(q, f)
            } else {
                e.mul(f, q)
            };
            let node = if case % 5 == 0 { e.neg(node) } else { node };
            let model = e.model(node, &[]);
            let ends = [
                (-2.0, 3.0),
                (-1.0, 1.0),
                (0.0, 2.0),
                (-10.0, 10.0),
                (0.5, 4.0),
            ];
            let b = ends[(case / 19) % 5];
            let (lo, hi) = ([b.0, -2.0, -2.0], [b.1, 3.0, 3.0]);
            let Ok(built) = build_spatial_spec(&model, &lo, &hi, None) else {
                continue; // a value past the largest number of the kernel
            };
            let s = &built.spec;
            products += usize::from(!s.blf_terms.is_empty() || !s.terms.is_empty());
            for i in 0..=40 {
                let x = [b.0 + (b.1 - b.0) * f64::from(i) / 40.0, 0.5, 0.5];
                if a * (d * x[0]).powf(m) + shift > 600.0 {
                    continue; // past the largest number
                }
                let z = lift(s, &x);
                let what = || format!("({c} x)^{p} e^({a} ({d} x)^{m} + {shift}) at {}", x[0]);
                for (j, &v) in z.iter().enumerate() {
                    let slack = 1e-9 * v.abs() + 1e-300;
                    let (l, h) = (s.global_lo[j], s.global_hi[j]);
                    let l = if l <= -LP_INF { f64::NEG_INFINITY } else { l };
                    let h = if h >= LP_INF { f64::INFINITY } else { h };
                    assert!(
                        l - slack <= v && v <= h + slack,
                        "{}: {v:e} {l:e} {h:e} column {j}",
                        what()
                    );
                }
                for r in &s.fixed_rows {
                    let terms = r.cols.iter().zip(&r.coeffs).map(|(&j, k)| k * z[j]);
                    let (act, size) =
                        terms.fold((0.0, r.rhs.abs()), |(s, m), t: f64| (s + t, m + t.abs()));
                    assert!(act <= r.rhs + 1e-9 * size, "{}: {act} {}", what(), r.rhs);
                }
                let cost: f64 = s.c.iter().zip(&z).map(|(c, z)| c * z).sum::<f64>() + built.offset;
                let true_cost = model.evaluate_objective(&x);
                assert!(
                    (cost - true_cost).abs() <= 1e-9 * true_cost.abs() + 1e-300,
                    "{}: {cost} {true_cost}",
                    what()
                );
                checked += 1;
            }
        }
        assert!(products > 1000 && checked > 40_000, "{products} {checked}");
    }

    /// The range of `x`, `-x`, `x^2` or `-x^2` over all `x`.
    fn enclosed(canon: &Canon<'_>, s: NodeId) -> Iv {
        match &canon.nodes[s] {
            Node::Var(_) => EVERYTHING,
            Node::Pow(b, p) => iv_power(enclosed(canon, *b), *p),
            Node::Sum(terms, c) => {
                let (k, t) = terms[0];
                iv_add(iv_mul((k, k), enclosed(canon, t)), (*c, *c))
            }
            other => panic!("{other:?}"),
        }
    }

    /// The columns of the terms that are no polynomial count with the least of their box, and
    /// the floor is below the objective at the points of an open box.
    #[test]
    fn the_objective_floor_takes_other_terms_by_their_columns() {
        // x e^x + z^4 - 3 z^2 + 2 e^y - 1
        let mut e = E::new();
        let ex = e.call(MathFunc::Exp, X);
        let first = e.mul(X, ex);
        let (four, two, three, one) = (e.c(4.0), e.c(2.0), e.c(3.0), e.c(1.0));
        let z4 = e.op(BinOp::Pow, Z, four);
        let z2 = e.op(BinOp::Pow, Z, two);
        let z2 = e.mul(three, z2);
        let ey = e.call(MathFunc::Exp, Y);
        let ey = e.mul(two, ey);
        let obj = e.add(first, z4);
        let obj = e.op(BinOp::Sub, obj, z2);
        let obj = e.add(obj, ey);
        let obj = e.op(BinOp::Sub, obj, one);
        let mut m = e.model(obj, &[]);
        for v in &mut m.variables {
            (v.lb[0], v.ub[0]) = (f64::NEG_INFINITY, f64::INFINITY);
        }
        let open = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        let spec = build_spatial_spec(&m, &open.0, &open.1, None).unwrap().spec;
        let floor = spec.obj_floor.as_ref().expect("a floor");
        assert_eq!((floor.columns.len(), floor.terms.len()), (2, 1));
        // -1/e - 9/4 + 0 - 1 in the objective, whose constant the kernel leaves out.
        let least = floor.bound(&spec.global_lo, &spec.global_hi) + floor.offset;
        let exact = -(-1.0f64).exp() - 2.25 - 1.0;
        assert!(least <= exact && exact - least < 1e-5, "{least} {exact}");
    }

    /// Random expansions with inexact coefficients, both functions in exact arithmetic.
    #[test]
    fn the_objective_floor_is_below_the_exact_objective() {
        use num_rational::BigRational as Q;
        let q = |v: f64| Q::from_float(v).unwrap();
        let mut state = 5u64;
        let mut draw = |scale: f64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / f64::from(1u32 << 30) - 1.0) * scale
        };
        let (mut checked, mut inexact) = (0, 0);
        for k in 0..60 {
            // (a x + b)^2 + c (x + d) y + g x, on a box of either sign or both
            let [a, b, c, d, g] = [3.0, 1e4, 0.7, 11.0, 0.3].map(&mut draw);
            let mut e = E::new();
            let [ka, kb, kc, kd, kg] = [a, b, c, d, g].map(|v| e.c(v));
            let ax = e.mul(ka, X);
            let t = e.add(ax, kb);
            let sq = e.pow(t, 2.0);
            let shifted = e.add(X, kd);
            let cs = e.mul(kc, shifted);
            let cross = e.mul(cs, Y);
            let gx = e.mul(kg, X);
            let obj = e.add(sq, cross);
            let obj = e.add(obj, gx);
            let m = e.model(obj, &[]);
            let mut canon = Canon::new(&m, None);
            let id = canon.canon(m.objective, 0).unwrap();
            let (lo, hi) = [(-9.0, 9.0), (0.0, 9.0), (-9.0, 0.0)][k % 3];
            let Some(f) = objective_floor(&canon, id, &[], (1.0, 0.0), (&[lo; 3], &[hi; 3])) else {
                panic!("no floor");
            };
            inexact += usize::from(poly(&canon, id).unwrap().values().any(|c| c.0 < c.1));
            for _ in 0..40 {
                let x = (draw(9.0)).clamp(lo, hi);
                // The bilinear split is tight at y = +-x.
                let y = if draw(1.0) > 0.0 { x } else { -x };
                let (rx, ry) = (q(x), q(y));
                let t = q(a) * &rx + q(b);
                let exact = &t * &t + q(c) * (&rx + q(d)) * &ry + q(g) * &rx;
                let mut floor = q(f.constant);
                for (j, row) in &f.terms {
                    let at = if *j == 0 { &rx } else { &ry };
                    floor += row.iter().rev().fold(q(0.0), |s, v| s * at + q(*v));
                }
                // `y` may leave a one-sided box by its sign; the floor holds inside only.
                if (lo..=hi).contains(&y) {
                    assert!(floor <= exact, "case {k}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000 && inexact > 50, "{checked} {inexact}");
    }

    /// Each lifted column's box holds the exact value of its definition.
    #[test]
    fn a_partial_product_lies_in_its_box() {
        let mut e = E::new();
        let xy = e.mul(X, Y);
        let xyz = e.mul(xy, Z);
        let m = e.model(xyz, &[]);
        let b = build_spatial_spec(&m, &[0.1; 3], &[0.3; 3], None).unwrap();
        let t = b
            .spec
            .blf_terms
            .iter()
            .find(|t| t.a_cols.len() == 1 && t.a_cols[0] < 3 && t.b_cols[0] < 3)
            .unwrap();
        // The error of `0.1 * 0.1`, from one exact product.
        let p = 0.1f64 * 0.1;
        assert!(0.1f64.mul_add(0.1, -p) < 0.0, "rounds up");
        assert!(b.spec.global_lo[t.w] < p);
        let p = 0.3f64 * 0.3;
        assert!(b.spec.global_hi[t.w] >= p + 0.3f64.mul_add(0.3, -p).max(0.0));
    }

    #[test]
    fn a_nan_is_refused_and_never_an_empty_range() {
        let nan = f64::NAN;
        assert_eq!(iv_mul((nan, 1.0), (0.0, 2.0)), EVERYTHING);
        assert_eq!(
            iv_add((f64::NEG_INFINITY, 1.0), (f64::INFINITY, 1.0)),
            EVERYTHING
        );
        let mut e = E::new();
        let huge = e.c(1e308);
        let ten = e.c(10.0);
        let inf = e.mul(huge, ten);
        let t = e.add(X, inf);
        let t = e.op(BinOp::Sub, t, inf);
        let obj = e.pow(t, 2.0);
        let m = e.model(obj, &[]);
        let r = build_spatial_spec(&m, &[-2.0; 3], &[3.0; 3], None);
        assert_eq!(r.unwrap_err().kind, RefusalKind::NonFinite);
    }

    #[test]
    fn a_one_variable_argument_tightens_the_box() {
        let mut e = E::new();
        // (x^3)^(1/3), (6 - 3 y)^0.5, z^2 raised to 0.5: only the last says nothing
        let c = e.pow(X, 3.0);
        let a = e.pow(c, 1.0 / 3.0);
        let (six, three) = (e.c(6.0), e.c(3.0));
        let y3 = e.mul(three, Y);
        let t = e.op(BinOp::Sub, six, y3);
        let b = e.pow(t, 0.5);
        let s = e.pow(Z, 2.0);
        let r = e.pow(s, 0.5);
        let obj = e.add(a, b);
        let obj = e.add(obj, r);
        let m = e.model(obj, &[]);
        let (mut lo, mut hi) = ([-2.0; 3], [3.0; 3]);
        domain_box(&m, &mut lo, &mut hi);
        assert_eq!((lo, hi), ([0.0, -2.0, -2.0], [3.0, 2.0, 3.0]));
    }
}
