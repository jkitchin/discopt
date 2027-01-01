//! Expression IR — arena-allocated DAG for MINLP expressions.
//!
//! Mirrors the Python expression hierarchy in `python/discopt/modeling/core.py`.
//! Each expression node is stored in an [`ExprArena`] and referenced by
//! an [`ExprId`] (lightweight index). The arena provides O(1) lookup
//! and guaranteed memory locality for tree-walking passes.

use crate::clock::{past, Instant};
use crate::lp::roundoff::add_prod_err;
use std::fmt;

// ─────────────────────────────────────────────────────────────
// Expression identifiers and node types
// ─────────────────────────────────────────────────────────────

/// Index into the [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExprId(pub usize);

impl fmt::Display for ExprId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}

/// Binary arithmetic operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    /// Addition (`left + right`).
    Add,
    /// Subtraction (`left - right`).
    Sub,
    /// Multiplication (`left * right`).
    Mul,
    /// Division (`left / right`).
    Div,
    /// Exponentiation (`left ^ right`).
    Pow,
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Absolute value (`|x|`).
    Abs,
}

/// Named mathematical functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathFunc {
    /// Exponential function (`e^x`).
    Exp,
    /// Natural logarithm (`ln(x)`).
    Log,
    /// Base-2 logarithm.
    Log2,
    /// Base-10 logarithm.
    Log10,
    /// Square root.
    Sqrt,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Arctangent.
    Atan,
    /// The angle `atan2(y, x)` of the point `(x, y)`, from `-pi` to `pi` and 0 at the origin.
    /// It jumps where `y = 0` and `x < 0`. Takes exactly two arguments, `y` first.
    Atan2,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Inverse sine (arcsine).
    Asin,
    /// Inverse cosine (arccosine).
    Acos,
    /// Hyperbolic tangent.
    Tanh,
    /// Absolute value.
    Abs,
    /// Sign function (-1, 0, or 1).
    Sign,
    /// Minimum of arguments.
    Min,
    /// Maximum of arguments.
    Max,
    /// Product of arguments.
    Prod,
    /// L2 norm.
    Norm2,
    /// Inverse hyperbolic sine (`asinh(x) = ln(x + sqrt(x^2 + 1))`).
    Asinh,
    /// Inverse hyperbolic cosine (`acosh(x) = ln(x + sqrt(x^2 - 1))`, x >= 1).
    Acosh,
    /// Inverse hyperbolic tangent (`atanh(x) = 0.5 ln((1+x)/(1-x))`, |x| < 1).
    Atanh,
    /// Gauss error function.
    Erf,
    /// A function the caller supplies (#2610).
    Custom(crate::operator::OperatorId),
    /// Natural log of one plus the argument (`log1p(x) = ln(1 + x)`).
    Log1p,
    /// Exponential minus one (`expm1(x) = e^x - 1`), without the cancellation
    /// near `x = 0` that `exp(x) - 1` suffers (#2780).
    Expm1,
    /// Logistic sigmoid (`sigmoid(x) = 1 / (1 + e^{-x})`).
    Sigmoid,
    /// Softplus (`softplus(x) = ln(1 + e^x)`).
    Softplus,
    /// Distribution function of the standard normal distribution
    /// (`norm_cdf(x) = (1 + erf(x / sqrt(2))) / 2`), to full precision also where it is small.
    NormCdf,
    /// The natural logarithm of `norm_cdf(x)`, which has a value for every `x`.
    LogNormCdf,
    /// `sign(x) |x|^p` for a constant `p > 0`, not 1.
    SignedPower(crate::signed_power::SignedPower),
    /// Negative-entropy term (`entropy(x) = x*ln(x)`), extended by continuity to
    /// `entropy(0) = 0`. Convex on `[0, inf)`, minimized at `x = 1/e` with value
    /// `-1/e`. Undefined for `x < 0`.
    Entropy,
    /// Relative entropy (`centropy(x, y) = x*ln(x/y)`, GAMS' intrinsic), with
    /// the `x -> 0+` limit `0`. Jointly convex on `x >= 0, y > 0`, decreasing in
    /// `y`. Undefined for `x < 0` or `y <= 0`. Takes exactly two arguments.
    Centropy,
    /// L1 norm (sum of absolute values).
    Norm1,
    /// L-infinity norm (maximum absolute value).
    NormInf,
    /// General p-norm `(Σ |x_i|^p)^{1/p}` for an integer order `p >= 1`
    /// (orders 1 and 2 use the dedicated `Norm1` / `Norm2` variants).
    NormP(u32),
}

/// `x*ln(x)` with the argument floored at [`XLOG_FLOOR`].
///
/// The floor is not a numerical nicety, it is the contract stated on
/// [`MathFunc::Entropy`] and on `dm.xlogx`: the value at `x = 0` is the limit
/// `0`, and the slope there is reported as the large finite `ln(1e-300)` rather
/// than the true `-inf`, so a box pinned at `[0, 0]` cannot push a non-finite
/// into a bound. It matches `_relax/dag_compiler.py` (`jnp.maximum(x, 1e-300)`)
/// and `_nl_expr_compiler._XLOG_FLOOR` exactly, so the Rust and Python
/// evaluators agree pointwise.
///
/// `x < 0` is outside the domain; it returns NaN rather than the clamp's
/// spurious positive value, so a caller that reaches it sees it.
pub fn xlogx(x: f64) -> f64 {
    if x < 0.0 {
        f64::NAN
    } else {
        x * x.max(XLOG_FLOOR).ln()
    }
}

/// The smaller of two values, NaN if one is: a function outside its domain has no value,
/// where `f64::min` would give the other one.
fn least(a: f64, b: f64) -> f64 {
    if a.is_nan() || a <= b {
        a
    } else {
        b
    }
}

/// The larger of two values, NaN if one is.
fn most(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b {
        a
    } else {
        b
    }
}

/// -1, 0 or 1, and NaN of NaN.
fn sign(v: f64) -> f64 {
    if v == 0.0 || v.is_nan() {
        v.abs()
    } else {
        v.signum()
    }
}

/// Logistic `1 / (1 + e^{-x})`, accurate in both tails. `0.5 + 0.5*tanh(x/2)`
/// cancels for `x < 0`: it returned exactly 0 at `x = -40`, where the value is
/// 4.2e-18 (#2780). The negative side is `e^x / (1 + e^x)`, as on the AD tape.
pub fn sigmoid(x: f64) -> f64 {
    if x < 0.0 {
        let t = x.exp();
        t / (1.0 + t)
    } else {
        0.5 + 0.5 * (0.5 * x).tanh()
    }
}

/// `x*ln(x/y)` with the numerator floored at [`XLOG_FLOOR`] -- the same
/// formula as `_relax/dag_compiler.py` (`x * log(max(x, 1e-300) / y)`), so the
/// Rust and Python evaluators agree pointwise, and the same contract as
/// [`xlogx`]: `centropy(0, y) = 0`. Outside the domain (`x < 0` or `y <= 0`)
/// it returns NaN.
pub fn centropy(x: f64, y: f64) -> f64 {
    if x < 0.0 || y.is_nan() || y <= 0.0 {
        f64::NAN
    } else {
        x * (x.max(XLOG_FLOOR) / y).ln()
    }
}

/// The angle of the point `(x, y)`, from `-pi` to `pi` and 0 at the origin. As the numbers 0 and
/// -0 are the same, `-0` is taken for 0, where [`f64::atan2`] has the other end of the jump.
pub fn atan2(y: f64, x: f64) -> f64 {
    (y + 0.0).atan2(x + 0.0)
}

/// Argument floor for [`xlogx`]; matches `_nl_expr_compiler._XLOG_FLOOR`.
pub const XLOG_FLOOR: f64 = 1e-300;

/// One axis of a generalized index: either a scalar position or a slice.
///
/// Slices use Python semantics: `start`, `stop`, `step` may be `None` to mean
/// "default for the direction of `step`", and negative values are interpreted
/// relative to the axis length. A step of zero is rejected at construction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IndexElem {
    /// A scalar index along this axis (e.g. `i` in `x[i, :]`).
    Scalar(usize),
    /// A slice along this axis. `Slice { start: None, stop: None, step: None }`
    /// represents the full slice (`:`).
    Slice {
        /// Inclusive start (Python-relative; negatives count from the end).
        start: Option<isize>,
        /// Exclusive stop.
        stop: Option<isize>,
        /// Stride. `None` means 1; must be non-zero.
        step: Option<isize>,
    },
    /// numpy's `np.newaxis` / `None` (e.g. the `None` in `x[:, None]`): inserts
    /// a length-1 axis into the result at this position and consumes **no**
    /// axis of the base. It selects nothing, so the elements an index picks --
    /// and their row-major order -- are exactly those of the same spec with every
    /// `NewAxis` removed; only the result's shape differs (see
    /// [`IndexSpec::base_elems`]). Collocation emits it for piecewise-constant
    /// controls (`u[:, None]` broadcasting over collocation points); before it
    /// existed the whole model failed to convert (#1516).
    NewAxis,
    /// numpy's `...` (`Ellipsis`): as many full slices as the base axes not
    /// addressed by the other elements. Kept symbolic rather than expanded at
    /// conversion because the base's rank is not always known there -- a
    /// trainable network squeezes its output with `h[..., 0]` where `h` is a
    /// matmul whose shape the modelling layer does not track (#1516). Every
    /// consumer resolves it against the base shape it already holds, through
    /// [`IndexSpec::base_elems`]. At most one per spec.
    Ellipsis,
}

impl IndexElem {
    /// The full-axis slice (`:`).
    pub const FULL: IndexElem = IndexElem::Slice {
        start: None,
        stop: None,
        step: None,
    };
}

/// Indexing specification for array access.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IndexSpec {
    /// Single scalar index: `x[i]`
    Scalar(usize),
    /// Tuple of scalar indices: `x[i, j]`
    Tuple(Vec<usize>),
    /// Mixed scalar/slice indexing: `x[i, :]`, `x[:, j]`, etc. The result is
    /// array-valued unless every element is `Scalar`.
    Multi(Vec<IndexElem>),
    /// Any other numpy index: an integer array, a list or a mask (`x[[0, 2]]`,
    /// `X[[0, 1], [2, 0]]`). Always array-valued.
    Gather {
        /// The row-major slot in the base of each element of the result, in row-major order.
        slots: Vec<usize>,
        /// The shape of the result.
        shape: Vec<usize>,
    },
}

impl IndexSpec {
    /// The elements of this spec as seen by a base of rank `rank`: one per base
    /// axis the index addresses, in order, containing only `Scalar` and `Slice`.
    ///
    /// An [`IndexElem::Ellipsis`] is replaced by the full slices it stands for
    /// and every [`IndexElem::NewAxis`] is dropped. Element *selection* (which
    /// base elements, in which order) depends only on these: a `NewAxis` inserts
    /// a length-1 output axis, which changes the result's shape but neither the
    /// selected elements nor their row-major order. Every consumer that maps an
    /// index to base positions must go through this, so a `NewAxis` is never
    /// mistaken for a base axis and an `Ellipsis` never for one axis.
    ///
    /// Unindexed trailing axes are NOT padded here (callers differ in whether
    /// they want them), and an arity above `rank` is returned as-is for the
    /// caller to refuse.
    ///
    /// # Panics
    ///
    /// On a `Gather`, which does not go axis by axis: callers read its slots.
    pub fn base_elems(&self, rank: usize) -> Vec<IndexElem> {
        match self {
            IndexSpec::Scalar(i) => vec![IndexElem::Scalar(*i)],
            IndexSpec::Tuple(v) => v.iter().map(|i| IndexElem::Scalar(*i)).collect(),
            IndexSpec::Multi(v) => {
                let addressed = v
                    .iter()
                    .filter(|e| matches!(e, IndexElem::Scalar(_) | IndexElem::Slice { .. }))
                    .count();
                let mut out = Vec::with_capacity(rank.max(addressed));
                for e in v {
                    match e {
                        IndexElem::NewAxis => {}
                        IndexElem::Ellipsis => {
                            for _ in 0..rank.saturating_sub(addressed) {
                                out.push(IndexElem::FULL);
                            }
                        }
                        other => out.push(other.clone()),
                    }
                }
                out
            }
            IndexSpec::Gather { .. } => unreachable!("a gather has no index per axis"),
        }
    }
}

/// A single node in the expression DAG.
#[derive(Debug, Clone)]
pub enum ExprNode {
    /// Scalar constant.
    Constant(f64),
    /// Dense constant array (flat data + shape).
    ConstantArray(Vec<f64>, Vec<usize>),
    /// Decision variable.
    Variable {
        /// Variable name.
        name: String,
        /// Index in the variables list.
        index: usize,
        /// Total number of scalar elements.
        size: usize,
        /// Shape of the variable (empty for scalars).
        shape: Vec<usize>,
    },
    /// Parameter (fixed per solve, differentiable).
    Parameter {
        /// Parameter name.
        name: String,
        /// Flat parameter values.
        value: Vec<f64>,
        /// Shape of the parameter (empty for scalars).
        shape: Vec<usize>,
    },
    /// Binary arithmetic: left op right.
    BinaryOp {
        /// The binary operator.
        op: BinOp,
        /// Left operand.
        left: ExprId,
        /// Right operand.
        right: ExprId,
    },
    /// Unary operation.
    UnaryOp {
        /// The unary operator.
        op: UnOp,
        /// The operand expression.
        operand: ExprId,
    },
    /// Named function call (exp, log, sin, ...).
    FunctionCall {
        /// The mathematical function.
        func: MathFunc,
        /// Function arguments.
        args: Vec<ExprId>,
    },
    /// Indexing into an array expression.
    Index {
        /// The base array expression.
        base: ExprId,
        /// The index specification.
        index: IndexSpec,
    },
    /// Matrix multiply: left @ right.
    MatMul {
        /// Left matrix operand.
        left: ExprId,
        /// Right matrix operand.
        right: ExprId,
    },
    /// Sum over an expression (optionally along an axis).
    Sum {
        /// The expression to sum.
        operand: ExprId,
        /// Optional axis to sum along (`None` for full reduction).
        axis: Option<usize>,
    },
    /// Sum of a list of terms.
    SumOver {
        /// The terms to sum.
        terms: Vec<ExprId>,
    },
}

// ─────────────────────────────────────────────────────────────
// Arena
// ─────────────────────────────────────────────────────────────

/// Content-addressed structural key for hash-consing (CSE) of arena nodes.
///
/// Two nodes with equal [`StructuralKey`]s are *structurally identical*: same
/// operator, same operand [`ExprId`]s (in order — commutative operands are **not**
/// reordered, so `a+b` and `b+a` intern separately; correctness over completeness),
/// and same literal payload. Interning a node whose key already exists returns the
/// existing id, which is sound because arena evaluation is a pure function of node
/// structure + operand ids (see [`ExprArena::evaluate`]). Scalar constants are keyed
/// by their exact IEEE-754 bit pattern (`f64::to_bits`) so `0.0`/`-0.0` and any NaN
/// bit patterns never falsely merge. Different shapes/types never share a key.
///
/// The key *borrows* from its node (#2293). The intern table used to own one key
/// per node -- 72 B, plus a heap copy of every operand list, index spec and
/// parameter value -- and at 2.06M nodes (#2293's 229,376 nonlinear rows) that
/// table was ~340 MiB, the peak of the whole evaluator build. The table now holds
/// only each key's 64-bit hash and the node's id (see [`InternTable`]), and a key
/// is rebuilt from the arena node, without allocating, whenever two hashes meet.
#[derive(Debug, PartialEq, Eq, Hash)]
enum StructuralKey<'a> {
    Constant(u64),
    ConstantArray(F64Bits<'a>, &'a [usize]),
    /// Variable identity is its block index (name is metadata, not identity).
    Variable(usize),
    /// Parameter identity is (name, value bits, shape).
    Parameter(&'a str, F64Bits<'a>, &'a [usize]),
    BinaryOp(BinOp, ExprId, ExprId),
    UnaryOp(UnOp, ExprId),
    FunctionCall(MathFunc, &'a [ExprId]),
    Index(ExprId, &'a IndexSpec),
    MatMul(ExprId, ExprId),
    Sum(ExprId, Option<usize>),
    SumOver(&'a [ExprId]),
}

/// A float slice compared and hashed by IEEE-754 bit pattern, element by element:
/// exactly the `Vec<u64>` of `to_bits` the owned key used to hold, without the copy.
#[derive(Debug)]
struct F64Bits<'a>(&'a [f64]);

impl PartialEq for F64Bits<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for F64Bits<'_> {}

impl std::hash::Hash for F64Bits<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.len());
        for v in self.0 {
            state.write_u64(v.to_bits());
        }
    }
}

impl<'a> StructuralKey<'a> {
    /// Derive the structural key for a node. All operand ids referenced are the
    /// (already-interned) child ids, so equal keys imply semantic equivalence.
    fn of(node: &'a ExprNode) -> Self {
        match node {
            ExprNode::Constant(v) => StructuralKey::Constant(v.to_bits()),
            ExprNode::ConstantArray(data, shape) => {
                StructuralKey::ConstantArray(F64Bits(data), shape)
            }
            ExprNode::Variable { index, .. } => StructuralKey::Variable(*index),
            ExprNode::Parameter { name, value, shape } => {
                StructuralKey::Parameter(name, F64Bits(value), shape)
            }
            ExprNode::BinaryOp { op, left, right } => StructuralKey::BinaryOp(*op, *left, *right),
            ExprNode::UnaryOp { op, operand } => StructuralKey::UnaryOp(*op, *operand),
            ExprNode::FunctionCall { func, args } => StructuralKey::FunctionCall(*func, args),
            ExprNode::Index { base, index } => StructuralKey::Index(*base, index),
            ExprNode::MatMul { left, right } => StructuralKey::MatMul(*left, *right),
            ExprNode::Sum { operand, axis } => StructuralKey::Sum(*operand, *axis),
            ExprNode::SumOver { terms } => StructuralKey::SumOver(terms),
        }
    }

    /// The key's 64-bit hash. `DefaultHasher::new()` has fixed keys, so this is a
    /// pure function of the key; nothing depends on its value beyond bucketing.
    fn hash64(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

/// A `u64` that is already a hash, used as a map key as it is.
#[derive(Default)]
struct PrehashedHasher(u64);

impl std::hash::Hasher for PrehashedHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        // Only `write_u64` is reached (the key type is `u64`); fold anything else
        // in rather than drop it, so a misuse degrades bucketing, not correctness.
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

type PrehashedMap<V> =
    std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<PrehashedHasher>>;

/// A cheap hash for the column indices that key a [`QuadForm`]: most of the time spent on
/// a dense form went to the default one. The indices are the model's own, so its
/// protection against chosen keys is not needed.
#[derive(Debug, Default, Clone, Copy)]
pub struct ColumnHasher(u64);

impl std::hash::Hasher for ColumnHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, v: u64) {
        // Both halves of the product by an odd constant (2^64 / the golden ratio), so that
        // every bit of the key reaches the low bits, which choose the bucket.
        let wide = u128::from(self.0 ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = (wide as u64) ^ ((wide >> 64) as u64);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

/// Coefficients by column, or by pair of columns, as [`QuadForm`] keeps them.
pub type Coefficients<K> =
    std::collections::HashMap<K, f64, std::hash::BuildHasherDefault<ColumnHasher>>;

/// Degrees by node, as [`ExprArena::max_degree`] keeps them.
type Degrees = std::collections::HashMap<usize, usize, std::hash::BuildHasherDefault<ColumnHasher>>;

/// The intern table: structural-key hash -> id of the first node with that key.
///
/// 16 B a bucket instead of the 80 B (plus heap) of an owned `(key, id)` pair
/// (#2293). Equality is decided by [`StructuralKey`] equality between the probe
/// and the stored node, so two different structures that share a 64-bit hash are
/// never merged: the second goes to `collisions`, which is otherwise empty.
/// A hash enters `collisions` only while `first` already holds it, and nothing is
/// ever removed, so a hash absent from `first` is absent from both.
#[derive(Debug, Clone, Default)]
struct InternTable {
    first: PrehashedMap<ExprId>,
    collisions: PrehashedMap<Vec<ExprId>>,
}

impl InternTable {
    fn with_capacity(n: usize) -> Self {
        Self {
            first: PrehashedMap::with_capacity_and_hasher(n, Default::default()),
            collisions: PrehashedMap::default(),
        }
    }

    /// The id of an arena node structurally equal to `key`, if one is recorded.
    fn get(&self, nodes: &[ExprNode], h: u64, key: &StructuralKey<'_>) -> Option<ExprId> {
        let &id = self.first.get(&h)?;
        if StructuralKey::of(&nodes[id.0]) == *key {
            return Some(id);
        }
        self.collisions
            .get(&h)?
            .iter()
            .copied()
            .find(|id| StructuralKey::of(&nodes[id.0]) == *key)
    }

    /// Record `id` under `h`; the caller has checked no equal node is recorded.
    fn insert(&mut self, h: u64, id: ExprId) {
        match self.first.entry(h) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(id);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                self.collisions.entry(h).or_default().push(id);
            }
        }
    }
}

/// Arena allocator for expression nodes.
///
/// All nodes live here; everything else holds [`ExprId`] handles.
///
/// Hash-consing (CSE): when interning is enabled via [`ExprArena::enable_interning`],
/// [`ExprArena::intern`] deduplicates structurally-identical nodes so that building the
/// same subexpression twice returns the same [`ExprId`]. The raw [`ExprArena::add`] is
/// **unchanged** — it always appends a fresh node — so post-construction passes
/// (presolve, reformulation) that rely on fresh-node semantics are unaffected.
#[derive(Debug, Clone)]
pub struct ExprArena {
    nodes: Vec<ExprNode>,
    /// Content-address → existing id, populated only while interning is enabled.
    /// Keyed lookup only (never iterated on an ordering-sensitive path), so
    /// node-id assignment stays deterministic and byte-reproducible.
    intern: Option<InternTable>,
    /// Memo of [`ExprArena::var_offset_map`] (#1712).
    var_offsets: VarOffsetCache,
}

/// [`ExprArena::var_offset_map`], memoized against the arena length (#1712).
///
/// The map is a pure function of the arena's `Variable` nodes, and the arena is
/// append-only (`add` is its only mutator; no node is ever rewritten in place),
/// so an unchanged `len()` means an unchanged map. Without it every
/// `quadratic_form` call rescanned the WHOLE arena: extracting a 600-row LP whose
/// arena holds ~800k nodes cost 2.6 s in that scan alone, O(rows x arena).
///
/// A clone starts empty rather than sharing: correctness never depends on the
/// memo, which is rebuilt on first use.
#[derive(Default)]
struct VarOffsetCache(std::sync::Mutex<Option<(usize, VarOffsets)>>);

/// Variable index -> flat column offset, as [`ExprArena::var_offset_map`] returns it.
type VarOffsets = std::sync::Arc<std::collections::HashMap<usize, usize>>;

impl Clone for VarOffsetCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for VarOffsetCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("VarOffsetCache")
    }
}

impl Default for ExprArena {
    fn default() -> Self {
        Self::new()
    }
}

impl ExprArena {
    /// Create an empty arena.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            intern: None,
            var_offsets: VarOffsetCache::default(),
        }
    }

    /// Create an arena with pre-allocated capacity.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            intern: None,
            var_offsets: VarOffsetCache::default(),
        }
    }

    /// Enable content-addressed hash-consing for subsequent [`ExprArena::intern`]
    /// calls. Seeds the intern table from any nodes already present so that
    /// interning a node equal to a pre-existing one returns that existing id.
    /// Idempotent. Interning is a *construction-time* optimization; disable it
    /// (or simply stop calling `intern`) before mutating passes that append nodes
    /// they intend to keep distinct.
    pub fn enable_interning(&mut self) {
        if self.intern.is_some() {
            return;
        }
        let mut table = InternTable::with_capacity(self.nodes.len());
        // First occurrence of each structural key wins (lowest id), matching the
        // append order and keeping the mapping deterministic.
        for (i, node) in self.nodes.iter().enumerate() {
            let key = StructuralKey::of(node);
            let h = key.hash64();
            if table.get(&self.nodes, h, &key).is_none() {
                table.insert(h, ExprId(i));
            }
        }
        self.intern = Some(table);
    }

    /// Disable hash-consing. Subsequent [`ExprArena::intern`] calls append like
    /// [`ExprArena::add`]. Existing node ids are untouched.
    pub fn disable_interning(&mut self) {
        self.intern = None;
    }

    /// Whether hash-consing is currently enabled.
    pub fn interning_enabled(&self) -> bool {
        self.intern.is_some()
    }

    /// Insert a node and return its id.
    pub fn add(&mut self, node: ExprNode) -> ExprId {
        let id = ExprId(self.nodes.len());
        self.nodes.push(node);
        id
    }

    /// Content-addressed insert: if interning is enabled and a structurally
    /// identical node already exists, returns its existing id without appending;
    /// otherwise appends (via [`ExprArena::add`]) and records the mapping. With
    /// interning disabled this is exactly [`ExprArena::add`].
    ///
    /// Semantic-preserving by construction: two nodes share an id only when their
    /// [`StructuralKey`]s are equal, i.e. same op, same operand ids, and same literal
    /// payload/shape — so the deduped node evaluates identically to the duplicate it
    /// replaces (both are pure functions of the same structure). Operands are assumed
    /// to already be interned; the caller (a bottom-up build) guarantees this.
    pub fn intern(&mut self, node: ExprNode) -> ExprId {
        if let Some(table) = &self.intern {
            let key = StructuralKey::of(&node);
            let h = key.hash64();
            if let Some(id) = table.get(&self.nodes, h, &key) {
                return id;
            }
            let id = self.add(node);
            if let Some(table) = &mut self.intern {
                table.insert(h, id);
            }
            id
        } else {
            self.add(node)
        }
    }

    /// Retrieve a node by id.
    ///
    /// # Panics
    /// Panics if the id is out of bounds.
    pub fn get(&self, id: ExprId) -> &ExprNode {
        &self.nodes[id.0]
    }

    /// Number of nodes in the arena.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the arena is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

// ─────────────────────────────────────────────────────────────
// Model representation
// ─────────────────────────────────────────────────────────────

/// Optimization direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectiveSense {
    /// Minimize the objective function.
    Minimize,
    /// Maximize the objective function.
    Maximize,
}

/// Constraint comparison sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintSense {
    /// Less-than-or-equal (`<=`).
    Le,
    /// Equality (`==`).
    Eq,
    /// Greater-than-or-equal (`>=`).
    Ge,
}

/// Variable domain type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarType {
    /// Real-valued continuous variable.
    Continuous,
    /// Binary variable (0 or 1).
    Binary,
    /// General integer variable.
    Integer,
}

/// Metadata for one decision variable block.
#[derive(Debug, Clone)]
pub struct VarInfo {
    /// Variable name.
    pub name: String,
    /// Domain type (continuous, binary, or integer).
    pub var_type: VarType,
    /// Position in the flat variable vector.
    pub offset: usize,
    /// Total number of scalar elements.
    pub size: usize,
    /// Shape of the variable (empty for scalars).
    pub shape: Vec<usize>,
    /// Element-wise lower bounds.
    pub lb: Vec<f64>,
    /// Element-wise upper bounds.
    pub ub: Vec<f64>,
}

/// A single constraint: body sense rhs.
#[derive(Debug, Clone)]
pub struct ConstraintRepr {
    /// Expression for the constraint left-hand side.
    pub body: ExprId,
    /// Comparison sense (<=, ==, >=).
    pub sense: ConstraintSense,
    /// Right-hand side constant.
    pub rhs: f64,
    /// Optional constraint name.
    pub name: Option<String>,
}

/// A complementarity relation recovered from an AMPL `.nl` file.
///
/// Represents `body ⊥ x[var_index]`: the constraint body expression is
/// complementary to the variable at `var_index` (0-based). This is *not* a field
/// of [`ModelRepr`] — the parser threads it out separately (see
/// [`crate::nl_parser::parse_nl_with_complementarity`]) so the ubiquitous
/// `ModelRepr` struct literal stays untouched — and it references arena nodes
/// owned by the accompanying `ModelRepr`.
///
/// `flag` is the raw type-5 bound flag from the `.nl` `r` segment, with AMPL MP
/// `ComplInfo` semantics (`include/mp/nl-reader.h`): bit 0 (`INF_UB`) set ⇒ the
/// variable has a finite lower bound, so the body's upper bound is `+inf`; bit 1
/// (`INF_LB`) set ⇒ the variable has a finite upper bound, so the body's lower
/// bound is `-inf`. The relation is `body ⊥ x ∈ [lb, ub]`, complementary to the
/// variable's *bound*; the standard MPEC form `0 <= body ⊥ x >= 0` is `flag == 1`
/// (#2056 — this comment used to state the two bits swapped).
#[derive(Debug, Clone)]
pub struct ComplementarityRepr {
    /// Arena id of the constraint body `f` complementary to the variable.
    pub body: ExprId,
    /// 0-based index of the complementary variable.
    pub var_index: usize,
    /// Raw type-5 bound flag (AMPL MP `ComplInfo` bit semantics; see struct docs).
    pub flag: usize,
}

/// Complete model representation in Rust.
#[derive(Debug, Clone)]
pub struct ModelRepr {
    /// Expression arena holding all nodes.
    pub arena: ExprArena,
    /// Root expression id for the objective function.
    pub objective: ExprId,
    /// Minimize or maximize.
    pub objective_sense: ObjectiveSense,
    /// List of constraints.
    pub constraints: Vec<ConstraintRepr>,
    /// Variable metadata blocks.
    pub variables: Vec<VarInfo>,
    /// Total number of scalar variables (sum of all var sizes).
    pub n_vars: usize,
}

// ─────────────────────────────────────────────────────────────
// ModelBuilder — fast construction without Python expression objects
// ─────────────────────────────────────────────────────────────

/// Incremental model builder for fast construction of linear/quadratic
/// models without Python expression objects. Builds directly into the
/// Rust ExprArena.
pub struct ModelBuilder {
    /// Expression arena holding all nodes.
    pub arena: ExprArena,
    /// Variable metadata blocks.
    pub variables: Vec<VarInfo>,
    /// Constraints built so far.
    pub constraints: Vec<ConstraintRepr>,
    /// Objective expression (if set).
    pub objective: Option<ExprId>,
    /// Optimization direction.
    pub objective_sense: ObjectiveSense,
    /// Total number of scalar variables.
    pub n_vars: usize,
    /// Block index → ExprId of the Variable node in the arena.
    pub var_expr_ids: Vec<ExprId>,
    /// Cache of Index nodes: (var_block_idx, column) → ExprId.
    index_cache: std::collections::HashMap<(usize, usize), ExprId>,
}

impl Default for ModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelBuilder {
    /// Create an empty builder.
    pub fn new() -> Self {
        Self {
            arena: ExprArena::new(),
            variables: Vec::new(),
            constraints: Vec::new(),
            objective: None,
            objective_sense: ObjectiveSense::Minimize,
            n_vars: 0,
            var_expr_ids: Vec::new(),
            index_cache: std::collections::HashMap::new(),
        }
    }

    /// Register a variable block. Returns the block index.
    pub fn add_variable(
        &mut self,
        name: String,
        var_type: VarType,
        shape: Vec<usize>,
        lb: Vec<f64>,
        ub: Vec<f64>,
    ) -> usize {
        let size: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };
        let offset = self.n_vars;
        let block_idx = self.variables.len();

        self.variables.push(VarInfo {
            name: name.clone(),
            var_type,
            offset,
            size,
            shape: shape.clone(),
            lb,
            ub,
        });

        let expr_id = self.arena.add(ExprNode::Variable {
            name,
            index: block_idx,
            size,
            shape,
        });
        self.var_expr_ids.push(expr_id);

        self.n_vars += size;
        block_idx
    }

    /// Get or create the Index node of flat column `col` of a variable block,
    /// caching to avoid duplicates (full-arity index on a rank >= 2 block). A scalar
    /// block has no axis to index and is its variable node, as in an expression.
    fn get_index_node(&mut self, var_block_idx: usize, col: usize) -> ExprId {
        if self.variables[var_block_idx].shape.is_empty() {
            return self.var_expr_ids[var_block_idx];
        }
        let key = (var_block_idx, col);
        if let Some(&id) = self.index_cache.get(&key) {
            return id;
        }
        let var_id = self.var_expr_ids[var_block_idx];
        // `col` is a FLAT column within the block. A bare `Scalar(col)` names that
        // element only on a rank <= 1 variable: on a 2-D or higher one it is the
        // numpy sub-array `X[col]` (`index_spec_collect_flat`), so write the
        // full-arity index there. Writing `Scalar(col)` for every shape misread
        // each fast-API element of a 2-D variable once a short integer index got
        // numpy semantics: an LP built with `add_linear_constraints(A, X, ...)` on
        // `X` of shape (2, 3) returned `feasible` 35.96 instead of `optimal` 27.06.
        let shape = &self.variables[var_block_idx].shape;
        let index = if shape.len() <= 1 {
            IndexSpec::Scalar(col)
        } else {
            let mut rem = col;
            let mut idx = vec![0usize; shape.len()];
            for (k, &d) in shape.iter().enumerate().rev() {
                idx[k] = rem % d;
                rem /= d;
            }
            IndexSpec::Tuple(idx)
        };
        let id = self.arena.add(ExprNode::Index {
            base: var_id,
            index,
        });
        self.index_cache.insert(key, id);
        id
    }

    /// Add linear constraints from CSR sparse data: A[row] @ x[var_idx] sense rhs[row].
    ///
    /// # Arguments
    /// * `indptr` — CSR row pointer array, length m+1
    /// * `indices` — CSR column indices
    /// * `data` — CSR nonzero values
    /// * `var_idx` — Variable block index
    /// * `sense` — Constraint sense (Le, Eq, Ge)
    /// * `rhs` — Right-hand side vector, length m
    /// * `name_prefix` — Optional name prefix for constraints
    #[allow(clippy::too_many_arguments)]
    pub fn add_linear_constraints_csr(
        &mut self,
        indptr: &[usize],
        indices: &[usize],
        data: &[f64],
        var_idx: usize,
        sense: ConstraintSense,
        rhs: &[f64],
        name_prefix: Option<&str>,
    ) {
        let m = indptr.len() - 1; // number of rows

        // Pre-allocate arena capacity: each nonzero needs a Constant + Mul node,
        // each row needs a SumOver node.
        let nnz = data.len();
        self.arena.reserve(nnz * 2 + m);

        for row in 0..m {
            let row_start = indptr[row];
            let row_end = indptr[row + 1];

            let body = if row_start == row_end {
                // Empty row → constant 0
                self.arena.add(ExprNode::Constant(0.0))
            } else {
                let mut terms = Vec::with_capacity(row_end - row_start);
                for k in row_start..row_end {
                    let col = indices[k];
                    let val = data[k];

                    let idx_node = self.get_index_node(var_idx, col);

                    if val == 1.0 {
                        // Coefficient is exactly 1.0, skip multiplication (#1813)
                        terms.push(idx_node);
                    } else {
                        let const_node = self.arena.add(ExprNode::Constant(val));
                        let mul_node = self.arena.add(ExprNode::BinaryOp {
                            op: BinOp::Mul,
                            left: const_node,
                            right: idx_node,
                        });
                        terms.push(mul_node);
                    }
                }

                if terms.len() == 1 {
                    terms[0]
                } else {
                    self.arena.add(ExprNode::SumOver { terms })
                }
            };

            let name = name_prefix.map(|p| format!("{}_{}", p, row));
            self.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs: rhs[row],
                name,
            });
        }
    }

    /// Add linear constraints from CSR data whose columns may belong to different
    /// variable blocks: column `k` of the matrix is element `col_local[k]` of block
    /// `col_var[k]`. Otherwise exactly
    /// [`Self::add_linear_constraints_csr`]: one `SumOver` of `coef * x` terms per row
    /// (a coefficient of exactly 1 skips the multiplication), an empty row is the
    /// constant 0.
    #[allow(clippy::too_many_arguments)]
    pub fn add_linear_constraints_cols(
        &mut self,
        indptr: &[usize],
        indices: &[usize],
        data: &[f64],
        col_var: &[usize],
        col_local: &[usize],
        sense: ConstraintSense,
        rhs: &[f64],
        name_prefix: Option<&str>,
    ) {
        assert_eq!(
            col_var.len(),
            col_local.len(),
            "column maps differ in length"
        );
        let m = indptr.len() - 1;
        self.arena.reserve(data.len() * 2 + m);
        for row in 0..m {
            let (row_start, row_end) = (indptr[row], indptr[row + 1]);
            let body = if row_start == row_end {
                self.arena.add(ExprNode::Constant(0.0))
            } else {
                let mut terms = Vec::with_capacity(row_end - row_start);
                for k in row_start..row_end {
                    let (var, local) = (col_var[indices[k]], col_local[indices[k]]);
                    let x = self.get_index_node(var, local);
                    let val = data[k];
                    if val == 1.0 {
                        terms.push(x);
                    } else {
                        let c = self.arena.add(ExprNode::Constant(val));
                        terms.push(self.arena.add(ExprNode::BinaryOp {
                            op: BinOp::Mul,
                            left: c,
                            right: x,
                        }));
                    }
                }
                if terms.len() == 1 {
                    terms[0]
                } else {
                    self.arena.add(ExprNode::SumOver { terms })
                }
            };
            let name = name_prefix.map(|p| format!("{}_{}", p, row));
            self.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs: rhs[row],
                name,
            });
        }
    }

    /// Set a linear objective: c'x + constant.
    pub fn set_linear_objective(
        &mut self,
        c: &[f64],
        var_idx: usize,
        constant: f64,
        sense: ObjectiveSense,
    ) {
        let mut terms = Vec::new();

        for (j, &cj) in c.iter().enumerate() {
            if cj == 0.0 {
                continue;
            }
            let idx_node = self.get_index_node(var_idx, j);
            if cj == 1.0 {
                terms.push(idx_node);
            } else {
                let const_node = self.arena.add(ExprNode::Constant(cj));
                let mul_node = self.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: const_node,
                    right: idx_node,
                });
                terms.push(mul_node);
            }
        }

        let expr = if terms.is_empty() {
            self.arena.add(ExprNode::Constant(constant))
        } else {
            let lin = if terms.len() == 1 {
                terms[0]
            } else {
                self.arena.add(ExprNode::SumOver { terms })
            };
            if constant == 0.0 {
                lin
            } else {
                let c_node = self.arena.add(ExprNode::Constant(constant));
                self.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: lin,
                    right: c_node,
                })
            }
        };

        self.objective = Some(expr);
        self.objective_sense = sense;
    }

    /// Set a quadratic objective: 0.5 x'Qx + c'x + constant.
    ///
    /// Q is provided in CSR format.
    #[allow(clippy::too_many_arguments)]
    pub fn set_quadratic_objective(
        &mut self,
        q_indptr: &[usize],
        q_indices: &[usize],
        q_data: &[f64],
        c: &[f64],
        var_idx: usize,
        constant: f64,
        sense: ObjectiveSense,
    ) {
        let mut terms = Vec::new();

        // Quadratic terms: 0.5 * sum_{i,j} Q[i,j] * x[i] * x[j]
        let n_rows = q_indptr.len() - 1;
        for i in 0..n_rows {
            let row_start = q_indptr[i];
            let row_end = q_indptr[i + 1];
            for k in row_start..row_end {
                let j = q_indices[k];
                let qij = q_data[k];
                // #1813: coefficients are stored exactly as given. Only an exact zero
                // is skipped and only an exact 1.0 drops its multiply; an absolute
                // tolerance here changed the model the solver and the convexity
                // certificate see (a diagonal of 2 - 2^-50 became 2).
                if qij == 0.0 {
                    continue;
                }
                // Only process upper triangle (i <= j) to avoid double-counting
                if i > j {
                    continue;
                }

                let xi = self.get_index_node(var_idx, i);
                let xj = self.get_index_node(var_idx, j);

                let coeff = if i == j { 0.5 * qij } else { qij };
                let prod = self.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: xi,
                    right: xj,
                });
                if coeff == 1.0 {
                    terms.push(prod);
                } else {
                    let c_node = self.arena.add(ExprNode::Constant(coeff));
                    terms.push(self.arena.add(ExprNode::BinaryOp {
                        op: BinOp::Mul,
                        left: c_node,
                        right: prod,
                    }));
                }
            }
        }

        // Linear terms: c'x
        for (j, &cj) in c.iter().enumerate() {
            if cj == 0.0 {
                continue;
            }
            let idx_node = self.get_index_node(var_idx, j);
            if cj == 1.0 {
                terms.push(idx_node);
            } else {
                let const_node = self.arena.add(ExprNode::Constant(cj));
                terms.push(self.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: const_node,
                    right: idx_node,
                }));
            }
        }

        let expr = if terms.is_empty() {
            self.arena.add(ExprNode::Constant(constant))
        } else {
            let body = if terms.len() == 1 {
                terms[0]
            } else {
                self.arena.add(ExprNode::SumOver { terms })
            };
            if constant == 0.0 {
                body
            } else {
                let c_node = self.arena.add(ExprNode::Constant(constant));
                self.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: body,
                    right: c_node,
                })
            }
        };

        self.objective = Some(expr);
        self.objective_sense = sense;
    }

    /// Consume the builder into a ModelRepr.
    ///
    /// Panics if no objective has been set.
    pub fn build(self) -> ModelRepr {
        let objective = self
            .objective
            .expect("ModelBuilder: no objective set. Call set_linear_objective() or set_quadratic_objective().");
        ModelRepr {
            arena: self.arena,
            objective,
            objective_sense: self.objective_sense,
            constraints: self.constraints,
            variables: self.variables,
            n_vars: self.n_vars,
        }
    }
}

impl ExprArena {
    /// Reserve additional capacity in the arena.
    pub fn reserve(&mut self, additional: usize) {
        self.nodes.reserve(additional);
    }
}

// ─────────────────────────────────────────────────────────────
// Structure detection
// ─────────────────────────────────────────────────────────────

impl ExprArena {
    /// Returns `true` if the expression is linear in the variables.
    ///
    /// An expression is linear if it is a sum of (constant * variable)
    /// terms plus a constant offset, with no variable-variable products.
    pub fn is_linear(&self, id: ExprId) -> bool {
        self.max_degree(id) <= 1
    }

    /// Returns `true` if the expression is at most quadratic.
    pub fn is_quadratic(&self, id: ExprId) -> bool {
        self.max_degree(id) <= 2
    }

    /// Returns `true` if the expression is a bilinear product of two
    /// different variables (exactly degree 2 with two distinct variable
    /// factors).
    pub fn is_bilinear(&self, id: ExprId) -> bool {
        match self.get(id) {
            ExprNode::BinaryOp {
                op: BinOp::Mul,
                left,
                right,
            } => {
                let ld = self.max_degree(*left);
                let rd = self.max_degree(*right);
                if ld == 1 && rd == 1 {
                    // Both sides must depend on variables, check they
                    // involve distinct variables.
                    let lv = self.collect_var_indices(*left);
                    let rv = self.collect_var_indices(*right);
                    // Bilinear means they touch at least one variable
                    // each, and at least some variables are different.
                    !lv.is_empty() && !rv.is_empty() && lv != rv
                } else {
                    false
                }
            }
            // A SumOver of bilinear terms is also bilinear-structured.
            ExprNode::SumOver { terms } => terms.iter().all(|t| self.is_bilinear(*t)),
            _ => false,
        }
    }

    // ── Symbolic quadratic-form extraction ────────────────────────────────
    //
    // `is_quadratic` above walks the entire DAG to decide a *degree*, then
    // throws away everything it learned and returns a bool. The Python QP
    // extractor, left with only that bool, recovered the coefficients by
    // finite-difference PROBING -- one full model evaluation per variable
    // *pair*, O(|support|^2) (`_relax/problem_classifier.py`,
    // `_extract_qp_data_from_repr`). Measured over the 150-instance MINLPLib
    // MIQP family (BQP/IQP/MBQP/MIQP): 29 instances need more than 60 s of
    // probing before the search can start, 71,330 s in total, worst case
    // `unitcommit_200_100_1_mod_8` at 28,288 s. That instance's objective DAG
    // has 56,299 nodes and 330,262,150 variable pairs -- the structure is
    // ~5,900x smaller than the space the probe searches.
    //
    // Worse, the probe is not merely slow. Its off-diagonal identity
    // `f(e_i + e_j) - f(e_i) - f(e_j) + f(0)` is a difference of nearly-equal
    // floats, so it loses precision to cancellation: on `chimera_mis-01` the
    // sweep costs 275 s and then fails its own #866 verification (recovers
    // -171.42 against a true -174.09), and all 275 s is discarded.
    //
    // This walk emits the coefficients the degree walk already sees. Every
    // output coefficient is a sum of products of literals that appear in the
    // DAG, so there is no subtractive cancellation and no step size. It is
    // O(nodes), it is iterative (a `.nl` objective is a left-nested chain --
    // 18,499 `+` nodes deep on `unitcommit_200_100_1_mod_8` -- which would
    // blow a recursive walk's stack), and it either succeeds exactly or
    // DECLINES. It never approximates: any form it cannot represent returns
    // `None` and the caller falls back to the existing ladder.
    //
    // The output is the same sparse COO triplet that `set_quadratic_objective`
    // (crates/discopt-python/src/expr_bindings.rs) already accepts in the
    // other direction; this is that function's missing inverse.

    /// Build the flat-offset map for every variable in the arena, in one pass.
    ///
    /// Distinct `index`, sorted, prefix-summed `size`; once, as re-scanning every node per
    /// variable occurrence would be quadratic on a model with many variables.
    fn var_offset_map(&self) -> VarOffsets {
        let mut slot = self
            .var_offsets
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((len, map)) = slot.as_ref() {
            if *len == self.nodes.len() {
                return std::sync::Arc::clone(map);
            }
        }
        let map = std::sync::Arc::new(self.compute_var_offset_map());
        *slot = Some((self.nodes.len(), std::sync::Arc::clone(&map)));
        map
    }

    /// The uncached scan behind [`ExprArena::var_offset_map`].
    fn compute_var_offset_map(&self) -> std::collections::HashMap<usize, usize> {
        let mut vars: Vec<(usize, usize)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for node in &self.nodes {
            if let ExprNode::Variable { index, size, .. } = node {
                if seen.insert(*index) {
                    vars.push((*index, *size));
                }
            }
        }
        vars.sort_by_key(|(idx, _)| *idx);
        let mut map = std::collections::HashMap::with_capacity(vars.len());
        let mut off = 0usize;
        for (idx, sz) in vars {
            map.insert(idx, off);
            off += sz;
        }
        map
    }

    /// The direct children of a node, in no particular order.
    fn quad_children(&self, id: ExprId) -> Vec<ExprId> {
        match self.get(id) {
            ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
                vec![*left, *right]
            }
            ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => vec![*operand],
            ExprNode::FunctionCall { args, .. } => args.clone(),
            ExprNode::SumOver { terms } => terms.clone(),
            // `Index` deliberately does NOT descend: the base is consumed
            // structurally below (only a Variable / ConstantArray / Parameter
            // base is representable), never as a polynomial value.
            _ => Vec::new(),
        }
    }

    /// Extract the objective/constraint body `id` as an exact sparse quadratic
    /// form over the arena's flat variable space.
    ///
    /// Returns `None` -- decline, never an approximation -- when the
    /// expression is not a quadratic form, when it uses a construct this walk
    /// does not represent, or when the accumulated coefficient count would
    /// exceed `max_terms` *live* coefficients (a dense `Q` on a large model
    /// is exactly the
    /// materialization this is meant to avoid; the caller keeps its fallback).
    ///
    /// The semantics mirror [`Self::evaluate`] / [`Self::collect_array_values`]
    /// node for node, including the `Sum { axis: Some(_) }` refusal (#1160) and
    /// the `abs`-of-a-variable refusal (#739). A caller that wants belt and
    /// braces can evaluate the returned form against `evaluate` at a random
    /// point; they agree to machine precision by construction.
    pub fn quadratic_form(&self, id: ExprId, max_terms: usize) -> Option<QuadForm> {
        self.quadratic_form_until(id, max_terms, None)
    }

    /// [`Self::quadratic_form`], which also ends with `None` once `deadline` has passed: a
    /// dense `x @ Q @ x` of 2,500 columns takes 1.7 s.
    pub fn quadratic_form_until(
        &self,
        id: ExprId,
        max_terms: usize,
        deadline: Option<Instant>,
    ) -> Option<QuadForm> {
        let offsets = self.var_offset_map();
        // #2706: a flat linear row -- what `add_linear_constraints` and
        // `add_linear_objective` build -- is read off directly. The general walk
        // below spends ~1.6 us per term on it (a memo entry, an `Rc<Vec<_>>` and
        // two hash maps per node); the 1,950-term objective of a small
        // transportation LP took 3.2 ms. The fast path performs the same
        // floating-point operations in the same order, so its output is
        // bit-identical (tested against the general walk below); anything it does
        // not recognise falls through unchanged.
        let fast = if max_terms > 0 {
            self.flat_linear_form(id, &offsets)
        } else {
            None
        };
        let mut out = match fast {
            Some(q) if q.n_terms() <= max_terms => q,
            _ => self.quadratic_form_walk(id, max_terms, &offsets, deadline)?,
        };
        // Drop exact zeros once, at the end. Pruning inside the accumulation
        // loop would re-scan the whole accumulator per term and reintroduce
        // the quadratic behaviour this function exists to remove.
        let before = out.n_terms();
        out.linear.retain(|_, v| *v != 0.0);
        out.quadratic.retain(|_, v| *v != 0.0);
        if out.lost > 0.0 && out.n_terms() < before {
            out.lost = f64::INFINITY;
        }

        // Refuse a non-finite coefficient rather than emit one. `scaled(0.0)`
        // collapses `0 * x` to the constant 0, which differs from `evaluate`'s
        // `0 * inf = NaN`; division by an infinite constant is the reachable
        // route to that divergence. Checking the output once (O(nnz)) is
        // cheaper and more general than case-analysing every operator, and a
        // decline costs only the caller's fallback -- never a wrong model.
        if !out.is_finite() {
            return None;
        }
        Some(out)
    }

    /// One term of a flat linear row: `(flat column, coefficient, constant)` as
    /// [`Self::quad_combine`] would compute that term's [`QuadForm`], or `None`
    /// when the term is not `x[i]`, `c * x[i]` or `x[i] * c`.
    fn flat_linear_term(
        &self,
        t: ExprId,
        offsets: &std::collections::HashMap<usize, usize>,
    ) -> Option<(usize, f64, f64)> {
        // A scalar element of a variable block: `QuadForm::variable(off + f)`.
        let var_col = |id: ExprId| -> Option<usize> {
            match self.get(id) {
                ExprNode::Variable { index, size, .. } if *size == 1 => Some(*offsets.get(index)?),
                ExprNode::Index { base, index } => match self.get(*base) {
                    ExprNode::Variable {
                        shape,
                        index: vi,
                        size,
                        ..
                    } => {
                        let flat = index_spec_collect_flat(index, shape);
                        if flat.len() != 1 || flat[0] >= *size {
                            return None;
                        }
                        Some(*offsets.get(vi)? + flat[0])
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        match self.get(t) {
            ExprNode::BinaryOp {
                op: BinOp::Mul,
                left,
                right,
            } => {
                // `QuadForm::mul` of a constant `c` and `x_j`: constant `c * 0.0`
                // (or `0.0 * c`), coefficient `0.0 + 1.0 * c`.
                if let ExprNode::Constant(c) = self.get(*left) {
                    let j = var_col(*right)?;
                    Some((j, 0.0 + 1.0 * *c, *c * 0.0))
                } else if let ExprNode::Constant(c) = self.get(*right) {
                    let j = var_col(*left)?;
                    Some((j, 0.0 + 1.0 * *c, 0.0 * *c))
                } else {
                    None
                }
            }
            _ => Some((var_col(t)?, 1.0, 0.0)),
        }
    }

    /// [`Self::quadratic_form`]'s fast path for a flat linear row: a single
    /// term, or a `SumOver` of terms, each `x[i]`, `c * x[i]` or `x[i] * c`.
    /// `None` when the body has any other shape. The result is the form the
    /// general walk computes, operation for operation (see `quad_combine`'s
    /// `SumOver` and `Mul` arms and `QuadForm::add_assign_scaled`).
    fn flat_linear_form(
        &self,
        id: ExprId,
        offsets: &std::collections::HashMap<usize, usize>,
    ) -> Option<QuadForm> {
        match self.get(id) {
            ExprNode::SumOver { terms } => {
                let mut acc = QuadForm::default();
                acc.linear.reserve(terms.len());
                for t in terms {
                    let (j, coef, cst) = self.flat_linear_term(*t, offsets)?;
                    acc.lost_constant += add_prod_err(&mut acc.constant, cst, 1.0);
                    acc.lost += add_prod_err(acc.linear.entry(j).or_insert(0.0), coef, 1.0);
                    acc.deg = 1;
                }
                Some(acc)
            }
            ExprNode::BinaryOp { op: BinOp::Mul, .. }
            | ExprNode::Index { .. }
            | ExprNode::Variable { .. } => {
                let (j, coef, cst) = self.flat_linear_term(id, offsets)?;
                let mut q = QuadForm::constant(cst);
                q.linear.insert(j, coef);
                q.deg = 1;
                Some(q)
            }
            _ => None,
        }
    }

    /// The general walk behind [`Self::quadratic_form`], before its final
    /// zero-pruning and finiteness check.
    fn quadratic_form_walk(
        &self,
        id: ExprId,
        max_terms: usize,
        offsets: &VarOffsets,
        deadline: Option<Instant>,
    ) -> Option<QuadForm> {
        let vals = self.quadratic_entries(id, max_terms, offsets, deadline)?;
        // An array-valued objective is not a scalar quadratic form.
        let mut vals = std::rc::Rc::try_unwrap(vals).unwrap_or_else(|shared| (*shared).clone());
        if vals.len() != 1 {
            return None;
        }
        vals.pop()
    }

    /// [`Self::quadratic_form_walk`] for a node of any shape, entry by entry.
    fn quadratic_entries(
        &self,
        id: ExprId,
        max_terms: usize,
        offsets: &VarOffsets,
        deadline: Option<Instant>,
    ) -> Option<std::rc::Rc<Vec<QuadForm>>> {
        let mut memo: std::collections::HashMap<ExprId, Option<std::rc::Rc<Vec<QuadForm>>>> =
            std::collections::HashMap::new();
        // Static shape of every node combined so far (#1845). The flat value
        // vectors carry no shape, and combining them by flat length alone was
        // wrong whenever two operands' shapes differed: a 2-D `A @ X`
        // contracted both flat vectors into one scalar, and `(2,1) * (1,2)`
        // zipped two length-2 vectors instead of broadcasting to `(2, 2)`.
        let mut shapes = ShapeMemo::default();

        // In-degree over the reachable sub-DAG, counting multiplicity (`x * x`
        // consumes `x` twice). A memo entry is dropped the moment its last
        // parent has consumed it, which is what keeps peak memory proportional
        // to the *live* frontier rather than to the whole DAG: a left-nested
        // `+` chain accumulating a dense form would otherwise memoize every
        // prefix, at O(terms^2).
        let mut indeg: std::collections::HashMap<ExprId, usize> = std::collections::HashMap::new();
        let mut seen = std::collections::HashSet::new();
        seen.insert(id);
        let mut walk = vec![id];
        while let Some(cur) = walk.pop() {
            for c in self.quad_children(cur) {
                *indeg.entry(c).or_insert(0) += 1;
                if seen.insert(c) {
                    walk.push(c);
                }
            }
        }

        let mut live = 0usize;

        // Iterative post-order: push (node, children_done). A `.nl` objective
        // is a deeply left-nested chain, so this must not recurse.
        let mut stack: Vec<(ExprId, bool)> = vec![(id, false)];
        while let Some((cur, done)) = stack.pop() {
            if memo.contains_key(&cur) {
                continue;
            }
            if !done {
                stack.push((cur, true));
                // Push children in REVERSE so they pop left-to-right. A `.nl`
                // objective is a left-nested `+` chain, and popping the right
                // operand first would compute and hold every term on the way
                // down -- peak live memory O(chain length) instead of O(1).
                for c in self.quad_children(cur).into_iter().rev() {
                    if !memo.contains_key(&c) {
                        stack.push((c, false));
                    }
                }
            } else {
                shapes.record(self, cur);
                let v = self.quad_combine(cur, offsets, &memo, &shapes, deadline);
                if let Some(rc) = v.as_ref() {
                    live += rc.iter().map(|q| q.n_terms()).sum::<usize>();
                    // Declining here keeps a would-be dense `Q` from ever being
                    // materialized; the caller keeps its fallback.
                    if live > max_terms {
                        return None;
                    }
                }
                memo.insert(cur, v);

                // Release every child whose last parent was this node. The
                // entry is tombstoned rather than removed so the
                // `contains_key` guards above stay valid; a stale read would
                // see `None` and decline, never a wrong answer.
                for c in self.quad_children(cur) {
                    if c == id {
                        continue;
                    }
                    if let Some(rem) = indeg.get_mut(&c) {
                        *rem -= 1;
                        if *rem == 0 {
                            if let Some(Some(rc)) = memo.get(&c) {
                                live -= rc.iter().map(|q| q.n_terms()).sum::<usize>();
                            }
                            memo.insert(c, None);
                        }
                    }
                }
            }
        }

        memo.remove(&id)?
    }

    /// Combine a node's already-computed children into its polynomial value.
    fn quad_combine(
        &self,
        id: ExprId,
        offsets: &std::collections::HashMap<usize, usize>,
        memo: &std::collections::HashMap<ExprId, Option<std::rc::Rc<Vec<QuadForm>>>>,
        shapes: &ShapeMemo,
        deadline: Option<Instant>,
    ) -> Option<std::rc::Rc<Vec<QuadForm>>> {
        if deadline.is_some_and(past) {
            return None;
        }
        let child = |c: &ExprId| -> Option<std::rc::Rc<Vec<QuadForm>>> { memo.get(c)?.clone() };
        // Operand shapes for the array-aware arms; `None` (decline) when a
        // shape is unknown.
        let shape = |c: &ExprId| -> Option<&Vec<usize>> { shapes.get(*c) };

        let vals: Vec<QuadForm> = match self.get(id) {
            ExprNode::Constant(v) => vec![QuadForm::constant(*v)],
            ExprNode::ConstantArray(data, _) => {
                data.iter().map(|v| QuadForm::constant(*v)).collect()
            }
            ExprNode::Parameter { value, .. } => {
                value.iter().map(|v| QuadForm::constant(*v)).collect()
            }
            ExprNode::Variable { index, size, .. } => {
                let off = *offsets.get(index)?;
                (0..*size).map(|k| QuadForm::variable(off + k)).collect()
            }
            ExprNode::BinaryOp { op, left, right } => {
                let l = child(left)?;
                let r = child(right)?;
                let (ls, rs) = (shape(left)?, shape(right)?);
                let broadcast = |l: &[QuadForm], r: &[QuadForm], f| broadcast(l, ls, r, rs, f);
                match op {
                    BinOp::Add => broadcast(&l, &r, &|a, b| {
                        let mut o = a.clone();
                        o.add_assign_scaled(b, 1.0);
                        Some(o)
                    })?,
                    BinOp::Sub => broadcast(&l, &r, &|a, b| {
                        let mut o = a.clone();
                        o.add_assign_scaled(b, -1.0);
                        Some(o)
                    })?,
                    BinOp::Mul => broadcast(&l, &r, &|a, b| a.mul(b))?,
                    BinOp::Div => broadcast(&l, &r, &|a, b| {
                        // A variable in the denominator is not polynomial;
                        // a zero denominator is not representable either.
                        //
                        // A non-finite denominator is refused for a subtler
                        // reason: `1.0 / inf` is `0.0`, and scaling by zero
                        // would report `x / inf` as the exact constant 0 while
                        // `evaluate` yields 0 only for finite `x` and NaN for
                        // `inf / inf`. Declining costs the caller its probe
                        // fallback; collapsing would hand back a coefficient
                        // the walk cannot stand behind.
                        if b.degree() != 0 || !b.constant.is_finite() || b.constant == 0.0 {
                            None
                        } else {
                            Some(a.scaled(1.0 / b.constant))
                        }
                    })?,
                    BinOp::Pow => broadcast(&l, &r, &|a, e| {
                        if e.degree() != 0 {
                            return None; // variable exponent
                        }
                        let p = e.constant;
                        if a.degree() == 0 {
                            return Some(QuadForm::constant(a.constant.powf(p)));
                        }
                        // Non-constant base: only integer powers 0, 1, 2, and
                        // only when the result stays within degree 2.
                        let n = p as i64;
                        if (p - n as f64).abs() != 0.0 || n < 0 {
                            return None;
                        }
                        match n {
                            0 => Some(QuadForm::constant(1.0)),
                            1 => Some(a.clone()),
                            2 => a.mul(a),
                            _ => None,
                        }
                    })?,
                }
            }
            ExprNode::UnaryOp { op, operand } => {
                let v = child(operand)?;
                match op {
                    UnOp::Neg => v.iter().map(|a| a.scaled(-1.0)).collect(),
                    // `abs` of anything variable-dependent is piecewise, not
                    // polynomial. Treating it as degree 1 is what certified a
                    // false optimum in #739; `max_degree` refuses it too.
                    UnOp::Abs => {
                        let mut out = Vec::with_capacity(v.len());
                        for a in v.iter() {
                            if a.degree() != 0 {
                                return None;
                            }
                            out.push(QuadForm::constant(a.constant.abs()));
                        }
                        out
                    }
                }
            }
            // Every named function is transcendental or piecewise; none is a
            // quadratic form of an argument that holds a variable. One of constants
            // and parameters only is a constant.
            ExprNode::FunctionCall { func, args } => {
                let mut operands = Vec::with_capacity(args.len());
                for a in args {
                    let v = child(a)?;
                    if v.iter().any(|q| q.degree() != 0) {
                        return None;
                    }
                    let v: Vec<f64> = v.iter().map(|q| q.constant).collect();
                    operands.push((v, shape(a)?));
                }
                constant_call(*func, &operands, shape(&id)?)?
                    .into_iter()
                    .map(QuadForm::constant)
                    .collect()
            }
            ExprNode::Index { base, index } => match self.get(*base) {
                ExprNode::Variable {
                    shape,
                    index: vi,
                    size,
                    ..
                } => {
                    let off = *offsets.get(vi)?;
                    let flat = index_spec_collect_flat(index, shape);
                    let mut out = Vec::with_capacity(flat.len());
                    for f in flat {
                        if f >= *size {
                            return None;
                        }
                        out.push(QuadForm::variable(off + f));
                    }
                    out
                }
                ExprNode::ConstantArray(data, shape) => {
                    let mut out = Vec::new();
                    for f in index_spec_collect_flat(index, shape) {
                        out.push(QuadForm::constant(*data.get(f)?));
                    }
                    out
                }
                ExprNode::Parameter { value, shape, .. } => {
                    let mut out = Vec::new();
                    for f in index_spec_collect_flat(index, shape) {
                        out.push(QuadForm::constant(*value.get(f)?));
                    }
                    out
                }
                // Indexing a compound expression needs shape inference the
                // arena does not carry; `evaluate` returns NaN here.
                _ => return None,
            },
            ExprNode::MatMul { left, right } => {
                let l = child(left)?;
                let r = child(right)?;
                // Numpy `@` over the operands' shapes (#1845). This used to
                // contract the two flat vectors whatever their rank, which is
                // `@` only for `(k,) @ (k,)`: `A @ X` with a 2-D `X` became
                // one scalar, and `sum(B * (A @ X))` was certified wrong.
                let (ls, rs) = (shape(left)?, shape(right)?);
                crate::expand::matmul_shape(ls, rs).ok()?;
                if l.len() != crate::expand::numel(ls) || r.len() != crate::expand::numel(rs) {
                    return None;
                }
                let inner = if ls.len() == 1 { ls[0] } else { ls[1] };
                let rows = if ls.len() == 1 { 1 } else { ls[0] };
                let cols = if rs.len() == 1 { 1 } else { rs[1] };
                let mut out = Vec::with_capacity(rows * cols);
                let mut unread = 0;
                for i in 0..rows {
                    for j in 0..cols {
                        let mut acc = QuadForm::default();
                        for p in 0..inner {
                            let lf = if ls.len() == 1 { p } else { i * inner + p };
                            let rf = if rs.len() == 1 { p } else { p * cols + j };
                            acc.add_product(&l[lf], &r[rf])?;
                            unread += 1 + l[lf].n_terms() + r[rf].n_terms();
                            if unread > 100_000 {
                                unread = 0;
                                if deadline.is_some_and(past) {
                                    return None;
                                }
                            }
                        }
                        out.push(acc);
                    }
                }
                out
            }
            ExprNode::Sum { operand, axis } => {
                if axis.is_some() {
                    // An axis reduction is array-valued; collapsing it to a
                    // full sum answers a DIFFERENT model (#1160).
                    return None;
                }
                let v = child(operand)?;
                let mut acc = QuadForm::default();
                for a in v.iter() {
                    acc.add_assign_scaled(a, 1.0);
                }
                vec![acc]
            }
            ExprNode::SumOver { terms } => {
                let mut acc = QuadForm::default();
                for t in terms {
                    let v = child(t)?;
                    if v.len() != 1 {
                        return None; // `evaluate` treats each term as scalar
                    }
                    acc.add_assign_scaled(&v[0], 1.0);
                }
                vec![acc]
            }
        };

        Some(std::rc::Rc::new(vals))
    }

    /// Compute the maximum polynomial degree of an expression.
    ///
    /// Returns `usize::MAX` for transcendental functions (exp, log, sin, ...).
    ///
    /// The walk keeps its own stack, and a sum written term by term is as deep as it is long:
    /// one call a node overflowed the thread's stack, which ends the process, on a row of some
    /// 40,000 terms. A node that several others share is read once.
    fn max_degree(&self, root: ExprId) -> usize {
        let mut known: Degrees = Degrees::default();
        let mut walk = vec![root];
        while let Some(&id) = walk.last() {
            if known.contains_key(&id.0) {
                walk.pop();
                continue;
            }
            let node = self.get(id);
            let below = walk.len();
            let mut wait = |c: ExprId| {
                if !known.contains_key(&c.0) {
                    walk.push(c);
                }
            };
            match node {
                ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
                    wait(*left);
                    wait(*right);
                }
                ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => wait(*operand),
                ExprNode::Index { base, .. } => wait(*base),
                ExprNode::SumOver { terms } => terms.iter().for_each(|t| wait(*t)),
                // Judged as a whole, whatever its arguments.
                ExprNode::FunctionCall { .. }
                | ExprNode::Constant(_)
                | ExprNode::ConstantArray(_, _)
                | ExprNode::Variable { .. }
                | ExprNode::Parameter { .. } => {}
            }
            if walk.len() == below {
                let degree = self.degree_over(id, |c| known[&c.0]);
                known.insert(id.0, degree);
                walk.pop();
            }
        }
        known[&root.0]
    }

    /// The degree of node `id` from the degrees `of` its operands.
    fn degree_over(&self, id: ExprId, of: impl Fn(ExprId) -> usize) -> usize {
        match self.get(id) {
            ExprNode::Constant(_) | ExprNode::ConstantArray(_, _) | ExprNode::Parameter { .. } => 0,
            ExprNode::Variable { .. } => 1,
            ExprNode::BinaryOp { op, left, right } => {
                let ld = of(*left);
                let rd = of(*right);
                match op {
                    BinOp::Add | BinOp::Sub => ld.max(rd),
                    BinOp::Mul => ld.saturating_add(rd),
                    BinOp::Div => {
                        // If denominator involves variables, not polynomial.
                        if rd > 0 {
                            usize::MAX
                        } else {
                            ld
                        }
                    }
                    BinOp::Pow => {
                        // x^c where c is constant integer
                        if ld == 0 && rd == 0 {
                            self.constant_degree(id) // whatever the exponent, `2^p` included
                        } else if rd == 0 {
                            // Try to extract the constant exponent.
                            if let Some(exp) = self.try_constant_value(*right) {
                                let exp_int = exp as usize;
                                // Exact only (#2191 class): `x^(1 + 2^-43)` is not
                                // linear. A 1e-12 window here classified it LP, and
                                // the tape rung linearised it into a false certificate.
                                if exp >= 0.0 && exp == exp_int as f64 {
                                    ld.saturating_mul(exp_int)
                                } else {
                                    usize::MAX
                                }
                            } else {
                                usize::MAX
                            }
                        } else {
                            usize::MAX
                        }
                    }
                }
            }
            ExprNode::UnaryOp { op, operand } => match op {
                UnOp::Neg => of(*operand),
                UnOp::Abs => {
                    // abs(constant) is a constant, but abs of anything
                    // variable-dependent is piecewise and NOT polynomial:
                    // classifying abs(linear) as degree 1 routed |x| models
                    // onto the LP fast path, whose extractors bake in one
                    // side's slope and certify a false optimum / drop the
                    // constraint (issue #739). FunctionCall(Abs) below already
                    // returns usize::MAX for the same reason.
                    if of(*operand) == 0 {
                        0
                    } else {
                        usize::MAX
                    }
                }
            },
            // Transcendental or piecewise, so not polynomial in an argument that holds a
            // variable; a constant when none does.
            ExprNode::FunctionCall { .. } => {
                if self.holds_variable(id) {
                    usize::MAX
                } else {
                    self.constant_degree(id)
                }
            }
            ExprNode::Index { base, .. } => of(*base),
            ExprNode::MatMul { left, right } => {
                let ld = of(*left);
                let rd = of(*right);
                ld.saturating_add(rd)
            }
            ExprNode::Sum { operand, .. } => of(*operand),
            ExprNode::SumOver { terms } => terms.iter().map(|t| of(*t)).max().unwrap_or(0),
        }
    }

    /// The degree of a node without variables: 0 when its entries are finite numbers. One
    /// that is not (`log(-1)`) is no polynomial, and no row of an LP can hold it.
    fn constant_degree(&self, id: ExprId) -> usize {
        match self.quadratic_entries(id, usize::MAX, &VarOffsets::default(), None) {
            Some(vals)
                if vals
                    .iter()
                    .all(|q| q.degree() == 0 && q.constant.is_finite()) =>
            {
                0
            }
            _ => usize::MAX,
        }
    }

    /// Whether a variable occurs below `id`. Each node once, and it stops at the first one.
    fn holds_variable(&self, id: ExprId) -> bool {
        let mut seen = std::collections::HashSet::from([id]);
        let mut left = vec![id];
        while let Some(node) = left.pop() {
            if let ExprNode::Variable { .. } = self.get(node) {
                return true;
            }
            for c in crate::expand::operands(self.get(node)) {
                if seen.insert(c) {
                    left.push(c);
                }
            }
        }
        false
    }

    /// Try to extract a scalar constant value from a node.
    fn try_constant_value(&self, id: ExprId) -> Option<f64> {
        match self.get(id) {
            ExprNode::Constant(v) => Some(*v),
            ExprNode::Parameter { value, shape, .. } => {
                if shape.is_empty() || (shape.len() == 1 && shape[0] == 1) {
                    value.first().copied()
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Collect all variable indices referenced by an expression.
    fn collect_var_indices(&self, id: ExprId) -> Vec<usize> {
        let mut indices = Vec::new();
        let mut seen = std::collections::HashSet::from([id]);
        let mut left = vec![id];
        while let Some(node) = left.pop() {
            if let ExprNode::Variable { index, .. } = self.get(node) {
                indices.push(*index);
            }
            for c in crate::expand::operands(self.get(node)) {
                if seen.insert(c) {
                    left.push(c);
                }
            }
        }
        indices.sort_unstable();
        indices.dedup();
        indices
    }
}

// ─────────────────────────────────────────────────────────────
// Expression evaluation
// ─────────────────────────────────────────────────────────────

impl ExprArena {
    /// Evaluate an expression at a given point.
    ///
    /// `x` is the flat variable vector (length = total scalar variables).
    /// For scalar expressions this returns the scalar value. For array
    /// variables, indexing is required first.
    pub fn evaluate(&self, id: ExprId, x: &[f64]) -> f64 {
        match self.get(id) {
            ExprNode::Constant(v) => *v,
            ExprNode::ConstantArray(data, _shape) => {
                // If used as a scalar, return the single element or sum.
                if data.len() == 1 {
                    data[0]
                } else {
                    // Array used as scalar -- shouldn't happen in well-formed
                    // expressions, but return NaN to signal misuse.
                    f64::NAN
                }
            }
            ExprNode::Variable { size, shape, .. } => {
                if *size == 1 {
                    // Scalar variable — compute the flat offset.
                    let offset = self.var_offset(id);
                    x[offset]
                } else {
                    // Array variable evaluated as scalar (need index node above).
                    // Return NaN to signal the user needs to index first.
                    // However, for single-element shapes like (1,), return the element.
                    if shape.iter().product::<usize>() == 1 {
                        let offset = self.var_offset(id);
                        x[offset]
                    } else {
                        f64::NAN
                    }
                }
            }
            ExprNode::Parameter { value, shape, .. } => {
                if value.len() == 1 || shape.is_empty() {
                    value[0]
                } else {
                    f64::NAN
                }
            }
            ExprNode::BinaryOp { op, left, right } => {
                let lv = self.evaluate(*left, x);
                let rv = self.evaluate(*right, x);
                match op {
                    BinOp::Add => lv + rv,
                    BinOp::Sub => lv - rv,
                    BinOp::Mul => lv * rv,
                    BinOp::Div => lv / rv,
                    BinOp::Pow => lv.powf(rv),
                }
            }
            ExprNode::UnaryOp { op, operand } => {
                let v = self.evaluate(*operand, x);
                match op {
                    UnOp::Neg => -v,
                    UnOp::Abs => v.abs(),
                }
            }
            ExprNode::FunctionCall { func, args } => {
                let a0 = if args.is_empty() {
                    f64::NAN
                } else {
                    self.evaluate(args[0], x)
                };
                match func {
                    MathFunc::Exp => a0.exp(),
                    MathFunc::Log => a0.ln(),
                    MathFunc::Log2 => a0.log2(),
                    MathFunc::Log10 => a0.log10(),
                    MathFunc::Sqrt => a0.sqrt(),
                    MathFunc::Sin => a0.sin(),
                    MathFunc::Cos => a0.cos(),
                    MathFunc::Tan => a0.tan(),
                    MathFunc::Atan => a0.atan(),
                    MathFunc::Sinh => a0.sinh(),
                    MathFunc::Cosh => a0.cosh(),
                    MathFunc::Asin => a0.asin(),
                    MathFunc::Acos => a0.acos(),
                    MathFunc::Tanh => a0.tanh(),
                    MathFunc::Asinh => a0.asinh(),
                    MathFunc::Acosh => libm::acosh(a0), // std cancels near 1
                    MathFunc::Atanh => libm::atanh(a0), // std cancels near -1
                    MathFunc::Erf => libm::erf(a0),
                    MathFunc::Custom(op) => op.get().value(a0),
                    MathFunc::Log1p => a0.ln_1p(),
                    MathFunc::Expm1 => a0.exp_m1(),
                    MathFunc::Sigmoid => sigmoid(a0),
                    // Numerically stable softplus: max(x,0) + ln(1 + e^{-|x|}).
                    MathFunc::Softplus => a0.max(0.0) + (-a0.abs()).exp().ln_1p(),
                    MathFunc::NormCdf => crate::normal::norm_cdf(a0),
                    MathFunc::LogNormCdf => crate::normal::log_norm_cdf(a0),
                    MathFunc::SignedPower(f) => f.value(a0),
                    MathFunc::Entropy => xlogx(a0),
                    MathFunc::Centropy => args
                        .get(1)
                        .map_or(f64::NAN, |&b| centropy(a0, self.evaluate(b, x))),
                    MathFunc::Atan2 => args
                        .get(1)
                        .map_or(f64::NAN, |&b| atan2(a0, self.evaluate(b, x))),
                    MathFunc::Abs => a0.abs(),
                    MathFunc::Sign => sign(a0),
                    MathFunc::Min => {
                        (args[1..].iter()).fold(a0, |m, &a| least(m, self.evaluate(a, x)))
                    }
                    MathFunc::Max => {
                        (args[1..].iter()).fold(a0, |m, &a| most(m, self.evaluate(a, x)))
                    }
                    MathFunc::Prod => self.reduction_values(args, x).iter().product(),
                    MathFunc::Norm1 => self.reduction_values(args, x).iter().map(|t| t.abs()).sum(),
                    MathFunc::Norm2 => self
                        .reduction_values(args, x)
                        .iter()
                        .map(|t| t * t)
                        .sum::<f64>()
                        .sqrt(),
                    MathFunc::NormInf => self
                        .reduction_values(args, x)
                        .iter()
                        .fold(0.0_f64, |m, t| m.max(t.abs())),
                    MathFunc::NormP(p) => {
                        let pf = *p as f64;
                        self.reduction_values(args, x)
                            .iter()
                            .map(|t| t.abs().powf(pf))
                            .sum::<f64>()
                            .powf(1.0 / pf)
                    }
                }
            }
            ExprNode::Index { base, index } => {
                // Evaluate the indexed element from a variable or constant array.
                match self.get(*base) {
                    // A non-element index (slice, short integer index) is
                    // array-valued; scalar evaluation reports NaN, as it does for
                    // any other unsupported node, rather than one aliased element.
                    ExprNode::Variable { shape, .. } => {
                        let offset = self.var_offset(*base);
                        match index_spec_to_flat(index, shape) {
                            Some(flat) => x[offset + flat],
                            None => f64::NAN,
                        }
                    }
                    ExprNode::ConstantArray(data, shape) => {
                        index_spec_to_flat(index, shape).map_or(f64::NAN, |f| data[f])
                    }
                    ExprNode::Parameter { value, shape, .. } => {
                        index_spec_to_flat(index, shape).map_or(f64::NAN, |f| value[f])
                    }
                    _ => {
                        // Indexing a compound expression — not yet supported
                        // in scalar evaluation. Would need array evaluation.
                        f64::NAN
                    }
                }
            }
            ExprNode::MatMul { left, right } => {
                // MatMul in scalar evaluation context: treat as dot product
                // of the two flat vectors.
                self.evaluate_matmul(*left, *right, x)
            }
            ExprNode::Sum { operand, axis } => {
                if axis.is_some() {
                    // An axis reduction is ARRAY-valued: `sum(A, axis=1)` on a
                    // (2, 3) operand is two row sums, not one sum of six terms.
                    // This evaluator is scalar-valued, so there is no honest
                    // answer -- returning the full sum silently answers a
                    // DIFFERENT model, and the Python LP/QP repr extractors then
                    // emit one collapsed row and certify its optimum (#1160).
                    // NaN is this arena's established "not scalar-representable"
                    // signal (see the Index fall-through above); every extractor
                    // that probes the repr checks for it and falls back to a
                    // per-component path. The arena carries no shape inference,
                    // so a 1-D `axis=0` operand -- which IS a full reduction --
                    // is refused here too; `_relax.scalarize.sum_is_full_reduction`
                    // is the precise predicate, on the Python side where shapes
                    // are known.
                    return f64::NAN;
                }
                // Sum all elements of the operand.
                self.evaluate_sum_all(*operand, x)
            }
            ExprNode::SumOver { terms } => terms.iter().map(|t| self.evaluate(*t, x)).sum(),
        }
    }

    /// The flat offset of a variable node, by [`Self::var_offset_map`]; 0 for any other.
    fn var_offset(&self, id: ExprId) -> usize {
        match self.get(id) {
            ExprNode::Variable { index, .. } => self.var_offset_map()[index],
            _ => 0,
        }
    }

    /// Evaluate matrix-multiply as a dot product for 1-D vectors,
    /// or sum(a_i * b_i) for arrays.
    fn evaluate_matmul(&self, left: ExprId, right: ExprId, x: &[f64]) -> f64 {
        // Scalar-valued only for `(k,) @ (k,)` (#1845): any other rank is an
        // array, and contracting the two flat vectors answered a different
        // model. NaN is this evaluator's "not scalar-representable" signal.
        if !(self.is_vector_leaf(left) && self.is_vector_leaf(right)) {
            return f64::NAN;
        }
        let lv = self.collect_array_values(left, x);
        let rv = self.collect_array_values(right, x);
        if lv.len() != rv.len() {
            return f64::NAN;
        }
        // Dot product of the collected values.
        lv.iter().zip(rv.iter()).map(|(a, b)| a * b).sum()
    }

    /// True when `id` is a 1-D leaf (variable / constant / parameter) or a 1-D
    /// index into one -- the operands [`Self::collect_array_values`] reads
    /// element by element, so a dot product of two of them is `@` (#1845).
    pub(crate) fn is_vector_leaf(&self, id: ExprId) -> bool {
        let mut shapes = ShapeMemo::default();
        shapes.record(self, id);
        shapes.get(id).is_some_and(|s| s.len() == 1)
    }

    /// Collect all scalar values from an expression that represents
    /// an array (variable or constant array).
    fn collect_array_values(&self, id: ExprId, x: &[f64]) -> Vec<f64> {
        match self.get(id) {
            ExprNode::Variable { size, .. } => {
                let offset = self.var_offset(id);
                x[offset..offset + size].to_vec()
            }
            ExprNode::ConstantArray(data, _) => data.clone(),
            ExprNode::Constant(v) => vec![*v],
            ExprNode::Parameter { value, .. } => value.clone(),
            ExprNode::Index { base, index } => match self.get(*base) {
                ExprNode::Variable { shape, .. } => {
                    let offset = self.var_offset(*base);
                    index_spec_collect_flat(index, shape)
                        .into_iter()
                        .map(|f| x[offset + f])
                        .collect()
                }
                ExprNode::ConstantArray(data, shape) => index_spec_collect_flat(index, shape)
                    .into_iter()
                    .map(|f| data[f])
                    .collect(),
                ExprNode::Parameter { value, shape, .. } => index_spec_collect_flat(index, shape)
                    .into_iter()
                    .map(|f| value[f])
                    .collect(),
                _ => vec![self.evaluate(id, x)],
            },
            _ => vec![self.evaluate(id, x)],
        }
    }

    /// Collect the scalar operands of a reduction function (prod / norm).
    ///
    /// A single array-valued argument (`norm(x)` with vector `x`) is expanded
    /// to its components; multiple scalar arguments are each evaluated.
    fn reduction_values(&self, args: &[ExprId], x: &[f64]) -> Vec<f64> {
        if args.len() == 1 {
            self.collect_array_values(args[0], x)
        } else {
            args.iter().map(|a| self.evaluate(*a, x)).collect()
        }
    }

    /// Sum all elements of an array-valued expression.
    fn evaluate_sum_all(&self, operand: ExprId, x: &[f64]) -> f64 {
        let vals = self.collect_array_values(operand, x);
        vals.iter().sum()
    }
}

/// The flat (row-major / C-order) slot of an index that selects exactly ONE
/// element of an array of `shape`, else `None`.
///
/// `None` for a slice, and for an integer index of lower arity than the rank
/// (`Q[g]` on a 4-D `Q` is a sub-array, not an element). This used to return
/// element 0 for any slice and the flat element `i` for a short `Scalar(i)`:
/// a wrong-but-in-range slot, which aliases another value silently. Callers
/// that need every selected element use [`index_spec_collect_flat`].
fn index_spec_to_flat(spec: &IndexSpec, shape: &[usize]) -> Option<usize> {
    let indices: Vec<usize> = match spec {
        IndexSpec::Scalar(i) => vec![*i],
        IndexSpec::Tuple(indices) => indices.clone(),
        IndexSpec::Multi(_) => {
            let elems = spec.base_elems(shape.len());
            let mut out: Vec<usize> = Vec::with_capacity(elems.len());
            for elem in &elems {
                match elem {
                    IndexElem::Scalar(i) => out.push(*i),
                    IndexElem::Slice { .. } => return None,
                    IndexElem::NewAxis | IndexElem::Ellipsis => {
                        unreachable!("base_elems() resolves NewAxis and Ellipsis")
                    }
                }
            }
            out
        }
        IndexSpec::Gather { .. } => return None,
    };
    // A rank-0 or rank-1 base takes one index; a higher rank needs one per axis.
    if indices.len() != shape.len().max(1) {
        return None;
    }
    Some(tuple_to_flat(&indices, shape))
}

fn tuple_to_flat(indices: &[usize], shape: &[usize]) -> usize {
    let mut flat = 0;
    let mut stride = 1;
    for (&idx, &dim) in indices.iter().rev().zip(shape.iter().rev()) {
        flat += idx * stride;
        stride *= dim;
    }
    flat
}

/// Enumerate the flat indices selected by an [`IndexSpec`] on an array of the
/// given shape (row-major / C-order). Always returns at least one index;
/// scalar specs collapse to a single-element vector. May return an empty
/// vector for slices that select no elements (e.g. `x[5:5]`).
pub fn index_spec_collect_flat(spec: &IndexSpec, shape: &[usize]) -> Vec<usize> {
    match spec {
        // An integer index of lower arity than the rank selects a sub-array
        // (numpy: `Q[g]` on a 4-D `Q` is `Q[g, :, :, :]`), so it takes the
        // padded `Multi` path below. Returning the single flat element `i` here
        // made `dm.sum(Q[g])` read as `Q.flat[g]`: the LP/MILP extraction then
        // optimized a different objective, and a Benders solve on it reported a
        // certified optimum of 67.07 for a point whose true objective is 193.49.
        IndexSpec::Scalar(i) if shape.len() > 1 => {
            index_spec_collect_flat(&IndexSpec::Multi(vec![IndexElem::Scalar(*i)]), shape)
        }
        IndexSpec::Tuple(indices) if indices.len() < shape.len() => index_spec_collect_flat(
            &IndexSpec::Multi(indices.iter().map(|i| IndexElem::Scalar(*i)).collect()),
            shape,
        ),
        IndexSpec::Scalar(i) => vec![*i],
        IndexSpec::Tuple(indices) => vec![tuple_to_flat(indices, shape)],
        IndexSpec::Gather { slots, .. } => slots.clone(),
        IndexSpec::Multi(_) => {
            // `base_elems` drops `NewAxis` and expands `Ellipsis`, so `axis`
            // below is a BASE axis: a `NewAxis` selects nothing and must not
            // shift the axis the following elements address (#1516).
            let mut elems = spec.base_elems(shape.len());
            // Unindexed trailing axes are kept whole, as numpy does (and as
            // `expand::index_axes` does). Without the padding `tuple_to_flat`
            // aligns the short index with the TRAILING axes and names the wrong
            // elements -- `x[:, None]` on a 2-D base would read `x.flat[0..n]`.
            while elems.len() < shape.len() {
                elems.push(IndexElem::FULL);
            }
            let mut out: Vec<Vec<usize>> = vec![Vec::new()];
            for (axis, elem) in elems.iter().enumerate() {
                let dim = shape.get(axis).copied().unwrap_or(1);
                let positions: Vec<usize> = match elem {
                    IndexElem::Scalar(i) => vec![*i],
                    IndexElem::Slice { start, stop, step } => {
                        resolve_slice(*start, *stop, *step, dim)
                    }
                    IndexElem::NewAxis | IndexElem::Ellipsis => {
                        unreachable!("base_elems() resolves NewAxis and Ellipsis")
                    }
                };
                let mut next: Vec<Vec<usize>> = Vec::with_capacity(out.len() * positions.len());
                for prefix in &out {
                    for p in &positions {
                        let mut v = prefix.clone();
                        v.push(*p);
                        next.push(v);
                    }
                }
                out = next;
            }
            out.iter().map(|ix| tuple_to_flat(ix, shape)).collect()
        }
    }
}

/// Resolve a Python-style slice `(start, stop, step)` against an axis of the
/// given length and return the selected positions.
///
/// Mirrors the semantics of `slice(start, stop, step).indices(length)` in
/// CPython, including handling of `None`, negative indices, and reversed
/// iteration when `step < 0`.
pub(crate) fn resolve_slice(
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
    length: usize,
) -> Vec<usize> {
    let length = length as isize;
    let step = step.unwrap_or(1);
    if step == 0 {
        // Rejected at construction time; treat as empty here.
        return Vec::new();
    }

    // Default bounds depend on the direction of iteration.
    let (lower, upper) = if step < 0 {
        (-1_isize, length - 1)
    } else {
        (0_isize, length)
    };

    let mut start = match start {
        None => {
            if step < 0 {
                upper
            } else {
                lower
            }
        }
        Some(mut s) => {
            if s < 0 {
                s += length;
            }
            s.clamp(lower, upper)
        }
    };
    let stop = match stop {
        None => {
            if step < 0 {
                lower
            } else {
                upper
            }
        }
        Some(mut s) => {
            if s < 0 {
                s += length;
            }
            s.clamp(lower, upper)
        }
    };

    let mut out = Vec::new();
    if step > 0 {
        while start < stop {
            out.push(start as usize);
            start += step;
        }
    } else {
        while start > stop {
            out.push(start as usize);
            start += step;
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────
// Evaluate with ModelRepr (uses VarInfo for offsets)
// ─────────────────────────────────────────────────────────────

impl ModelRepr {
    /// Evaluate the objective at a given point.
    pub fn evaluate_objective(&self, x: &[f64]) -> f64 {
        self.evaluate_expr(self.objective, x)
    }

    /// Evaluate an expression using the model's variable info for offsets.
    pub fn evaluate_expr(&self, id: ExprId, x: &[f64]) -> f64 {
        self.evaluate_node(id, x)
    }

    fn evaluate_node(&self, id: ExprId, x: &[f64]) -> f64 {
        match self.arena.get(id) {
            ExprNode::Constant(v) => *v,
            ExprNode::ConstantArray(data, _) => {
                if data.len() == 1 {
                    data[0]
                } else {
                    f64::NAN
                }
            }
            ExprNode::Variable { index, size, .. } => {
                if *size == 1 {
                    let offset = self.variables[*index].offset;
                    x[offset]
                } else {
                    f64::NAN
                }
            }
            ExprNode::Parameter { value, .. } => {
                if value.len() == 1 {
                    value[0]
                } else {
                    f64::NAN
                }
            }
            ExprNode::BinaryOp { op, left, right } => {
                let lv = self.evaluate_node(*left, x);
                let rv = self.evaluate_node(*right, x);
                match op {
                    BinOp::Add => lv + rv,
                    BinOp::Sub => lv - rv,
                    BinOp::Mul => lv * rv,
                    BinOp::Div => lv / rv,
                    BinOp::Pow => lv.powf(rv),
                }
            }
            ExprNode::UnaryOp { op, operand } => {
                let v = self.evaluate_node(*operand, x);
                match op {
                    UnOp::Neg => -v,
                    UnOp::Abs => v.abs(),
                }
            }
            ExprNode::FunctionCall { func, args } => {
                let a0 = if args.is_empty() {
                    f64::NAN
                } else {
                    self.evaluate_node(args[0], x)
                };
                match func {
                    MathFunc::Exp => a0.exp(),
                    MathFunc::Log => a0.ln(),
                    MathFunc::Log2 => a0.log2(),
                    MathFunc::Log10 => a0.log10(),
                    MathFunc::Sqrt => a0.sqrt(),
                    MathFunc::Sin => a0.sin(),
                    MathFunc::Cos => a0.cos(),
                    MathFunc::Tan => a0.tan(),
                    MathFunc::Atan => a0.atan(),
                    MathFunc::Sinh => a0.sinh(),
                    MathFunc::Cosh => a0.cosh(),
                    MathFunc::Asin => a0.asin(),
                    MathFunc::Acos => a0.acos(),
                    MathFunc::Tanh => a0.tanh(),
                    MathFunc::Asinh => a0.asinh(),
                    MathFunc::Acosh => libm::acosh(a0), // std cancels near 1
                    MathFunc::Atanh => libm::atanh(a0), // std cancels near -1
                    MathFunc::Erf => libm::erf(a0),
                    MathFunc::Custom(op) => op.get().value(a0),
                    MathFunc::Log1p => a0.ln_1p(),
                    MathFunc::Expm1 => a0.exp_m1(),
                    MathFunc::Sigmoid => sigmoid(a0),
                    // Numerically stable softplus: max(x,0) + ln(1 + e^{-|x|}).
                    MathFunc::Softplus => a0.max(0.0) + (-a0.abs()).exp().ln_1p(),
                    MathFunc::NormCdf => crate::normal::norm_cdf(a0),
                    MathFunc::LogNormCdf => crate::normal::log_norm_cdf(a0),
                    MathFunc::SignedPower(f) => f.value(a0),
                    MathFunc::Entropy => xlogx(a0),
                    MathFunc::Centropy => args
                        .get(1)
                        .map_or(f64::NAN, |&b| centropy(a0, self.evaluate_node(b, x))),
                    MathFunc::Atan2 => args
                        .get(1)
                        .map_or(f64::NAN, |&b| atan2(a0, self.evaluate_node(b, x))),
                    MathFunc::Abs => a0.abs(),
                    MathFunc::Sign => sign(a0),
                    MathFunc::Min => {
                        (args[1..].iter()).fold(a0, |m, &a| least(m, self.evaluate_node(a, x)))
                    }
                    MathFunc::Max => {
                        (args[1..].iter()).fold(a0, |m, &a| most(m, self.evaluate_node(a, x)))
                    }
                    MathFunc::Prod => self.reduction_values(args, x).iter().product(),
                    MathFunc::Norm1 => self.reduction_values(args, x).iter().map(|t| t.abs()).sum(),
                    MathFunc::Norm2 => self
                        .reduction_values(args, x)
                        .iter()
                        .map(|t| t * t)
                        .sum::<f64>()
                        .sqrt(),
                    MathFunc::NormInf => self
                        .reduction_values(args, x)
                        .iter()
                        .fold(0.0_f64, |m, t| m.max(t.abs())),
                    MathFunc::NormP(p) => {
                        let pf = *p as f64;
                        self.reduction_values(args, x)
                            .iter()
                            .map(|t| t.abs().powf(pf))
                            .sum::<f64>()
                            .powf(1.0 / pf)
                    }
                }
            }
            ExprNode::Index { base, index } => match self.arena.get(*base) {
                ExprNode::Variable {
                    index: var_idx,
                    shape,
                    ..
                } => {
                    let offset = self.variables[*var_idx].offset;
                    match index_spec_to_flat(index, shape) {
                        Some(flat) => x[offset + flat],
                        None => f64::NAN, // array-valued: see index_spec_to_flat
                    }
                }
                ExprNode::ConstantArray(data, shape) => {
                    index_spec_to_flat(index, shape).map_or(f64::NAN, |f| data[f])
                }
                ExprNode::Parameter { value, shape, .. } => {
                    index_spec_to_flat(index, shape).map_or(f64::NAN, |f| value[f])
                }
                _ => f64::NAN,
            },
            ExprNode::MatMul { left, right } => self.evaluate_matmul(*left, *right, x),
            ExprNode::Sum { operand, axis } => {
                // Array-valued unless it is a full reduction -- see the matching
                // guard in `ExprArena::evaluate` (#1160).
                if axis.is_some() {
                    f64::NAN
                } else {
                    self.evaluate_sum_all(*operand, x)
                }
            }
            ExprNode::SumOver { terms } => terms.iter().map(|t| self.evaluate_node(*t, x)).sum(),
        }
    }

    /// Collect the scalar operands of a reduction (prod / norm): a single
    /// array argument is expanded to its components, multiple scalar arguments
    /// are each evaluated.
    fn reduction_values(&self, args: &[ExprId], x: &[f64]) -> Vec<f64> {
        if args.len() == 1 {
            self.collect_array_values(args[0], x)
        } else {
            args.iter().map(|a| self.evaluate_node(*a, x)).collect()
        }
    }

    fn collect_array_values(&self, id: ExprId, x: &[f64]) -> Vec<f64> {
        match self.arena.get(id) {
            ExprNode::Variable { index, size, .. } => {
                let offset = self.variables[*index].offset;
                x[offset..offset + size].to_vec()
            }
            ExprNode::ConstantArray(data, _) => data.clone(),
            ExprNode::Constant(v) => vec![*v],
            ExprNode::Parameter { value, .. } => value.clone(),
            ExprNode::Index { base, index } => match self.arena.get(*base) {
                ExprNode::Variable {
                    index: var_idx,
                    shape,
                    ..
                } => {
                    let offset = self.variables[*var_idx].offset;
                    index_spec_collect_flat(index, shape)
                        .into_iter()
                        .map(|f| x[offset + f])
                        .collect()
                }
                ExprNode::ConstantArray(data, shape) => index_spec_collect_flat(index, shape)
                    .into_iter()
                    .map(|f| data[f])
                    .collect(),
                ExprNode::Parameter { value, shape, .. } => index_spec_collect_flat(index, shape)
                    .into_iter()
                    .map(|f| value[f])
                    .collect(),
                _ => vec![self.evaluate_node(id, x)],
            },
            _ => vec![self.evaluate_node(id, x)],
        }
    }

    fn evaluate_matmul(&self, left: ExprId, right: ExprId, x: &[f64]) -> f64 {
        // `(k,) @ (k,)` only; see `ExprArena::evaluate_matmul` (#1845).
        if !(self.arena.is_vector_leaf(left) && self.arena.is_vector_leaf(right)) {
            return f64::NAN;
        }
        let lv = self.collect_array_values(left, x);
        let rv = self.collect_array_values(right, x);
        if lv.len() != rv.len() {
            return f64::NAN;
        }
        lv.iter().zip(rv.iter()).map(|(a, b)| a * b).sum()
    }

    fn evaluate_sum_all(&self, operand: ExprId, x: &[f64]) -> f64 {
        let vals = self.collect_array_values(operand, x);
        vals.iter().sum()
    }
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Symbolic quadratic-form extraction ────────────────────────────────

    /// Evaluate a [`QuadForm`] at `x`, for cross-checking against
    /// [`ExprArena::evaluate`].
    fn qf_eval(q: &QuadForm, x: &[f64]) -> f64 {
        let mut v = q.constant;
        for (i, c) in &q.linear {
            v += c * x[*i];
        }
        for ((i, j), c) in &q.quadratic {
            v += c * x[*i] * x[*j];
        }
        v
    }

    fn var(arena: &mut ExprArena, name: &str, index: usize, size: usize) -> ExprId {
        let shape = if size == 1 { vec![] } else { vec![size] };
        arena.add(ExprNode::Variable {
            name: name.into(),
            index,
            size,
            shape,
        })
    }

    fn bin(arena: &mut ExprArena, op: BinOp, l: ExprId, r: ExprId) -> ExprId {
        arena.add(ExprNode::BinaryOp {
            op,
            left: l,
            right: r,
        })
    }

    /// The general walk's answer, with `quadratic_form`'s final pruning and
    /// finiteness check: what `quadratic_form` returned before the #2706 fast path.
    fn walk_form(a: &ExprArena, id: ExprId) -> Option<QuadFormCoo> {
        let offsets = a.var_offset_map();
        let mut out = a.quadratic_form_walk(id, 20_000_000, &offsets, None)?;
        out.linear.retain(|_, v| *v != 0.0);
        out.quadratic.retain(|_, v| *v != 0.0);
        if !out.is_finite() {
            return None;
        }
        Some(out.to_coo())
    }

    /// Bitwise image of a COO payload, so `-0.0` vs `0.0` and NaN payloads count.
    fn coo_bits(q: &Option<QuadFormCoo>) -> Option<(Vec<usize>, Vec<u64>, u64)> {
        q.as_ref().map(|(qi, _, _, ci, cd, c)| {
            assert!(qi.is_empty());
            (
                ci.clone(),
                cd.iter().map(|v| v.to_bits()).collect(),
                c.to_bits(),
            )
        })
    }

    #[test]
    fn test_flat_linear_fast_path_matches_general_walk() {
        // #2706: the fast path must return exactly what the general walk does,
        // bit for bit, on every row shape the fast API builds: unit, negative,
        // zero and -0.0 coefficients, duplicate columns, non-finite values (both
        // must decline), 1-D, 2-D and scalar blocks, and a linear objective with
        // and without a constant.
        let mut seed: u64 = 0x2706;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let specials = [1.0, -1.0, 0.0, -0.0, 2.5, -3.75, 1e-300, 1e300, 0.1, -7.0];
        let mut checked = 0usize;
        let mut fast_hits = 0usize;
        for case in 0..60 {
            let mut b = ModelBuilder::new();
            let v1 = b.add_variable(
                "x".into(),
                VarType::Continuous,
                vec![12],
                vec![0.0; 12],
                vec![1.0; 12],
            );
            let v2 = b.add_variable(
                "Y".into(),
                VarType::Continuous,
                vec![3, 4],
                vec![0.0; 12],
                vec![1.0; 12],
            );
            let v3 = b.add_variable(
                "z".into(),
                VarType::Continuous,
                vec![],
                vec![0.0],
                vec![1.0],
            );
            let m = 1 + next() % 6;
            for (blk, ncol) in [(v1, 12usize), (v2, 12usize)] {
                let mut indptr = vec![0usize];
                let mut indices = Vec::new();
                let mut data = Vec::new();
                for _ in 0..m {
                    let k = next() % 7; // 0 = empty row
                    for _ in 0..k {
                        indices.push(next() % ncol); // duplicates allowed
                        let v = if case % 13 == 7 && next() % 5 == 0 {
                            [f64::INFINITY, f64::NAN, f64::NEG_INFINITY][next() % 3]
                        } else if next() % 2 == 0 {
                            specials[next() % specials.len()]
                        } else {
                            (next() % 2001) as f64 / 97.0 - 10.0
                        };
                        data.push(v);
                    }
                    indptr.push(indices.len());
                }
                b.add_linear_constraints_csr(
                    &indptr,
                    &indices,
                    &data,
                    blk,
                    ConstraintSense::Le,
                    &vec![1.0; m],
                    None,
                );
            }
            // Rows over several blocks, including the scalar `z` (a bare Variable node).
            let col_var = [v1, v2, v3, v1];
            let col_local = [next() % 12, next() % 12, 0, next() % 12];
            let indptr = [0usize, 4, 5];
            let indices = [0usize, 1, 2, 3, 2];
            let data = [specials[next() % 10], -2.0, 1.0, 0.5, -1.0];
            b.add_linear_constraints_cols(
                &indptr,
                &indices,
                &data,
                &col_var,
                &col_local,
                ConstraintSense::Eq,
                &[0.0, 1.0],
                None,
            );
            let c: Vec<f64> = (0..12).map(|_| specials[next() % 10]).collect();
            b.set_linear_objective(
                &c,
                v1,
                if case % 2 == 0 { 0.0 } else { -4.5 },
                ObjectiveSense::Minimize,
            );

            let a = &b.arena;
            let offsets = a.var_offset_map();
            let mut bodies: Vec<ExprId> = b.constraints.iter().map(|c| c.body).collect();
            bodies.push(b.objective.expect("objective set"));
            for id in bodies {
                if a.flat_linear_form(id, &offsets).is_some() {
                    fast_hits += 1;
                }
                let got = a.quadratic_form(id, 20_000_000).map(|q| q.to_coo());
                assert_eq!(
                    coo_bits(&got),
                    coo_bits(&walk_form(a, id)),
                    "case {case}, body {id:?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 300, "only {checked} bodies compared");
        assert!(
            fast_hits * 2 > checked,
            "fast path taken on {fast_hits} of {checked}"
        );
    }

    #[test]
    fn test_quadratic_form_declines_non_finite_coefficients() {
        // x / inf: `scaled` would collapse this to the constant 0, but the
        // constant term inf/inf is NaN under `evaluate`. The walk must decline
        // rather than hand a coefficient it cannot stand behind to the caller.
        let mut a = ExprArena::new();
        let x = var(&mut a, "x0", 0, 1);
        let inf = a.add(ExprNode::Constant(f64::INFINITY));
        let q = bin(&mut a, BinOp::Div, inf, inf);
        let e = bin(&mut a, BinOp::Add, x, q);
        assert!(
            a.quadratic_form(e, 1_000).is_none(),
            "a non-finite coefficient must be declined, not emitted"
        );

        // The finite twin still extracts, so the guard is not a blanket refusal.
        let mut b = ExprArena::new();
        let x2 = var(&mut b, "x0", 0, 1);
        let two = b.add(ExprNode::Constant(2.0));
        let ok = bin(&mut b, BinOp::Div, x2, two);
        let f = b
            .quadratic_form(ok, 1_000)
            .expect("x/2 is a quadratic form");
        assert_eq!(f.linear.get(&0).copied(), Some(0.5));
    }

    /// A sum added up term by term is as deep as it is long, and the process ended with its
    /// stack (SIGSEGV) when the degree was asked for with one call a node.
    #[test]
    fn the_degree_of_a_long_sum_needs_no_stack() {
        let mut a = ExprArena::new();
        let v: Vec<ExprId> = (0..5)
            .map(|index| {
                a.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        for factors in 1..=3 {
            let mut sum = v[0];
            for i in 0..100_000 {
                let c = a.add(ExprNode::Constant(f64::from(i % 1000) + 0.5));
                let term = (0..factors).fold(c, |t, k| bin(&mut a, BinOp::Mul, t, v[k]));
                sum = bin(&mut a, BinOp::Add, sum, term);
            }
            assert_eq!(a.max_degree(sum), factors);
            assert_eq!(a.is_linear(sum), factors == 1);
            assert_eq!(a.is_quadratic(sum), factors <= 2);
            assert_eq!(a.collect_var_indices(sum), (0..factors).collect::<Vec<_>>());
        }
        // `((x^2)^2)^2 ...`, each a product of the one before with itself: read once each.
        let square =
            |a: &mut ExprArena, x, times| (0..times).fold(x, |x, _| bin(a, BinOp::Mul, x, x));
        let tall = square(&mut a, v[0], 60);
        assert_eq!(a.max_degree(tall), 1 << 60);
        let taller = square(&mut a, tall, 60);
        assert_eq!(a.max_degree(taller), usize::MAX);
    }

    /// A function of constants and parameters is a number, of degree 0 -- unless it is not
    /// finite, or holds a variable.
    #[test]
    fn a_function_of_constants_has_degree_zero() {
        let mut a = ExprArena::new();
        let x = a.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 3,
            shape: vec![3],
        });
        let p = a.add(ExprNode::Parameter {
            name: "p".into(),
            shape: vec![3],
            value: vec![0.5, 1.0, 4.0],
        });
        let two = a.add(ExprNode::Constant(2.0));
        let call = |a: &mut ExprArena, func, arg| {
            a.add(ExprNode::FunctionCall {
                func,
                args: vec![arg],
            })
        };
        let root = call(&mut a, MathFunc::Sqrt, p);
        let power = bin(&mut a, BinOp::Pow, two, p);
        let norm = call(&mut a, MathFunc::Norm1, p);
        for (value, want) in [
            (root, [0.5f64.sqrt(), 1.0, 2.0]),
            (power, [2f64.sqrt(), 2.0, 16.0]),
            (norm, [5.5; 3]),
        ] {
            let scaled = bin(&mut a, BinOp::Mul, value, x);
            assert!(a.is_linear(value) && a.is_linear(scaled));
            let total = a.add(ExprNode::Sum {
                operand: scaled,
                axis: None,
            });
            let q = a.quadratic_form(total, 10).unwrap();
            assert_eq!([0, 1, 2].map(|i| q.linear[&i]), want);
        }
        let below = bin(&mut a, BinOp::Sub, p, two);
        for undefined in [
            call(&mut a, MathFunc::Log, below),
            call(&mut a, MathFunc::Sqrt, x),
        ] {
            let scaled = bin(&mut a, BinOp::Mul, undefined, x);
            assert!(!a.is_linear(undefined) && !a.is_linear(scaled));
        }
    }

    #[test]
    fn test_quadratic_form_coefficients() {
        // 2*x0*x0 + 3*x0*x1 - x1 + 5
        let mut a = ExprArena::new();
        let x0 = var(&mut a, "x0", 0, 1);
        let x1 = var(&mut a, "x1", 1, 1);
        let c2 = a.add(ExprNode::Constant(2.0));
        let c3 = a.add(ExprNode::Constant(3.0));
        let c5 = a.add(ExprNode::Constant(5.0));
        let sq = bin(&mut a, BinOp::Mul, x0, x0);
        let t1 = bin(&mut a, BinOp::Mul, c2, sq);
        let x0x1 = bin(&mut a, BinOp::Mul, x0, x1);
        let t2 = bin(&mut a, BinOp::Mul, c3, x0x1);
        let s1 = bin(&mut a, BinOp::Add, t1, t2);
        let s2 = bin(&mut a, BinOp::Sub, s1, x1);
        let root = bin(&mut a, BinOp::Add, s2, c5);

        let q = a.quadratic_form(root, 1_000).expect("should extract");
        assert_eq!(q.constant, 5.0);
        assert_eq!(q.linear.len(), 1);
        assert_eq!(q.linear[&1], -1.0);
        assert_eq!(q.quadratic.len(), 2);
        assert_eq!(q.quadratic[&(0, 0)], 2.0);
        assert_eq!(q.quadratic[&(0, 1)], 3.0);
        // The (i, j) key carries the FULL cross coefficient, not a half.
        assert!(!q.quadratic.contains_key(&(1, 0)));
    }

    #[test]
    fn test_quadratic_form_offset_memo_follows_appended_variables() {
        // #1712: the var-offset memo must not survive an append that moves an
        // offset. `y` (index 1) sits at column 0 until `x` (index 0, size 2)
        // joins the arena, after which it sits at column 2.
        let mut a = ExprArena::new();
        let y = var(&mut a, "y", 1, 1);
        let c3 = a.add(ExprNode::Constant(3.0));
        let ty = bin(&mut a, BinOp::Mul, c3, y);
        let before = a.quadratic_form(ty, 1_000).expect("linear");
        assert_eq!(before.linear[&0], 3.0);
        // Repeated calls on an unchanged arena hit the memo and agree.
        let again = a.quadratic_form(ty, 1_000).expect("linear");
        assert_eq!(again.to_coo(), before.to_coo());

        let _x = var(&mut a, "x", 0, 2);
        let after = a.quadratic_form(ty, 1_000).expect("linear");
        assert_eq!(after.linear.len(), 1);
        assert_eq!(after.linear[&2], 3.0);
        // A clone starts with an empty memo and computes the same map.
        let b = a.clone();
        assert_eq!(
            b.quadratic_form(ty, 1_000).expect("linear").to_coo(),
            after.to_coo()
        );
    }

    #[test]
    fn test_quadratic_form_matches_evaluate() {
        // Cross-check the symbolic walk against the arena's own evaluator on a
        // mix of forms: powers, negation, division by a constant, nested sums.
        let mut a = ExprArena::new();
        let x0 = var(&mut a, "x0", 0, 1);
        let x1 = var(&mut a, "x1", 1, 1);
        let x2 = var(&mut a, "x2", 2, 1);
        let two = a.add(ExprNode::Constant(2.0));
        let seven = a.add(ExprNode::Constant(7.0));
        let four = a.add(ExprNode::Constant(4.0));

        let p = bin(&mut a, BinOp::Pow, x0, two); // x0^2
        let neg = a.add(ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand: x1,
        });
        let prod = bin(&mut a, BinOp::Mul, x1, x2);
        let div = bin(&mut a, BinOp::Div, prod, four); // x1*x2/4
        let s = bin(&mut a, BinOp::Add, p, neg);
        let s = bin(&mut a, BinOp::Add, s, div);
        let root = bin(&mut a, BinOp::Sub, s, seven);

        let q = a.quadratic_form(root, 1_000).expect("should extract");
        let mut checked = 0;
        for pt in [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [-1.5, 0.25, 4.0],
            [1e3, -1e3, 1e-3],
        ] {
            let want = a.evaluate(root, &pt);
            let got = qf_eval(&q, &pt);
            assert!(
                (want - got).abs() <= 1e-9 * want.abs().max(1.0),
                "point {pt:?}: evaluate={want} quadratic_form={got}"
            );
            checked += 1;
        }
        assert_eq!(checked, 4);
    }

    #[test]
    fn test_quadratic_form_declines_non_quadratic() {
        // Every arm here must DECLINE, not approximate. `is_quadratic` agrees.
        let mut a = ExprArena::new();
        let x0 = var(&mut a, "x0", 0, 1);
        let x1 = var(&mut a, "x1", 1, 1);
        let three = a.add(ExprNode::Constant(3.0));

        let exp = a.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x0],
        });
        assert!(
            a.quadratic_form(exp, 1_000).is_none(),
            "exp(x) is not quadratic"
        );

        let ratio = bin(&mut a, BinOp::Div, x0, x1);
        assert!(
            a.quadratic_form(ratio, 1_000).is_none(),
            "x0/x1 is not polynomial"
        );

        // |x| is piecewise, not degree 1 -- treating it as linear certified a
        // false optimum in #739.
        let abs = a.add(ExprNode::UnaryOp {
            op: UnOp::Abs,
            operand: x0,
        });
        assert!(
            a.quadratic_form(abs, 1_000).is_none(),
            "abs(x) is not quadratic"
        );
        assert!(!a.is_quadratic(abs));

        let cube = bin(&mut a, BinOp::Pow, x0, three);
        assert!(
            a.quadratic_form(cube, 1_000).is_none(),
            "x^3 exceeds degree 2"
        );

        // Degree 3 as a product of a square and a variable.
        let sq = bin(&mut a, BinOp::Mul, x0, x0);
        let cubed = bin(&mut a, BinOp::Mul, sq, x1);
        assert!(
            a.quadratic_form(cubed, 1_000).is_none(),
            "x0^2*x1 exceeds degree 2"
        );

        // An axis reduction is array-valued; collapsing it answers a different
        // model (#1160), so it is refused here as it is in `evaluate`.
        let axis_sum = a.add(ExprNode::Sum {
            operand: x0,
            axis: Some(0),
        });
        assert!(
            a.quadratic_form(axis_sum, 1_000).is_none(),
            "axis sum is refused"
        );
    }

    #[test]
    fn test_quadratic_form_deep_chain_does_not_overflow() {
        // A `.nl` objective is a left-nested chain -- 18,499 `+` nodes deep on
        // `unitcommit_200_100_1_mod_8`. A recursive walk blows the stack here.
        let mut a = ExprArena::new();
        let n = 100_000usize;
        let x = var(&mut a, "x", 0, 1);
        let mut acc = a.add(ExprNode::Constant(0.0));
        for k in 0..n {
            let c = a.add(ExprNode::Constant((k % 7) as f64));
            let t = bin(&mut a, BinOp::Mul, c, x);
            acc = bin(&mut a, BinOp::Add, acc, t);
        }
        // A budget of 16 live coefficients proves the walk holds only the
        // frontier: the chain has 100,000 terms but never more than a handful
        // alive at once.
        let q = a
            .quadratic_form(acc, 16)
            .expect("deep chain should extract");
        let want: f64 = (0..n).map(|k| (k % 7) as f64).sum();
        assert_eq!(q.linear[&0], want);
        assert_eq!(q.constant, 0.0);
    }

    #[test]
    fn test_quadratic_form_array_matmul() {
        // x' x for a 3-vector, via MatMul -- the array path.
        let mut a = ExprArena::new();
        let x = var(&mut a, "x", 0, 3);
        let root = a.add(ExprNode::MatMul { left: x, right: x });
        let q = a.quadratic_form(root, 1_000).expect("should extract");
        assert_eq!(q.quadratic.len(), 3);
        for i in 0..3 {
            assert_eq!(q.quadratic[&(i, i)], 1.0);
        }
        let pt = [1.0, -2.0, 3.0];
        assert_eq!(qf_eval(&q, &pt), a.evaluate(root, &pt));
    }

    /// A matrix product is one node, so the walk asks for the time inside it too.
    #[test]
    fn a_quadratic_form_ends_with_its_deadline() {
        use std::time::Duration;
        let n = 500;
        let mut a = ExprArena::new();
        let x = a.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: n,
            shape: vec![n],
        });
        let q = a.add(ExprNode::ConstantArray(
            (0..n * n).map(|k| 1.0 + k as f64).collect(),
            vec![n, n],
        ));
        let xq = a.add(ExprNode::MatMul { left: x, right: q });
        let xqx = a.add(ExprNode::MatMul { left: xq, right: x });
        let begin = Instant::now();
        let whole = a.quadratic_form(xqx, usize::MAX).unwrap();
        let full = begin.elapsed();
        assert_eq!(whole.n_terms(), n * (n + 1) / 2);

        let part = full / 8;
        let begin = Instant::now();
        assert!(a
            .quadratic_form_until(xqx, usize::MAX, Some(begin + part))
            .is_none());
        let took = begin.elapsed();
        assert!(took < full / 2, "{took:?} of {full:?}");
        // Time enough changes nothing.
        let late = Some(Instant::now() + Duration::from_secs(3600));
        assert_eq!(a.quadratic_form_until(xqx, usize::MAX, late), Some(whole));
    }

    #[test]
    fn test_quadratic_form_2d_matmul_follows_numpy_1845() {
        // sum(B * (A @ X)) with X (2, 2): the walk used to contract A's and X's
        // flat vectors into one scalar. Coefficient of X[p, j] is
        // sum_i B[i, j] * A[i, p].
        let mut a = ExprArena::new();
        let x = a.add(ExprNode::Variable {
            name: "X".into(),
            index: 0,
            size: 4,
            shape: vec![2, 2],
        });
        let am = [2.0, -1.0, 0.5, 1.0];
        let bm = [1.0, 0.0, 3.0, -2.0];
        let ca = a.add(ExprNode::ConstantArray(am.to_vec(), vec![2, 2]));
        let cb = a.add(ExprNode::ConstantArray(bm.to_vec(), vec![2, 2]));
        let mm = a.add(ExprNode::MatMul { left: ca, right: x });
        let prod = bin(&mut a, BinOp::Mul, cb, mm);
        let root = a.add(ExprNode::Sum {
            operand: prod,
            axis: None,
        });
        let q = a.quadratic_form(root, 1_000).expect("should extract");
        assert!(q.quadratic.is_empty());
        for p in 0..2 {
            for j in 0..2 {
                let want: f64 = (0..2).map(|i| bm[i * 2 + j] * am[i * 2 + p]).sum();
                assert_eq!(q.linear.get(&(p * 2 + j)).copied().unwrap_or(0.0), want);
            }
        }
        // The scalar evaluator has no array semantics for a 2-D matmul: NaN
        // (decline), not the flat dot product it used to return.
        assert!(a.evaluate(mm, &[1.0, 0.5, 0.2, 1.0]).is_nan());
    }

    #[test]
    fn test_quadratic_form_broadcasts_by_shape_1845() {
        // (2, 1) * (1, 2) is a (2, 2) outer product; zipping the two length-2
        // flat vectors (what flat-length broadcasting did) is a different sum.
        let mut a = ExprArena::new();
        let x = a.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 2,
            shape: vec![1, 2],
        });
        let col = a.add(ExprNode::ConstantArray(vec![3.0, 5.0], vec![2, 1]));
        let prod = bin(&mut a, BinOp::Mul, col, x);
        let root = a.add(ExprNode::Sum {
            operand: prod,
            axis: None,
        });
        let q = a.quadratic_form(root, 1_000).expect("should extract");
        assert_eq!(q.linear[&0], 8.0);
        assert_eq!(q.linear[&1], 8.0);
    }

    #[test]
    fn test_quadratic_form_respects_term_budget() {
        // The budget exists so a would-be dense `Q` is never materialized.
        // A 200-variable dense form is 20,100 coefficients.
        let mut a = ExprArena::new();
        let x = var(&mut a, "x", 0, 200);
        let root = a.add(ExprNode::MatMul { left: x, right: x });
        assert!(
            a.quadratic_form(root, 10).is_none(),
            "should decline under budget"
        );
        assert!(
            a.quadratic_form(root, 1_000_000).is_some(),
            "should extract with budget"
        );
    }

    #[test]
    fn test_quadratic_form_coo_is_sorted_and_deterministic() {
        // COO output must be byte-reproducible: iterating the hash maps
        // directly would not be.
        let mut a = ExprArena::new();
        let x = var(&mut a, "x", 0, 40);
        let root = a.add(ExprNode::MatMul { left: x, right: x });
        let q = a.quadratic_form(root, 1_000_000).unwrap();
        let first = q.to_coo();
        for _ in 0..5 {
            let again = a.quadratic_form(root, 1_000_000).unwrap().to_coo();
            assert_eq!(first, again);
        }
        let (qi, qj, _, _, _, _) = &first;
        let mut keys: Vec<(usize, usize)> = qi.iter().copied().zip(qj.iter().copied()).collect();
        let sorted = {
            let mut k = keys.clone();
            k.sort();
            k
        };
        assert_eq!(keys, sorted, "COO entries must be in ascending key order");
        keys.dedup();
        assert_eq!(keys.len(), qi.len(), "no duplicate COO keys");
        // i <= j for every entry.
        assert!(qi.iter().zip(qj.iter()).all(|(i, j)| i <= j));
    }

    #[test]
    fn test_arena_add_get() {
        let mut arena = ExprArena::new();
        let c = arena.add(ExprNode::Constant(3.14));
        assert_eq!(c, ExprId(0));
        assert_eq!(arena.len(), 1);
        match arena.get(c) {
            ExprNode::Constant(v) => assert!((v - 3.14).abs() < 1e-15),
            _ => panic!("expected Constant"),
        }
    }

    /// #2191 class: a near-integer exponent is not a monomial. `max_degree`
    /// read `x^(1 + 2^-43)` as linear within 1e-12, and the LP route then
    /// linearised it into a certified false optimum.
    #[test]
    fn near_integer_exponent_is_not_polynomial() {
        let mut checked = 0;
        for (p, expect_lin, expect_quad) in [
            (1.0, true, true),
            (2.0, false, true),
            (0.0, true, true),
            (1.0 + 2f64.powi(-43), false, false),
            (1.0 - 2f64.powi(-43), false, false),
            (2.0 + 2f64.powi(-42), false, false),
            (2f64.powi(-50), false, false),
        ] {
            let mut arena = ExprArena::new();
            let x0 = arena.add(ExprNode::Variable {
                name: "x".into(),
                index: 0,
                size: 1,
                shape: vec![],
            });
            let c = arena.add(ExprNode::Constant(p));
            let pw = arena.add(ExprNode::BinaryOp {
                op: BinOp::Pow,
                left: x0,
                right: c,
            });
            assert_eq!(arena.is_linear(pw), expect_lin, "is_linear(x^{p:e})");
            assert_eq!(arena.is_quadratic(pw), expect_quad, "is_quadratic(x^{p:e})");
            checked += 1;
        }
        assert_eq!(checked, 7);
    }

    /// Like terms are added up in floating point, and the form knows where that loses
    /// digits that a row needs.
    #[test]
    fn a_form_knows_whether_it_kept_its_digits() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let mut sum = |parts: &[f64], constants: &[f64]| {
            let mut terms: Vec<ExprId> = Vec::new();
            for &c in parts {
                let k = arena.add(ExprNode::Constant(c));
                terms.push(arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: k,
                    right: x,
                }));
            }
            terms.extend(constants.iter().map(|&c| arena.add(ExprNode::Constant(c))));
            let all = terms.into_iter().reduce(|left, right| {
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left,
                    right,
                })
            });
            arena.quadratic_form(all.unwrap(), 100).unwrap()
        };
        let big = 2f64.powi(60);
        let lost = sum(&[-2.0, big, -big], &[]);
        assert!(lost.linear.is_empty(), "the premise: it is read as 0");
        assert!(!lost.keeps_its_digits(1.0));
        assert!(!sum(&[-2.0, big, 3.0 - big], &[]).keeps_its_digits(1.0));
        assert!(!sum(&[1.0], &[0.5, big, -big]).keeps_its_digits(1.0));
        // One more than 2^53: a column that goes to 3 is off by 3, one at 0 by nothing.
        let rounded = sum(&[2f64.powi(53), 1.0], &[]);
        assert!(!rounded.keeps_its_digits(3.0) && rounded.keeps_its_digits(0.0));
        // Decimals, whole numbers, and terms that go for good.
        for kept in [&[0.1, 0.2][..], &[3e12 - 2.0, -3e12], &[7.0, -7.0], &[1.0]] {
            assert!(sum(kept, &[0.1, 0.7]).keeps_its_digits(f64::INFINITY));
        }
    }

    /// The two short ways of [`QuadForm::add_product`] give the sums of the long one.
    #[test]
    fn adding_a_product_is_adding_what_mul_gives() {
        let affine = |constant: f64, terms: &[(usize, f64)]| QuadForm {
            constant,
            linear: terms.iter().copied().collect(),
            deg: 1,
            ..Default::default()
        };
        let mut forms: Vec<QuadForm> = [0.0, -0.0, 1.0, -2.5, f64::INFINITY, f64::NAN]
            .into_iter()
            .map(QuadForm::constant)
            .collect();
        forms.extend([
            QuadForm::variable(0),
            QuadForm::variable(3),
            affine(0.0, &[(0, -1.5)]),
            affine(0.0, &[(0, 2.0), (1, -0.5), (3, 1.0)]),
            affine(4.0, &[(0, 1.0)]),
            affine(-1.0, &[(1, 1.0), (2, 3.0)]),
            affine(0.0, &[(2, f64::INFINITY)]),
        ]);
        let square = forms[9].mul(&forms[11]).unwrap();
        forms.push(square.clone());
        let nonzero = |q: &QuadForm| {
            let linear = q.linear.iter().filter(|(_, v)| **v != 0.0);
            let quadratic = q.quadratic.iter().filter(|(_, v)| **v != 0.0);
            let linear: std::collections::BTreeMap<usize, f64> =
                linear.map(|(k, v)| (*k, *v)).collect();
            let quadratic: std::collections::BTreeMap<(usize, usize), f64> =
                quadratic.map(|(k, v)| (*k, *v)).collect();
            (q.constant, linear, quadratic, q.deg)
        };
        let mut finite = 0;
        for a in &forms {
            for b in &forms {
                let (mut short, mut long) = (square.clone(), square.clone());
                let product = a.mul(b);
                assert_eq!(short.add_product(a, b).is_some(), product.is_some());
                let Some(product) = product else { continue };
                long.add_assign_scaled(&product, 1.0);
                assert_eq!(short.is_finite(), long.is_finite(), "{a:?} {b:?}");
                if long.is_finite() {
                    assert_eq!(nonzero(&short), nonzero(&long), "{a:?} {b:?}");
                    finite += 1;
                }
            }
        }
        assert!(finite > 60, "{finite}");
    }

    /// The low bits choose the bucket: the columns, their pairs and the columns of a
    /// wide stride all have to spread over them.
    #[test]
    fn the_hash_of_a_column_reaches_its_low_bits() {
        use std::hash::{BuildHasher, BuildHasherDefault};
        let of = BuildHasherDefault::<ColumnHasher>::default();
        let most = |hashes: Vec<u64>| {
            let mut held = [0usize; 256];
            for h in &hashes {
                held[(h % 256) as usize] += 1;
            }
            (held.into_iter().max().unwrap(), hashes.len() / 256)
        };
        let pairs = (0..256usize).flat_map(|i| (i..256).map(move |j| (i, j)));
        for (most, mean) in [
            most((0..32768usize).map(|k| of.hash_one(k)).collect()),
            most((0..32768usize).map(|k| of.hash_one(k << 20)).collect()),
            most(pairs.map(|k| of.hash_one(k)).collect()),
        ] {
            assert!(most < 3 * mean, "{most} of {mean}");
        }
    }

    #[test]
    fn test_linear_detection() {
        let mut arena = ExprArena::new();
        // x0 + 3.0
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let c3 = arena.add(ExprNode::Constant(3.0));
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x0,
            right: c3,
        });
        assert!(arena.is_linear(sum));
        assert!(arena.is_quadratic(sum));
    }

    #[test]
    fn test_quadratic_detection() {
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let c2 = arena.add(ExprNode::Constant(2.0));
        let sq = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: x0,
            right: c2,
        });
        assert!(!arena.is_linear(sq));
        assert!(arena.is_quadratic(sq));
    }

    #[test]
    fn test_nonlinear_detection() {
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x0],
        });
        assert!(!arena.is_linear(exp_x));
        assert!(!arena.is_quadratic(exp_x));
    }

    #[test]
    fn test_abs_of_variable_is_not_linear_or_quadratic() {
        // Issue #739: abs(linear) is piecewise linear, NOT linear. Classifying
        // it as degree 1 sent |x| models down the LP fast path, which baked in
        // one side's slope (false optimal certificate / dropped constraint).
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let abs_x = arena.add(ExprNode::UnaryOp {
            op: UnOp::Abs,
            operand: x0,
        });
        assert!(!arena.is_linear(abs_x));
        assert!(!arena.is_quadratic(abs_x));

        // abs buried in an otherwise-linear sum still poisons the degree.
        let c3 = arena.add(ExprNode::Constant(3.0));
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: abs_x,
            right: c3,
        });
        assert!(!arena.is_linear(sum));
        assert!(!arena.is_quadratic(sum));
    }

    #[test]
    fn test_abs_of_constant_is_constant_degree() {
        // abs of a genuine constant folds to degree 0: x + |c| must stay linear.
        let mut arena = ExprArena::new();
        let c = arena.add(ExprNode::Constant(-3.0));
        let abs_c = arena.add(ExprNode::UnaryOp {
            op: UnOp::Abs,
            operand: c,
        });
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x0,
            right: abs_c,
        });
        assert!(arena.is_linear(sum));
    }

    #[test]
    fn test_bilinear_detection() {
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let x1 = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x0,
            right: x1,
        });
        assert!(arena.is_bilinear(prod));
        assert!(arena.is_quadratic(prod));
    }

    #[test]
    fn test_not_bilinear_same_var() {
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let x0b = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x0,
            right: x0b,
        });
        // x * x is quadratic but NOT bilinear (same variable)
        assert!(!arena.is_bilinear(prod));
    }

    #[test]
    fn test_evaluate_constant() {
        let mut arena = ExprArena::new();
        let c = arena.add(ExprNode::Constant(42.0));
        assert!((arena.evaluate(c, &[]) - 42.0).abs() < 1e-15);
    }

    #[test]
    fn test_evaluate_linear() {
        // 2*x + 3
        let mut arena = ExprArena::new();
        let x0 = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let c2 = arena.add(ExprNode::Constant(2.0));
        let c3 = arena.add(ExprNode::Constant(3.0));
        let mul = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c2,
            right: x0,
        });
        let add = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: mul,
            right: c3,
        });
        let val = arena.evaluate(add, &[5.0]);
        assert!((val - 13.0).abs() < 1e-15);
    }

    #[test]
    fn test_evaluate_quadratic() {
        // x^2 + y^2
        let model = ModelRepr {
            arena: {
                let mut a = ExprArena::new();
                let x = a.add(ExprNode::Variable {
                    name: "x".into(),
                    index: 0,
                    size: 1,
                    shape: vec![],
                });
                let y = a.add(ExprNode::Variable {
                    name: "y".into(),
                    index: 1,
                    size: 1,
                    shape: vec![],
                });
                let c2 = a.add(ExprNode::Constant(2.0));
                let c2b = a.add(ExprNode::Constant(2.0));
                let xsq = a.add(ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    left: x,
                    right: c2,
                });
                let ysq = a.add(ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    left: y,
                    right: c2b,
                });
                let _sum = a.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: xsq,
                    right: ysq,
                });
                a
            },
            objective: ExprId(6), // the sum node
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![-1e20],
                    ub: vec![1e20],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![-1e20],
                    ub: vec![1e20],
                },
            ],
            n_vars: 2,
        };
        let val = model.evaluate_objective(&[3.0, 4.0]);
        assert!((val - 25.0).abs() < 1e-15); // 9 + 16 = 25
    }

    #[test]
    fn test_evaluate_exp() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x],
        });
        let val = arena.evaluate(exp_x, &[1.0]);
        assert!((val - 1.0_f64.exp()).abs() < 1e-14);
    }

    #[test]
    fn test_evaluate_vector_norm_and_prod() {
        // Regression: norm/prod over an array argument must reduce over the
        // vector components, not return NaN (the old single-scalar stub).
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 2,
            shape: vec![2],
        });
        let pt = [3.0_f64, -4.0_f64];
        let n1 = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Norm1,
            args: vec![x],
        });
        let n2 = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Norm2,
            args: vec![x],
        });
        let ninf = arena.add(ExprNode::FunctionCall {
            func: MathFunc::NormInf,
            args: vec![x],
        });
        let pr = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Prod,
            args: vec![x],
        });
        assert!((arena.evaluate(n1, &pt) - 7.0).abs() < 1e-12);
        assert!((arena.evaluate(n2, &pt) - 5.0).abs() < 1e-12);
        assert!((arena.evaluate(ninf, &pt) - 4.0).abs() < 1e-12);
        assert!((arena.evaluate(pr, &pt) - (-12.0)).abs() < 1e-12);
    }

    #[test]
    fn test_index_spec_to_flat() {
        assert_eq!(index_spec_to_flat(&IndexSpec::Scalar(3), &[5]), Some(3));
        // 2D: shape (3, 4), index (1, 2) => 1*4 + 2 = 6
        assert_eq!(
            index_spec_to_flat(&IndexSpec::Tuple(vec![1, 2]), &[3, 4]),
            Some(6)
        );
        // A short integer index is a sub-array, and a slice is not one element:
        // neither has a single slot (they used to alias flat 1 and flat 0).
        assert_eq!(index_spec_to_flat(&IndexSpec::Scalar(1), &[3, 4]), None);
        assert_eq!(
            index_spec_to_flat(&IndexSpec::Tuple(vec![1]), &[2, 3, 4]),
            None
        );
        let full = IndexSpec::Multi(vec![IndexElem::FULL]);
        assert_eq!(index_spec_to_flat(&full, &[3]), None);
    }

    #[test]
    fn test_builder_index_names_one_element_on_any_rank() {
        // The fast-API builder addresses a FLAT column of a variable block. On a
        // rank >= 2 block that must be a full-arity index: a bare `Scalar(col)` is
        // the numpy sub-array `X[col]` there.
        let mut b = ModelBuilder::new();
        let shape = vec![2, 3];
        let v = b.add_variable(
            "X".into(),
            VarType::Continuous,
            shape.clone(),
            vec![0.0; 6],
            vec![1.0; 6],
        );
        let one_d = b.add_variable(
            "y".into(),
            VarType::Continuous,
            vec![4],
            vec![0.0; 4],
            vec![1.0; 4],
        );
        for col in 0..6 {
            let id = b.get_index_node(v, col);
            match b.arena.get(id) {
                ExprNode::Index { index, .. } => {
                    assert_eq!(index_spec_collect_flat(index, &shape), vec![col]);
                    assert_eq!(index_spec_to_flat(index, &shape), Some(col));
                }
                other => panic!("expected an Index node, got {other:?}"),
            }
        }
        let id = b.get_index_node(one_d, 3);
        match b.arena.get(id) {
            ExprNode::Index { index, .. } => assert_eq!(index, &IndexSpec::Scalar(3)),
            other => panic!("expected an Index node, got {other:?}"),
        }
    }

    #[test]
    fn test_short_integer_index_selects_subarray() {
        // `Q[1]` on (2, 3) is row 1 -> flat 3, 4, 5 (numpy), not flat element 1.
        assert_eq!(
            index_spec_collect_flat(&IndexSpec::Scalar(1), &[2, 3]),
            vec![3, 4, 5]
        );
        // `Q[1]` on (2, 2, 3) -> flat 6..12; `Q[1, 0]` (a short Tuple) -> 6, 7, 8.
        assert_eq!(
            index_spec_collect_flat(&IndexSpec::Scalar(1), &[2, 2, 3]),
            (6..12).collect::<Vec<_>>()
        );
        assert_eq!(
            index_spec_collect_flat(&IndexSpec::Tuple(vec![1, 0]), &[2, 2, 3]),
            vec![6, 7, 8]
        );
        // Full-arity indices are unchanged: one element.
        assert_eq!(
            index_spec_collect_flat(&IndexSpec::Scalar(2), &[5]),
            vec![2]
        );
        assert_eq!(
            index_spec_collect_flat(&IndexSpec::Tuple(vec![1, 2]), &[3, 4]),
            vec![6]
        );
    }

    #[test]
    fn test_newaxis_selects_like_numpy() {
        // #1516: `x[:, None]` on x of shape (3,) selects x[0], x[1], x[2].
        let spec = IndexSpec::Multi(vec![IndexElem::FULL, IndexElem::NewAxis]);
        assert_eq!(index_spec_collect_flat(&spec, &[3]), vec![0, 1, 2]);
        // `y[:, 1, None]` on (3, 2): column 1 -> flat 1, 3, 5. A NewAxis must
        // not shift the base axis the scalar addresses.
        let spec = IndexSpec::Multi(vec![
            IndexElem::FULL,
            IndexElem::Scalar(1),
            IndexElem::NewAxis,
        ]);
        assert_eq!(index_spec_collect_flat(&spec, &[3, 2]), vec![1, 3, 5]);
        // `y[None, 2]` on (3, 2): row 2 -> flat 4, 5 (trailing axis kept whole).
        let spec = IndexSpec::Multi(vec![IndexElem::NewAxis, IndexElem::Scalar(2)]);
        assert_eq!(index_spec_collect_flat(&spec, &[3, 2]), vec![4, 5]);
        // A scalar-only spec with a NewAxis still names one element.
        let spec = IndexSpec::Multi(vec![
            IndexElem::Scalar(2),
            IndexElem::NewAxis,
            IndexElem::Scalar(1),
        ]);
        assert_eq!(index_spec_to_flat(&spec, &[3, 2]), Some(5));
    }

    #[test]
    fn test_ellipsis_selects_like_numpy() {
        // #1516: `y[..., 1]` on (3, 2) is column 1 -> flat 1, 3, 5; the
        // ellipsis spans the leading axis, not zero axes.
        let spec = IndexSpec::Multi(vec![IndexElem::Ellipsis, IndexElem::Scalar(1)]);
        assert_eq!(index_spec_collect_flat(&spec, &[3, 2]), vec![1, 3, 5]);
        // `y[2, ...]` -> row 2; `y[..., None]` -> every element, in order.
        let spec = IndexSpec::Multi(vec![IndexElem::Scalar(2), IndexElem::Ellipsis]);
        assert_eq!(index_spec_collect_flat(&spec, &[3, 2]), vec![4, 5]);
        let spec = IndexSpec::Multi(vec![IndexElem::Ellipsis, IndexElem::NewAxis]);
        assert_eq!(
            index_spec_collect_flat(&spec, &[3, 2]),
            vec![0, 1, 2, 3, 4, 5]
        );
        // An ellipsis spanning zero axes leaves a pure scalar index.
        let spec = IndexSpec::Multi(vec![
            IndexElem::Scalar(1),
            IndexElem::Ellipsis,
            IndexElem::Scalar(0),
        ]);
        assert_eq!(index_spec_to_flat(&spec, &[3, 2]), Some(2));
    }

    #[test]
    fn test_partial_multi_index_keeps_trailing_axes() {
        // `y[:1]` on (3, 2) is row 0 -- both of its elements. Before the padding
        // the short index aligned with the TRAILING axis and returned [0] only.
        let spec = IndexSpec::Multi(vec![IndexElem::Slice {
            start: None,
            stop: Some(1),
            step: None,
        }]);
        assert_eq!(index_spec_collect_flat(&spec, &[3, 2]), vec![0, 1]);
    }

    #[test]
    fn test_axis_reduced_sum_is_not_scalar_representable() {
        // #1160: `sum(A, axis=k)` is ARRAY-valued -- one row per surviving
        // element. This evaluator returns one f64, so the only honest answer is
        // NaN (the arena's "not scalar-representable" signal, which every
        // repr-based extractor checks for). Returning the full sum answered a
        // DIFFERENT model: `sum(A, axis=1) <= b` was extracted as the single row
        // `sum(A) <= b` and its optimum certified.
        let mut arena = ExprArena::new();
        let a = arena.add(ExprNode::Variable {
            name: "A".into(),
            index: 0,
            size: 6,
            shape: vec![2, 3],
        });
        let pt = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];

        let full = arena.add(ExprNode::Sum {
            operand: a,
            axis: None,
        });
        assert!((arena.evaluate(full, &pt) - 21.0).abs() < 1e-12);

        for axis in [0_usize, 1] {
            let reduced = arena.add(ExprNode::Sum {
                operand: a,
                axis: Some(axis),
            });
            let v = arena.evaluate(reduced, &pt);
            assert!(v.is_nan(), "axis={axis} evaluated to {v}, expected NaN");
        }
    }

    #[test]
    fn test_evaluate_sum_over() {
        // sum of [c1, c2, c3] = 6.0
        let mut arena = ExprArena::new();
        let c1 = arena.add(ExprNode::Constant(1.0));
        let c2 = arena.add(ExprNode::Constant(2.0));
        let c3 = arena.add(ExprNode::Constant(3.0));
        let s = arena.add(ExprNode::SumOver {
            terms: vec![c1, c2, c3],
        });
        assert!((arena.evaluate(s, &[]) - 6.0).abs() < 1e-15);
    }

    #[test]
    fn test_unary_neg() {
        let mut arena = ExprArena::new();
        let c = arena.add(ExprNode::Constant(5.0));
        let neg = arena.add(ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand: c,
        });
        assert!((arena.evaluate(neg, &[]) - (-5.0)).abs() < 1e-15);
    }

    #[test]
    fn test_default_arena() {
        let arena = ExprArena::default();
        assert!(arena.is_empty());
    }

    // ─────────────────────────────────────────────────────────────
    // Phase 4 CSE / hash-consing (structural interning)
    // ─────────────────────────────────────────────────────────────

    #[test]
    fn test_intern_same_subexpr_returns_same_id() {
        // Building the identical subexpression twice returns the SAME id and
        // does not append a duplicate node.
        let mut arena = ExprArena::new();
        arena.enable_interning();
        let x = arena.intern(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let c2 = arena.intern(ExprNode::Constant(2.0));
        let c2_again = arena.intern(ExprNode::Constant(2.0));
        assert_eq!(c2, c2_again, "identical constants must intern to one id");

        let prod1 = arena.intern(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c2,
            right: x,
        });
        let prod2 = arena.intern(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c2_again,
            right: x,
        });
        assert_eq!(prod1, prod2, "identical products must intern to one id");
        // Nodes present: x, c2, prod  → exactly 3 (no duplicate constant/product).
        assert_eq!(arena.len(), 3);
    }

    #[test]
    fn test_intern_structurally_different_get_different_ids() {
        let mut arena = ExprArena::new();
        arena.enable_interning();
        let x = arena.intern(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.intern(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        // Different variable indices → different ids.
        assert_ne!(x, y);
        // Different operator over the same operands → different ids.
        let add = arena.intern(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: y,
        });
        let mul = arena.intern(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        });
        assert_ne!(add, mul);
        // Different operand ORDER is NOT merged (commutative operands not reordered).
        let add_rev = arena.intern(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: y,
            right: x,
        });
        assert_ne!(add, add_rev, "operand order is not canonicalized");
        // Constants distinguished bit-exactly: 0.0 vs -0.0 must not merge.
        let cp = arena.intern(ExprNode::Constant(0.0));
        let cn = arena.intern(ExprNode::Constant(-0.0));
        assert_ne!(cp, cn, "+0.0 and -0.0 must not intern together");
    }

    #[test]
    fn test_intern_disabled_appends_like_add() {
        let mut arena = ExprArena::new();
        // No enable_interning → intern must behave exactly like add.
        let a = arena.intern(ExprNode::Constant(1.0));
        let b = arena.intern(ExprNode::Constant(1.0));
        assert_ne!(a, b, "with interning off, duplicates are distinct nodes");
        assert_eq!(arena.len(), 2);
        assert!(!arena.interning_enabled());
    }

    #[test]
    fn test_intern_seeds_from_existing_nodes() {
        // A node added BEFORE enabling interning is found by a later intern of an
        // equal node (enable seeds the table from pre-existing nodes).
        let mut arena = ExprArena::new();
        let c = arena.add(ExprNode::Constant(7.0));
        arena.enable_interning();
        let c2 = arena.intern(ExprNode::Constant(7.0));
        assert_eq!(c, c2);
        assert_eq!(arena.len(), 1);
    }

    #[test]
    fn test_intern_table_never_merges_on_a_hash_collision() {
        // #2293: the table keys on a 64-bit hash, so two different structures
        // can share one. Force that: both nodes are recorded under the same hash,
        // and each must still be found as itself, and only itself.
        let nodes = vec![
            ExprNode::Constant(1.0),
            ExprNode::Constant(2.0),
            ExprNode::Constant(3.0),
        ];
        let key = |i: usize| StructuralKey::of(&nodes[i]);
        let mut t = InternTable::default();
        assert_eq!(t.get(&nodes, 7, &key(0)), None);
        t.insert(7, ExprId(0));
        assert_eq!(
            t.get(&nodes, 7, &key(1)),
            None,
            "a collision must not merge"
        );
        t.insert(7, ExprId(1));
        t.insert(7, ExprId(2));
        assert_eq!(t.get(&nodes, 7, &key(0)), Some(ExprId(0)));
        assert_eq!(t.get(&nodes, 7, &key(1)), Some(ExprId(1)));
        assert_eq!(t.get(&nodes, 7, &key(2)), Some(ExprId(2)));
        // A hash nothing was recorded under finds nothing, whatever the key.
        assert_eq!(t.get(&nodes, 8, &key(0)), None);
        assert_eq!(t.collisions.get(&7).map(Vec::len), Some(2));
    }

    #[test]
    fn test_intern_table_entry_is_hash_and_id() {
        // #2293: the table holds a hash and an id per node, not an owned key.
        // The owned `(StructuralKey, ExprId)` it replaced was 80 B per bucket
        // plus a heap copy of every operand list; at 2.06M nodes that table was
        // the peak of the whole evaluator build.
        assert_eq!(std::mem::size_of::<(u64, ExprId)>(), 16);
        let mut arena = ExprArena::new();
        arena.enable_interning();
        let x = arena.intern(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 4,
            shape: vec![4],
        });
        for i in 0..1000usize {
            arena.intern(ExprNode::Index {
                base: x,
                index: IndexSpec::Tuple(vec![i % 4, i]),
            });
        }
        let t = arena.intern.as_ref().expect("interning is on");
        assert_eq!(t.first.len(), 1001);
        assert!(t.collisions.is_empty());
    }

    #[test]
    fn test_intern_keys_floats_and_payloads_by_bit_pattern() {
        // The rules the owned key had, held by the borrowed one: floats compare
        // by IEEE-754 bits (0.0 and -0.0 never merge, one NaN pattern merges with
        // itself), and a parameter is (name, value bits, shape).
        let mut arena = ExprArena::new();
        arena.enable_interning();
        let z = arena.intern(ExprNode::Constant(0.0));
        assert_ne!(z, arena.intern(ExprNode::Constant(-0.0)));
        let nan = arena.intern(ExprNode::Constant(f64::NAN));
        assert_eq!(nan, arena.intern(ExprNode::Constant(f64::NAN)));
        let a = arena.intern(ExprNode::ConstantArray(vec![0.0, 1.0], vec![2]));
        assert_ne!(
            a,
            arena.intern(ExprNode::ConstantArray(vec![-0.0, 1.0], vec![2]))
        );
        assert_ne!(
            a,
            arena.intern(ExprNode::ConstantArray(vec![0.0, 1.0], vec![2, 1]))
        );
        assert_eq!(
            a,
            arena.intern(ExprNode::ConstantArray(vec![0.0, 1.0], vec![2]))
        );
        let p = |name: &str, v: f64| ExprNode::Parameter {
            name: name.into(),
            value: vec![v],
            shape: vec![],
        };
        let p1 = arena.intern(p("p", 1.0));
        assert_eq!(p1, arena.intern(p("p", 1.0)));
        assert_ne!(p1, arena.intern(p("q", 1.0)));
        assert_ne!(p1, arena.intern(p("p", 2.0)));
        // An array and a scalar with the same bits are different shapes.
        let one = arena.intern(ExprNode::Constant(1.0));
        assert_ne!(
            one,
            arena.intern(ExprNode::ConstantArray(vec![1.0], vec![1]))
        );
    }

    /// Build a moderately deep expression with heavy structural sharing, once
    /// with interning ON and once with interning OFF, then assert both arenas
    /// evaluate the same objective id to within 1e-12 on random points — the
    /// deduped arena must be evaluation-equivalent to the naive one. Returns the
    /// (deduped_len, naive_len) node counts so the test can also assert dedup
    /// actually removed nodes.
    fn build_shared_expr(intern: bool) -> (ExprArena, ExprId) {
        let mut a = ExprArena::new();
        // Three variables, added first (identity by index).
        let vars: Vec<ExprId> = (0..3)
            .map(|i| {
                a.add(ExprNode::Variable {
                    name: format!("x{i}"),
                    index: i,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        if intern {
            a.enable_interning();
        }
        // Helper builders that go through intern (a no-op append when disabled).
        let mk = |a: &mut ExprArena, n: ExprNode| a.intern(n);

        // Common subexpression t = x0*x1 + x2, built repeatedly.
        let build_t = |a: &mut ExprArena| -> ExprId {
            let p = mk(
                a,
                ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: vars[0],
                    right: vars[1],
                },
            );
            mk(
                a,
                ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: p,
                    right: vars[2],
                },
            )
        };
        // Build t four separate times; with interning they collapse to one.
        let t1 = build_t(&mut a);
        let t2 = build_t(&mut a);
        let t3 = build_t(&mut a);
        let t4 = build_t(&mut a);

        // f = exp(t1) + exp(t2) + t3*t4  (exp(t1)==exp(t2) structurally)
        let e1 = mk(
            &mut a,
            ExprNode::FunctionCall {
                func: MathFunc::Exp,
                args: vec![t1],
            },
        );
        let e2 = mk(
            &mut a,
            ExprNode::FunctionCall {
                func: MathFunc::Exp,
                args: vec![t2],
            },
        );
        let sum_e = mk(
            &mut a,
            ExprNode::BinaryOp {
                op: BinOp::Add,
                left: e1,
                right: e2,
            },
        );
        let prod_t = mk(
            &mut a,
            ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: t3,
                right: t4,
            },
        );
        let f = mk(
            &mut a,
            ExprNode::BinaryOp {
                op: BinOp::Add,
                left: sum_e,
                right: prod_t,
            },
        );
        (a, f)
    }

    #[test]
    fn test_intern_evaluation_equivalence_random_points() {
        let (deduped, f_dedup) = build_shared_expr(true);
        let (naive, f_naive) = build_shared_expr(false);

        // Dedup must have strictly fewer nodes (structural sharing realized).
        assert!(
            deduped.len() < naive.len(),
            "hash-consing should remove duplicate nodes: deduped={} naive={}",
            deduped.len(),
            naive.len()
        );

        // Deterministic LCG so the test is reproducible (no rand dependency).
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Map to [-2, 2].
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0
        };
        for _ in 0..200 {
            let x = [next(), next(), next()];
            let vd = deduped.evaluate(f_dedup, &x);
            let vn = naive.evaluate(f_naive, &x);
            assert!(
                (vd - vn).abs() <= 1e-12 * (1.0 + vn.abs()),
                "deduped {vd} != naive {vn} at x={x:?}"
            );
        }
    }
}

/// An exact sparse quadratic form over an [`ExprArena`]'s flat variable space:
///
/// ```text
/// constant + sum_i linear[i] * x_i + sum_{i <= j} quadratic[(i, j)] * x_i * x_j
/// ```
///
/// `quadratic` is keyed by an ordered pair, so `(i, i)` carries the full
/// coefficient of `x_i^2` and `(i, j)` with `i < j` the full coefficient of the
/// cross term -- NOT the symmetric-matrix halves. A caller building a `Q` with
/// the `0.5 x' Q x` convention must double the off-diagonals; one building the
/// COO triplet that `set_quadratic_objective` consumes can use these directly.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QuadForm {
    /// The constant term.
    pub constant: f64,
    /// Linear coefficients, keyed by flat variable index.
    pub linear: Coefficients<usize>,
    /// Quadratic coefficients, keyed by `(i, j)` with `i <= j`.
    pub quadratic: Coefficients<(usize, usize)>,
    /// Structural degree (0, 1 or 2), carried explicitly.
    ///
    /// It is tracked incrementally rather than read off the maps for two
    /// reasons. It keeps [`Self::degree`] O(1): deriving it from map emptiness
    /// would require pruning cancelled coefficients after every operation,
    /// which re-scans the whole accumulator per term and restores the
    /// quadratic cost this module exists to remove. And it keeps the answer
    /// consistent with [`ExprArena::max_degree`], which likewise counts a term
    /// whose coefficient happens to cancel to zero.
    deg: usize,
    /// Most that adding up its like terms in floating point has put any coefficient off by,
    /// infinite where one came out as 0 for it.
    lost: f64,
    /// The same for the constant.
    lost_constant: f64,
}

impl QuadForm {
    /// A degree-0 form holding a single constant.
    pub fn constant(v: f64) -> Self {
        Self {
            constant: v,
            ..Default::default()
        }
    }

    /// The degree-1 form `x_i`.
    pub fn variable(i: usize) -> Self {
        let mut linear = Coefficients::default();
        linear.insert(i, 1.0);
        Self {
            linear,
            deg: 1,
            ..Default::default()
        }
    }

    /// Structural polynomial degree: 0, 1 or 2.
    pub fn degree(&self) -> usize {
        self.deg
    }

    /// Number of stored linear + quadratic coefficients.
    pub fn n_terms(&self) -> usize {
        self.linear.len() + self.quadratic.len()
    }

    /// True when every coefficient of this form is finite.
    pub fn is_finite(&self) -> bool {
        self.constant.is_finite()
            && self.linear.values().all(|v| v.is_finite())
            && self.quadratic.values().all(|v| v.is_finite())
    }

    /// This form scaled by a constant.
    ///
    /// Scaling by exactly zero collapses the degree: `0 * x` is the constant 0,
    /// and keeping it at degree 1 would make an otherwise-representable
    /// product (`(0 * x) * y`) decline for no reason.
    pub fn scaled(&self, s: f64) -> Self {
        // `0 * x` is the constant 0 -- but only when the coefficients of `x`
        // are finite, since `evaluate` gives `0 * inf = NaN`. Short-circuiting
        // unconditionally would erase a non-finite before the walk's output
        // check can decline it, so a non-finite operand falls through to the
        // ordinary multiply and propagates the NaN the caller must see.
        if s == 0.0 && self.is_finite() {
            return Self::constant(0.0);
        }
        Self {
            constant: self.constant * s,
            linear: self.linear.iter().map(|(k, v)| (*k, v * s)).collect(),
            quadratic: self.quadratic.iter().map(|(k, v)| (*k, v * s)).collect(),
            deg: self.deg,
            lost: self.lost * s.abs(),
            lost_constant: self.lost_constant * s.abs(),
        }
    }

    /// Whether adding up its like terms in floating point has left the form what it is, but
    /// for what no row notices: 1e-7 for a column that goes as far as `reach`, and 1e-9 of
    /// the smallest coefficient. `2^60 x + 2 x - 2^60 x` is 0 as it is added up.
    pub fn keeps_its_digits(&self, reach: f64) -> bool {
        const ROW: f64 = 1e-7;
        const LEAST: f64 = 1e-9;
        /// Farthest that a column without a bound is taken to go.
        const FAR: f64 = 1e6;
        let sizes = self.linear.values().chain(self.quadratic.values());
        let least = sizes.fold(f64::INFINITY, |m, v| m.min(v.abs()));
        self.lost_constant <= ROW
            && (self.lost == 0.0
                || (self.lost * reach.min(FAR) <= ROW && self.lost <= LEAST * least))
    }

    /// The size of the largest number in it.
    fn most(&self) -> f64 {
        let sizes = self.linear.values().chain(self.quadratic.values());
        sizes.fold(self.constant.abs(), |m, v| m.max(v.abs()))
    }

    /// `self += other * s`, in place.
    pub fn add_assign_scaled(&mut self, other: &Self, s: f64) {
        self.lost_constant += other.lost_constant * s.abs();
        self.lost_constant += add_prod_err(&mut self.constant, other.constant, s);
        if s == 0.0 {
            return;
        }
        self.lost += other.lost * s.abs();
        // Room for all of `other` first: keys that arrive in the order of their hashes
        // would pile up in a table that is still small.
        let missing = |have: usize, more: usize| more.saturating_sub(have);
        let linear = missing(self.linear.len(), other.linear.len());
        self.linear.reserve(linear);
        let quadratic = missing(self.quadratic.len(), other.quadratic.len());
        self.quadratic.reserve(quadratic);
        for (k, v) in &other.linear {
            self.lost += add_prod_err(self.linear.entry(*k).or_insert(0.0), *v, s);
        }
        for (k, v) in &other.quadratic {
            self.lost += add_prod_err(self.quadratic.entry(*k).or_insert(0.0), *v, s);
        }
        self.deg = self.deg.max(other.deg);
    }

    /// The product `self * other`, or `None` when it would exceed degree 2.
    pub fn mul(&self, other: &Self) -> Option<Self> {
        if self.deg + other.deg > 2 {
            return None;
        }
        let mut out = Self::constant(self.constant * other.constant);
        out.deg = self.deg + other.deg;
        let mut lost = 0.0;
        let mut add = |to: &mut f64, a: f64, b: f64| lost += add_prod_err(to, a, b);
        // constant x (linear, quadratic), both directions.
        for (i, a) in &self.linear {
            add(out.linear.entry(*i).or_insert(0.0), *a, other.constant);
        }
        for (i, b) in &other.linear {
            add(out.linear.entry(*i).or_insert(0.0), *b, self.constant);
        }
        for (k, a) in &self.quadratic {
            add(out.quadratic.entry(*k).or_insert(0.0), *a, other.constant);
        }
        for (k, b) in &other.quadratic {
            add(out.quadratic.entry(*k).or_insert(0.0), *b, self.constant);
        }
        // linear x linear -> quadratic. Degree 3 and 4 products are excluded
        // by the guard above, so there is nothing else to form.
        for (i, a) in &self.linear {
            for (j, b) in &other.linear {
                let key = if i <= j { (*i, *j) } else { (*j, *i) };
                add(out.quadratic.entry(key).or_insert(0.0), *a, *b);
            }
        }
        // What the factors have lost already counts with the size of the other one.
        for (f, g) in [(self, other), (other, self)] {
            let before = f.lost.max(f.lost_constant);
            if before > 0.0 {
                let more = before * g.most();
                out.lost_constant += more;
                lost += more;
            }
        }
        out.lost = lost;
        Some(out)
    }

    /// `self += a * b`, or `None` where [`Self::mul`] is.
    ///
    /// The same sums as adding that product. Two cases that make up a matrix product are
    /// added without building it: a factor that is a constant, and one that is a variable.
    fn add_product(&mut self, a: &Self, b: &Self) -> Option<()> {
        for (f, g) in [(a, b), (b, a)] {
            // A zero is left to `mul`, which keeps `0 * inf` a NaN for the caller to see.
            if f.n_terms() == 0 && f.deg == 0 && f.constant != 0.0 {
                self.add_assign_scaled(g, f.constant);
                return Some(());
            }
        }
        for (f, g) in [(a, b), (b, a)] {
            let Some((&j, &one)) = f.linear.iter().next() else {
                continue;
            };
            let variable = f.n_terms() == 1 && f.constant == 0.0 && one == 1.0;
            if variable && f.deg == 1 && g.deg == 1 && g.constant == 0.0 {
                for (&i, v) in &g.linear {
                    let key = if i <= j { (i, j) } else { (j, i) };
                    self.lost += add_prod_err(self.quadratic.entry(key).or_insert(0.0), *v, 1.0);
                }
                self.lost += g.lost;
                self.deg = 2;
                return Some(());
            }
        }
        self.add_assign_scaled(&a.mul(b)?, 1.0);
        Some(())
    }

    /// The form as sparse COO plus linear and constant parts, ready for the
    /// Python boundary: `(qi, qj, qd, ci, cd, constant)`.
    ///
    /// Entries are emitted in ascending key order so the output is
    /// deterministic and byte-reproducible across runs, which iterating the
    /// hash maps directly would not be.
    pub fn to_coo(&self) -> QuadFormCoo {
        let mut q: Vec<((usize, usize), f64)> =
            self.quadratic.iter().map(|(k, v)| (*k, *v)).collect();
        q.sort_by_key(|(k, _)| *k);
        let mut l: Vec<(usize, f64)> = self.linear.iter().map(|(k, v)| (*k, *v)).collect();
        l.sort_by_key(|(k, _)| *k);
        (
            q.iter().map(|((i, _), _)| *i).collect(),
            q.iter().map(|((_, j), _)| *j).collect(),
            q.iter().map(|(_, v)| *v).collect(),
            l.iter().map(|(i, _)| *i).collect(),
            l.iter().map(|(_, v)| *v).collect(),
            self.constant,
        )
    }
}

/// The COO payload of [`QuadForm::to_coo`]: `(qi, qj, qd, ci, cd, constant)`,
/// i.e. the quadratic row/col/value triple, the linear index/value pair, and
/// the constant term. Named so the tuple stays one thing at every call site
/// rather than six positional vectors clippy has to read as a type.
pub type QuadFormCoo = (Vec<usize>, Vec<usize>, Vec<f64>, Vec<usize>, Vec<f64>, f64);

/// Apply a binary operation elementwise over two flat polynomial arrays,
/// broadcasting a length-1 operand against a longer one.
///
/// Any other length pairing is refused rather than zipped: truncating to the
/// shorter operand would silently answer a different model.
fn broadcast(
    l: &[QuadForm],
    ls: &[usize],
    r: &[QuadForm],
    rs: &[usize],
    f: &dyn Fn(&QuadForm, &QuadForm) -> Option<QuadForm>,
) -> Option<Vec<QuadForm>> {
    use crate::expand::{broadcast_flat, idx_of, numel};
    // Numpy broadcasting by SHAPE (#1845), not by flat length: `(2,1) * (1,2)`
    // is a `(2, 2)` outer product even though both operands have two entries.
    if l.len() != numel(ls) || r.len() != numel(rs) {
        return None;
    }
    let out_shape = crate::expand::broadcast(ls, rs)?;
    let n = numel(&out_shape);
    let mut out = Vec::with_capacity(n);
    if ls == rs {
        for k in 0..n {
            out.push(f(&l[k], &r[k])?);
        }
        return Some(out);
    }
    for k in 0..n {
        let idx = idx_of(k, &out_shape);
        out.push(f(
            &l[broadcast_flat(&idx, ls)],
            &r[broadcast_flat(&idx, rs)],
        )?);
    }
    Some(out)
}

/// The entries of `func` applied to constant `operands` (values and shape each), whose
/// result has shape `out_shape`. `None` when an entry is not finite (`log(-1)`): the
/// caller then keeps the call as it is.
fn constant_call(
    func: MathFunc,
    operands: &[(Vec<f64>, &Vec<usize>)],
    out_shape: &[usize],
) -> Option<Vec<f64>> {
    use crate::expand::{broadcast_flat, idx_of, numel};
    // Each value from the scalar evaluator itself, so the two cannot disagree.
    let value = |args: Vec<ExprNode>| -> Option<f64> {
        let mut one = ExprArena::new();
        let args = args.into_iter().map(|a| one.add(a)).collect();
        let call = one.add(ExprNode::FunctionCall { func, args });
        let v = one.evaluate(call, &[]);
        v.is_finite().then_some(v)
    };
    if operands.iter().any(|(v, s)| v.len() != numel(s)) {
        return None;
    }
    if matches!(
        func,
        MathFunc::Prod | MathFunc::Norm1 | MathFunc::Norm2 | MathFunc::NormInf | MathFunc::NormP(_)
    ) {
        let [(v, s)] = operands else { return None };
        // A matrix norm is not a fold over the entries.
        if func != MathFunc::Prod && s.len() != 1 {
            return None;
        }
        let whole = ExprNode::ConstantArray(v.clone(), vec![v.len()]);
        return Some(vec![value(vec![whole])?]);
    }
    (0..numel(out_shape))
        .map(|k| {
            let at = idx_of(k, out_shape);
            let entry =
                |(v, s): &(Vec<f64>, &Vec<usize>)| ExprNode::Constant(v[broadcast_flat(&at, s)]);
            value(operands.iter().map(entry).collect())
        })
        .collect()
}

/// Static shapes of the nodes [`ExprArena::quadratic_form`] has combined, keyed
/// by node; `None` for a node whose shape cannot be inferred (#1845).
#[derive(Default)]
struct ShapeMemo(std::collections::HashMap<ExprId, Option<Vec<usize>>>);

impl ShapeMemo {
    fn get(&self, id: ExprId) -> Option<&Vec<usize>> {
        self.0.get(&id)?.as_ref()
    }

    /// Record `id`'s shape. Its operands are already recorded (post-order),
    /// except an `Index` base, which `quadratic_form` does not descend into: it
    /// is a leaf whenever the walk can use it, so its shape is read directly.
    fn record(&mut self, arena: &ExprArena, id: ExprId) {
        if self.0.contains_key(&id) {
            return;
        }
        if let ExprNode::Index { base, .. } = arena.get(id) {
            if !self.0.contains_key(base) {
                let leaf = crate::expand::operands(arena.get(*base)).is_empty();
                let s = if leaf {
                    crate::expand::node_shape(arena, base.0, &ShapeView(self)).ok()
                } else {
                    None
                };
                self.0.insert(*base, s);
            }
        }
        let known = crate::expand::operands(arena.get(id))
            .iter()
            .all(|c| self.get(*c).is_some());
        let s = if known {
            crate::expand::node_shape(arena, id.0, &ShapeView(self)).ok()
        } else {
            None
        };
        self.0.insert(id, s);
    }
}

/// `shapes[i]` view of a [`ShapeMemo`] for [`crate::expand::node_shape`], which
/// reads only operands the caller has checked are recorded.
struct ShapeView<'a>(&'a ShapeMemo);

impl std::ops::Index<usize> for ShapeView<'_> {
    type Output = Vec<usize>;
    fn index(&self, i: usize) -> &Vec<usize> {
        self.0
            .get(ExprId(i))
            .expect("ShapeMemo: operand shape read before it was recorded")
    }
}
