//! Scalar expansion of array-valued arena nodes.
//!
//! A discopt model may hold **array-structured** expressions: `A @ x <= b` is
//! one [`ConstraintRepr`] and many rows; `exp(x) + y <= b` on a shaped variable
//! is one node and many rows. Measured, that vectorised form reaches solve-ready
//! 36x faster and 28x lighter than the equivalent per-element model
//! (`docs/dev/performance-plan.md` §41), so it is the shape a 100k-row model has
//! to be written in.
//!
//! Both consumers of a model are nevertheless **scalar**: POUNCE's `NlExpr` has
//! no vector node, and `.nl` is a row-oriented file format. Each therefore needs
//! the same fan-out — one array node to N scalar rows — and it was being done
//! twice in Python (`_nl_expr_compiler` for the tape, `export/_arrays.py` for
//! the writers) while `tape_program` simply refused array bodies outright. This
//! module does it once, in Rust, over the arena that `model_to_repr` has already
//! built.
//!
//! # What comes out
//!
//! A [`ScalarProgram`]: a flat instruction list in the same opcode encoding
//! `tape_program` uses, plus one root per output row. A caller lowers it with a
//! single forward scan — every instruction's operands have lower indices than
//! itself, because instructions are only ever appended after their operands.
//!
//! # Refusal, not approximation
//!
//! Every path that cannot be expanded exactly returns [`ExpandError`] naming the
//! node. Nothing is guessed and nothing is skipped: a wrong fan-out is a wrong
//! model — the wrong number of rows, or the right number carrying the wrong
//! variables — and unlike a refusal it would not announce itself. Callers fall
//! back to the existing Python path, which is unchanged.

use crate::expr::{
    resolve_slice, BinOp, ExprArena, ExprId, ExprNode, IndexElem, IndexSpec, MathFunc, ModelRepr,
    UnOp,
};
use crate::signed_power::SignedPower;

// Opcodes. These MUST track `crates/discopt-python/src/expr_bindings.rs`
// (`tape_program`, `math_func_code`) and `python/discopt/_arena_tape.py`, which
// share this encoding.
/// Node the encoding does not cover.
pub const OP_UNSUPPORTED: i32 = 0;
/// Literal constant; the value is in `k`.
pub const OP_CONST: i32 = 1;
/// Variable reference; the **flat slot** is in `k`.
pub const OP_VAR: i32 = 2;
/// `a + b`.
pub const OP_ADD: i32 = 3;
/// `a - b`.
pub const OP_SUB: i32 = 4;
/// `a * b`.
pub const OP_MUL: i32 = 5;
/// `a / b`.
pub const OP_DIV: i32 = 6;
/// `a ** b`.
pub const OP_POW: i32 = 7;
/// `-a`.
pub const OP_NEG: i32 = 8;
/// `|a|`.
pub const OP_ABS: i32 = 9;
/// n-ary sum over the instruction's `args` slice.
pub const OP_SUMOVER: i32 = 10;
/// Base for [`MathFunc`] opcodes; the code is added to this.
pub const OP_FUNC_BASE: i32 = 20;

/// A node or shape this expansion does not cover. Never silently skipped.
#[derive(Debug, Clone)]
pub struct ExpandError(pub String);

impl std::fmt::Display for ExpandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ExpandError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ExpandError> {
    Err(ExpandError(msg.into()))
}

/// A flat, fully scalar instruction list plus one root per output row.
#[derive(Debug, Clone, Default)]
pub struct ScalarProgram {
    /// Opcode per instruction.
    pub op: Vec<i32>,
    /// First operand instruction index, or -1.
    pub a: Vec<i64>,
    /// Second operand instruction index, or -1.
    pub b: Vec<i64>,
    /// Literal payload: value for `OP_CONST`, flat variable slot for `OP_VAR`.
    pub k: Vec<f64>,
    /// Operands of n-ary instructions, sliced by `args_ptr`.
    pub args_flat: Vec<i64>,
    /// `args_flat[args_ptr[i]..args_ptr[i + 1]]` are instruction `i`'s operands.
    /// Length is `op.len() + 1`.
    pub args_ptr: Vec<i64>,
    /// Instruction index of the objective's root.
    pub objective_root: i64,
    /// Instruction index of each constraint ROW's root, constraints in order.
    pub row_roots: Vec<i64>,
    /// How many rows each source constraint expanded to, same order as
    /// [`ModelRepr::constraints`]. Sums to `row_roots.len()`.
    pub rows_per_constraint: Vec<usize>,
}

/// Numpy broadcast of two shapes, or `None` when they do not broadcast.
pub(crate) fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for axis in 0..rank {
        // Align right, as numpy does: a missing leading axis is an implicit 1.
        let da = if axis + a.len() >= rank {
            a[axis + a.len() - rank]
        } else {
            1
        };
        let db = if axis + b.len() >= rank {
            b[axis + b.len() - rank]
        } else {
            1
        };
        out[axis] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape
        .iter()
        .product::<usize>()
        .max(if shape.is_empty() { 1 } else { 0 })
}

/// Row-major flat index of `idx` within `shape`.
pub(crate) fn flat_of(idx: &[usize], shape: &[usize]) -> usize {
    let mut flat = 0usize;
    for (axis, &i) in idx.iter().enumerate() {
        let mut stride = 1usize;
        for &d in &shape[axis + 1..] {
            stride *= d;
        }
        flat += i * stride;
    }
    flat
}

/// Row-major multi-index of flat position `pos` within `shape`.
pub(crate) fn idx_of(mut pos: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize; shape.len()];
    for axis in (0..shape.len()).rev() {
        let d = shape[axis].max(1);
        out[axis] = pos % d;
        pos /= d;
    }
    out
}

/// Flat index into `operand_shape` for output multi-index `out_idx`, applying
/// numpy broadcasting: a size-1 operand axis is read at 0 whatever the output
/// index is, and missing leading axes are ignored.
pub(crate) fn broadcast_flat(out_idx: &[usize], operand_shape: &[usize]) -> usize {
    let r = operand_shape.len();
    let lead = out_idx.len() - r;
    let mut idx = vec![0usize; r];
    for axis in 0..r {
        idx[axis] = if operand_shape[axis] == 1 {
            0
        } else {
            out_idx[lead + axis]
        };
    }
    flat_of(&idx, operand_shape)
}

/// Resolve a slice element against an axis length, matching Python semantics.
fn slice_indices(
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
    len: usize,
) -> Result<Vec<usize>, ExpandError> {
    if step == Some(0) {
        return err("slice step must be non-zero");
    }
    Ok(resolve_slice(start, stop, step, len))
}

/// The per-axis index lists an [`IndexSpec`] selects from `base_shape`, and
/// whether each axis is dropped (a scalar index) or kept (a slice).
fn index_axes(
    spec: &IndexSpec,
    base_shape: &[usize],
) -> Result<Vec<(Vec<usize>, bool)>, ExpandError> {
    // `NewAxis` consumes no base axis and selects nothing, so selection runs on
    // the base-addressing elements only; `index_result_shape` puts the inserted
    // length-1 axes back (#1516).
    let elems: Vec<IndexElem> = spec.base_elems(base_shape.len());
    if elems.len() > base_shape.len() {
        return err(format!(
            "index of arity {} into a shape of rank {}",
            elems.len(),
            base_shape.len()
        ));
    }
    let mut axes: Vec<(Vec<usize>, bool)> = Vec::with_capacity(base_shape.len());
    for (axis, dim) in base_shape.iter().enumerate() {
        match elems.get(axis) {
            Some(IndexElem::Scalar(i)) => {
                if *i >= *dim {
                    return err(format!(
                        "index {i} out of range for axis {axis} of size {dim}"
                    ));
                }
                axes.push((vec![*i], true));
            }
            Some(IndexElem::Slice { start, stop, step }) => {
                axes.push((slice_indices(*start, *stop, *step, *dim)?, false));
            }
            Some(IndexElem::NewAxis | IndexElem::Ellipsis) => {
                unreachable!("base_elems() resolves NewAxis and Ellipsis")
            }
            // Unindexed trailing axes are kept whole, as numpy does.
            None => axes.push(((0..*dim).collect(), false)),
        }
    }
    Ok(axes)
}

/// Numpy result shape of indexing `base_shape` with `spec` (basic indexing).
///
/// In index order: a scalar drops its base axis, a slice keeps it at the
/// slice's length, a `NewAxis` inserts a length-1 axis without consuming a base
/// axis; unindexed trailing base axes follow, whole. Because a `NewAxis` only
/// inserts length-1 axes, the element count and row-major element order equal
/// those of the kept base axes -- which is why the Index emission in
/// [`expand_node`] can enumerate `index_axes` and ignore `NewAxis` entirely.
fn index_result_shape(spec: &IndexSpec, base_shape: &[usize]) -> Result<Vec<usize>, ExpandError> {
    if let IndexSpec::Gather { slots, shape } = spec {
        let n = numel(base_shape);
        return match slots.iter().find(|s| **s >= n) {
            Some(s) => err(format!("slot {s} out of range for shape {base_shape:?}")),
            None => Ok(shape.clone()),
        };
    }
    let axes = index_axes(spec, base_shape)?;
    let elems: Vec<IndexElem> = match spec {
        IndexSpec::Multi(v) => v.clone(),
        _ => spec.base_elems(base_shape.len()),
    };
    let n_ellipsis = elems
        .iter()
        .filter(|e| matches!(e, IndexElem::Ellipsis))
        .count();
    if n_ellipsis > 1 {
        return err("an index can only have a single ellipsis");
    }
    let addressed = elems
        .iter()
        .filter(|e| matches!(e, IndexElem::Scalar(_) | IndexElem::Slice { .. }))
        .count();
    let mut out: Vec<usize> = Vec::with_capacity(axes.len() + elems.len());
    let mut base_axis = 0usize;
    for e in &elems {
        match e {
            IndexElem::NewAxis => out.push(1),
            IndexElem::Ellipsis => {
                // The axes it spans are kept whole, in place.
                for _ in 0..base_shape.len().saturating_sub(addressed) {
                    out.push(axes[base_axis].0.len());
                    base_axis += 1;
                }
            }
            IndexElem::Scalar(_) => base_axis += 1,
            IndexElem::Slice { .. } => {
                out.push(axes[base_axis].0.len());
                base_axis += 1;
            }
        }
    }
    for (sel, _) in &axes[base_axis..] {
        out.push(sel.len());
    }
    Ok(out)
}

/// Static shape of every arena node, computed in one forward pass.
///
/// `pub(crate)` for `presolve::fbbt`, whose `Sum` interval rule needs the number
/// of elements a reduction folds (#1364). Re-deriving shapes there would be the
/// duplicated-inference drift this single definition exists to prevent.
pub(crate) fn shapes_of(arena: &ExprArena) -> Result<Vec<Vec<usize>>, ExpandError> {
    let n = arena.len();
    let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        shapes[i] = node_shape(arena, i, &shapes)?;
    }
    Ok(shapes)
}

/// The operands of a node, in order (empty for a leaf).
pub(crate) fn operands(node: &ExprNode) -> Vec<ExprId> {
    match node {
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            vec![*left, *right]
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => vec![*operand],
        ExprNode::Index { base, .. } => vec![*base],
        ExprNode::FunctionCall { args, .. } => args.clone(),
        ExprNode::SumOver { terms } => terms.clone(),
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(..)
        | ExprNode::Variable { .. }
        | ExprNode::Parameter { .. } => Vec::new(),
    }
}

/// Per-node variant of [`shapes_of`]: `Err` for a node this arena cannot shape
/// AND for every node above one (carrying the deepest reason), `Ok(shape)` for
/// the rest.
///
/// [`shapes_of`] is all-or-nothing, which is right for a consumer that must
/// export the whole model. [`expand_rowwise`] (the in-tree FBBT view, #1568)
/// expands row by row instead, so one unshapeable node must cost only the rows
/// that contain it.
pub(crate) fn shapes_of_partial(arena: &ExprArena) -> Vec<Result<Vec<usize>, ExpandError>> {
    let n = arena.len();
    let mut shapes: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut out: Vec<Result<Vec<usize>, ExpandError>> = Vec::with_capacity(n);
    for i in 0..n {
        let bad_child = operands(arena.get(ExprId(i)))
            .into_iter()
            .find_map(|c| out[c.0].as_ref().err().cloned());
        let r = match bad_child {
            Some(e) => Err(e),
            None => {
                node_shape(arena, i, &shapes).map_err(|e| ExpandError(format!("node {i}: {e}")))
            }
        };
        if let Ok(s) = &r {
            shapes[i] = s.clone();
        }
        out.push(r);
    }
    out
}

/// Shape of node `i` from its operands' (already computed) shapes.
pub(crate) fn node_shape<S>(
    arena: &ExprArena,
    i: usize,
    shapes: &S,
) -> Result<Vec<usize>, ExpandError>
where
    S: std::ops::Index<usize, Output = Vec<usize>> + ?Sized,
{
    {
        let s: Vec<usize> = match arena.get(ExprId(i)) {
            ExprNode::Constant(_) => Vec::new(),
            ExprNode::ConstantArray(_, shape) => shape.clone(),
            ExprNode::Variable { shape, .. } => shape.clone(),
            ExprNode::Parameter { shape, .. } => shape.clone(),
            ExprNode::BinaryOp { left, right, .. } => broadcast(&shapes[left.0], &shapes[right.0])
                .ok_or_else(|| {
                    ExpandError(format!(
                        "operand shapes {:?} and {:?} do not broadcast",
                        shapes[left.0], shapes[right.0]
                    ))
                })?,
            ExprNode::UnaryOp { operand, .. } => shapes[operand.0].clone(),
            ExprNode::FunctionCall { func, args } => match func {
                // Reductions, NOT element-wise: folding them element-wise would
                // turn `norm2(x)` on a 3-vector into three rows of `norm2(x[i])`,
                // which is a different model (see `export/_arrays.py`).
                MathFunc::Prod
                | MathFunc::Norm1
                | MathFunc::Norm2
                | MathFunc::NormInf
                | MathFunc::NormP(_) => {
                    if args.len() != 1 {
                        return err(format!("{func:?} takes one argument"));
                    }
                    let rank = shapes[args[0].0].len();
                    // `norm2` of a MATRIX is the induced (spectral) norm, which
                    // is not a fold over elements -- expanding it entrywise
                    // computes the Frobenius norm instead and exports different
                    // mathematics, silently. Refused, as `_lower_norm` and
                    // `export/_arrays.py::scalarize_reduction` both do. A 0-d
                    // argument is not a vector reduction either.
                    if rank != 1 && *func == MathFunc::Norm2 {
                        return err(format!(
                            "{func:?} of a {rank}-D argument is not a vector reduction"
                        ));
                    }
                    Vec::new()
                }
                _ => {
                    let mut acc: Vec<usize> = Vec::new();
                    for arg in args {
                        acc = broadcast(&acc, &shapes[arg.0]).ok_or_else(|| {
                            ExpandError("function argument shapes do not broadcast".into())
                        })?;
                    }
                    acc
                }
            },
            ExprNode::Index { base, index } => index_result_shape(index, &shapes[base.0])?,
            ExprNode::MatMul { left, right } => matmul_shape(&shapes[left.0], &shapes[right.0])?,
            ExprNode::Sum { operand, axis } => match axis {
                None => Vec::new(),
                Some(ax) => {
                    let s = &shapes[operand.0];
                    if *ax >= s.len() {
                        return err(format!("sum axis {ax} out of range for shape {s:?}"));
                    }
                    s.iter()
                        .enumerate()
                        .filter(|(j, _)| j != ax)
                        .map(|(_, d)| *d)
                        .collect()
                }
            },
            ExprNode::SumOver { terms } => {
                let mut acc: Vec<usize> = Vec::new();
                for t in terms {
                    acc = broadcast(&acc, &shapes[t.0])
                        .ok_or_else(|| ExpandError("sum term shapes do not broadcast".into()))?;
                }
                acc
            }
        };
        Ok(s)
    }
}

/// Numpy `@` result shape for the four rank combinations discopt emits.
pub(crate) fn matmul_shape(l: &[usize], r: &[usize]) -> Result<Vec<usize>, ExpandError> {
    match (l.len(), r.len()) {
        (1, 1) if l[0] == r[0] => Ok(Vec::new()),
        (2, 1) if l[1] == r[0] => Ok(vec![l[0]]),
        (1, 2) if l[0] == r[0] => Ok(vec![r[1]]),
        (2, 2) if l[1] == r[0] => Ok(vec![l[0], r[1]]),
        _ => err(format!("matmul of shapes {l:?} and {r:?}")),
    }
}

/// [`MathFunc`] opcode offset. Must match `expr_bindings.rs::math_func_code`
/// AND `nl_writer.rs::nl_func_opcode`, which turns these codes into `.nl`
/// opcodes -- a code admitted here that the writer does not cover is a bug
/// the writer cannot see. `nl_writer`'s
/// `nl_func_opcode_covers_every_expanded_func` asserts the two agree, which is
/// why this is `pub(crate)`.
pub(crate) fn func_code(f: MathFunc) -> Option<i32> {
    Some(match f {
        MathFunc::Exp => 0,
        MathFunc::Log => 1,
        MathFunc::Log2 => 2,
        MathFunc::Log10 => 3,
        MathFunc::Sqrt => 4,
        MathFunc::Sin => 5,
        MathFunc::Cos => 6,
        MathFunc::Tan => 7,
        MathFunc::Atan => 8,
        MathFunc::Sinh => 9,
        MathFunc::Cosh => 10,
        MathFunc::Asin => 11,
        // 12-17: everything `.nl` can express that is NOT a plain
        // opcode-per-call. `Acos`/`Tanh`/`Abs` have opcodes (53/37/15);
        // `Log1p`/`Sigmoid`/`Softplus` are rewritten from existing ones,
        // exactly as `export/nl.py::_function_call_sequence` does.
        MathFunc::Acos => 12,
        MathFunc::Tanh => 13,
        MathFunc::Abs => 14,
        MathFunc::Log1p => 15,
        MathFunc::Sigmoid => 16,
        MathFunc::Softplus => 17,
        // 18-22 are the FBBT-only functions below; `Expm1` (#2780) is written to
        // `.nl` as `exp(x) - 1`, as `log1p` is written as `log(1 + x)`.
        MathFunc::Expm1 => 23,
        _ => return None,
    })
}

/// Which [`MathFunc`]s an expansion may emit as an element-wise function
/// instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuncSet {
    /// Exactly [`func_code`]: what the AD tape and the `.nl` writer consume.
    /// [`expand`] always uses this set.
    Export,
    /// [`FuncSet::Export`] plus the pointwise scalar functions that FBBT has
    /// forward and backward rules for and that have no `func_code`: `asinh`,
    /// `acosh`, `atanh`, `erf`, `entropy` (`x ln x`), the normal distribution function, its
    /// logarithm and the signed powers. Each one maps a scalar
    /// to a scalar, and an array argument is applied element by element, so
    /// expanding one per element is exact. Used only by the in-tree FBBT view
    /// (#1568), which lowers the program straight back into an arena and never
    /// hands it to a writer. The extra codes are 18-22 and 28-30.
    Fbbt,
    /// Every function of the arena but a caller's own: what a consumer of a scalar
    /// [`ModelRepr`] takes. Beyond [`FuncSet::Fbbt`] these are `sign`, the functions of
    /// several arguments and the norms, which are written out.
    Arena,
}

/// The code of `max` in [`FuncSet::Arena`].
const CODE_OF_MAX: i32 = 26;

/// [`func_code`] widened to `set` (see [`FuncSet`]).
pub(crate) fn func_code_in(f: MathFunc, set: FuncSet) -> Option<i32> {
    func_code(f).or(match set {
        FuncSet::Export => None,
        FuncSet::Fbbt | FuncSet::Arena => match f {
            MathFunc::Asinh => Some(18),
            MathFunc::Acosh => Some(19),
            MathFunc::Atanh => Some(20),
            MathFunc::Erf => Some(21),
            MathFunc::Entropy => Some(22),
            MathFunc::NormCdf => Some(28),
            MathFunc::LogNormCdf => Some(29),
            MathFunc::SignedPower(_) => Some(30),
            MathFunc::Sign if set == FuncSet::Arena => Some(24),
            MathFunc::Min if set == FuncSet::Arena => Some(25),
            MathFunc::Max if set == FuncSet::Arena => Some(CODE_OF_MAX),
            MathFunc::Centropy if set == FuncSet::Arena => Some(27),
            MathFunc::Atan2 if set == FuncSet::Arena => Some(31),
            _ => None,
        },
    })
}

/// The constant of the instruction that applies `f`: the exponent of a signed power.
fn func_constant(f: MathFunc) -> f64 {
    match f {
        MathFunc::SignedPower(f) => f.exponent(),
        _ => 0.0,
    }
}

/// The inverse of [`func_code_in`] with [`FuncSet::Arena`] (a superset of the
/// others): the [`MathFunc`] an `OP_FUNC_BASE + code` instruction with the constant `k`
/// applies, or `None` for a code neither emits. `func_code_round_trips` pins
/// the two together.
pub(crate) fn func_from_code(code: i32, k: f64) -> Option<MathFunc> {
    Some(match code {
        0 => MathFunc::Exp,
        1 => MathFunc::Log,
        2 => MathFunc::Log2,
        3 => MathFunc::Log10,
        4 => MathFunc::Sqrt,
        5 => MathFunc::Sin,
        6 => MathFunc::Cos,
        7 => MathFunc::Tan,
        8 => MathFunc::Atan,
        9 => MathFunc::Sinh,
        10 => MathFunc::Cosh,
        11 => MathFunc::Asin,
        12 => MathFunc::Acos,
        13 => MathFunc::Tanh,
        14 => MathFunc::Abs,
        15 => MathFunc::Log1p,
        16 => MathFunc::Sigmoid,
        17 => MathFunc::Softplus,
        18 => MathFunc::Asinh,
        19 => MathFunc::Acosh,
        20 => MathFunc::Atanh,
        21 => MathFunc::Erf,
        22 => MathFunc::Entropy,
        23 => MathFunc::Expm1,
        24 => MathFunc::Sign,
        25 => MathFunc::Min,
        CODE_OF_MAX => MathFunc::Max,
        27 => MathFunc::Centropy,
        28 => MathFunc::NormCdf,
        29 => MathFunc::LogNormCdf,
        30 => MathFunc::SignedPower(SignedPower::new(k)?),
        31 => MathFunc::Atan2,
        _ => return None,
    })
}

/// Append-only instruction buffer. Operands always have lower indices than the
/// instruction referencing them, because nothing is emitted before its operands.
struct Emitter {
    op: Vec<i32>,
    a: Vec<i64>,
    b: Vec<i64>,
    k: Vec<f64>,
    args_flat: Vec<i64>,
    args_ptr: Vec<i64>,
}

impl Emitter {
    fn new() -> Self {
        Emitter {
            op: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            k: Vec::new(),
            args_flat: Vec::new(),
            args_ptr: Vec::new(),
        }
    }

    fn push(&mut self, op: i32, a: i64, b: i64, k: f64) -> i64 {
        self.args_ptr.push(self.args_flat.len() as i64);
        self.op.push(op);
        self.a.push(a);
        self.b.push(b);
        self.k.push(k);
        (self.op.len() - 1) as i64
    }

    fn push_nary(&mut self, op: i32, args: &[i64]) -> i64 {
        self.args_ptr.push(self.args_flat.len() as i64);
        self.args_flat.extend_from_slice(args);
        self.op.push(op);
        self.a.push(-1);
        self.b.push(-1);
        self.k.push(0.0);
        (self.op.len() - 1) as i64
    }

    /// An n-ary sum, for a genuine `SumOver` node. Degenerate arities match
    /// `_nl_expr_compiler`: no terms is the constant 0, one term is that term.
    fn sum(&mut self, parts: &[i64]) -> i64 {
        match parts.len() {
            0 => self.push(OP_CONST, -1, -1, 0.0),
            1 => parts[0],
            _ => self.push_nary(OP_SUMOVER, parts),
        }
    }

    /// A left-folded `+` chain, for a sum this module SYNTHESISES -- a matmul
    /// row, an axis reduction, the squares inside `norm2`.
    ///
    /// Not interchangeable with [`Self::sum`]: `export/_arrays.py` builds these
    /// with `sum_terms`, which folds with `+`, while a `SumOver` the user wrote
    /// is emitted by the writer as the n-ary `.nl` opcode 54. Emitting `o54`
    /// here instead put `o54` where the Python writer puts `o0`, which the
    /// byte-diff caught on a `norm2` body -- the corpus missed it because there
    /// these sums land in linear parts that never reach an expression body.
    fn fold_add(&mut self, parts: &[i64]) -> i64 {
        match parts.len() {
            0 => self.push(OP_CONST, -1, -1, 0.0),
            1 => parts[0],
            _ => {
                let mut acc = parts[0];
                for t in &parts[1..] {
                    acc = self.push(OP_ADD, acc, *t, 0.0);
                }
                acc
            }
        }
    }
}

/// Expand `repr`'s objective and constraints into a fully scalar program.
///
/// Returns one root per constraint ROW (an array-valued body contributes
/// several), in constraint order, alongside the per-constraint row counts a
/// caller needs to map rows back to the `Constraint` they came from — duals,
/// row maps and feasibility reports all depend on that attribution.
pub fn expand(repr: &ModelRepr) -> Result<ScalarProgram, ExpandError> {
    let arena = &repr.arena;
    let shapes = shapes_of(arena)?;

    // Flat variable offsets, matching `ExprArena::add_variable`.
    let offsets: Vec<usize> = repr.variables.iter().map(|v| v.offset).collect();

    let mut em = Emitter::new();
    // `slots[i]` holds one instruction index per element of node `i`, filled in
    // arena order. Empty until the node is expanded; a node is expanded at most
    // once however many parents use it, which is what keeps a shared
    // subexpression shared in the emitted program too.
    let mut slots: Vec<Vec<i64>> = vec![Vec::new(); arena.len()];
    let mut done = vec![false; arena.len()];

    for i in 0..arena.len() {
        expand_node(
            arena,
            i,
            &shapes,
            &offsets,
            FuncSet::Export,
            &mut em,
            &mut slots,
            &mut done,
        )?;
    }

    let obj_slots = &slots[repr.objective.0];
    if obj_slots.len() != 1 {
        return err(format!(
            "objective expands to {} scalar expressions; an objective must be scalar",
            obj_slots.len()
        ));
    }
    let objective_root = obj_slots[0];

    let mut row_roots = Vec::new();
    let mut rows_per_constraint = Vec::with_capacity(repr.constraints.len());
    for c in &repr.constraints {
        let rows = &slots[c.body.0];
        rows_per_constraint.push(rows.len());
        row_roots.extend_from_slice(rows);
    }

    let mut args_ptr = em.args_ptr;
    args_ptr.push(em.args_flat.len() as i64);

    Ok(ScalarProgram {
        op: em.op,
        a: em.a,
        b: em.b,
        k: em.k,
        args_flat: em.args_flat,
        args_ptr,
        objective_root,
        row_roots,
        rows_per_constraint,
    })
}

/// The per-row result of [`expand_rowwise`].
#[derive(Debug, Clone)]
pub struct RowwiseProgram {
    /// Every instruction emitted for the nodes that DID expand. Its
    /// `objective_root` is `-1` when the objective failed; its `row_roots` and
    /// `rows_per_constraint` cover only the constraints that expanded (a failed
    /// constraint counts 0 rows there).
    pub program: ScalarProgram,
    /// The objective's root instruction, or why it has none.
    pub objective: Result<i64, ExpandError>,
    /// Per constraint, in [`ModelRepr::constraints`] order: its row roots, or
    /// why its body did not expand.
    pub rows: Vec<Result<Vec<i64>, ExpandError>>,
}

/// [`expand`] with a per-row failure mode, for consumers that can keep an
/// unexpanded row in its original form (the in-tree FBBT view, #1568).
///
/// The node semantics are [`expand`]'s own -- every node goes through the same
/// `expand_node` -- so a row that expands here expands to exactly what
/// [`expand`] would emit (with `funcs = FuncSet::Export`). The differences: a
/// node that cannot be shaped or expanded marks itself and every node above it
/// as failed instead of aborting, and the objective and each constraint report
/// separately whether their body expanded. A node with a failed operand is
/// never handed to `expand_node`, whose operands must all be filled in.
pub fn expand_rowwise(repr: &ModelRepr, funcs: FuncSet) -> RowwiseProgram {
    expand_wanted(repr, funcs, None)
}

/// [`expand_rowwise`] of these constraints only, by their index: the objective and every
/// other row are refused, and no node that only they read is expanded.
pub fn expand_some_rows(repr: &ModelRepr, funcs: FuncSet, constraints: &[usize]) -> RowwiseProgram {
    let mut wanted = vec![false; repr.arena.len()];
    for c in constraints.iter().filter_map(|&c| repr.constraints.get(c)) {
        wanted[c.body.0] = true;
    }
    for i in (0..wanted.len()).rev() {
        if wanted[i] {
            for c in operands(repr.arena.get(ExprId(i))) {
                wanted[c.0] = true;
            }
        }
    }
    expand_wanted(repr, funcs, Some(&wanted))
}

fn expand_wanted(repr: &ModelRepr, funcs: FuncSet, wanted: Option<&[bool]>) -> RowwiseProgram {
    let arena = &repr.arena;
    let n = arena.len();
    let partial = shapes_of_partial(arena);
    let shapes: Vec<Vec<usize>> = partial
        .iter()
        .map(|r| r.as_ref().cloned().unwrap_or_default())
        .collect();
    let offsets: Vec<usize> = repr.variables.iter().map(|v| v.offset).collect();

    let mut em = Emitter::new();
    let mut slots: Vec<Vec<i64>> = vec![Vec::new(); n];
    let mut done = vec![false; n];
    let mut failed: Vec<Option<ExpandError>> = vec![None; n];

    for i in 0..n {
        if wanted.is_some_and(|w| !w[i]) {
            failed[i] = Some(ExpandError("not asked for".into()));
            continue;
        }
        if let Err(e) = &partial[i] {
            failed[i] = Some(e.clone());
            continue;
        }
        if let Some(e) = operands(arena.get(ExprId(i)))
            .into_iter()
            .find_map(|c| failed[c.0].clone())
        {
            failed[i] = Some(e);
            continue;
        }
        if let Err(e) = expand_node(
            arena, i, &shapes, &offsets, funcs, &mut em, &mut slots, &mut done,
        ) {
            failed[i] = Some(ExpandError(format!("node {i}: {e}")));
        }
    }

    let objective = match &failed[repr.objective.0] {
        Some(e) => Err(e.clone()),
        None => {
            let s = &slots[repr.objective.0];
            if s.len() == 1 {
                Ok(s[0])
            } else {
                Err(ExpandError(format!(
                    "objective expands to {} scalar expressions; an objective must be scalar",
                    s.len()
                )))
            }
        }
    };

    let mut row_roots = Vec::new();
    let mut rows_per_constraint = Vec::with_capacity(repr.constraints.len());
    let mut rows = Vec::with_capacity(repr.constraints.len());
    for c in &repr.constraints {
        match &failed[c.body.0] {
            Some(e) => {
                rows_per_constraint.push(0);
                rows.push(Err(e.clone()));
            }
            None => {
                let r = slots[c.body.0].clone();
                rows_per_constraint.push(r.len());
                row_roots.extend_from_slice(&r);
                rows.push(Ok(r));
            }
        }
    }

    let mut args_ptr = em.args_ptr;
    args_ptr.push(em.args_flat.len() as i64);
    RowwiseProgram {
        program: ScalarProgram {
            op: em.op,
            a: em.a,
            b: em.b,
            k: em.k,
            args_flat: em.args_flat,
            args_ptr,
            objective_root: *objective.as_ref().unwrap_or(&-1),
            row_roots,
            rows_per_constraint,
        },
        objective,
        rows,
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_node(
    arena: &ExprArena,
    i: usize,
    shapes: &[Vec<usize>],
    offsets: &[usize],
    funcs: FuncSet,
    em: &mut Emitter,
    slots: &mut [Vec<i64>],
    done: &mut [bool],
) -> Result<(), ExpandError> {
    if done[i] {
        return Ok(());
    }
    done[i] = true;
    let shape = &shapes[i];
    let count = numel(shape);
    let mut out: Vec<i64> = Vec::with_capacity(count);

    match arena.get(ExprId(i)) {
        ExprNode::Constant(v) => out.push(em.push(OP_CONST, -1, -1, *v)),
        ExprNode::ConstantArray(data, _) => {
            for v in data.iter().take(count) {
                out.push(em.push(OP_CONST, -1, -1, *v));
            }
        }
        ExprNode::Parameter { value, .. } => {
            // A parameter is fixed for the solve, so it lowers to a constant --
            // the same choice the tape and every writer make.
            for v in value.iter().take(count) {
                out.push(em.push(OP_CONST, -1, -1, *v));
            }
        }
        ExprNode::Variable { index, size, .. } => {
            let base = offsets[*index];
            for e in 0..(*size).min(count.max(1)) {
                out.push(em.push(OP_VAR, -1, -1, (base + e) as f64));
            }
            if out.len() != count {
                return err(format!(
                    "variable block {index} has {} elements but shape {shape:?}",
                    out.len()
                ));
            }
        }
        ExprNode::Index {
            base,
            index: IndexSpec::Gather { slots: picked, .. },
        } => out.extend(picked.iter().map(|&s| slots[base.0][s])),
        ExprNode::Index { base, index } => {
            let bshape = &shapes[base.0];
            let axes = index_axes(index, bshape)?;
            // Cartesian product of the per-axis selections, row-major over the
            // axes the index KEEPS -- exactly numpy's result ordering.
            let kept: Vec<usize> = axes
                .iter()
                .enumerate()
                .filter(|(_, (_, d))| !d)
                .map(|(j, _)| j)
                .collect();
            let kept_shape: Vec<usize> = kept.iter().map(|&j| axes[j].0.len()).collect();
            for pos in 0..numel(&kept_shape) {
                let kidx = idx_of(pos, &kept_shape);
                let mut full = vec![0usize; bshape.len()];
                for (axis, (sel, dropped)) in axes.iter().enumerate() {
                    full[axis] = if *dropped {
                        sel[0]
                    } else {
                        let which = kept.iter().position(|&j| j == axis).unwrap();
                        sel[kidx[which]]
                    };
                }
                out.push(slots[base.0][flat_of(&full, bshape)]);
            }
        }
        ExprNode::BinaryOp { op, left, right } => {
            let code = match op {
                BinOp::Add => OP_ADD,
                BinOp::Sub => OP_SUB,
                BinOp::Mul => OP_MUL,
                BinOp::Div => OP_DIV,
                BinOp::Pow => OP_POW,
            };
            for pos in 0..count {
                let idx = idx_of(pos, shape);
                let la = slots[left.0][broadcast_flat(&idx, &shapes[left.0])];
                let rb = slots[right.0][broadcast_flat(&idx, &shapes[right.0])];
                out.push(em.push(code, la, rb, 0.0));
            }
        }
        ExprNode::UnaryOp { op, operand } => {
            let code = match op {
                UnOp::Neg => OP_NEG,
                UnOp::Abs => OP_ABS,
            };
            // Element-wise and shape-preserving, so operand element k is
            // output element k -- no broadcast map needed.
            let operands: Vec<i64> = slots[operand.0][..count].to_vec();
            for slot in operands {
                out.push(em.push(code, slot, -1, 0.0));
            }
        }
        ExprNode::FunctionCall { func, args } => match func {
            MathFunc::Prod => {
                let terms = &slots[args[0].0];
                if terms.is_empty() {
                    return err("prod over an empty array has no scalar form");
                }
                let mut acc = terms[0];
                for t in &terms[1..] {
                    acc = em.push(OP_MUL, acc, *t, 0.0);
                }
                out.push(acc);
            }
            MathFunc::Norm2 => {
                let terms: Vec<i64> = slots[args[0].0].clone();
                if terms.is_empty() {
                    return err("norm2 over an empty array has no scalar form");
                }
                let squares: Vec<i64> =
                    terms.iter().map(|t| em.push(OP_MUL, *t, *t, 0.0)).collect();
                let total = em.fold_add(&squares);
                let sqrt = OP_FUNC_BASE + func_code(MathFunc::Sqrt).unwrap();
                out.push(em.push(sqrt, total, -1, 0.0));
            }
            MathFunc::Norm1 | MathFunc::NormInf | MathFunc::NormP(_)
                if funcs == FuncSet::Arena && args.len() == 1 && shapes[args[0].0].len() < 2 =>
            {
                let terms = slots[args[0].0].clone();
                let mut each: Vec<i64> =
                    terms.iter().map(|t| em.push(OP_ABS, *t, -1, 0.0)).collect();
                out.push(match func {
                    _ if each.len() < 2 => em.sum(&each),
                    MathFunc::NormInf => em.push_nary(OP_FUNC_BASE + CODE_OF_MAX, &each),
                    MathFunc::NormP(p) => {
                        let p = f64::from(*p);
                        let e = em.push(OP_CONST, -1, -1, p);
                        for t in &mut each {
                            *t = em.push(OP_POW, *t, e, 0.0);
                        }
                        let (total, root) = (em.sum(&each), em.push(OP_CONST, -1, -1, 1.0 / p));
                        em.push(OP_POW, total, root, 0.0)
                    }
                    _ => em.sum(&each),
                });
            }
            f => {
                let fits = match f {
                    // Of one array these are its extremes, not one value per element.
                    MathFunc::Min | MathFunc::Max => {
                        args.len() > 1 || (args.len() == 1 && count == 1)
                    }
                    MathFunc::Centropy | MathFunc::Atan2 => args.len() == 2,
                    _ => args.len() == 1,
                };
                if !fits {
                    return err(format!("{f:?} with {} arguments", args.len()));
                }
                let code = match func_code_in(*f, funcs) {
                    Some(c) => OP_FUNC_BASE + c,
                    None => return err(format!("no opcode for {f:?}")),
                };
                for pos in 0..count {
                    let idx = idx_of(pos, shape);
                    let of = |a: &ExprId| slots[a.0][broadcast_flat(&idx, &shapes[a.0])];
                    out.push(match args.len() {
                        1 => em.push(code, of(&args[0]), -1, func_constant(*f)),
                        _ => em.push_nary(code, &args.iter().map(of).collect::<Vec<_>>()),
                    });
                }
            }
        },
        ExprNode::SumOver { terms } => {
            for pos in 0..count {
                let idx = idx_of(pos, shape);
                let parts: Vec<i64> = terms
                    .iter()
                    .map(|t| slots[t.0][broadcast_flat(&idx, &shapes[t.0])])
                    .collect();
                // A SumOver that stays scalar is written by the `.nl` writer as
                // the n-ary opcode 54, which is what the Python writer emits for
                // an unexpanded `SumOverExpression`. One that FANS OUT is rebuilt
                // per element, and `export/_arrays.py::scalarize` rebuilds it
                // with `sum_terms` -- a `+` fold. Matching both is what keeps the
                // two writers byte-identical either way.
                out.push(if count == 1 {
                    em.sum(&parts)
                } else {
                    em.fold_add(&parts)
                });
            }
        }
        ExprNode::Sum { operand, axis } => {
            let os = &shapes[operand.0];
            match axis {
                None => {
                    let parts: Vec<i64> = slots[operand.0].clone();
                    out.push(em.fold_add(&parts));
                }
                Some(ax) => {
                    for pos in 0..count {
                        let oidx = idx_of(pos, shape);
                        let mut parts = Vec::with_capacity(os[*ax]);
                        for j in 0..os[*ax] {
                            let mut full = Vec::with_capacity(os.len());
                            let mut it = oidx.iter();
                            for (axis_i, _) in os.iter().enumerate() {
                                full.push(if axis_i == *ax {
                                    j
                                } else {
                                    *it.next().unwrap()
                                });
                            }
                            parts.push(slots[operand.0][flat_of(&full, os)]);
                        }
                        out.push(em.fold_add(&parts));
                    }
                }
            }
        }
        ExprNode::MatMul { left, right } => {
            let (ls, rs) = (&shapes[left.0], &shapes[right.0]);
            let inner = if ls.len() == 1 { ls[0] } else { ls[1] };
            let (rows, cols) = match (ls.len(), rs.len()) {
                (1, 1) => (1usize, 1usize),
                (2, 1) => (ls[0], 1),
                (1, 2) => (1, rs[1]),
                (2, 2) => (ls[0], rs[1]),
                _ => return err(format!("matmul of shapes {ls:?} and {rs:?}")),
            };
            for r in 0..rows {
                for c in 0..cols {
                    let mut parts = Vec::with_capacity(inner);
                    for p in 0..inner {
                        let lf = if ls.len() == 1 {
                            p
                        } else {
                            flat_of(&[r, p], ls)
                        };
                        let rf = if rs.len() == 1 {
                            p
                        } else {
                            flat_of(&[p, c], rs)
                        };
                        parts.push(em.push(OP_MUL, slots[left.0][lf], slots[right.0][rf], 0.0));
                    }
                    out.push(em.fold_add(&parts));
                }
            }
        }
    }

    if out.len() != count {
        return err(format!(
            "node {i} has shape {shape:?} ({count} elements) but expanded to {}",
            out.len()
        ));
    }
    slots[i] = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn func_code_round_trips() {
        // Every MathFunc func_code covers comes back from func_from_code, and no
        // other code decodes: the in-tree FBBT lowering (#1568) depends on both.
        let all = [
            MathFunc::Exp,
            MathFunc::Log,
            MathFunc::Log2,
            MathFunc::Log10,
            MathFunc::Sqrt,
            MathFunc::Sin,
            MathFunc::Cos,
            MathFunc::Tan,
            MathFunc::Atan,
            MathFunc::Sinh,
            MathFunc::Cosh,
            MathFunc::Asin,
            MathFunc::Acos,
            MathFunc::Tanh,
            MathFunc::Abs,
            MathFunc::Sign,
            MathFunc::Min,
            MathFunc::Max,
            MathFunc::Prod,
            MathFunc::Norm2,
            MathFunc::Asinh,
            MathFunc::Acosh,
            MathFunc::Atanh,
            MathFunc::Erf,
            MathFunc::Log1p,
            MathFunc::Expm1,
            MathFunc::Sigmoid,
            MathFunc::Softplus,
            MathFunc::Entropy,
            MathFunc::Centropy,
            MathFunc::Atan2,
            MathFunc::Norm1,
            MathFunc::NormInf,
            MathFunc::NormP(3),
            MathFunc::NormCdf,
            MathFunc::LogNormCdf,
            MathFunc::SignedPower(SignedPower::new(1.5).unwrap()),
        ];
        let mut covered = 0;
        for f in all {
            if let Some(c) = func_code(f) {
                assert_eq!(
                    func_from_code(c, func_constant(f)),
                    Some(f),
                    "{f:?} (code {c})"
                );
                covered += 1;
            }
        }
        // The export set, which the `.nl` writer and the tape consume.
        assert_eq!(covered, 19);
        // The FBBT superset adds exactly the eight pointwise functions, at codes
        // 18-22 and 28-30, and still decodes them back.
        let mut fbbt_only = Vec::new();
        for f in all {
            match (func_code(f), func_code_in(f, FuncSet::Fbbt)) {
                (Some(a), Some(b)) => assert_eq!(a, b, "{f:?}"),
                (None, Some(c)) => {
                    assert_eq!(
                        func_from_code(c, func_constant(f)),
                        Some(f),
                        "{f:?} (code {c})"
                    );
                    fbbt_only.push(c);
                }
                (Some(_), None) => panic!("{f:?} lost from the FBBT set"),
                (None, None) => {}
            }
            assert_eq!(func_code_in(f, FuncSet::Export), func_code(f), "{f:?}");
        }
        fbbt_only.sort();
        assert_eq!(fbbt_only, vec![18, 19, 20, 21, 22, 28, 29, 30]);
        // The arena's set has all but the reductions, which are written out.
        let of_arena = |f: &MathFunc| func_code_in(*f, FuncSet::Arena);
        let left_out: Vec<_> = all.iter().filter(|f| of_arena(f).is_none()).collect();
        let sums = [
            MathFunc::Prod,
            MathFunc::Norm2,
            MathFunc::Norm1,
            MathFunc::NormInf,
            MathFunc::NormP(3),
        ];
        assert_eq!(left_out, sums.iter().collect::<Vec<_>>());
        for f in all.iter().filter(|f| of_arena(f).is_some()) {
            let back = func_from_code(of_arena(f).unwrap(), func_constant(*f));
            assert_eq!(back, Some(*f));
        }
        for c in [-1, 32, 100] {
            assert_eq!(func_from_code(c, 1.5), None);
        }
    }

    #[test]
    fn slices_with_a_negative_step_select_like_numpy() {
        type End = Option<isize>;
        let cases: [(End, End, isize, usize, &[usize]); 7] = [
            (None, None, -1, 3, &[2, 1, 0]),
            (Some(2), Some(0), -1, 3, &[2, 1]),
            (Some(-1), Some(-4), -2, 4, &[3, 1]),
            (Some(5), None, -2, 4, &[3, 1]),
            (None, Some(1), -1, 4, &[3, 2]),
            (Some(0), Some(3), -1, 4, &[]),
            (None, None, -1, 0, &[]),
        ];
        for (start, stop, step, len, want) in cases {
            let got = slice_indices(start, stop, Some(step), len).unwrap();
            assert_eq!(got, want, "[{start:?}:{stop:?}:{step}] of {len}");
        }
        assert!(slice_indices(None, None, Some(0), 3).is_err());
    }

    fn shape_of(spec: IndexSpec, base: &[usize]) -> Vec<usize> {
        index_result_shape(&spec, base).expect("index is valid")
    }

    #[test]
    fn newaxis_result_shapes_match_numpy() {
        // #1516. Each case is numpy's `np.empty(base)[index].shape`.
        let full = IndexElem::FULL;
        // x[:, None], x.shape == (3,)  -> (3, 1)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![full.clone(), IndexElem::NewAxis]),
                &[3]
            ),
            vec![3, 1]
        );
        // y[:, 1, None], y.shape == (3, 2) -> (3, 1)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![full.clone(), IndexElem::Scalar(1), IndexElem::NewAxis]),
                &[3, 2]
            ),
            vec![3, 1]
        );
        // y[None, 2] -> (1, 2): the unindexed trailing axis follows the new one.
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![IndexElem::NewAxis, IndexElem::Scalar(2)]),
                &[3, 2]
            ),
            vec![1, 2]
        );
        // y[:, None] -> (3, 1, 2)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![full.clone(), IndexElem::NewAxis]),
                &[3, 2]
            ),
            vec![3, 1, 2]
        );
        // y[None, None] -> (1, 1, 3, 2)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![IndexElem::NewAxis, IndexElem::NewAxis]),
                &[3, 2]
            ),
            vec![1, 1, 3, 2]
        );
        // Plain forms are unchanged: y[1] -> (2,), y[1, 0] -> ().
        assert_eq!(shape_of(IndexSpec::Scalar(1), &[3, 2]), vec![2]);
        assert_eq!(
            shape_of(IndexSpec::Tuple(vec![1, 0]), &[3, 2]),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn ellipsis_result_shapes_match_numpy() {
        // #1516: numpy's `np.empty(base)[index].shape`.
        let e = IndexElem::Ellipsis;
        // y[..., 0] -> (3,)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![e.clone(), IndexElem::Scalar(0)]),
                &[3, 2]
            ),
            vec![3]
        );
        // y[..., None] -> (3, 2, 1)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![e.clone(), IndexElem::NewAxis]),
                &[3, 2]
            ),
            vec![3, 2, 1]
        );
        // y[None, ..., 1] -> (1, 3)
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![IndexElem::NewAxis, e.clone(), IndexElem::Scalar(1)]),
                &[3, 2]
            ),
            vec![1, 3]
        );
        // z[1, ..., 0] on (4, 3, 2) -> (3,); x[...] on a scalar -> ()
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![IndexElem::Scalar(1), e.clone(), IndexElem::Scalar(0)]),
                &[4, 3, 2]
            ),
            vec![3]
        );
        assert_eq!(
            shape_of(IndexSpec::Multi(vec![e.clone()]), &[]),
            Vec::<usize>::new()
        );
        // x[..., None] on a scalar -> (1,) (`_with_trailing_axis` on a scalar)
        assert_eq!(
            shape_of(IndexSpec::Multi(vec![e.clone(), IndexElem::NewAxis]), &[]),
            vec![1]
        );
        // Two ellipses are refused, as numpy does.
        assert!(index_result_shape(&IndexSpec::Multi(vec![e.clone(), e]), &[3, 2]).is_err());
    }

    #[test]
    fn a_gather_has_its_own_shape_and_stays_inside_the_base() {
        // x[[4, 0]] of five entries, and one slot past the end.
        let gather = |slot| IndexSpec::Gather {
            slots: vec![slot, 0],
            shape: vec![2, 1],
        };
        assert_eq!(shape_of(gather(4), &[5]), vec![2, 1]);
        assert!(index_result_shape(&gather(5), &[5]).is_err());
        assert_eq!(
            crate::expr::index_spec_collect_flat(&gather(4), &[5]),
            vec![4, 0]
        );
    }

    #[test]
    fn newaxis_does_not_count_toward_index_arity() {
        // x[0, None] on a 1-D base is valid numpy (shape (1,)); two SCALARS
        // into a 1-D base are not.
        assert_eq!(
            shape_of(
                IndexSpec::Multi(vec![IndexElem::Scalar(0), IndexElem::NewAxis]),
                &[3]
            ),
            vec![1]
        );
        assert!(index_result_shape(&IndexSpec::Tuple(vec![0, 0]), &[3]).is_err());
    }
}
