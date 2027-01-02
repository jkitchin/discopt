//! Is a point feasible for the model as declared, and what is it worth there (#2610)?
//!
//! The spatial kernel works on a lifted relaxation, and its acceptance test lets
//! every lifted term miss by a tolerance; those misses compose. A caller with no
//! Python therefore needs its own judge of the kernel's points: [`PointCheck`]
//! evaluates the model's own expressions, not the lift.
//!
//! The test follows `discopt.validation.feasibility.verify_point` and is never
//! looser. Integer columns must be within `1e-5` of an integer and are **rounded
//! before the rows are judged** (a binary at `1e-6` must not buy slack on a big-M
//! row). A row may be violated by at most
//!
//! ```text
//! min( 1e-6 * max(1, |rhs|, max_j |J_ij x_j|),              the row's scale
//!      1e-4 * g + min(1e-12, 1e-4 * max_j |J_ij|) )         the distance to repair it
//! ```
//!
//! where `g` is the violation a move of at most `1e-4` per variable, inside the
//! declared bounds and with integers fixed, can remove per unit moved. The second
//! line rejects a point whose small residual sits on a nearly flat row and is
//! really far from feasible (#1254).
//!
//! A slope says this of a small move only. That of `sqrt(t)` at `t = 1e-15` is 1.6e7, and no
//! move repairs what it promises. A miss that only a slope allows is therefore tried: the row
//! must hold once every variable has moved by `1e-6` of itself, or by less
//! ([`PointCheck::repaired`]). In a linear row that is what the slopes say.
//!
//! Both lines read the row off its tangent, and the tangent says nothing at the edge of a
//! domain or across a pole. At `x + y = 1e-9` the slope of `log(x + y)` is `1e9`, and at
//! `u = -1e-7` that of `1 / u` is `1e14`: a row that asks for `-1` where the logarithm is
//! `-20.7`, or for `1 / u >= 0.1`, would hold. A curved row that misses by more than `1e-6`
//! of its right-hand side is therefore enclosed over the moves of `1e-6 max(1, |x_j|)` on the
//! point's side of every pole, and fails where all of the enclosure misses
//! ([`PointCheck::out_of_reach`]; #2942).
//!
//! No move repairs a row over integers and fixed columns alone, nor one whose columns are at
//! the bounds that stop them, and one rounding of `336933.306` is `5.8e-11`: held to `1e-12`,
//! the solution of `0.2 x == ...` misses its own row, and so does `x = 600000` in
//! `0.4 x <= 240000, x >= 600000`. A row may in addition miss by what its data cannot resolve:
//! a few roundings of each decimal number and function value in it. A whole number or a short
//! fraction is what it says, whatever its size, and adds nothing. The value of a column is data
//! only where the column is fixed or at a bound that someone wrote ([`is_written`]):
//! `3 x >= 1e6` has no point with `x <= 1e6 / 3` as rounded. Past `1e12`, where numbers are
//! further apart than the distance above, a column may be off by half of what they are.
//!
//! Such a miss may be worth as much to the objective. `min x - 0.2333333333333333 y` over
//! `3 x - 0.7 y >= 9.9` is 3.3 with `y >= -4`, and at `y = 4e20` the row may miss by 50000 and the
//! objective is -16000, all of it what is left of `1e20 - 1e20`. A point that misses a row by more
//! than `1e-6` and whose own objective is not known to `1e-4` is none
//! ([`PointCheck::worth_nothing`]).
//!
//! What one row may miss by rounding, all rows may not always miss at once. `y / 3 + z = 6` and
//! `y + 3 z >= 10.5` hold down to `y = -1.35e17`, where the `1.9e-17` that `1 / 3` as stored is
//! short by has used up the room between 18 and 10.5. At `y = -1.9e17` the first is missed by 1,
//! which it may be there, and the nearest point that keeps both is `5e16` away. Such a point is
//! not refused: `0.1 x + 0.2 y = 3e13` and `0.3 x + 0.6 y = 9e13` are one row to whoever wrote
//! them, and as stored they are two that meet somewhere. But what an answer claims must not hang
//! on the rounding. It does where the objective gains by more than the gap once every row gives
//! by what it may miss ([`PointCheck::stands`]), as `-0.7 y - 2 z` does above and no bounded cost
//! of `x` and `y` does here (#3054). A search after one that ended so takes only points near one
//! that keeps all rows ([`PointCheck::together`]).
//!
//! Each row is judged by itself, and near a pole that is not enough. `t = x + y + z` holds within
//! the tolerance at `x = y = 0`, `z = 2e-15` and `t = 1e-15`, and `z / t >= 2` holds as well,
//! where no point of the model has `z > t`. A point is therefore also held to what the misses of
//! the rows together leave open: where a quotient, a logarithm or a negative power is near its
//! pole, and moving the columns by what another row is missed by would change the value of its
//! row by more than `1e-4` of its largest term, or the row itself is missed by more and the
//! others leave no room to repair it, the point is moved onto its rows
//! ([`PointCheck::cleaned`]) and judged there. It fails if that is not reached
//! ([`PointCheck::open_near_a_pole`]).
//!
//! The violation itself is that of the exact row, to 106 bits. `2^53 x + z - 2^53 y <= 0` holds
//! in floating point at `x = y = z = 1`, where it is violated by 1.
//!
//! A point is in the model only where every function and quotient in it has a value, as the
//! search and AMPL take it. Floating point goes on past `1 / 0` and `log 0`, to a finite
//! `max(1 / x, -5)` at `x = 0` that is also another number for `x = -0`.

use crate::bnb::elementary::{tan_branch_ends, Elementary};
use crate::bnb::mccormick_patch::Univariate;
use crate::bnb::spatial_build::{
    atom_range, iv_add, iv_call, iv_exp, iv_log, iv_mul, iv_power, var_leaf, Func, Iv, EVERYTHING,
};
use crate::expr::{
    atan2, BinOp, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr,
    ObjectiveSense, UnOp, VarType,
};
use crate::lp::roundoff::{two_prod, two_sum, Sum};
use crate::lp::simplex::one_lp::{lp_options, solve_cold};
use crate::lp::simplex::{LpStatus, SparseCols};
use crate::presolve::fbbt::{
    atan2_interval, forward_propagate_counted, reduce_count_table, FwdScratch, Interval,
};
use std::sync::Arc;

/// The LP layer's infinity.
const LP_INF: f64 = 1e20;
/// Absolute residual tolerance on a unit-scale row.
const ABS_TOL: f64 = 1e-6;
/// Integrality tolerance.
const INT_TOL: f64 = 1e-5;
/// Relative slack on a continuous variable's bound.
const BOUND_REL_TOL: f64 = 1e-4;
/// How far, per variable, a point may sit from satisfying a row.
const DISTANCE_TOL: f64 = 1e-4;
/// Residual that arithmetic on a unit-scale row cannot resolve.
const ROW_FLOOR: f64 = 1e-12;
/// How many roundings of its decimal numbers a row may miss by: a right-hand side
/// that the caller added up is off by several.
const ROUNDING_SAFETY: f64 = 4.0;
/// Roundings of a function value, whose library is good to a few units in the last place.
const FUNC_ROUNDINGS: f64 = 8.0;

/// [`PointCheck::open_near_a_pole`]: how near to a pole its rule applies, as a distance in a
/// column, and the share of a row's scale that may be left open there. Further
/// away no move by [`DISTANCE_TOL`] changes a divisor by more than 1 %.
const NEAR_POLE: f64 = 100.0 * DISTANCE_TOL;
const LEFT_OPEN: f64 = 1e-4;

/// Up to this size the rounding of `g x`, four times over, is less than the [`DISTANCE_TOL`] `g`
/// that a move of `x` is allowed.
const ROUNDING_COUNTS: f64 = 1e10;
/// [`PointCheck::stands`]: how many times its own size a column may move, where its bounds let it.
const FAR: f64 = 1e3;
/// An integer of this size can move as if it were none.
const LIKE_CONTINUOUS: f64 = 1e6;
/// [`PointCheck::holds_together`]: how many times half the distance of the numbers round it a
/// column may be away from a point that keeps all rows. The last digits of a vertex are those of
/// its LP solve, not the nearest ones.
const NUMBERS_AWAY: f64 = 4096.0;
/// Most simplex pivots of the linear programs for both.
const MOVE_PIVOTS: usize = 50_000;

/// [`PointCheck::cleaned`]: most rows it solves for at once (a dense system), and steps.
const CLEAN_ROWS: usize = 400;
const CLEAN_STEPS: usize = 8;
/// How many times the next step the point that keeps the rows can be away
/// ([`PointCheck::settled`]). At a root of order `m` it is `m` times.
const STILL_TO_GO: f64 = 10.0;

/// A point that passed, with its integers rounded.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedPoint {
    /// The point, one value per scalar variable.
    pub x: Vec<f64>,
    /// The model's own objective at `x`.
    pub objective: f64,
    /// The most by which it misses a row or a bound, within the tolerances.
    pub excess: f64,
}

/// By how much a row may be missed ([`PointCheck::allowance`]).
#[derive(Clone, Copy, Debug)]
struct Allowance {
    /// What its slopes allow.
    miss: f64,
    /// That, whatever its slopes are.
    always: f64,
    /// What both may be more by: what its data leaves open, and the distance of the numbers
    /// round its columns.
    rounding: f64,
}

/// By how much a point misses a row that it keeps within the tolerances.
#[derive(Clone, Copy, Debug)]
struct Kept {
    excess: f64,
    /// It is only kept because of what rounding leaves open.
    by_rounding: bool,
}

/// See [`PointCheck::settled`].
#[derive(Clone, Debug)]
pub struct Settled {
    /// It passed as well, and mostly misses the rows by less than the one it was made of.
    pub point: CheckedPoint,
    /// How far from it, in each column, a point can be that keeps the rows.
    pub off: f64,
}

/// What the body of a row must change by, and its slopes.
type Miss = (f64, Vec<(usize, f64)>);

/// Newton's steps from a point to one that keeps the rows.
struct Way {
    /// Where they lead, `None` if the point misses no row by more than rounding.
    x: Option<Vec<f64>>,
    /// The rows that some step was for.
    active: Vec<bool>,
    /// Whether nothing is left to gain there.
    ended: bool,
}

/// How to work out columns of a model that others determine: of a point with one value per
/// column, the same point with those at the values that the others give them.
///
/// A share `r = x / t` is a column with a row `r t = x`. At `t = 1e-7` that row holds within the
/// tolerances for every `r`, and at `t = 0` exactly, where the model that `r` was written for has
/// no value.
#[derive(Clone)]
pub struct Completion {
    by: Arc<Completes>,
    zeros: Vec<Zero>,
    loose: Vec<usize>,
}

/// The column `.2` is 0 wherever the column `.0` has the value `.1`.
pub type Zero = (usize, f64, usize);

type Completes = dyn Fn(&[f64]) -> Vec<f64> + Send + Sync;

impl Completion {
    /// By `f`, whose answers are as long as what it gets. NaN where a column has no value:
    /// such a point is none of the model.
    pub fn new(f: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static) -> Self {
        Completion {
            by: Arc::new(f),
            zeros: Vec::new(),
            loose: Vec::new(),
        }
    }

    /// With the columns `(x, c, r)` for which `r` is 0 wherever `x` is `c`. The rows need not say
    /// so: `r t = x - c` leaves `r` free at `t = 0`.
    pub fn with_zeros(self, zeros: Vec<Zero>) -> Self {
        Completion { zeros, ..self }
    }

    /// By [`Self::with_zeros`].
    pub fn zeros(&self) -> &[Zero] {
        &self.zeros
    }

    /// With the columns whose value no row of the model gives. By its rows such a column is free,
    /// and a reduction that moves it where that costs nothing takes its values away: every point
    /// is then refused.
    pub fn with_loose(self, loose: Vec<usize>) -> Self {
        Completion { loose, ..self }
    }

    /// By [`Self::with_loose`].
    pub fn loose(&self) -> &[usize] {
        &self.loose
    }

    fn of(&self, x: &[f64]) -> Vec<f64> {
        (self.by)(x)
    }
}

impl std::fmt::Debug for Completion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Completion")
    }
}

/// Judges points of one model. Holds the scratch space, so checking many points
/// allocates only the answers.
pub struct PointCheck<'m> {
    model: &'m ModelRepr,
    lb: Vec<f64>,
    ub: Vec<f64>,
    is_int: Vec<bool>,
    /// By [`PointCheck::switched`].
    switched: bool,
    /// By [`PointCheck::on_the_way`].
    on_the_way: bool,
    /// By [`PointCheck::together`].
    together: bool,
    /// The rows that do not count in [`PointCheck::undecided`]. Empty for none.
    off: Vec<bool>,
    /// By [`PointCheck::completed`].
    completion: Option<Completion>,
    /// Arena ids each root reads, ascending: the arena stores operands before
    /// their operators, so this is an evaluation order. Entry 0 is the objective.
    order: Vec<Vec<usize>>,
    /// The column a node reads, for the nodes that are a scalar variable.
    column: Vec<Option<usize>>,
    val: Vec<f64>,
    /// What `val` rounded off, by [`PointCheck::correct`].
    high: Vec<f64>,
    low: Vec<f64>,
    adj: Vec<f64>,
    seen: Vec<bool>,
    grad: Vec<f64>,
    /// The roots that hold a node without a value for some operands.
    partial: Vec<usize>,
    /// The poles of each root that has one ([`pole_of`]).
    poles: Vec<(usize, Vec<(ExprId, f64)>)>,
    /// Whether a root holds a function, a divisor or a power that is no polynomial.
    curved: Vec<bool>,
    /// By [`PointCheck::out_of_reach`].
    near: Vec<Iv>,
    /// For [`PointCheck::enclosures`].
    counts: Option<Vec<Option<usize>>>,
    boxes: Vec<Interval>,
    scratch: FwdScratch,
}

/// What a box holds, by [`PointCheck::region`].
#[derive(Debug, PartialEq)]
pub(super) enum Region {
    /// No point of the model.
    Empty,
    /// This point and no other.
    Point(CheckedPoint),
    /// Not known.
    Open,
}

/// The operands of a node that is not a scalar variable, or what cannot be
/// evaluated.
pub fn operands(node: &ExprNode) -> Result<Vec<ExprId>, String> {
    match node {
        ExprNode::Constant(_) => Ok(vec![]),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            Ok(vec![])
        }
        ExprNode::BinaryOp { left, right, .. } => Ok(vec![*left, *right]),
        ExprNode::UnaryOp { operand, .. } => Ok(vec![*operand]),
        ExprNode::SumOver { terms } => Ok(terms.clone()),
        ExprNode::FunctionCall { func, args } if Func::of(*func).is_some() && args.len() == 1 => {
            Ok(args.clone())
        }
        ExprNode::FunctionCall { func, args } if takes_several(*func, args.len()) => {
            Ok(args.clone())
        }
        ExprNode::FunctionCall { func, .. } => Err(format!("the function {func:?}")),
        _ => Err("an array-valued expression".into()),
    }
}

/// Whether `func` is a covered function of `n` arguments.
pub fn takes_several(func: MathFunc, n: usize) -> bool {
    match func {
        MathFunc::Min | MathFunc::Max => n > 0,
        MathFunc::Centropy | MathFunc::Atan2 => n == 2,
        _ => false,
    }
}

/// Whether `func` has a pole at `t`.
pub fn pole(func: MathFunc, t: f64) -> bool {
    match func {
        MathFunc::Log | MathFunc::Log2 | MathFunc::Log10 => t == 0.0,
        MathFunc::Log1p => t == -1.0,
        MathFunc::Atanh => t.abs() == 1.0,
        _ => false,
    }
}

/// Whether the node has no value for any operands in `of`: the logarithm of what is never
/// positive, a quotient by 0.
fn never_defined(node: &ExprNode, of: impl Fn(ExprId) -> Interval) -> bool {
    use MathFunc::*;
    let zero = |t: Interval| t.lo == 0.0 && t.hi == 0.0;
    match node {
        ExprNode::BinaryOp { op, left, right } => match op {
            BinOp::Div => zero(of(*right)),
            BinOp::Pow => {
                let (t, p) = (of(*left), of(*right));
                let below = p.hi < 0.0;
                let whole = p.lo != p.hi || p.lo.fract() == 0.0;
                (below && zero(t)) || (!whole && (t.hi < 0.0 || (below && t.hi <= 0.0)))
            }
            _ => false,
        },
        ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
            (Log | Log2 | Log10, [t]) => of(*t).hi <= 0.0,
            (Sqrt | Entropy, [t]) => of(*t).hi < 0.0,
            (Log1p, [t]) => of(*t).hi <= -1.0,
            (Atanh, [t]) => of(*t).hi <= -1.0 || of(*t).lo >= 1.0,
            (Asin | Acos, [t]) => of(*t).hi < -1.0 || of(*t).lo > 1.0,
            (Acosh, [t]) => of(*t).hi < 1.0,
            _ => false,
        },
        _ => false,
    }
}

/// Whether the node has a value for some operands only.
fn is_partial(node: &ExprNode) -> bool {
    use MathFunc::*;
    match node {
        ExprNode::BinaryOp { op, .. } => matches!(op, BinOp::Div | BinOp::Pow),
        ExprNode::FunctionCall { func, .. } => matches!(
            func,
            Log | Log2 | Log10 | Sqrt | Entropy | Log1p | Atanh | Asin | Acos | Acosh
        ),
        _ => false,
    }
}

/// The operand of `node` that makes its value infinite, and the size of that operand there, for
/// a node that has such a pole: a quotient by an expression, a power that can be negative, a
/// logarithm.
fn pole_of(arena: &ExprArena, node: &ExprNode) -> Option<(ExprId, f64)> {
    use MathFunc::*;
    let fixed = |t: ExprId| match arena.get(t) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => {
            Some(v.iter().copied().fold(f64::INFINITY, f64::min))
        }
        _ => None,
    };
    match node {
        ExprNode::BinaryOp { op, left, right } => match op {
            BinOp::Div if fixed(*right).is_none() => Some((*right, 0.0)),
            BinOp::Pow if fixed(*left).is_none() && fixed(*right).is_none_or(|p| p < 0.0) => {
                Some((*left, 0.0))
            }
            _ => None,
        },
        ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
            (Log | Log2 | Log10, [t]) => Some((*t, 0.0)),
            (Log1p | Atanh, [t]) => Some((*t, 1.0)),
            (Centropy, [_, b]) => Some((*b, 0.0)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a value in `model` can be infinite: without one, no point of it is
/// [undecided](PointCheck::undecided). Of a model with arrays as well.
pub fn has_pole(model: &ModelRepr) -> bool {
    (0..model.arena.len()).any(|k| pole_of(&model.arena, model.arena.get(ExprId(k))).is_some())
}

/// Whether the node is a function, or a quotient or power that is no polynomial of its operands.
fn is_curved(arena: &ExprArena, node: &ExprNode) -> bool {
    let value = |t: ExprId| match arena.get(t) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => Some(v[0]),
        _ => None,
    };
    match node {
        ExprNode::BinaryOp { op, right, .. } => match op {
            BinOp::Div => value(*right).is_none(),
            BinOp::Pow => value(*right).is_none_or(|p| p < 0.0 || p.fract() != 0.0),
            _ => false,
        },
        ExprNode::FunctionCall { .. } => true,
        _ => false,
    }
}

/// Which argument of a `Min` or `Max` node gives its value, the first of equals.
fn extreme(func: MathFunc, args: &[ExprId], val: &[f64]) -> ExprId {
    let better = |a: f64, b: f64| match func {
        MathFunc::Max => a > b,
        _ => a < b,
    };
    // A NaN is the answer, never passed over.
    (args.iter().copied())
        .reduce(|m, t| {
            let (best, v) = (val[m.0], val[t.0]);
            if !best.is_nan() && (v.is_nan() || better(v, best)) {
                t
            } else {
                m
            }
        })
        .expect("checked by `operands`")
}

/// Whether `v` is the nearest number to another one, as `0.1` is, by its many digits. A whole
/// number or a short fraction, as `0.375`, is what it says.
pub fn is_decimal(v: f64) -> bool {
    /// Zeros at the end of a fraction that no rounding leaves.
    const SHORT: u32 = 20;
    v.is_finite() && v.fract() != 0.0 && v.to_bits().trailing_zeros() < SHORT
}

/// Whether someone wrote `v`: a decimal of at most twelve digits. This is a guess. Of the numbers
/// that come out of a computation, as `1e6 / 3`, about one in ten thousand looks like one, and is
/// allowed what any decimal in the row is: a few roundings of itself.
fn is_written(v: f64) -> bool {
    const DIGITS: usize = 12;
    let digits = format!("{v:e}");
    let digits = digits.split('e').next().unwrap_or("");
    is_decimal(v) && digits.bytes().filter(u8::is_ascii_digit).count() <= DIGITS
}

/// `p` as an exponent that [`power`] multiplies out.
fn small_power(p: f64) -> Option<i32> {
    (p.fract() == 0.0 && p.abs() <= 64.0).then_some(p as i32)
}

/// `(a + da)^n` as two numbers.
fn power((a, da): (f64, f64), n: i32) -> (f64, f64) {
    let (mut p, mut dp) = (1.0, 0.0);
    for _ in 0..n.abs() {
        let (q, e) = two_prod(p, a);
        (p, dp) = two_sum(q, e + (p * da + dp * a));
    }
    if n >= 0 {
        (p, dp)
    } else {
        let v = 1.0 / p;
        (v, (v.mul_add(-p, 1.0) - v * dp) / p)
    }
}

impl<'m> PointCheck<'m> {
    /// Prepare to check points of `model`. `Err` names an expression this check
    /// cannot evaluate; it never skips one.
    pub fn new(model: &'m ModelRepr) -> Result<Self, String> {
        let n = model.n_vars;
        let (mut lb, mut ub, mut is_int) = (vec![0.0; n], vec![0.0; n], vec![false; n]);
        for v in &model.variables {
            for k in 0..v.size {
                let j = v.offset + k;
                (lb[j], ub[j]) = declared_bounds(v, k);
                is_int[j] = v.var_type != VarType::Continuous;
            }
        }
        let n_nodes = model.arena.len();
        // The last root that visited each node, so one pass needs no clearing.
        let mut seen = vec![usize::MAX; n_nodes];
        let mut column = vec![None; n_nodes];
        let mut order = Vec::with_capacity(model.constraints.len() + 1);
        let roots =
            std::iter::once(model.objective).chain(model.constraints.iter().map(|c| c.body));
        for (r, root) in roots.enumerate() {
            let mut ids = Vec::new();
            let mut stack = vec![root];
            while let Some(id) = stack.pop() {
                if std::mem::replace(&mut seen[id.0], r) == r {
                    continue;
                }
                ids.push(id.0);
                let node = model.arena.get(id);
                column[id.0] = var_leaf(model, node);
                if column[id.0].is_some() {
                    continue;
                }
                for ch in operands(node)? {
                    if ch.0 >= id.0 {
                        return Err("an expression that precedes its operands".into());
                    }
                    stack.push(ch);
                }
            }
            ids.sort_unstable();
            order.push(ids);
        }
        let is = |k: &usize| is_partial(model.arena.get(ExprId(*k)));
        let partial = (0..order.len()).filter(|&r| order[r].iter().any(is));
        let partial = partial.collect();
        let of = |&k: &usize| pole_of(&model.arena, model.arena.get(ExprId(k)));
        let poles = (order.iter().enumerate())
            .map(|(r, all)| -> (usize, Vec<_>) { (r, all.iter().filter_map(of).collect()) })
            .filter(|(_, all)| !all.is_empty())
            .collect();
        let is = |k: &usize| is_curved(&model.arena, model.arena.get(ExprId(*k)));
        let curved = order.iter().map(|all| all.iter().any(is)).collect();
        Ok(PointCheck {
            model,
            lb,
            ub,
            is_int,
            switched: false,
            on_the_way: false,
            together: false,
            off: Vec::new(),
            completion: None,
            order,
            column,
            val: vec![0.0; n_nodes],
            high: vec![0.0; n_nodes],
            low: vec![0.0; n_nodes],
            adj: vec![0.0; n_nodes],
            seen: vec![false; n_nodes],
            grad: vec![0.0; n],
            partial,
            poles,
            curved,
            near: vec![EVERYTHING; n_nodes],
            counts: None,
            boxes: Vec::new(),
            scratch: FwdScratch::new(),
        })
    }

    /// With `on`, a row is judged without the terms of its integers, on the scale of what
    /// is left once they are fixed. `f(x) + M y <= b + M` stands for `f(x) <= b` where
    /// `y = 1`, and what a solver is off by there must not grow with `M`. Never looser than
    /// without.
    pub fn switched(mut self, on: bool) -> Self {
        self.switched = on;
        self
    }

    /// [`Self::cleaned`] gives the last of the steps also where they still gain (#2999). That
    /// is next to a row whose slope vanishes on its boundary, `x^2 <= 0`: Newton's steps halve
    /// the distance and have no end, and the last is on the row to rounding.
    pub fn on_the_way(mut self, on: bool) -> Self {
        self.on_the_way = on;
        self
    }

    /// With `on`, a point that misses a row by more than its slopes allow, and is let pass for
    /// the rounding of large numbers, must be near one that keeps all rows.
    pub fn together(mut self, on: bool) -> Self {
        self.together = on;
        self
    }

    /// Judge each point with the columns that `by` gives it.
    pub fn completed(mut self, by: Option<Completion>) -> Self {
        self.completion = by;
        self
    }

    /// What the box `lo..hi`, one end per scalar variable, holds, where that can be said
    /// without a search.
    pub(super) fn region(&mut self, lo: &[f64], hi: &[f64]) -> Region {
        let ends = self.ends(lo, hi);
        self.set_box(&ends);
        if self.defined_nowhere() {
            return Region::Empty;
        }
        if ends.iter().any(|e| e.0 != e.1) {
            return Region::Open;
        }
        let x: Vec<f64> = ends.iter().map(|e| e.0).collect();
        match self.check(&x) {
            Ok(p) => Region::Point(p),
            Err(_) if self.far_outside(&x) => Region::Empty,
            Err(_) => Region::Open,
        }
    }

    /// Whether the model has a value nowhere in its own box: then it has no point, but for
    /// one a tolerance outside that box.
    pub fn without_value(&mut self) -> bool {
        let ends = self.ends(&self.lb, &self.ub);
        self.set_box(&ends);
        self.defined_nowhere()
    }

    /// The box `lo..hi` with the integers' ends whole.
    pub(super) fn ends(&self, lo: &[f64], hi: &[f64]) -> Vec<(f64, f64)> {
        // An integer's own box may stop short of it by a rounding.
        let ends = |j: usize| match self.is_int[j] {
            true => ((lo[j] - INT_TOL).ceil(), (hi[j] + INT_TOL).floor()),
            false => (lo[j], hi[j]),
        };
        (0..self.model.n_vars).map(ends).collect()
    }

    /// Take `ends` as the box of [`Self::enclosures`].
    fn set_box(&mut self, ends: &[(f64, f64)]) {
        let end = |v: f64| match v.abs() >= LP_INF {
            true => v * f64::INFINITY,
            false => v,
        };
        // One interval per variable, around those of its elements.
        self.boxes.clear();
        self.boxes.extend(self.model.variables.iter().map(|v| {
            let hull = |h: (f64, f64), e: &(f64, f64)| (h.0.min(end(e.0)), h.1.max(end(e.1)));
            let open = (f64::INFINITY, f64::NEG_INFINITY);
            let (l, u) = ends[v.offset..v.offset + v.size].iter().fold(open, hull);
            Interval::new(l, u)
        }));
    }

    /// The enclosures of root `r` and of what it reads, over the box last set.
    fn enclosures(&mut self, r: usize) -> &[Interval] {
        let model = self.model;
        let counts = (self.counts).get_or_insert_with(|| reduce_count_table(&model.arena));
        let root = match r {
            0 => model.objective,
            _ => model.constraints[r - 1].body,
        };
        forward_propagate_counted(&model.arena, root, &self.boxes, &mut self.scratch, counts)
    }

    /// Whether some function or quotient of the model has a value nowhere in the box last
    /// set: then [`Self::check`] accepts none of its points.
    fn defined_nowhere(&mut self) -> bool {
        let arena = &self.model.arena;
        for at in 0..self.partial.len() {
            let r = self.partial[at];
            self.enclosures(r);
            let of = |t: ExprId| self.scratch.bounds()[t.0];
            let never = |&k: &usize| never_defined(arena.get(ExprId(k)), of);
            if self.order[r].iter().any(never) {
                return true;
            }
        }
        false
    }

    /// Whether `x`, all there is of the box last set, misses a row by more than the `1e-6`
    /// of the row's scale that a point may miss it by, in outward rounding.
    fn far_outside(&mut self, x: &[f64]) -> bool {
        (0..self.model.constraints.len()).any(|i| {
            let (body, sense, rhs) = {
                let c = &self.model.constraints[i];
                (c.body, c.sense, c.rhs)
            };
            let at = self.enclosures(i + 1)[body.0];
            let (over, under) = (at.lo - rhs, rhs - at.hi);
            let missed = match sense {
                ConstraintSense::Le => over,
                ConstraintSense::Ge => under,
                ConstraintSense::Eq => over.max(under),
            };
            if missed <= ABS_TOL {
                return false;
            }
            self.value(i + 1, x);
            let columns = self.gradient(i + 1);
            let terms = columns.into_iter().map(|j| (self.grad[j] * x[j]).abs());
            let scale = terms.fold(rhs.abs().max(1.0), |m, t| if t <= m { m } else { t });
            if missed > ABS_TOL * scale {
                return true;
            }
            self.correct(i + 1); // the sides of the poles
            self.out_of_reach(i, x)
        })
    }

    /// Whether row `i` holds at no point near `x`, by the enclosure of its body over the moves
    /// of `ABS_TOL max(1, |x_j|)` in the bounds, on the side of every pole that `x` is on. The
    /// row misses by more than `ABS_TOL max(1, |rhs|)` at all of them. Never so for a
    /// polynomial, whose tangent is right to the size of the move. After [`Self::value`] and
    /// [`Self::correct`] at `x`.
    fn out_of_reach(&mut self, i: usize, x: &[f64]) -> bool {
        let r = i + 1;
        let c = &self.model.constraints[i];
        if !self.curved[r] {
            return false;
        }
        for at in 0..self.order[r].len() {
            let k = self.order[r][at];
            self.near[k] = match self.column[k] {
                Some(j) if self.is_int[j] => (x[j], x[j]),
                Some(j) => {
                    let move_ = ABS_TOL * x[j].abs().max(1.0);
                    // In the bounds, or no further out than the point is.
                    let (l, u) = (self.lb[j].min(x[j]), self.ub[j].max(x[j]));
                    ((x[j] - move_).max(l), (x[j] + move_).min(u))
                }
                None => self.range_near(self.model.arena.get(ExprId(k))),
            };
        }
        let (lo, hi) = self.order[r]
            .last()
            .map_or((0.0, 0.0), |&root| self.near[root]);
        let tol = ABS_TOL * c.rhs.abs().max(1.0);
        let over = lo - c.rhs > tol;
        let under = c.rhs - hi > tol;
        match c.sense {
            ConstraintSense::Le => over,
            ConstraintSense::Ge => under,
            ConstraintSense::Eq => over || under,
        }
    }

    /// The range of `node` over those of its operands in [`Self::near`], where it has a value
    /// and on the side of its pole that the point of [`Self::value`] is on.
    fn range_near(&self, node: &ExprNode) -> Iv {
        let of = |t: ExprId| self.near[t.0];
        // The part of a divisor on the point's side of 0.
        let beside = |t: ExprId| match (of(t), self.high[t.0]) {
            ((lo, hi), v) if lo < 0.0 && 0.0 < hi && v > 0.0 => (0.0, hi),
            ((lo, hi), v) if lo < 0.0 && 0.0 < hi && v < 0.0 => (lo, 0.0),
            (all, _) => all,
        };
        let quotient = |a: Iv, t: ExprId| iv_mul(a, iv_power(beside(t), -1.0));
        match node {
            ExprNode::Constant(v) => (*v, *v),
            ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => (v[0], v[0]),
            ExprNode::BinaryOp { op, left, right } => {
                let (a, b) = (of(*left), of(*right));
                match op {
                    BinOp::Add => iv_add(a, b),
                    BinOp::Sub => iv_add(a, (-b.1, -b.0)),
                    BinOp::Mul => iv_mul(a, b),
                    BinOp::Div => quotient(a, *right),
                    BinOp::Pow if b.0 == b.1 && b.0 < 0.0 => iv_power(beside(*left), b.0),
                    BinOp::Pow if b.0 == b.1 => iv_power(a, b.0),
                    BinOp::Pow if a.0 >= 0.0 => iv_exp(iv_mul(b, iv_log(a))),
                    BinOp::Pow => EVERYTHING,
                }
            }
            ExprNode::UnaryOp { op, operand } => match (op, of(*operand)) {
                (UnOp::Neg, a) => (-a.1, -a.0),
                (UnOp::Abs, a) => iv_call(Func::Abs, a),
            },
            ExprNode::SumOver { terms } => terms.iter().map(|t| of(*t)).fold((0.0, 0.0), iv_add),
            ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
                (MathFunc::Min, _) => (args.iter().map(|t| of(*t)))
                    .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1)))
                    .unwrap_or(EVERYTHING),
                (MathFunc::Max, _) => (args.iter().map(|t| of(*t)))
                    .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
                    .unwrap_or(EVERYTHING),
                (MathFunc::Centropy, [a, b]) => iv_mul(of(*a), iv_log(quotient(of(*a), *b))),
                (MathFunc::Atan2, [y, x]) => {
                    let side = |t: ExprId| Interval::new(of(t).0, of(t).1);
                    let angles = atan2_interval(&side(*y), &side(*x));
                    (angles.lo, angles.hi)
                }
                (_, [t]) => match Func::of(*func).expect("checked by `operands`").atom() {
                    atom @ Univariate::Elementary(Elementary::Tan) => {
                        // `tan` over the branch of the point has any size next to a pole.
                        let (a, Some(ends)) = (of(*t), tan_branch_ends(self.high[t.0])) else {
                            return EVERYTHING;
                        };
                        let inner = atom_range(atom, (a.0.max(ends.0), a.1.min(ends.1)));
                        (
                            if a.0 < ends.0 { EVERYTHING.0 } else { inner.0 },
                            if a.1 > ends.1 { EVERYTHING.1 } else { inner.1 },
                        )
                    }
                    atom => atom_range(atom, of(*t)),
                },
                _ => EVERYTHING,
            },
            _ => EVERYTHING,
        }
    }

    /// Value of root `r` at `x`, NaN where a function or a quotient in it has none.
    fn value(&mut self, r: usize, x: &[f64]) -> f64 {
        let val = &mut self.val;
        for &k in &self.order[r] {
            if let Some(j) = self.column[k] {
                val[k] = x[j];
                continue;
            }
            val[k] = match self.model.arena.get(ExprId(k)) {
                ExprNode::Constant(v) => *v,
                ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => v[0],
                ExprNode::BinaryOp { op, left, right } => {
                    let (a, b) = (val[left.0], val[right.0]);
                    match op {
                        BinOp::Add => a + b,
                        BinOp::Sub => a - b,
                        BinOp::Mul => a * b,
                        BinOp::Div if b == 0.0 => f64::NAN,
                        BinOp::Div => a / b,
                        BinOp::Pow if a.is_nan() || b.is_nan() => f64::NAN,
                        BinOp::Pow if a == 0.0 && b < 0.0 => f64::NAN,
                        BinOp::Pow => a.powf(b),
                    }
                }
                ExprNode::UnaryOp { op, operand } => match op {
                    UnOp::Neg => -val[operand.0],
                    UnOp::Abs => val[operand.0].abs(),
                },
                ExprNode::SumOver { terms } => terms.iter().map(|t| val[t.0]).sum(),
                ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
                    (MathFunc::Min | MathFunc::Max, _) => val[extreme(*func, args, val).0],
                    (MathFunc::Centropy, [a, b]) => crate::expr::centropy(val[a.0], val[b.0]),
                    (MathFunc::Atan2, [y, x]) => atan2(val[y.0], val[x.0]),
                    (_, [t]) if pole(*func, val[t.0]) => f64::NAN,
                    _ => {
                        let f = Func::of(*func).expect("checked by `operands`");
                        f.atom().f(val[args[0].0])
                    }
                },
                _ => unreachable!("rejected by `operands`"),
            };
        }
        self.order[r].last().map_or(0.0, |&k| val[k])
    }

    /// Reverse sweep of root `r` after [`Self::value`]: returns the columns it
    /// reads, with the partials left in `self.grad`.
    fn gradient(&mut self, r: usize) -> Vec<usize> {
        let order = std::mem::take(&mut self.order[r]);
        let columns = self.gradient_over(&order);
        self.order[r] = order;
        columns
    }

    /// Node `t` and all below it, in ascending order.
    fn below(&mut self, t: ExprId) -> Vec<usize> {
        let (mut out, mut stack) = (Vec::new(), vec![t.0]);
        while let Some(k) = stack.pop() {
            if std::mem::replace(&mut self.seen[k], true) {
                continue;
            }
            out.push(k);
            if self.column[k].is_none() {
                let under = operands(self.model.arena.get(ExprId(k)));
                stack.extend(under.expect("checked by `new`").iter().map(|t| t.0));
            }
        }
        for &k in &out {
            self.seen[k] = false;
        }
        out.sort_unstable();
        out
    }

    /// [`Self::gradient`] of the last node of `order`: all below it, in ascending order.
    fn gradient_over(&mut self, order: &[usize]) -> Vec<usize> {
        let (val, adj, grad) = (&self.val, &mut self.adj, &mut self.grad);
        for &k in order {
            adj[k] = 0.0;
        }
        if let Some(&k) = order.last() {
            adj[k] = 1.0;
        }
        // A variable may own several nodes, so its entry is zeroed before the sweep.
        let mut cols: Vec<usize> = order.iter().filter_map(|&k| self.column[k]).collect();
        cols.sort_unstable();
        cols.dedup();
        for &j in &cols {
            grad[j] = 0.0;
        }
        for &k in order.iter().rev() {
            let w = adj[k];
            if let Some(j) = self.column[k] {
                grad[j] += w;
                continue;
            }
            match self.model.arena.get(ExprId(k)) {
                ExprNode::BinaryOp { op, left, right } => {
                    let (a, b) = (val[left.0], val[right.0]);
                    let (da, db) = match op {
                        BinOp::Add => (1.0, 1.0),
                        BinOp::Sub => (1.0, -1.0),
                        BinOp::Mul => (b, a),
                        BinOp::Div => (1.0 / b, -a / (b * b)),
                        BinOp::Pow => (
                            if b == 0.0 { 0.0 } else { b * a.powf(b - 1.0) },
                            // Zero for a constant exponent; its adjoint is unread.
                            if a > 0.0 { a.powf(b) * a.ln() } else { 0.0 },
                        ),
                    };
                    // A slope too large for a number may be small by what the chain makes of it.
                    let (by_left, by_right) = match op {
                        BinOp::Div if db.is_infinite() => (w * da, -(w * (a / b)) / b),
                        BinOp::Pow if da.is_infinite() && a != 0.0 => {
                            (w * a.powf(b) * (b / a), w * db)
                        }
                        _ => (w * da, w * db),
                    };
                    adj[left.0] += by_left;
                    adj[right.0] += by_right;
                }
                ExprNode::UnaryOp { op, operand } => {
                    adj[operand.0] += match op {
                        UnOp::Neg => -w,
                        UnOp::Abs => w * val[operand.0].signum(),
                    }
                }
                ExprNode::SumOver { terms } => {
                    for t in terms {
                        adj[t.0] += w;
                    }
                }
                ExprNode::FunctionCall { func, args }
                    if matches!(func, MathFunc::Min | MathFunc::Max) =>
                {
                    adj[extreme(*func, args, val).0] += w;
                }
                ExprNode::FunctionCall {
                    func: MathFunc::Centropy,
                    args,
                } => {
                    let (a, b) = (val[args[0].0], val[args[1].0]);
                    adj[args[0].0] += w * ((a / b).ln() + 1.0);
                    adj[args[1].0] -= w * (a / b);
                }
                ExprNode::FunctionCall {
                    func: MathFunc::Atan2,
                    args,
                } => {
                    let (y, x) = (val[args[0].0], val[args[1].0]);
                    let r = y.hypot(x);
                    adj[args[0].0] += w * (x / r / r);
                    adj[args[1].0] -= w * (y / r / r);
                }
                ExprNode::FunctionCall { func, args } => {
                    let f = Func::of(*func).expect("checked by `operands`");
                    let slope = f.atom().fp(val[args[0].0]);
                    // These rise everywhere. Where that has no digit left, `sqrt(e^t)` does not
                    // move either, although the root has an infinite slope at 0.
                    let rises = matches!(
                        func,
                        MathFunc::Exp
                            | MathFunc::Sigmoid
                            | MathFunc::Softplus
                            | MathFunc::NormCdf
                            | MathFunc::LogNormCdf
                    );
                    if slope != 0.0 || !rises {
                        adj[args[0].0] += w * slope;
                    }
                }
                _ => {}
            }
        }
        cols
    }

    /// The value and the gradient at `x` of the objective (`row` is `None`) or of the body of
    /// a row.
    pub fn linearize(&mut self, row: Option<usize>, x: &[f64]) -> (f64, Vec<(usize, f64)>) {
        let r = row.map_or(0, |r| r + 1);
        let value = self.value(r, x);
        let columns = self.gradient(r);
        let slopes = columns.into_iter().map(|j| (j, self.grad[j])).collect();
        (value, slopes)
    }

    /// Largest violation row `r` may carry at `x`, given that its body must move in
    /// direction `-dir`.
    fn allowance(&mut self, r: usize, x: &[f64], rhs: f64, dir: f64) -> Allowance {
        let mut rest = rhs;
        let cols = self.gradient(r);
        let (mut scale, mut plain, mut room_sum, mut spacing) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut largest = 0.0f64;
        for j in cols {
            let g = self.grad[j];
            if !g.is_finite() {
                let (miss, always, rounding) = (0.0, 0.0, 0.0);
                return Allowance {
                    miss,
                    always,
                    rounding,
                };
            }
            largest = largest.max(g.abs());
            if self.switched && self.is_int[j] {
                rest -= g * x[j];
                continue;
            }
            plain = plain.max(g.abs());
            scale = scale.max((g * x[j]).abs());
            if g != 0.0 && !self.is_int[j] {
                let (room, next) = if g * dir > 0.0 {
                    (x[j] - self.lb[j], x[j].next_down())
                } else {
                    (self.ub[j] - x[j], x[j].next_up())
                };
                room_sum += g.abs() * (room.max(0.0) / DISTANCE_TOL).min(1.0);
                // `x = 1.5e16 - 1` has no number of its own: the next ones are 2 apart.
                let half = (next - x[j]).abs() / 2.0;
                if half > DISTANCE_TOL {
                    spacing += g.abs() * room.clamp(0.0, half);
                }
            }
        }
        // A constant `M` can stand on either side of the row.
        let anchor = ABS_TOL * rhs.abs().min(rest.abs()).max(1.0);
        // Of a switched row that has integers only, theirs, as without the switch.
        let slope = if plain > 0.0 { plain } else { largest };
        let floor = if slope > 0.0 {
            ROW_FLOOR.min(DISTANCE_TOL * slope)
        } else {
            ROW_FLOOR
        };
        let miss = anchor
            .max(ABS_TOL * scale)
            .min(DISTANCE_TOL * room_sum.min(plain) + floor);
        Allowance {
            miss,
            always: anchor,
            rounding: spacing + self.unresolved(r, rhs),
        }
    }

    /// Whether what the numbers at `x` leave open of the objective, as of a row in
    /// [`Self::allowance`], is more than a share of it. After [`Self::value`] of it.
    fn worth_nothing(&mut self, x: &[f64], objective: f64) -> bool {
        let mut open = 0.0f64;
        for j in self.gradient(0) {
            let half = (x[j].abs().next_up() - x[j].abs()) / 2.0;
            if half > DISTANCE_TOL && !self.is_int[j] {
                open += self.grad[j].abs() * half;
            }
        }
        open + self.unresolved(0, 0.0) > LEFT_OPEN * objective.abs().max(1.0)
    }

    /// Whether an answer that is proven to `gap` at `x`, a point that passed, stands for the model
    /// with its numbers off by their rounding too.
    ///
    /// It does where no row is missed by more than its slopes allow, or a point near `x` keeps all
    /// rows, or the objective gains no more than `gap` and a share of itself when every row gives
    /// by what it may miss. The last is a linear program on the tangents at `x`, with the integers
    /// where they are.
    pub fn stands(&mut self, x: &[f64], gap: f64) -> bool {
        if x.iter().all(|v| v.abs() < ROUNDING_COUNTS) {
            return true;
        }
        let rounded = (0..self.model.constraints.len())
            .any(|i| self.excess(i, x).is_ok_and(|kept| kept.by_rounding));
        if !rounded {
            return true;
        }
        let objective = self.value(0, x) + self.correct(0);
        let share = LEFT_OPEN * objective.abs().max(1.0);
        if self.holds_together(x, objective) {
            return true;
        }
        let size = |v: f64| v.abs().max(1.0);
        let reach: Vec<f64> = (x.iter().zip(&self.is_int))
            .map(|(v, whole)| match whole & (v.abs() < LIKE_CONTINUOUS) {
                true => 0.0,
                false => size(*v),
            })
            .collect();
        let gain = self.best_move(x, &reach, FAR, |may, _| may.miss + may.rounding);
        gain.is_some_and(|v| -v <= gap + share)
    }

    /// Whether a point near `x` keeps all rows, and is not worse than `objective` by more than a
    /// share of it. For an `x` that keeps some row only because of rounding.
    ///
    /// Near is [`NUMBERS_AWAY`] half distances of the numbers there, which is no move that a curved
    /// row notices.
    fn holds_together(&mut self, x: &[f64], objective: f64) -> bool {
        let reach: Vec<f64> = (x.iter().zip(&self.is_int))
            .map(|(v, &whole)| {
                let half = (v.abs().next_up() - v.abs()) / 2.0;
                match whole {
                    true => 0.0,
                    false => (NUMBERS_AWAY * half).max(ABS_TOL),
                }
            })
            .collect();
        // `0.4 x <= 2.4e14` with `x >= 6e14` is missed by the rounding of `0.4`, and no move
        // repairs it: what one row may miss for lack of a better point, it may here.
        let may = |may: Allowance, repaired: bool| match repaired {
            true => may.miss,
            false => may.miss + may.rounding,
        };
        let cost = self.best_move(x, &reach, 1.0, may);
        cost.is_some_and(|v| v <= LEFT_OPEN * objective.abs().max(1.0))
    }

    /// The least that the objective, as it is minimized, changes by when column `j` moves by up
    /// to `times reach_j` within its bounds and every row stays within what `may` says, by the
    /// tangents at `x`. `may` hears whether a move of that length brings the row within what its
    /// slopes allow. `None` where no move does, or none was found.
    fn best_move(
        &mut self,
        x: &[f64],
        reach: &[f64],
        times: f64,
        may: impl Fn(Allowance, bool) -> f64,
    ) -> Option<f64> {
        let (from, to): (Vec<f64>, Vec<f64>) = (0..x.len())
            .map(|j| match reach[j] > 0.0 {
                true => (
                    ((self.lb[j] - x[j]) / reach[j]).clamp(-times, 0.0),
                    ((self.ub[j] - x[j]) / reach[j]).clamp(0.0, times),
                ),
                false => (0.0, 0.0),
            })
            .unzip();
        let mut rows: Vec<Held> = Vec::new();
        for i in 0..self.model.constraints.len() {
            let (sense, rhs) = {
                let c = &self.model.constraints[i];
                (c.sense, c.rhs)
            };
            let residual = self.residual(i, x)?;
            let dir = match sense {
                ConstraintSense::Le => 1.0,
                ConstraintSense::Ge => -1.0,
                ConstraintSense::Eq => 1f64.copysign(residual),
            };
            let allowed = self.allowance(i + 1, x, rhs, dir);
            let entries: Vec<(usize, f64)> = (self.gradient(i + 1).into_iter())
                .map(|j| (j, self.grad[j] * reach[j]))
                .filter(|e| e.1 != 0.0)
                .collect();
            // A row with an edge here says nothing of the moves.
            if entries.iter().any(|e| !e.1.is_finite()) {
                continue;
            }
            let room: f64 = (entries.iter())
                .map(|&(j, v)| -(v * from[j] * dir).min(v * to[j] * dir))
                .sum();
            let may = may(allowed, residual * dir - room <= allowed.miss);
            rows.push(Held {
                entries,
                low: match sense {
                    ConstraintSense::Le => f64::NEG_INFINITY,
                    _ => -residual - may,
                },
                high: match sense {
                    ConstraintSense::Ge => f64::INFINITY,
                    _ => may - residual,
                },
            });
        }
        self.value(0, x);
        let sign = match self.model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let mut cost = vec![0.0; x.len()];
        for j in self.gradient(0) {
            cost[j] = sign * self.grad[j] * reach[j];
        }
        least_cost(&rows, &cost, &from, &to)
    }

    /// Whether a small move of `x` takes row `i` from `violation` to `within`: every variable
    /// by `1e-6` of itself, the way its slope of the last [`Self::gradient`] says, or by a part
    /// of that where the function turns or ends before, up to that end: `sqrt(t) <= 0` holds
    /// nowhere else.
    fn repaired(&mut self, i: usize, x: &[f64], dir: f64, violation: f64, within: f64) -> bool {
        /// The least part of the move that changes a number.
        const PARTS: i32 = 16;
        /// How often the way to where the function ends is halved.
        const HALVINGS: usize = 45;
        let slopes: Vec<(usize, f64)> = (self.gradient(i + 1).into_iter())
            .map(|j| (j, self.grad[j]))
            .filter(|&(_, g)| g != 0.0)
            .collect();
        // The sum of a linear row is exact but for rounding.
        let within = within.max(0.01 * violation);
        let mut moved = x.to_vec();
        // `None` past the end of a domain, where there is no residual.
        let mut holds = |part: f64| {
            for &(j, g) in &slopes {
                moved[j] = x[j] - part * ABS_TOL * x[j].abs() * (g * dir).signum();
            }
            self.residual(i, &moved).map(|r| r * dir <= within)
        };
        let mut end = None;
        for k in 0..=PARTS {
            let part = 0.25f64.powi(k);
            match holds(part) {
                Some(true) => return true,
                Some(false) => {}
                None => end = Some(part),
            }
        }
        let Some(mut high) = end else { return false };
        let mut low = high / 4.0;
        for _ in 0..HALVINGS {
            let part = (low + high) / 2.0;
            match holds(part) {
                Some(true) => return true,
                Some(false) => low = part,
                None => high = part,
            }
        }
        false
    }

    /// The body of row `i` at `x` less its right-hand side, to 106 bits.
    fn residual(&mut self, i: usize, x: &[f64]) -> Option<f64> {
        let rhs = self.model.constraints[i].rhs;
        let value = self.value(i + 1, x);
        if !(value - rhs).is_finite() {
            return None;
        }
        let (residual, off) = two_sum(value, -rhs);
        let residual = residual + (off + self.correct(i + 1));
        residual.is_finite().then_some(residual)
    }

    /// What the data of root `r` leaves open of its residual: roundings of its decimal numbers
    /// and function values, by the adjoints of the last [`Self::gradient`].
    ///
    /// A number is off by the same wherever it stands: `C x - C y` is 0 at `x = y` for the `C`
    /// that `100000000000000.1` is short for, as it is for the nearest one to it.
    fn unresolved(&self, r: usize, rhs: f64) -> f64 {
        // By the size of the number.
        let mut slopes: Vec<(u64, f64)> = Vec::new();
        let mut functions = 0.0;
        let mut decimal = |v: f64, slope: f64| {
            if is_decimal(v) {
                slopes.push((v.abs().to_bits(), slope * v));
            }
        };
        decimal(rhs, -1.0);
        for &k in &self.order[r] {
            let (v, slope) = (self.val[k], self.adj[k]);
            if let Some(j) = self.column[k] {
                let at_bound = v == self.lb[j] || v == self.ub[j];
                if self.lb[j] == self.ub[j] || (at_bound && is_written(v)) {
                    decimal(v, slope);
                }
                continue;
            }
            let known = |t: &ExprId| self.val[t.0].fract() == 0.0;
            let rounded = match self.model.arena.get(ExprId(k)) {
                ExprNode::Constant(_)
                | ExprNode::ConstantArray(..)
                | ExprNode::Parameter { .. } => {
                    decimal(v, slope);
                    false
                }
                ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    right,
                    ..
                } => small_power(self.val[right.0]).is_none(),
                ExprNode::FunctionCall { func, args } => match func {
                    MathFunc::Min | MathFunc::Max | MathFunc::Abs | MathFunc::Sqrt => false,
                    // As `log2 8`.
                    _ => v.fract() != 0.0 || !args.iter().all(known),
                },
                _ => false,
            };
            if rounded && slope != 0.0 {
                functions += FUNC_ROUNDINGS * (slope * v).abs();
            }
        }
        slopes.sort_unstable_by_key(|s| s.0);
        let alike = slopes.chunk_by(|a, b| a.0 == b.0);
        let numbers = alike.map(|all| all.iter().map(|s| s.1).sum::<f64>().abs());
        let sum = ROUNDING_SAFETY * f64::EPSILON / 2.0 * (numbers.sum::<f64>() + functions);
        // Nothing is known of a sum without a value, so nothing is allowed.
        if sum.is_finite() {
            sum
        } else {
            0.0
        }
    }

    /// What [`Self::value`] of root `r` rounded off: its exact value, to 106 bits, is the sum of
    /// the two. A function other than a root or a whole power counts as it is computed. NaN
    /// where one has no value at its exact argument.
    ///
    /// Every node has its exact value as the sum of a number and what that one rounds off. The
    /// square of `(2^53 x + 3) - 2^53 x`, 4 in floating point and off by 1, is 9: neither 16 nor
    /// what the slope at 4 makes of it, 8.
    fn correct(&mut self, r: usize) -> f64 {
        let Some(&root) = self.order[r].last() else {
            return 0.0;
        };
        for i in 0..self.order[r].len() {
            let k = self.order[r][i];
            let v = self.val[k];
            let (hi, lo) = match self.column[k] {
                Some(_) => (v, 0.0),
                None => self.exact_node(k, v),
            };
            (self.high[k], self.low[k]) = match two_sum(hi, lo) {
                (high, low) if high.is_finite() && low.is_finite() => (high, low),
                _ if hi == v => (v, 0.0), // infinite as computed
                // Past the largest number, where the computed value is not.
                _ => (f64::NAN, 0.0),
            };
        }
        (self.high[root] - self.val[root]) + self.low[root]
    }

    /// The exact value of node `k`, `v` in floating point, by those of its operands.
    fn exact_node(&self, k: usize, v: f64) -> (f64, f64) {
        let of = |t: &ExprId| (self.high[t.0], self.low[t.0]);
        // A slope that is not wanted may be infinite.
        let times = |d: f64, slope: f64| if d == 0.0 { 0.0 } else { slope * d };
        // The value is as computed if every operand is, but for the rounding of the node.
        let known = |all: &[ExprId]| all.iter().all(|t| of(t) == (self.val[t.0], 0.0));
        // Rounding may put an argument past the end of a domain that has a value there.
        let ended = |all: &[ExprId]| {
            let near = |t: &ExprId| (self.high[t.0] - self.val[t.0]).abs() <= ABS_TOL;
            if all.iter().all(near) {
                (v, 0.0)
            } else {
                (f64::NAN, 0.0)
            }
        };
        match self.model.arena.get(ExprId(k)) {
            ExprNode::BinaryOp { op, left, right } => {
                let ((a, da), (b, db)) = (of(left), of(right));
                match op {
                    BinOp::Add => {
                        let (sum, off) = two_sum(a, b);
                        (sum, off + (da + db))
                    }
                    BinOp::Sub => {
                        let (sum, off) = two_sum(a, -b);
                        (sum, off + (da - db))
                    }
                    BinOp::Mul => {
                        let (product, off) = two_prod(a, b);
                        (product, off + (a * db + b * da))
                    }
                    BinOp::Div if b == 0.0 => (f64::NAN, 0.0),
                    BinOp::Div => {
                        let q = a / b;
                        (q, (q.mul_add(-b, a) + (da - q * db)) / b)
                    }
                    BinOp::Pow if a == 0.0 && b < 0.0 => (f64::NAN, 0.0),
                    BinOp::Pow => match small_power(b) {
                        Some(n) if db == 0.0 => power((a, da), n),
                        _ if known(&[*left, *right]) => (v, 0.0),
                        _ => match a.powf(b) {
                            p if p.is_nan() => ended(&[*left, *right]),
                            p => {
                                let slope = b * p / a;
                                // Too large for a number next to a pole, where `da` is small.
                                let by_base = match slope.is_infinite() {
                                    true => times(da / a, b * p),
                                    false => times(da, slope),
                                };
                                (p, by_base + times(db, p * a.ln()))
                            }
                        },
                    },
                }
            }
            ExprNode::UnaryOp { op, operand } => match (op, of(operand)) {
                (UnOp::Abs, (a, da)) if a >= 0.0 => (a, da),
                (_, (a, da)) => (-a, -da),
            },
            ExprNode::SumOver { terms } => {
                let mut sum = Sum::default();
                let mut rest = 0.0;
                for (a, da) in terms.iter().map(of) {
                    sum.add_prod(a, 1.0);
                    rest += da;
                }
                (sum.hi, sum.lo + rest)
            }
            ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
                (MathFunc::Min | MathFunc::Max, _) => {
                    let below =
                        |a: (f64, f64), b: (f64, f64)| a.0 < b.0 || (a.0 == b.0 && a.1 < b.1);
                    let least = *func == MathFunc::Min;
                    let all = args.iter().map(of);
                    all.reduce(|a, b| if below(b, a) == least { b } else { a })
                        .unwrap_or((v, 0.0))
                }
                (MathFunc::Abs, [t]) => match of(t) {
                    (a, da) if a < 0.0 => (-a, -da),
                    own => own,
                },
                (MathFunc::Sqrt, [t]) if of(t).0 > 0.0 => {
                    let (a, da) = of(t);
                    let root = a.sqrt();
                    (root, (root.mul_add(-root, a) + da) / (2.0 * root))
                }
                _ if known(args) => (v, 0.0),
                (MathFunc::Centropy, [x, y]) => {
                    let ((a, da), (b, db)) = (of(x), of(y));
                    match crate::expr::centropy(a, b) {
                        w if w.is_nan() => ended(args),
                        w => (w, times(da, (a / b).ln() + 1.0) - times(db, a / b)),
                    }
                }
                (MathFunc::Atan2, [y, x]) => {
                    let ((a, da), (b, db)) = (of(y), of(x));
                    let r = a.hypot(b);
                    match r == 0.0 {
                        true => (f64::NAN, 0.0), // any angle
                        false => (atan2(a, b), (b / r) * (da / r) - (a / r) * (db / r)),
                    }
                }
                (_, [t]) if pole(*func, of(t).0) => (f64::NAN, 0.0),
                // What a large argument rounds off is not small for these: a slope would add
                // 1e85 to the sine of a number of 1e101. By the addition formulas.
                (MathFunc::Sin | MathFunc::Cos | MathFunc::Tan, [t]) => {
                    let (a, da) = of(t);
                    let ((s, c), turn) = (a.sin_cos(), da.sin());
                    let short = -2.0 * (0.5 * da).sin().powi(2); // cos(da) - 1
                    match func {
                        MathFunc::Sin => (s, s * short + c * turn),
                        MathFunc::Cos => (c, c * short - s * turn),
                        _ => {
                            let (t, d) = (a.tan(), da.tan());
                            (t, (1.0 + t * t) * d / (1.0 - t * d))
                        }
                    }
                }
                (_, [t]) => {
                    let atom = Func::of(*func).expect("checked by `operands`").atom();
                    let (a, da) = of(t);
                    match atom.f(a) {
                        w if w.is_nan() => ended(args),
                        w => (w, times(da, atom.fp(a))),
                    }
                }
                _ => (v, 0.0),
            },
            _ => (v, 0.0),
        }
    }

    /// Judge `x` (at least one value per scalar variable; the rest is ignored).
    /// `Err` says what fails.
    ///
    /// A value just outside its bounds is moved onto them where the rows allow it: near a
    /// pole the value there is another (`atanh` at `-1 + 6e-15` for a bound of `-1 + 1e-13`:
    /// -16.7 against -15.3). Where it has no value there, `x` is not in the model: `log(-x)` at
    /// `x = -2e-12` for a bound of 0 owes its value to the tolerance alone.
    pub fn check(&mut self, x: &[f64]) -> Result<CheckedPoint, String> {
        let boxed: Vec<f64> = (x.iter().zip(self.lb.iter().zip(&self.ub)))
            .map(|(&v, (&l, &u))| v.max(l).min(u))
            .collect();
        if boxed[..] != x[..boxed.len()] && x.iter().all(|v| v.is_finite()) {
            // The value as given must be near enough to be moved.
            let near = (0..boxed.len())
                .all(|j| (boxed[j] - x[j]).abs() <= ABS_TOL + BOUND_REL_TOL * boxed[j].abs());
            if near {
                if let Ok(p) = self.judge(&boxed) {
                    return self.decided(p);
                }
                if !self.has_value(boxed) {
                    return Err("a function has no value inside the bounds".into());
                }
            }
        }
        self.judge(x).and_then(|p| self.decided(p))
    }

    /// `p`, or the point next to it that keeps the rows, where what `p` misses them by decides
    /// the value of a row near a pole. `Err` where there is none.
    fn decided(&mut self, p: CheckedPoint) -> Result<CheckedPoint, String> {
        let Some(r) = self.open_near_a_pole(&p.x) else {
            return Ok(p);
        };
        self.cleaned(&p).ok_or_else(|| self.left_open(r, &p.x))
    }

    /// Why a point is refused at root `r`, which is [open near a pole](Self::open_near_a_pole).
    fn left_open(&mut self, r: usize, x: &[f64]) -> String {
        let what = match r {
            0 => "the objective".to_string(),
            _ => match &self.model.constraints[r - 1].name {
                Some(name) => format!("constraint {} ({name})", r - 1),
                None => format!("constraint {}", r - 1),
            },
        };
        if r > 0 && self.residual(r - 1, x).is_none() {
            return format!("{what} has no value at the point");
        }
        format!("{what} is near a pole, and what the rows are missed by decides its value")
    }

    /// Why the rows of the model that each pass at `x` say nothing together, if so: what some of
    /// them are missed by decides the value of another one near a pole. `x` is judged in the
    /// box `lb..ub`, for a caller with a check of its own of each row and bound. `on`: the rows
    /// that count, as the rows of a disjunct that is not chosen do not.
    pub fn undecided(
        &mut self,
        x: &[f64],
        lb: &[f64],
        ub: &[f64],
        on: Option<&[bool]>,
    ) -> Option<String> {
        let own = (self.lb.clone(), self.ub.clone());
        self.lb.copy_from_slice(lb);
        self.ub.copy_from_slice(ub);
        self.off = on.map_or(Vec::new(), |on| on.iter().map(|on| !on).collect());
        let why = self.open_near_a_pole(x).map(|r| self.left_open(r, x));
        // They are for this call only: `check` judges by every row, in the box of the model.
        (self.lb, self.ub) = own;
        self.off.clear();
        why
    }

    fn is_off(&self, row: usize) -> bool {
        self.off.get(row).is_some_and(|off| *off)
    }

    /// How far a column is from where node `t` has the size `pole`, by its steepest slope and
    /// after [`Self::value`] of its root. A divisor of 0.006 may be a mesh width, and nowhere
    /// near 0.
    fn distance_from_pole(&mut self, t: ExprId, pole: f64) -> f64 {
        let gap = (self.val[t.0].abs() - pole).abs();
        if self.column[t.0].is_some() || gap == 0.0 {
            return gap;
        }
        // Of what is below it alone: the objective of MINLPLib elec200 has 19,900 poles, and
        // with a sweep of all before each of them one point took 35 s.
        let below = self.below(t);
        let columns = self.gradient_over(&below);
        let steepest = (columns.iter().map(|&j| self.grad[j].abs())).fold(0.0, f64::max);
        gap / steepest // infinite where no column moves it
    }

    /// The size of the largest term that root `r` adds up, after [`Self::value`]. Not a slope
    /// times its column, as in [`Self::allowance`]: next to the pole of `z / (y - 0.6)` that is
    /// `1e15` for a quotient of 2.
    fn largest_term(&self, r: usize) -> f64 {
        let mut size = 0.0f64;
        let mut stack: Vec<usize> = self.order[r].last().copied().into_iter().collect();
        while let Some(k) = stack.pop() {
            match self.model.arena.get(ExprId(k)) {
                ExprNode::BinaryOp {
                    op: BinOp::Add | BinOp::Sub,
                    left,
                    right,
                } => stack.extend([left.0, right.0]),
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => stack.push(operand.0),
                ExprNode::SumOver { terms } => stack.extend(terms.iter().map(|t| t.0)),
                _ => size = size.max(self.val[k].abs()),
            }
        }
        size
    }

    /// Whether one column can move by what repairs row `r - 1`, which is missed at `x`, and break
    /// no bound and no other row. A move of `4e-9` repairs `ln z - ln(y - 3) >= 1` where it is
    /// missed by 1, but breaks `z <= y - 3`.
    fn has_room(&mut self, r: usize, x: &[f64], free: &[bool]) -> bool {
        let Some(residual) = self.residual(r - 1, x) else {
            return false;
        };
        let columns = self.gradient(r);
        let mut steps: Vec<(usize, f64)> = (columns.into_iter())
            .filter(|&j| free[j] && self.grad[j] != 0.0)
            .map(|j| (j, -residual / self.grad[j]))
            .filter(|&(j, by)| {
                by.abs() <= DISTANCE_TOL && self.lb[j] <= x[j] + by && x[j] + by <= self.ub[j]
            })
            .collect();
        for i in (0..self.model.constraints.len()).filter(|&i| i + 1 != r) {
            if self.is_off(i) {
                continue;
            }
            if steps.is_empty() {
                return false;
            }
            let sense = self.model.constraints[i].sense;
            let Some(residual) = self.residual(i, x) else {
                return false;
            };
            let columns = self.gradient(i + 1);
            steps.retain(|&(j, by)| {
                // The slope is that of an earlier row where the column is not in this one.
                if columns.binary_search(&j).is_err() || self.grad[j] == 0.0 {
                    return true;
                }
                let change = self.grad[j] * by;
                match sense {
                    ConstraintSense::Le => change <= (-residual).max(0.0),
                    ConstraintSense::Ge => change >= (-residual).min(0.0),
                    ConstraintSense::Eq => false,
                }
            });
        }
        !steps.is_empty()
    }

    /// The first root near a pole whose value changes by more than [`LEFT_OPEN`] of its scale
    /// when a column of `x` moves by as much as the miss of another row, or of a bound, leaves
    /// open: by the miss over the column's slope in that row. And a row near a pole that is
    /// itself missed by more, where the other rows [leave it no room](Self::has_room).
    fn open_near_a_pole(&mut self, x: &[f64]) -> Option<usize> {
        let mut near: Vec<(usize, f64)> = Vec::new();
        for at in 0..self.poles.len() {
            let r = self.poles[at].0;
            if r > 0 && self.is_off(r - 1) {
                continue;
            }
            self.value(r, x);
            let mut nearest = f64::INFINITY;
            for k in 0..self.poles[at].1.len() {
                let (t, pole) = self.poles[at].1[k];
                nearest = nearest.min(self.distance_from_pole(t, pole));
            }
            if nearest <= NEAR_POLE {
                near.push((r, nearest));
            }
        }
        if near.is_empty() {
            return None;
        }
        let free: Vec<bool> = (0..x.len())
            .map(|j| !self.is_int[j] && self.lb[j] < self.ub[j])
            .collect();
        // Per column its largest move, the root it is from and the largest from another one.
        // Root 0, the objective, is missed by nothing: it stands for the bounds.
        let mut moves: Vec<(f64, usize, f64)> = (0..x.len())
            .map(|j| ((self.lb[j] - x[j]).max(x[j] - self.ub[j]).max(0.0), 0, 0.0))
            .collect();
        let mut misses = vec![0.0; self.model.constraints.len()];
        for i in 0..misses.len() {
            if self.is_off(i) {
                continue;
            }
            let sense = self.model.constraints[i].sense;
            let Some(residual) = self.residual(i, x) else {
                return Some(i + 1);
            };
            let miss = match sense {
                ConstraintSense::Le => residual,
                ConstraintSense::Ge => -residual,
                ConstraintSense::Eq => residual.abs(),
            };
            if miss <= 0.0 {
                continue;
            }
            misses[i] = miss;
            for j in self.gradient(i + 1) {
                if !free[j] || self.grad[j] == 0.0 {
                    continue;
                }
                // No row is missed by more than moves of this size repair.
                let by = (miss / self.grad[j].abs()).min(DISTANCE_TOL);
                let (most, _, second) = &mut moves[j];
                if by > *most {
                    moves[j] = (by, i + 1, *most);
                } else {
                    *second = second.max(by);
                }
            }
        }
        let mut moved = x.to_vec();
        let open = near.into_iter().find(|&(r, nearest)| {
            let at = self.value(r, x);
            let rhs = r
                .checked_sub(1)
                .map_or(0.0, |i| self.model.constraints[i].rhs);
            let columns = self.gradient(r);
            let slopes: Vec<f64> = columns.iter().map(|&j| self.grad[j].abs()).collect();
            let scale = self.largest_term(r).max(rhs.abs()).max(1.0);
            if r > 0 && misses[r - 1] > LEFT_OPEN * scale && !self.has_room(r, x, &free) {
                return true;
            }
            columns.into_iter().enumerate().any(|(k, j)| {
                let (most, from, other) = moves[j];
                let by = if from == r && r > 0 { other } else { most };
                // The value there and not the slope: that of `t^0.8` at 0 is infinite, and a
                // move by `1e-12` changes it by `3e-10`. No value is any value.
                let (low, high) = (self.lb[j].min(x[j]), self.ub[j].max(x[j]));
                // Not one look at a row per column for what is only rounding.
                if by <= 1e-6 * nearest && slopes[k] * by <= 0.01 * LEFT_OPEN * scale {
                    return false;
                }
                let open = [(x[j] - by).max(low), (x[j] + by).min(high)]
                    .into_iter()
                    .filter(|&v| v != x[j])
                    .any(|v| {
                        moved[j] = v;
                        let change = (self.value(r, &moved) - at).abs();
                        // Also where the change is not a number.
                        !matches!(change.partial_cmp(&(LEFT_OPEN * scale)), Some(o) if o.is_le())
                    });
                moved[j] = x[j];
                open
            })
        });
        open.map(|(r, _)| r)
    }

    /// Whether the objective and every row have a value at `x`, with its integers rounded.
    fn has_value(&mut self, mut x: Vec<f64>) -> bool {
        for (v, _) in x.iter_mut().zip(&self.is_int).filter(|e| *e.1) {
            *v = v.round();
        }
        let objective = self.value(0, &x);
        (objective + self.correct(0)).is_finite()
            && (0..self.model.constraints.len()).all(|i| self.residual(i, &x).is_some())
    }

    /// The most by which `x`, moved into its bounds and its integers rounded, misses a row,
    /// relative to `max(1, |body|)`; infinite where a row has no value there.
    pub fn miss(&mut self, x: &[f64]) -> f64 {
        let x: Vec<f64> = (0..self.model.n_vars)
            .map(|j| {
                let v = x[j].max(self.lb[j]).min(self.ub[j]);
                if self.is_int[j] {
                    v.round()
                } else {
                    v
                }
            })
            .collect();
        let mut most = 0.0f64;
        for i in 0..self.model.constraints.len() {
            let body = self.value(i + 1, &x);
            let c = &self.model.constraints[i];
            let out = match c.sense {
                ConstraintSense::Le => body - c.rhs,
                ConstraintSense::Ge => c.rhs - body,
                ConstraintSense::Eq => (body - c.rhs).abs(),
            };
            if !out.is_finite() {
                return f64::INFINITY;
            }
            most = most.max(out / body.abs().max(1.0));
        }
        most
    }

    /// `p` moved onto the rows it misses, or `None` where that is not reached (#2925).
    ///
    /// A row may be missed by a tolerance, and a point of the relaxation uses it: its
    /// objective is then better than that of any point which keeps the rows, by the tolerance
    /// times the row's multiplier. A search that takes that value for its incumbent stops too
    /// early for the point it can report, and `Model.solve()`, which repairs the point
    /// it publishes, had to withdraw proofs for it (`ex8_5_6`: 2.4e-7 of a row, 5.9e-7
    /// of the objective, a gap of 1e-6 to close).
    ///
    /// The steps are those of `discopt.validation.feasibility.repair_point`: Newton's on the
    /// rows that are missed by more than rounding and on every equality, each the shortest one,
    /// with the integers fixed and the continuous variables in their bounds. The result
    /// misses no row by more than rounding. Where more steps gain nothing (a variable at its
    /// bound can hold a row open), it is the step that misses its worst row by the least, and by
    /// less than `p` does. `repair_point` would move such a point too, and it was published at
    /// another value than the one the search stopped at (`cstr_nt5_hull_0008`: 2e-5 of the
    /// objective, a gap of 1e-5).
    ///
    /// There is none where the point it comes to is [open](Self::open_near_a_pole) near a pole.
    ///
    /// There is none while the steps still gain, except by [`Self::on_the_way`]. Next to a
    /// point where the slopes of its rows vanish or depend on each other, a miss of 3e-8 can be
    /// worth 4e-4 of the objective. The tree misses rows by that much too, and may never prove
    /// the value of the point moved.
    pub fn cleaned(&mut self, p: &CheckedPoint) -> Option<CheckedPoint> {
        let any = self.on_the_way;
        let way = self.steps(p)?;
        let x = way.x.filter(|_| way.ended || any)?;
        self.judge_away_from_poles(&x)
    }

    /// `x` where every row passes and none is [open](Self::open_near_a_pole) near a pole.
    fn judge_away_from_poles(&mut self, x: &[f64]) -> Option<CheckedPoint> {
        let p = self.judge(x).ok()?;
        self.open_near_a_pole(&p.x).is_none().then_some(p)
    }

    /// The point near `p` that keeps the rows, or the way there: as [`Self::cleaned`], and
    /// with the last step where that has none, and how much of the way is left. `x^4 <= 0` holds
    /// at 0 alone and passes at 1e-4 too. From there the steps lead to 1e-5, and it says that at most
    /// 2.5e-5 is left. `None` where there is no telling.
    pub fn settled(&mut self, p: &CheckedPoint) -> Option<Settled> {
        let mut way = self.steps(p)?;
        let point = match way.x {
            Some(x) => self.judge_away_from_poles(&x)?,
            None => p.clone(),
        };
        let free: Vec<bool> = (0..point.x.len())
            .map(|j| !self.is_int[j] && self.lb[j] < self.ub[j])
            .collect();
        let still = (vec![false; point.x.len()], 0.0);
        let (rows, _) = self.missed(&point.x, &mut way.active, &free, &still)?;
        let next = shortest_step(rows, point.x.len());
        let next = next.iter().fold(0.0f64, |m, d| m.max(d.1.abs()));
        let off = STILL_TO_GO * next;
        off.is_finite().then_some(Settled { point, off })
    }

    /// The rows that are `active` or that `x` misses by more than rounding, which become so: what
    /// the body of each must change by, and its slopes in the columns that are `free`. And by how much
    /// `x` misses the worst one beyond rounding. `last` has the columns of the step that led to `x`
    /// and its largest component.
    fn missed(
        &mut self,
        x: &[f64],
        active: &mut [bool],
        free: &[bool],
        last: &(Vec<bool>, f64),
    ) -> Option<(Vec<Miss>, f64)> {
        let (moved, stride) = last;
        let mut system: Vec<Miss> = Vec::new();
        let mut worst = 0.0f64;
        for (i, active) in active.iter_mut().enumerate() {
            let (sense, rhs) = {
                let c = &self.model.constraints[i];
                (c.sense, c.rhs)
            };
            let body = self.value(i + 1, x);
            let residual = body - rhs;
            if !residual.is_finite() {
                return None;
            }
            let out = match sense {
                ConstraintSense::Le => residual,
                ConstraintSense::Ge => -residual,
                ConstraintSense::Eq => residual.abs(),
            };
            if out <= 0.0 && !*active {
                continue;
            }
            let cols = self.gradient(i + 1);
            let slopes: Vec<(usize, f64)> = cols.into_iter().map(|j| (j, self.grad[j])).collect();
            // Without what the step was rounded by, a row at zero (`w - v = 0` of a
            // disjunct that is off) has no noise, and is missed at 1e-28 (#2001).
            let own = |&(j, g): &(usize, f64)| {
                (g * x[j]).abs() + if moved[j] { g.abs() * stride } else { 0.0 }
            };
            let size: f64 = slopes.iter().map(own).sum();
            let noise = 16.0 * f64::EPSILON * (size + body.abs() + rhs.abs());
            if !noise.is_finite() {
                return None;
            }
            worst = worst.max(out - noise);
            *active |= out > noise;
            if *active {
                let slopes = slopes.into_iter().filter(|e| free[e.0] && e.1 != 0.0);
                system.push((-residual, slopes.collect()));
            }
        }
        Some((system, worst))
    }

    fn steps(&mut self, p: &CheckedPoint) -> Option<Way> {
        let mut x: Vec<f64> = (p.x.iter().zip(self.lb.iter().zip(&self.ub)))
            .map(|(&v, (&l, &u))| v.max(l).min(u))
            .collect();
        let mut free: Vec<bool> = (0..x.len())
            .map(|j| !self.is_int[j] && self.lb[j] < self.ub[j])
            .collect();
        let mut active: Vec<bool> = (self.model.constraints.iter())
            .map(|c| c.sense == ConstraintSense::Eq)
            .collect();
        // The step that misses its worst row by the least, and by how much beyond rounding.
        let mut best: Option<Vec<f64>> = None;
        let mut least = f64::INFINITY;
        let mut ended = false; // whether one of the later steps gained nothing
                               // The last step: its columns and its largest component, to which each is exact.
        let mut last = (vec![false; x.len()], 0.0f64);
        for step in 0..=CLEAN_STEPS {
            let (system, worst) = self.missed(&x, &mut active, &free, &last)?;
            // Newton's steps to a root leave `(1 - 1/m)^m` of a miss where it has order `m`:
            // 0 at a simple one and never more than `1/e`.
            // Rounding goes up and down, so one step says little.
            ended |= step > CLEAN_STEPS / 2 && worst > 0.5 * least;
            if step == 0 {
                if worst <= 0.0 {
                    break; // the point is clean as it is
                }
                least = worst;
            } else if worst < least {
                least = worst;
                best = Some(x.clone());
            }
            ended |= worst <= 0.0;
            if worst <= 0.0 || step == CLEAN_STEPS {
                break;
            }
            if system.len() > CLEAN_ROWS {
                return None;
            }
            last = (vec![false; x.len()], 0.0);
            for (j, d) in shortest_step(system, x.len()) {
                let v = x[j] + d;
                x[j] = v.max(self.lb[j]).min(self.ub[j]);
                // A variable that would leave its box stays at its bound.
                free[j] &= x[j] == v;
                last.0[j] = d != 0.0;
                last.1 = last.1.max(d.abs());
            }
        }
        Some(Way {
            x: best,
            active,
            ended,
        })
    }

    /// Whether `x` keeps row `i`, on one value per scalar variable. `Err` says how it fails.
    pub fn row(&mut self, i: usize, x: &[f64]) -> Result<(), String> {
        self.excess(i, x).map(|_| ())
    }

    /// The amount by which `x` misses row `i`, where that is allowed.
    fn excess(&mut self, i: usize, x: &[f64]) -> Result<Kept, String> {
        let (sense, rhs) = {
            let c = &self.model.constraints[i];
            (c.sense, c.rhs)
        };
        let Some(residual) = self.residual(i, x) else {
            return Err(format!("constraint {i} has no finite value"));
        };
        let violation = match sense {
            ConstraintSense::Le => residual,
            ConstraintSense::Ge => -residual,
            ConstraintSense::Eq => residual.abs(),
        };
        let mut by_rounding = false;
        if violation > 0.0 {
            let dir = residual.signum();
            let may = self.allowance(i + 1, x, rhs, dir);
            let (allowed, always) = (may.miss + may.rounding, may.always + may.rounding);
            by_rounding = violation > may.miss;
            if violation > allowed {
                return Err(format!(
                    "constraint {i} is violated by {violation:.3e} (allowed {allowed:.3e})"
                ));
            }
            if violation > always && !self.repaired(i, x, dir, violation, always) {
                return Err(format!(
                    "constraint {i} is violated by {violation:.3e}, and no small move repairs it"
                ));
            }
            if violation > ABS_TOL * rhs.abs().max(1.0) && self.out_of_reach(i, x) {
                return Err(format!(
                    "constraint {i} is violated by {violation:.3e}, and holds at no point near"
                ));
            }
        }
        Ok(Kept {
            excess: violation.max(0.0),
            by_rounding,
        })
    }

    /// [`Self::check`] of `x` as it is.
    fn judge(&mut self, x: &[f64]) -> Result<CheckedPoint, String> {
        let n = self.model.n_vars;
        if x.len() < n {
            return Err(format!("the point has {} of {n} values", x.len()));
        }
        let mut x = x[..n].to_vec();
        if let Some(completion) = &self.completion {
            for (v, _) in x.iter_mut().zip(&self.is_int).filter(|e| *e.1) {
                if (*v - v.round()).abs() <= INT_TOL {
                    *v = v.round();
                }
            }
            x = completion.of(&x);
        }
        let mut excess = 0.0f64;
        for (j, v) in x.iter_mut().enumerate() {
            let (l, u) = (self.lb[j], self.ub[j]);
            if !v.is_finite() {
                return Err(format!("variable {j} is not finite"));
            }
            if self.is_int[j] {
                if (*v - v.round()).abs() > INT_TOL {
                    return Err(format!("variable {j} is not integral"));
                }
                *v = v.round();
                if *v < (l - INT_TOL).ceil() || *v > (u + INT_TOL).floor() {
                    return Err(format!("variable {j} is out of bounds"));
                }
            } else if *v < l - (ABS_TOL + BOUND_REL_TOL * l.abs())
                || *v > u + (ABS_TOL + BOUND_REL_TOL * u.abs())
            {
                return Err(format!("variable {j} is out of bounds"));
            }
            excess = excess.max(l - *v).max(*v - u);
        }
        let mut by_rounding = false;
        for i in 0..self.model.constraints.len() {
            let kept = self.excess(i, &x)?;
            excess = excess.max(kept.excess);
            by_rounding |= kept.by_rounding;
        }
        let objective = self.value(0, &x) + self.correct(0);
        if !objective.is_finite() {
            return Err("the objective has no finite value".into());
        }
        if excess > ABS_TOL && self.worth_nothing(&x, objective) {
            return Err("the objective is lost in the rounding of larger numbers".into());
        }
        if by_rounding && self.together && !self.holds_together(&x, objective) {
            return Err("no point near keeps all constraints at once".into());
        }
        Ok(CheckedPoint {
            x,
            objective,
            excess,
        })
    }
}

/// A row `low <= sum_j a_j d_j <= high` on the moves of [`PointCheck::best_move`].
struct Held {
    entries: Vec<(usize, f64)>,
    low: f64,
    high: f64,
}

impl Held {
    fn largest(&self) -> f64 {
        self.entries.iter().fold(0.0, |w, e| e.1.abs().max(w))
    }
}

/// The least `cost . d` over `from <= d <= to` and `rows`, by the simplex method, and `None`
/// without an optimum that keeps them.
fn least_cost(rows: &[Held], cost: &[f64], from: &[f64], to: &[f64]) -> Option<f64> {
    /// What a row may miss by, as a share of its largest entry and the longest move: the LP is
    /// good to `1e-9`.
    const NOISE: f64 = 1e-8;
    let moves = |j: usize| from[j].abs().max(to[j]);
    let rows: Vec<&Held> = (rows.iter())
        .filter(|row| {
            let most: f64 = row.entries.iter().map(|&(j, v)| v.abs() * moves(j)).sum();
            -most < row.low || most > row.high
        })
        .collect();
    // The columns in those rows, or with a cost, by their place in the LP.
    let mut place = vec![usize::MAX; cost.len()];
    let mut used: Vec<usize> = Vec::new();
    let priced = (0..cost.len()).filter(|&j| cost[j] != 0.0);
    for j in (rows.iter().flat_map(|r| &r.entries))
        .map(|e| e.0)
        .chain(priced)
    {
        if place[j] == usize::MAX {
            place[j] = used.len();
            used.push(j);
        }
    }
    let (m, k) = (rows.len(), used.len());
    let mut columns: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
    let (mut lower, mut upper): (Vec<f64>, Vec<f64>) =
        used.iter().map(|&j| (from[j], to[j])).unzip();
    for (i, row) in rows.iter().enumerate() {
        let largest = row.largest();
        if largest == 0.0 {
            return None; // it misses, and nothing moves it
        }
        for &(j, v) in &row.entries {
            columns[place[j]].push((i, v / largest));
        }
        lower.push((row.low / largest).max(-LP_INF));
        upper.push((row.high / largest).min(LP_INF));
    }
    // A column for the value of each row.
    columns.extend((0..m).map(|i| vec![(i, -1.0)]));
    let (mut starts, mut at, mut values) = (vec![0], Vec::new(), Vec::new());
    for (i, v) in columns.iter().flatten() {
        at.push(*i);
        values.push(*v);
    }
    for column in &columns {
        starts.push(starts[starts.len() - 1] + column.len());
    }
    let most = used.iter().fold(0.0f64, |w, &j| w.max(cost[j].abs()));
    let unit = if most > 0.0 { most } else { 1.0 };
    let mut price: Vec<f64> = used.iter().map(|&j| cost[j] / unit).collect();
    price.resize(k + m, 0.0);
    let best = solve_cold(
        SparseCols::from_csc(starts, at, values),
        m,
        k + m,
        &price,
        &lower,
        &upper,
        &vec![0.0; m],
        &lp_options(1e-9, MOVE_PIVOTS, None, false),
    );
    if best.status != LpStatus::Optimal {
        return None;
    }
    let d: Vec<f64> = (used.iter().zip(&best.x))
        .map(|(&j, v)| v.clamp(from[j], to[j]))
        .collect();
    let longest = used.iter().fold(1.0f64, |w, &j| w.max(moves(j)));
    let kept = rows.iter().all(|row| {
        let sum: f64 = row.entries.iter().map(|&(j, v)| v * d[place[j]]).sum();
        let noise = NOISE * longest * row.largest();
        sum >= row.low - noise && sum <= row.high + noise
    });
    kept.then(|| used.iter().zip(&d).map(|(&j, v)| cost[j] * v).sum())
}

/// The shortest `d` with `sum_j a_j d_j = r` for each row `(r, a)`, as column and value: `A' y`
/// with `A A' y = r` by a Cholesky factorisation that leaves out rows which depend on the
/// ones before.
fn shortest_step(rows: Vec<Miss>, n: usize) -> Vec<(usize, f64)> {
    const DEPENDENT: f64 = 1e-12; // the share of a row of length 1 that is new
    let unit = |(r, a): (f64, Vec<(usize, f64)>)| {
        let length = a.iter().map(|e| e.1 * e.1).sum::<f64>().sqrt();
        let scaled = a.into_iter().map(|(j, v)| (j, v / length)).collect();
        (length > 0.0 && length.is_finite()).then_some((r / length, scaled))
    };
    let rows: Vec<(f64, Vec<(usize, f64)>)> = rows.into_iter().filter_map(unit).collect();
    let k = rows.len();
    let mut dense = vec![0.0; n];
    // Row `i` of the factor, up to its diagonal; empty for a row that was left out.
    let mut factor: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut y = vec![0.0; k];
    for (i, (r, a)) in rows.iter().enumerate() {
        a.iter().for_each(|&(j, v)| dense[j] = v);
        let mut own = vec![0.0; i + 1];
        for (h, (_, other)) in rows.iter().enumerate().take(i + 1) {
            if h < i && factor[h].is_empty() {
                continue;
            }
            let mut v: f64 = other.iter().map(|&(j, w)| w * dense[j]).sum();
            let above: &[f64] = if h < i { &factor[h] } else { &own };
            v -= (0..h).map(|g| own[g] * above[g]).sum::<f64>();
            own[h] = if h < i { v / factor[h][h] } else { v };
        }
        a.iter().for_each(|&(j, _)| dense[j] = 0.0);
        if own[i] > DEPENDENT {
            own[i] = own[i].sqrt();
            y[i] = (r - (0..i).map(|g| own[g] * y[g]).sum::<f64>()) / own[i];
            factor.push(own);
        } else {
            factor.push(Vec::new());
        }
    }
    for i in (0..k).rev() {
        if factor[i].is_empty() {
            continue;
        }
        y[i] /= factor[i][i];
        for g in 0..i {
            y[g] -= factor[i][g] * y[i];
        }
    }
    let mut moved = vec![false; n];
    for ((_, a), &y) in rows.iter().zip(&y) {
        for &(j, v) in a {
            dense[j] += v * y;
            moved[j] = true;
        }
    }
    (0..n)
        .filter(|&j| moved[j])
        .map(|j| (j, dense[j]))
        .collect()
}

/// Bounds of element `k` of a variable; a binary is held to `[0, 1]`.
pub(crate) fn declared_bounds(v: &crate::expr::VarInfo, k: usize) -> (f64, f64) {
    let (l, u) = (v.lb[k], v.ub[k]);
    if v.var_type == VarType::Binary {
        (l.max(0.0), u.min(1.0))
    } else {
        (l, u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintRepr, ExprArena, ObjectiveSense, VarInfo};
    use crate::signed_power::SignedPower;

    /// `min x*y  s.t.  body(x, y) <sense> rhs` with `x` continuous, `y` as given.
    fn model(
        y_type: VarType,
        bounds: [(f64, f64); 2],
        sense: ConstraintSense,
        rhs: f64,
        body: impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId,
    ) -> ModelRepr {
        let mut arena = ExprArena::new();
        let var = |arena: &mut ExprArena, i: usize| {
            arena.add(ExprNode::Variable {
                name: format!("v{i}"),
                index: i,
                size: 1,
                shape: vec![],
            })
        };
        let (x, y) = (var(&mut arena, 0), var(&mut arena, 1));
        let objective = bin(&mut arena, BinOp::Mul, x, y);
        let body = body(&mut arena, x, y);
        let info = |i: usize, t: VarType| VarInfo {
            name: format!("v{i}"),
            var_type: t,
            offset: i,
            size: 1,
            shape: vec![],
            lb: vec![bounds[i].0],
            ub: vec![bounds[i].1],
        };
        ModelRepr {
            arena,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            }],
            variables: vec![info(0, VarType::Continuous), info(1, y_type)],
            n_vars: 2,
        }
    }

    fn bin(a: &mut ExprArena, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
        a.add(ExprNode::BinaryOp { op, left, right })
    }

    /// Onto its bound where the row allows it, and as given where only that keeps the row.
    #[test]
    fn a_value_just_outside_its_bound_is_moved_onto_it() {
        let sum = |a: &mut ExprArena, x, y| bin(a, BinOp::Add, x, y);
        let outside = 1.0 - 9e-7;
        for (rhs, want) in [(9.0, 1.0), (2.0 * outside, outside)] {
            let bounds = [(1.0, 5.0), (1.0, 5.0)];
            let m = model(VarType::Continuous, bounds, ConstraintSense::Le, rhs, sum);
            let p = PointCheck::new(&m).unwrap().check(&[outside; 2]).unwrap();
            assert_eq!(p.x, [want; 2]);
        }
    }

    /// The largest miss of the one row `x*y >= 2` at `p`, and the objective there.
    fn miss(p: &CheckedPoint) -> f64 {
        2.0 - p.x[0] * p.x[1]
    }

    #[test]
    fn a_point_that_uses_the_tolerance_is_moved_onto_its_row() {
        // min x*y s.t. x*y >= 2: the row's tolerance is worth as much of the objective.
        let m = model(
            VarType::Continuous,
            [(0.0, 4.0), (0.0, 4.0)],
            ConstraintSense::Ge,
            2.0,
            |a, x, y| bin(a, BinOp::Mul, x, y),
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0, 2.0 - 5e-7]).unwrap();
        assert!(miss(&p) > 4e-7);
        let clean = c.cleaned(&p).unwrap();
        assert!(miss(&clean) <= 1e-14, "{}", miss(&clean));
        assert!(clean.objective >= 2.0 - 1e-14);
        // The shortest way there: along the row's gradient (2, 1).
        let (dx, dy) = (clean.x[0] - 1.0, clean.x[1] - (2.0 - 5e-7));
        assert!((dx - 2e-7).abs() < 1e-12 && (dy - 1e-7).abs() < 1e-12);
        // It has nothing left to do for the result, nor for a point inside the row.
        assert!(c.cleaned(&clean).is_none());
        let inside = c.check(&[2.0, 2.0]).unwrap();
        assert!(c.cleaned(&inside).is_none());
    }

    #[test]
    fn integers_and_bounds_hold_while_a_point_is_moved() {
        let product = |a: &mut ExprArena, x, y| bin(a, BinOp::Mul, x, y);
        let bounds = [(0.0, 1.0), (0.0, 4.0)];
        // y is an integer, so x moves alone.
        let m = model(
            VarType::Integer,
            [(0.0, 4.0), (0.0, 4.0)],
            ConstraintSense::Ge,
            2.0,
            product,
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0 - 2e-7, 2.0]).unwrap();
        let clean = c.cleaned(&p).unwrap();
        assert_eq!(clean.x[1], 2.0);
        assert!((clean.x[0] - 1.0).abs() < 1e-14);
        // x stands on its upper bound, so y moves alone after the first step.
        let m = model(
            VarType::Continuous,
            bounds,
            ConstraintSense::Ge,
            2.0,
            product,
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0, 2.0 - 5e-7]).unwrap();
        let clean = c.cleaned(&p).unwrap();
        assert_eq!(clean.x[0], 1.0);
        assert!((clean.x[1] - 2.0).abs() < 1e-14);
        // Where no point keeps the row, there is none to give: x*y < 2 on this box.
        let tight = [(0.0, 1.0), (0.0, 2.0 - 5e-7)];
        let m = model(
            VarType::Continuous,
            tight,
            ConstraintSense::Ge,
            2.0,
            product,
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = CheckedPoint {
            x: vec![1.0, 2.0 - 5e-7],
            objective: 2.0 - 5e-7,
            excess: 5e-7,
        };
        assert!(c.cleaned(&p).is_none());
    }

    /// `min x0  s.t.  a x = b` for each row `(a, b)`, over continuous variables.
    fn equalities(bounds: &[(f64, f64)], rows: &[(Vec<f64>, f64)]) -> ModelRepr {
        let mut arena = ExprArena::new();
        let x: Vec<ExprId> = (0..bounds.len())
            .map(|index| {
                arena.add(ExprNode::Variable {
                    name: format!("v{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let mut constraints = Vec::new();
        for (a, rhs) in rows {
            let mut body = arena.add(ExprNode::Constant(0.0));
            for (&x, &a) in x.iter().zip(a).filter(|e| *e.1 != 0.0) {
                let a = arena.add(ExprNode::Constant(a));
                let term = bin(&mut arena, BinOp::Mul, a, x);
                body = bin(&mut arena, BinOp::Add, body, term);
            }
            constraints.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: *rhs,
                name: None,
            });
        }
        let info = |(i, &(lo, hi)): (usize, &(f64, f64))| VarInfo {
            name: format!("v{i}"),
            var_type: VarType::Continuous,
            offset: i,
            size: 1,
            shape: vec![],
            lb: vec![lo],
            ub: vec![hi],
        };
        ModelRepr {
            arena,
            objective: x[0],
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables: bounds.iter().enumerate().map(info).collect(),
            n_vars: bounds.len(),
        }
    }

    /// A row that holds a variable at zero, as those of a disjunct that is off do, is kept when
    /// nothing but the rounding of the last step is left in it. The rows it shares the variable
    /// with never come out exact, so every step leaves some 1e-17 there.
    #[test]
    fn rows_at_zero_are_kept_up_to_the_rounding_of_the_step() {
        let mut state = 7u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        for k in 0..200 {
            let a: Vec<f64> = (0..9).map(|_| 0.1 + 3.0 * draw()).collect();
            let at = [1.1, 0.7, 0.0, 0.0];
            let row = |c: [f64; 4]| (c.to_vec(), c.iter().zip(at).map(|(c, v)| c * v).sum());
            let rows = [
                row([a[0], a[1], 0.0, 0.0]),
                row([0.0, 0.0, a[2], 0.0]),
                row([a[3], 0.0, a[4], a[5]]),
                row([0.0, a[6], a[7], a[8]]),
            ];
            let m = equalities(&[(-9.0, 9.0); 4], &rows);
            let mut c = PointCheck::new(&m).unwrap();
            let p = c.check(&at.map(|v| v + 1e-7 * (draw() - 0.5))).unwrap();
            let clean = c.cleaned(&p);
            let clean = clean.unwrap_or_else(|| panic!("model {k}: {a:?}"));
            assert!(clean.excess <= 1e-14, "model {k}: {}", clean.excess);
        }
    }

    /// Where two rows cannot both be kept, a point is moved to where they are missed by the
    /// least, and not left where it was (#2580).
    #[test]
    fn rows_that_exclude_each_other_are_missed_by_less() {
        let rows = [(vec![1.0, 1.0], 2.0), (vec![1.0, 1.0], 2.0 + 8e-9)];
        let m = equalities(&[(0.0, 5.0); 2], &rows);
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0 - 5e-7, 1.0]).unwrap();
        assert!(p.excess > 5e-7);
        let clean = c.cleaned(&p).unwrap();
        assert!((clean.excess - 8e-9).abs() < 1e-14, "{}", clean.excess);
        assert!(c.cleaned(&clean).is_none(), "nothing more can be done");
    }

    /// `x^2 <= 0` holds at 0 alone, where its slope is 0: every step halves what is left of
    /// `x`, and a miss of 3e-8 is 1.7e-4 of `x`. Such a point stays as it is.
    #[test]
    fn a_point_that_is_still_on_its_way_is_not_moved() {
        let square = |a: &mut ExprArena, x, y| {
            let two = a.add(ExprNode::Constant(2.0));
            let (xx, yy) = (bin(a, BinOp::Pow, x, two), bin(a, BinOp::Pow, y, two));
            bin(a, BinOp::Add, xx, yy)
        };
        let ends = [(-3.0, 3.0), (-3.0, 3.0)];
        let m = model(VarType::Continuous, ends, ConstraintSense::Le, 0.0, square);
        let mut c = PointCheck::new(&m).unwrap();
        let p = CheckedPoint {
            x: vec![1.7e-4, 0.0],
            objective: 0.0,
            excess: 1.7e-4 * 1.7e-4,
        };
        assert!(c.cleaned(&p).is_none());
        let there = c.settled(&p).unwrap();
        assert!(there.point.x[0] < 1e-6 && there.point.x[0] > 0.0);
        assert!(there.off > there.point.x[0], "{there:?}");
        // Unless asked for (#2999). It is never further from the row than the point was.
        let near = c.on_the_way(true).cleaned(&p).unwrap();
        assert!(near.x[0] > 0.0 && near.x[0] < 1e-6, "{near:?}");
        assert!(near.excess < 1e-3 * p.excess, "{near:?}");
    }

    /// What is left of the way to the only point of `x^m + y^m <= 0` is never more than it says,
    /// from as far away as the tolerance allows and from much nearer.
    #[test]
    fn it_says_how_far_the_rows_are_from_a_point_on_its_way() {
        let mut told = 0;
        for m in [2.0, 4.0, 6.0, 8.0, 10.0] {
            let power = |a: &mut ExprArena, x, y| {
                let of = a.add(ExprNode::Constant(m));
                let (x, y) = (bin(a, BinOp::Pow, x, of), bin(a, BinOp::Pow, y, of));
                bin(a, BinOp::Add, x, y)
            };
            let ends = [(-3.0, 3.0), (-3.0, 3.0)];
            let row = model(VarType::Continuous, ends, ConstraintSense::Le, 0.0, power);
            let mut c = PointCheck::new(&row).unwrap();
            for far in [1e-4, 1e-5, 1e-6] {
                let p = c.check(&[far, -far]).unwrap();
                let there = c.settled(&p).unwrap();
                let (x, off) = (&there.point.x, there.off);
                assert!(x[0] < 0.5 * far, "{m} {far}: {there:?}");
                assert!(x[0] <= off * (1.0 + 1e-9), "{m} {far}: {there:?}");
                told += 1;
            }
        }
        assert_eq!(told, 15);
        // A row with a slope is reached.
        let sum = |a: &mut ExprArena, x, y| bin(a, BinOp::Add, x, y);
        let ends = [(-3.0, 3.0), (-3.0, 3.0)];
        let m = model(VarType::Continuous, ends, ConstraintSense::Le, 0.0, sum);
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[4e-7, 4e-7]).unwrap();
        let there = c.settled(&p).unwrap();
        assert!(there.off < 1e-15 && there.point.excess < 1e-15, "{there:?}");
    }

    #[test]
    fn the_shortest_step_solves_dependent_rows_together() {
        // x + y = 3 twice (once scaled) and x - z = 1.
        let rows = vec![
            (3.0, vec![(0, 1.0), (1, 1.0)]),
            (30.0, vec![(0, 10.0), (1, 10.0)]),
            (1.0, vec![(0, 1.0), (2, -1.0)]),
        ];
        let mut d = [0.0; 4];
        for (j, v) in shortest_step(rows, 4) {
            d[j] = v;
        }
        assert!((d[0] + d[1] - 3.0).abs() < 1e-12 && (d[0] - d[2] - 1.0).abs() < 1e-12);
        // The minimum-norm solution of the two rows, by hand.
        let want = [4.0 / 3.0, 5.0 / 3.0, 1.0 / 3.0, 0.0];
        assert!(
            d.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12),
            "{d:?}"
        );
        assert!(shortest_step(vec![(1.0, vec![])], 2).is_empty());
    }

    #[test]
    fn a_point_says_by_how_much_it_misses_a_row() {
        let sum = |a: &mut ExprArena, x, y| bin(a, BinOp::Add, x, y);
        let bounds = [(0.0, 5.0), (0.0, 5.0)];
        let m = model(VarType::Integer, bounds, ConstraintSense::Le, 3.0, sum);
        let mut check = PointCheck::new(&m).unwrap();
        assert_eq!(check.check(&[1.0, 2.0]).unwrap().excess, 0.0);
        let over = check.check(&[1.0 + 5e-7, 2.0]).unwrap().excess;
        assert!((over - 5e-7).abs() < 1e-12, "{over}");
    }

    #[test]
    fn integers_are_rounded_before_the_rows_are_judged() {
        // x - 1000 z <= 0 with z = 1e-6: the fraction would buy 1e-3 of slack.
        let m = model(
            VarType::Binary,
            [(0.0, 10.0), (0.0, 1.0)],
            ConstraintSense::Le,
            0.0,
            |a, x, y| {
                let k = a.add(ExprNode::Constant(1000.0));
                let ky = bin(a, BinOp::Mul, k, y);
                bin(a, BinOp::Sub, x, ky)
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        assert!(c.check(&[9e-4, 1e-6]).unwrap_err().contains("constraint 0"));
        assert!(c.check(&[0.5, 0.5]).unwrap_err().contains("integral"));
        assert!(c.check(&[0.5, 2.0]).unwrap_err().contains("bounds"));
        let ok = c.check(&[3.0, 1.0 - 1e-6]).unwrap();
        assert_eq!(ok.x, vec![3.0, 1.0]);
        assert_eq!(ok.objective, 3.0);
    }

    /// `x + 1e6 y <= 1e6 + 2` is `x <= 2` where `y = 1`: 1e-3 too much is nothing beside
    /// `1e6`, and is too much for the condition.
    #[test]
    fn a_switched_row_is_judged_without_its_switch() {
        for constant_in_body in [false, true] {
            let rhs = if constant_in_body { 2.0 } else { 1e6 + 2.0 };
            let body = |a: &mut ExprArena, x, y| {
                let m = a.add(ExprNode::Constant(1e6));
                let on = bin(a, BinOp::Mul, m, y);
                let sum = bin(a, BinOp::Add, x, on);
                if constant_in_body {
                    bin(a, BinOp::Sub, sum, m)
                } else {
                    sum
                }
            };
            let bounds = [(0.0, 10.0), (0.0, 1.0)];
            let m = model(VarType::Binary, bounds, ConstraintSense::Le, rhs, body);
            let ok = |on, x: f64, y| {
                let mut check = PointCheck::new(&m).unwrap().switched(on);
                check.check(&[x, y]).is_ok()
            };
            assert!(ok(false, 2.00005, 1.0) && !ok(true, 2.00005, 1.0));
            assert!(ok(true, 2.0 + 5e-7, 1.0) && ok(true, 10.0, 0.0));
        }
    }

    /// `2e-13 y == 0` at `y = 1`: the switch, with no other column, allows no more than without.
    #[test]
    fn a_switched_row_of_integers_is_judged_no_looser() {
        let body = |a: &mut ExprArena, _, y| {
            let k = a.add(ExprNode::Constant(2e-13));
            bin(a, BinOp::Mul, k, y)
        };
        let bounds = [(0.0, 1.0), (0.0, 1.0)];
        let m = model(VarType::Binary, bounds, ConstraintSense::Eq, 0.0, body);
        for on in [false, true] {
            let mut check = PointCheck::new(&m).unwrap().switched(on);
            assert!(check.check(&[0.0, 1.0]).is_err(), "switched: {on}");
        }
    }

    #[test]
    fn a_row_over_integers_may_miss_by_its_rounding() {
        // c x == c 33333 in decimal data, the right-hand side added up in another order.
        for (scale, off) in [(1.0, 0.0), (1e5, 0.0), (1e5, 1.5e-11), (1e9, 1e-7)] {
            let c = 0.37 * scale;
            let row = |rhs: f64| {
                model(
                    VarType::Integer,
                    [(0.0, 10.0), (0.0, 1e5)],
                    ConstraintSense::Eq,
                    rhs,
                    |a, _, y| {
                        let k = a.add(ExprNode::Constant(c));
                        bin(a, BinOp::Mul, k, y)
                    },
                )
            };
            let rhs = c * 7.0 + off;
            let m = row(rhs);
            let mut check = PointCheck::new(&m).unwrap();
            assert!(check.check(&[0.0, 7.0]).is_ok(), "{scale} {off}");
            assert!(check.check(&[0.0, 8.0]).is_err(), "{scale} {off}");
            // Far less than the tolerance, and far more than rounding.
            let m = row(rhs * (1.0 + 1e-12) + 2e-12);
            let mut check = PointCheck::new(&m).unwrap();
            let e = check.check(&[0.0, 7.0]).unwrap_err();
            assert!(e.contains("constraint 0"), "{e}");
        }
    }

    /// Every row here is missed by 1 or more, by less than floating point has at `2^53`.
    #[test]
    fn a_row_of_whole_numbers_is_judged_without_rounding() {
        const M: f64 = 9007199254740992.0;
        // M x + k - M x, in the order that loses k, or as given.
        let row = |sense, rhs: f64, k: f64, first: bool, power: f64| {
            model(
                VarType::Integer,
                [(1.0, 1.0), (0.0, 10.0)],
                sense,
                rhs,
                |a, _, y| {
                    let p = a.add(ExprNode::Constant(power));
                    let (big, k) = (a.add(ExprNode::Constant(M)), a.add(ExprNode::Constant(k)));
                    let t = bin(a, BinOp::Pow, y, p);
                    let t = bin(a, BinOp::Mul, big, t);
                    if first {
                        let s = bin(a, BinOp::Add, t, k);
                        bin(a, BinOp::Sub, s, t)
                    } else {
                        let s = bin(a, BinOp::Sub, t, t);
                        bin(a, BinOp::Add, s, k)
                    }
                },
            )
        };
        use ConstraintSense::*;
        let (mut kept, mut broken) = (0, 0);
        for (sense, rhs, k, holds) in [
            (Le, 0.0, 1.0, false),
            (Le, 1.0, 1.0, true),
            (Ge, 1.0, 0.0, false),
            (Ge, 1.0, 1.0, true),
            (Ge, 2.0, 1.0, false),
            (Eq, 1.0, 1.0, true),
            (Eq, 0.0, 1.0, false),
            (Eq, 0.375, 0.375, true),
        ] {
            for (first, power, y) in [(true, 1.0, 1.0), (false, 1.0, 1.0), (true, 2.0, 3.0)] {
                let m = row(sense, rhs, k, first, power);
                let found = PointCheck::new(&m).unwrap().check(&[1.0, y]);
                assert_eq!(
                    found.is_ok(),
                    holds,
                    "{sense:?} {rhs} {k} {first}: {found:?}"
                );
                *(if holds { &mut kept } else { &mut broken }) += 1;
            }
        }
        assert_eq!((kept, broken), (12, 12));
    }

    /// `s = (2^53 y + 3) - 2^53 y` is 4 in floating point at `y = 1`, and 3.
    #[test]
    fn a_value_far_from_the_computed_one_is_exact_in_a_function() {
        const M: f64 = 9007199254740992.0;
        type Of = fn(&mut ExprArena, ExprId) -> ExprId;
        let call = |func| {
            move |a: &mut ExprArena, s| {
                a.add(ExprNode::FunctionCall {
                    func,
                    args: vec![s],
                })
            }
        };
        let square: Of = |a, s| bin(a, BinOp::Mul, s, s);
        let quotient: Of = |a, s| {
            let one = a.add(ExprNode::Constant(1.0));
            bin(a, BinOp::Div, one, s)
        };
        let power: Of = |a, s| {
            let p = a.add(ExprNode::Constant(1.5));
            bin(a, BinOp::Pow, s, p)
        };
        let cases: [(&dyn Fn(&mut ExprArena, ExprId) -> ExprId, f64); 6] = [
            (&square, 9.0),
            (&quotient, 1.0 / 3.0),
            (&power, 3f64.powf(1.5)),
            (&call(MathFunc::Exp), 3f64.exp()),
            (&call(MathFunc::Log), 3f64.ln()),
            (&call(MathFunc::Sqrt), 3f64.sqrt()),
        ];
        for (k, (of, value)) in cases.into_iter().enumerate() {
            let at = |sense, rhs| {
                let m = model(
                    VarType::Integer,
                    [(0.0, 1.0), (1.0, 1.0)],
                    sense,
                    rhs,
                    |a, _, y| {
                        let (big, three) =
                            (a.add(ExprNode::Constant(M)), a.add(ExprNode::Constant(3.0)));
                        let t = bin(a, BinOp::Mul, big, y);
                        let s = bin(a, BinOp::Add, t, three);
                        let s = bin(a, BinOp::Sub, s, t);
                        of(a, s)
                    },
                );
                PointCheck::new(&m).unwrap().check(&[0.0, 1.0]).is_ok()
            };
            use ConstraintSense::{Ge, Le};
            assert!(at(Le, value + 1e-9) && at(Ge, value - 1e-9), "{k}");
            assert!(!at(Le, value - 1e-5) && !at(Ge, value + 1e-5), "{k}");
        }
    }

    /// `log(-y) <= 100` with `y >= 0`, and `y (y - 1) >= 0`, which has a value everywhere.
    #[test]
    fn a_value_outside_the_bounds_only_is_none() {
        let judge = |of: fn(&mut ExprArena, ExprId) -> ExprId, sense, rhs, y: f64| {
            let ends = [(0.0, 1.0), (0.0, 1.0)];
            let m = model(VarType::Continuous, ends, sense, rhs, |a, _, v| of(a, v));
            PointCheck::new(&m).unwrap().check(&[0.0, y]).is_ok()
        };
        let log: fn(&mut ExprArena, ExprId) -> ExprId = |a, y| {
            let t = a.add(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand: y,
            });
            a.add(ExprNode::FunctionCall {
                func: MathFunc::Log,
                args: vec![t],
            })
        };
        for y in [-1e-7, -2.4e-12, 0.0, 1e-9] {
            assert!(!judge(log, ConstraintSense::Le, 100.0, y), "{y}");
        }
        let product: fn(&mut ExprArena, ExprId) -> ExprId = |a, y| {
            let one = a.add(ExprNode::Constant(1.0));
            let t = bin(a, BinOp::Sub, y, one);
            bin(a, BinOp::Mul, y, t)
        };
        for y in [-1e-7, 0.0, 1.0, 1.0 + 1e-7] {
            assert!(judge(product, ConstraintSense::Ge, 0.0, y), "{y}");
        }
    }

    /// `6 sin(sqrt((2.95 y)^2 - 6)) + z <= -2.58` at an argument of 2e-15 has a slope of 1e9, and
    /// was off by 2.6. A row that a small move does repair keeps what its scale allows.
    #[test]
    fn a_slope_that_holds_nowhere_allows_nothing() {
        use ConstraintSense::{Ge, Le};
        let root = |a: &mut ExprArena, y| {
            let (c, six) = (
                a.add(ExprNode::Constant(2.95)),
                a.add(ExprNode::Constant(6.0)),
            );
            let t = bin(a, BinOp::Mul, c, y);
            let t = bin(a, BinOp::Mul, t, t);
            let t = bin(a, BinOp::Sub, t, six);
            a.add(ExprNode::FunctionCall {
                func: MathFunc::Sqrt,
                args: vec![t],
            })
        };
        let ends = [(0.0, 1.0), (0.0, 3.0)];
        let judge = |sense, rhs: f64, factor: f64, y: f64| {
            let m = model(VarType::Continuous, ends, sense, rhs, |a, _, v| {
                let (f, s) = (a.add(ExprNode::Constant(factor)), root(a, v));
                bin(a, BinOp::Mul, f, s)
            });
            PointCheck::new(&m).unwrap().check(&[0.0, y]).is_ok()
        };
        // The first number with a root, and one well inside.
        let mut y = (6f64.sqrt() / 2.95).next_down().next_down();
        while (2.95 * y) * (2.95 * y) - 6.0 <= 0.0 {
            y = y.next_up();
        }
        assert!(!judge(Le, -2.6, 6.0, y) && !judge(Ge, 2.6, 6.0, y));
        assert!(judge(Le, 0.0, 6.0, y) && judge(Ge, 0.0, 6.0, y));
        // The end itself is within the move of 8.3e-7, and the root is 0 there only.
        for beyond in [1e-10, 3e-10, 1e-9, 2e-8, 3e-7] {
            let near = 6f64.sqrt() / 2.95 + beyond;
            assert!(judge(Le, 0.0, 1.0, near), "{beyond}");
            assert!(!judge(Le, -1e-4, 1.0, near), "{beyond}");
        }
        assert!(!judge(Le, 0.0, 1.0, 6f64.sqrt() / 2.95 + 2e-6));
        // 1e8 sqrt(6.53): 1e-6 of its slope times y is 490.
        let v = 1e8 * ((2.95f64 * 1.2).powi(2) - 6.0).sqrt();
        for off in [1.0, 50.0] {
            assert!(judge(Le, v - off, 1e8, 1.2) && judge(Ge, v + off, 1e8, 1.2));
        }
        assert!(!judge(Le, v - 1e5, 1e8, 1.2) && !judge(Ge, v + 1e5, 1e8, 1.2));
    }

    /// `2^80 + 3 2^20 + 1` rounds off as much as many turns of the circle. The values are those
    /// of 50 digits, and within the rounding of the sum that is left at 106 bits.
    #[test]
    fn the_sine_of_a_large_number_is_that_of_its_exact_value() {
        let two = |e: i32| 2f64.powi(e);
        let sums = [
            (
                [two(53), 1.0, 0.0],
                [-0.9034039880133538, 0.4287904318447045, -2.106866014073142],
            ),
            (
                [two(80), 3.0 * two(20), 1.0],
                [0.8296829166928482, 0.5582349485190338, 1.4862611502449836],
            ),
        ];
        for (parts, want) in sums {
            let calls = [MathFunc::Sin, MathFunc::Cos, MathFunc::Tan];
            for (func, want) in calls.into_iter().zip(want) {
                for (rhs, ok) in [(want + 1e-9, true), (want - 1e-3, false)] {
                    let bounds = [(0.0, 1.0), (1.0, 1.0)];
                    let m = model(
                        VarType::Integer,
                        bounds,
                        ConstraintSense::Le,
                        rhs,
                        |a, _, y| {
                            let parts = parts.map(|v| a.add(ExprNode::Constant(v)));
                            let first = bin(a, BinOp::Mul, parts[0], y);
                            let sum = bin(a, BinOp::Add, first, parts[1]);
                            let sum = bin(a, BinOp::Add, sum, parts[2]);
                            a.add(ExprNode::FunctionCall {
                                func,
                                args: vec![sum],
                            })
                        },
                    );
                    let found = PointCheck::new(&m).unwrap().check(&[0.0, 1.0]);
                    assert_eq!(found.is_ok(), ok, "{func:?} {parts:?} {rhs}: {found:?}");
                }
            }
        }
    }

    /// `C x - C y` is 0 at `x = y` for every `C`, so `C = 100000000000000.1` being rounded
    /// explains no miss. With another number beside it, it does.
    #[test]
    fn a_number_that_cancels_leaves_nothing_open() {
        let c = 100000000000000.1;
        let row = |d: f64, rhs: f64| {
            let bounds = [(1.0, 1.0), (0.0, 2.0)];
            model(
                VarType::Integer,
                bounds,
                ConstraintSense::Ge,
                rhs,
                |a, x, y| {
                    let (c, d) = (a.add(ExprNode::Constant(c)), a.add(ExprNode::Constant(d)));
                    let (l, r) = (bin(a, BinOp::Mul, c, x), bin(a, BinOp::Mul, d, y));
                    bin(a, BinOp::Sub, l, r)
                },
            )
        };
        let ok = |m: &ModelRepr| PointCheck::new(m).unwrap().check(&[1.0, 1.0]).is_ok();
        assert!(ok(&row(c, 0.0)));
        assert!(!ok(&row(c, 0.01)) && !ok(&row(c, 0.4)));
        let next = f64::from_bits(c.to_bits() + 1);
        assert!(ok(&row(next, 0.01)) && !ok(&row(next, 0.4)));
    }

    /// Floating point has a positive argument for the logarithm, and it is -1.
    #[test]
    fn a_function_without_a_value_at_its_exact_argument_is_refused() {
        const M: f64 = 9007199254740992.0;
        for (add, holds) in [(3.0, true), (-1.0, false)] {
            let m = model(
                VarType::Integer,
                [(0.0, 1.0), (1.0, 1.0)],
                ConstraintSense::Le,
                9.0,
                |a, _, y| {
                    let (big, k) = (a.add(ExprNode::Constant(M)), a.add(ExprNode::Constant(add)));
                    let two = a.add(ExprNode::Constant(2.0));
                    let t = bin(a, BinOp::Mul, big, y);
                    // 2^53 + 3 is rounded up, and 2^54 - 1 to 2^54.
                    let t = if add < 0.0 {
                        bin(a, BinOp::Mul, two, t)
                    } else {
                        t
                    };
                    let s = bin(a, BinOp::Add, t, k);
                    let s = bin(a, BinOp::Sub, s, t);
                    let one = a.add(ExprNode::Constant(if add < 0.0 { 0.5 } else { 0.0 }));
                    let s = bin(a, BinOp::Add, s, one);
                    a.add(ExprNode::FunctionCall {
                        func: MathFunc::Log,
                        args: vec![s],
                    })
                },
            );
            let found = PointCheck::new(&m).unwrap().check(&[0.0, 1.0]);
            assert_eq!(found.is_ok(), holds, "{add}: {found:?}");
        }
    }

    /// `x - 0.2333333333333333 y` is 3.3 with `3 x - 0.7 y >= 9.9` and `y = -4`. At `y = 4e20` one
    /// step of `x` is 16384, which the row may miss by, and the objective is of that size.
    #[test]
    fn an_objective_that_is_only_rounding_has_no_value() {
        fn scaled(a: &mut ExprArena, c: f64, x: ExprId) -> ExprId {
            let c = a.add(ExprNode::Constant(c));
            bin(a, BinOp::Mul, c, x)
        }
        let row = |cost: f64| {
            let open = f64::INFINITY;
            let bounds = [(-open, open), (-4.0, open)];
            let columns = std::cell::Cell::new(None);
            let sense = ConstraintSense::Ge;
            let mut m = model(VarType::Continuous, bounds, sense, 9.9, |a, x, y| {
                columns.set(Some((x, y)));
                let (x, y) = (scaled(a, 3.0, x), scaled(a, 0.7, y));
                bin(a, BinOp::Sub, x, y)
            });
            let (x, y) = columns.get().unwrap();
            let y = scaled(&mut m.arena, cost, y);
            m.objective = bin(&mut m.arena, BinOp::Sub, x, y);
            m
        };
        let check = |m: &ModelRepr, x: [f64; 2]| PointCheck::new(m).unwrap().check(&x);
        let tie = row(0.2333333333333333);
        assert!(check(&tie, [0.5, -4.0]).is_err());
        assert!((check(&tie, [7.1 / 3.0, -4.0]).unwrap().objective - 3.3).abs() < 1e-9);
        let y = 4.28e20;
        // The step below the least `x`, and two above it: these keep the row.
        let least: f64 = 0.7 * y / 3.0;
        assert!(check(&tie, [least.next_down(), y]).is_err());
        assert!(check(&tie, [least.next_up().next_up(), y]).is_ok());
        // Rounding is no matter where the objective is as large as its terms.
        let p = check(&row(0.5), [least.next_down(), y]).unwrap();
        assert!(p.excess > 1e3 && p.objective < -1e19, "{p:?}");
    }

    /// `min cost . (x, y)` with `a x + b y <sense> rhs` for two rows `(a, b, sense, rhs)`.
    fn two_rows(
        bounds: [(f64, f64); 2],
        cost: [f64; 2],
        rows: [(f64, f64, ConstraintSense, f64); 2],
    ) -> ModelRepr {
        let ids = std::cell::Cell::new(None);
        let (_, _, sense, rhs) = rows[0];
        let mut m = model(VarType::Continuous, bounds, sense, rhs, |a, x, y| {
            ids.set(Some((x, y)));
            bin(a, BinOp::Add, x, y)
        });
        let (x, y) = ids.get().unwrap();
        let mut sum = |p: f64, q: f64| {
            let arena = &mut m.arena;
            let [p, q] = [p, q].map(|v| arena.add(ExprNode::Constant(v)));
            let (p, q) = (bin(arena, BinOp::Mul, p, x), bin(arena, BinOp::Mul, q, y));
            bin(arena, BinOp::Add, p, q)
        };
        let objective = sum(cost[0], cost[1]);
        let constraints = rows.map(|(p, q, sense, rhs)| ConstraintRepr {
            body: sum(p, q),
            sense,
            rhs,
            name: None,
        });
        m.objective = objective;
        m.constraints = constraints.to_vec();
        m
    }

    /// `y / 3 + z = 6` and `y + 3 z >= 10.5` with `1 / 3` as stored end at `y = -1.35e17`, and
    /// at -1.9e17 the first is missed by 1, far less than `1 / 3` is off by (#3054).
    #[test]
    fn a_value_that_hangs_on_rounding_is_no_proven_one() {
        use ConstraintSense::{Eq, Ge};
        let open = f64::INFINITY;
        let rows = [(1.0 / 3.0, 1.0, Eq, 6.0), (1.0, 3.0, Ge, 10.5)];
        // The cost falls along `(-3, 1)`.
        let m = two_rows([(-open, open), (0.0, open)], [0.7, 2.0], rows);
        let far = [-1.9e17, (10.5 + 1.9e17) / 3.0];
        let mut check = PointCheck::new(&m).unwrap();
        let p = check.check(&far).unwrap();
        assert!(p.excess > 0.5, "{p:?}");
        assert!(!check.stands(&p.x, 0.0));
        let strict = || PointCheck::new(&m).unwrap().together(true);
        assert!(strict().check(&far).is_err());
        // Before the rows meet, as near to them as the numbers are.
        let near = [-1.2e17, 6.0 + 1.2e17 * (1.0 / 3.0)];
        let p = strict().check(&near).unwrap();
        assert!(check.stands(&p.x, 0.0), "{p:?}");
    }

    /// `0.3 x + 0.6 y = 9e13` is three times `0.1 x + 0.2 y = 3e13` to its author and not as
    /// stored: nothing near keeps both, and the optimum, where `y = 0`, does not hang on it.
    #[test]
    fn a_row_that_says_the_same_in_decimals_costs_no_proof() {
        use ConstraintSense::Eq;
        let rows = [(0.1, 0.2, Eq, 3e13), (0.3, 0.6, Eq, 9e13 + 0.0625)];
        let m = two_rows([(0.0, 1e20), (0.0, 1e20)], [1.0, 3.0], rows);
        let mut check = PointCheck::new(&m).unwrap();
        let p = check.check(&[3e14, 0.0]).unwrap();
        assert!(check.stands(&p.x, 0.0), "{p:?}");
        // Where the cost falls along the rows it is no optimum.
        let other = check.check(&[1e14, 1e14]).unwrap();
        assert!(!check.stands(&other.x, 0.0), "{other:?}");
    }

    /// `0.4 x <= 2.4e14` with `x >= 6e14` is missed by the rounding of `0.4`, and no column can
    /// repair it: a search for points that keep all rows takes it as any other does.
    #[test]
    fn a_row_that_no_move_repairs_may_miss_by_its_rounding() {
        use ConstraintSense::{Ge, Le};
        let rows = [(0.4, 0.0, Le, 2.4e14), (0.0, 1.0, Ge, 0.5)];
        let m = two_rows([(6e14, 1e15), (0.0, 1.0)], [1.0, 1.0], rows);
        let mut check = PointCheck::new(&m).unwrap().together(true);
        let p = check.check(&[6e14, 0.5]).unwrap();
        assert!(p.excess > 1e-3 && check.stands(&p.x, 0.0), "{p:?}");
    }

    /// `0.4` is a little more than it says, so `0.4 * 600000` is over 240000 by 1.3e-11.
    #[test]
    fn a_column_at_its_bound_may_miss_by_the_rounding_of_its_row() {
        let row = |lb: f64, rhs: f64| {
            let bounds = [(lb, 600600.0), (0.0, 1.0)];
            model(
                VarType::Integer,
                bounds,
                ConstraintSense::Le,
                rhs,
                |a, x, _| {
                    let k = a.add(ExprNode::Constant(0.4));
                    bin(a, BinOp::Mul, k, x)
                },
            )
        };
        let ok = |m: &ModelRepr, x| PointCheck::new(m).unwrap().check(&[x, 0.0]).is_ok();
        assert!(ok(&row(600000.0, 240000.0), 600000.0));
        assert!(!ok(&row(600000.0, 239999.9999999), 600000.0));
        assert!(!ok(&row(600001.0, 240000.0), 600001.0));
    }

    /// `3 x >= 1e6` has only whole numbers in it, and `1e6 / 3` as rounded misses it by 5.8e-11:
    /// the value of a column that could have another is no data. That of a fixed one is, and so is
    /// a bound that someone wrote.
    #[test]
    fn a_column_at_a_bound_that_was_computed_may_not_miss_its_row() {
        assert!([0.1, -336933.306, 749522.461, 1.5e-7].map(is_written) == [true; 4]);
        assert!([0.1 + 0.2, 1e6 / 3.0, 2.0 / 7.0, 0.375, 3e8].map(is_written) == [false; 5]);
        const THIRD: f64 = 1e6 / 3.0;
        let row = |lb: f64, square: bool| {
            let bounds = [(lb, THIRD), (0.0, 1.0)];
            let sense = ConstraintSense::Ge;
            model(VarType::Integer, bounds, sense, 1e6, |a, x, y| {
                let three = a.add(ExprNode::Constant(3.0));
                let term = bin(a, BinOp::Mul, three, x);
                let y = if square { bin(a, BinOp::Mul, y, y) } else { y };
                bin(a, BinOp::Add, term, y)
            })
        };
        let ok = |m: &ModelRepr, x| PointCheck::new(m).unwrap().check(&[x, 0.0]).is_ok();
        for square in [false, true] {
            assert!(!ok(&row(0.0, square), THIRD));
            assert!(ok(&row(THIRD, square), THIRD));
        }
        // `x + y >= 1e6` at the end of both columns, short by 5.8e-11 each time.
        let sum = |x: f64, y: f64| {
            let bounds = [(0.0, x), (0.0, y)];
            let sense = ConstraintSense::Ge;
            let m = model(VarType::Continuous, bounds, sense, 1e6, |a, x, y| {
                bin(a, BinOp::Add, x, y)
            });
            let mut c = PointCheck::new(&m).unwrap();
            [c.check(&[x, y]).is_ok(), c.check(&[x, y - 1e-6]).is_ok()]
        };
        assert_eq!(sum(100004.886, 899995.114), [true, false]);
        assert_eq!(sum(THIRD, 2e6 / 3.0), [false, false]);
    }

    /// `y = 1.5e16 - 1` has no number of its own: the next ones are 2 apart.
    #[test]
    fn a_column_may_be_off_by_half_the_distance_of_the_numbers_round_it() {
        const TOP: f64 = 1.5e16;
        let ok = |lb: f64, rhs: f64| {
            let bounds = [(0.0, TOP), (lb, TOP)];
            let sense = ConstraintSense::Le;
            let m = model(VarType::Continuous, bounds, sense, rhs, |a, x, y| {
                bin(a, BinOp::Sub, y, x)
            });
            PointCheck::new(&m).unwrap().check(&[TOP, TOP]).is_ok()
        };
        assert!(ok(0.0, -1.0));
        assert!(!ok(0.0, -3.0));
        assert!(!ok(TOP, -1.0)); // `y` at its lower bound, `x` at its upper one

        // The numbers below `2^54` are 2 apart, and those above it 4.
        let miss = |sense, op, by: f64| {
            let power = 54f64.exp2();
            let bounds = [(0.0, 1e17), (0.0, 4.0)];
            let m = model(VarType::Integer, bounds, sense, power, |a, x, y| {
                bin(a, op, x, y)
            });
            PointCheck::new(&m).unwrap().check(&[power, by]).is_ok()
        };
        let above = [1.0, 2.0, 3.0].map(|by| miss(ConstraintSense::Le, BinOp::Add, by));
        let below = [1.0, 2.0, 3.0].map(|by| miss(ConstraintSense::Ge, BinOp::Sub, by));
        assert_eq!((above, below), ([true, false, false], [true, true, false]));
    }

    /// `1e-300 exp((2^61 y + 760) - 2^61 y)` at `y = 1`: the argument is 512 in floating point,
    /// and `exp(760)` is past the largest number.
    #[test]
    fn an_exact_value_past_the_largest_number_is_refused() {
        let row = |add: f64| {
            let bounds = [(0.0, 1.0), (0.0, 1.0)];
            let sense = ConstraintSense::Le;
            model(VarType::Integer, bounds, sense, 1.0, |a, _, y| {
                let [large, add, small] =
                    [61f64.exp2(), add, 1e-300].map(|v| a.add(ExprNode::Constant(v)));
                let term = bin(a, BinOp::Mul, large, y);
                let sum = bin(a, BinOp::Add, term, add);
                let arg = bin(a, BinOp::Sub, sum, term);
                let exp = call(a, MathFunc::Exp, arg);
                bin(a, BinOp::Mul, small, exp)
            })
        };
        let ok = |m: &ModelRepr| PointCheck::new(m).unwrap().check(&[0.0, 1.0]).is_ok();
        assert!(!ok(&row(760.0)));
        assert!(ok(&row(600.0)));
        // Infinite as computed too: 1 / exp(1000) is 0, and exp(1000) has no value to judge.
        let inverse = model(
            VarType::Integer,
            [(0.0, 1.0), (0.0, 1.0)],
            ConstraintSense::Le,
            1.0,
            |a, _, _| {
                let [one, large] = [1.0, 1000.0].map(|v| a.add(ExprNode::Constant(v)));
                let exp = call(a, MathFunc::Exp, large);
                bin(a, BinOp::Div, one, exp)
            },
        );
        assert!(ok(&inverse));
    }

    /// The value and its correction against the same tree in rational numbers.
    #[test]
    fn the_correction_gives_the_exact_value() {
        use num_rational::BigRational;
        use num_traits::{Signed, ToPrimitive, Zero};
        let q = |v: f64| BigRational::from_float(v).unwrap();
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let numbers = [
            9007199254740992.0,
            1.0,
            3.0,
            0.1,
            1e10,
            -7.0,
            0.375,
            -1e-3,
            2.0,
        ];
        let mut rounded = 0;
        for _ in 0..3000 {
            let mut arena = ExprArena::new();
            let mut exact: Vec<BigRational> = Vec::new();
            for _ in 0..4 {
                let v = numbers[next(9) as usize];
                arena.add(ExprNode::Constant(v));
                exact.push(q(v));
            }
            for _ in 0..8 {
                let n = exact.len() as u64;
                let (i, j) = (next(n) as usize, next(n) as usize);
                let (l, r) = (ExprId(i), ExprId(j));
                let (a, b) = (exact[i].clone(), exact[j].clone());
                let (node, value) = match next(9) {
                    0 | 1 => (BinOp::Add, a + b),
                    2 | 3 => (BinOp::Sub, a - b),
                    4 => (BinOp::Mul, a * b),
                    5 if !b.is_zero() => (BinOp::Div, a / b),
                    6 => {
                        let two = arena.add(ExprNode::Constant(2.0));
                        exact.push(q(2.0));
                        arena.add(ExprNode::BinaryOp {
                            op: BinOp::Pow,
                            left: l,
                            right: two,
                        });
                        exact.push(&a * &a);
                        continue;
                    }
                    7 => {
                        arena.add(ExprNode::SumOver {
                            terms: vec![l, r, l],
                        });
                        exact.push(&a + b + &a);
                        continue;
                    }
                    _ => {
                        arena.add(ExprNode::FunctionCall {
                            func: MathFunc::Max,
                            args: vec![l, r],
                        });
                        exact.push(if a > b { a } else { b });
                        continue;
                    }
                };
                arena.add(ExprNode::BinaryOp {
                    op: node,
                    left: l,
                    right: r,
                });
                exact.push(value);
            }
            let root = ExprId(arena.len() - 1);
            let m = ModelRepr {
                arena,
                objective: root,
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![],
                variables: vec![],
                n_vars: 0,
            };
            let mut c = PointCheck::new(&m).unwrap();
            let v = c.value(0, &[]);
            if !v.is_finite() {
                continue; // a quotient by what floating point has as 0
            }
            let off = c.correct(0);
            let size = c.order[0]
                .iter()
                .map(|&k| c.val[k].abs())
                .fold(1.0, f64::max);
            let steep = c.gradient(0).len(); // no column
            assert_eq!(steep, 0);
            let adjoint = c.order[0]
                .iter()
                .map(|&k| c.adj[k].abs())
                .fold(1.0, f64::max);
            let miss = (q(v) + q(off) - &exact[root.0]).abs().to_f64().unwrap();
            // Two roundings of 2^-53 on top of each other, some tens of times.
            let second = 1e3 * (f64::EPSILON / 2.0).powi(2) * size * adjoint.max(size);
            assert!(
                miss <= second.max(1e-290),
                "{miss:e} {second:e} {v:e} {off:e}"
            );
            rounded += usize::from((q(v) - &exact[root.0]).abs().to_f64().unwrap() > 1e-3);
        }
        assert!(rounded > 300, "{rounded}");
    }

    #[test]
    fn a_flat_row_does_not_vouch_for_a_distant_point() {
        // 1e-7 * x >= 1e-7 needs x = 1; at x = 0 the residual is only 1e-7.
        let m = model(
            VarType::Continuous,
            [(0.0, 10.0), (0.0, 1.0)],
            ConstraintSense::Ge,
            1e-7,
            |a, x, _| {
                let k = a.add(ExprNode::Constant(1e-7));
                bin(a, BinOp::Mul, k, x)
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        assert!(c.check(&[0.0, 0.0]).is_err());
        assert!(c.check(&[1.0, 0.0]).is_ok());
    }

    #[test]
    fn the_gradient_is_right_for_every_operator() {
        // (x*y - 3)^3 / 2 + x - (-y)
        let m = model(
            VarType::Continuous,
            [(-5.0, 5.0), (-5.0, 5.0)],
            ConstraintSense::Le,
            0.0,
            |a, x, y| {
                let three = a.add(ExprNode::Constant(3.0));
                let two = a.add(ExprNode::Constant(2.0));
                let xy = bin(a, BinOp::Mul, x, y);
                let d = bin(a, BinOp::Sub, xy, three);
                let p = bin(a, BinOp::Pow, d, three);
                let h = bin(a, BinOp::Div, p, two);
                let n = a.add(ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand: y,
                });
                let s = a.add(ExprNode::SumOver { terms: vec![h, x] });
                bin(a, BinOp::Sub, s, n)
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        let (x, y) = (1.25, -0.75);
        let v = c.value(1, &[x, y]);
        let d: f64 = x * y - 3.0;
        assert!((v - (d.powi(3) / 2.0 + x + y)).abs() < 1e-12);
        let mut cols = c.gradient(1);
        cols.sort_unstable();
        assert_eq!(cols, vec![0, 1]);
        assert!((c.grad[0] - (1.5 * d * d * y + 1.0)).abs() < 1e-12);
        assert!((c.grad[1] - (1.5 * d * d * x + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn an_unknown_function_is_refused_not_skipped() {
        let m = model(
            VarType::Continuous,
            [(0.0, 1.0), (0.0, 1.0)],
            ConstraintSense::Le,
            0.0,
            |a, x, _| call(a, MathFunc::Norm1, x),
        );
        assert!(PointCheck::new(&m).err().unwrap().contains("Norm1"));
    }

    fn call(a: &mut ExprArena, func: MathFunc, arg: ExprId) -> ExprId {
        let args = vec![arg];
        a.add(ExprNode::FunctionCall { func, args })
    }

    const FUNCTIONS: [MathFunc; 14] = [
        MathFunc::Exp,
        MathFunc::Expm1,
        MathFunc::Log,
        MathFunc::Log2,
        MathFunc::Log10,
        MathFunc::Sqrt,
        MathFunc::Sin,
        MathFunc::Cos,
        MathFunc::Tanh,
        MathFunc::Erf,
        MathFunc::Abs,
        MathFunc::Entropy,
        MathFunc::NormCdf,
        MathFunc::LogNormCdf,
    ];

    /// Values against the model's own evaluator, slopes against a difference quotient.
    #[test]
    fn every_function_has_its_value_and_slope() {
        let signed = SignedPower::new(1.852).unwrap();
        for func in FUNCTIONS.into_iter().chain([MathFunc::SignedPower(signed)]) {
            // f(x / y)
            let m = model(
                VarType::Continuous,
                [(0.0, 9.0), (0.0, 9.0)],
                ConstraintSense::Le,
                0.0,
                |a, x, y| {
                    let q = bin(a, BinOp::Div, x, y);
                    call(a, func, q)
                },
            );
            let mut c = PointCheck::new(&m).unwrap();
            let body = m.constraints[0].body;
            for p in [[1.3, 2.1], [4.0, 0.7]] {
                assert_eq!(c.value(1, &p), m.evaluate_expr(body, &p), "{func:?}");
                c.gradient(1);
                for j in 0..2 {
                    let (mut up, mut down) = (p, p);
                    up[j] += 1e-6;
                    down[j] -= 1e-6;
                    let d = (m.evaluate_expr(body, &up) - m.evaluate_expr(body, &down)) / 2e-6;
                    assert!((c.grad[j] - d).abs() <= 1e-6 * (1.0 + d.abs()), "{func:?}");
                }
            }
        }
    }

    /// An angle in each quarter of the plane: its value, its slope, and that a row of it is kept
    /// by its own value and by no other.
    #[test]
    fn an_angle_has_its_value_and_slope() {
        for (p, angle) in [
            ([2.0, 3.0], 0.5880026035475675),
            ([2.0, -3.0], 2.5535900500422257),
            ([-2.0, -3.0], -2.5535900500422257),
            ([-2.0, 3.0], -0.5880026035475675),
            ([2.0, 0.0], std::f64::consts::FRAC_PI_2),
            ([-1e-3, 5.0], -1.9999999733333336e-4),
        ] {
            let row = |rhs: f64| {
                model(
                    VarType::Continuous,
                    [(-9.0, 9.0), (-9.0, 9.0)],
                    ConstraintSense::Eq,
                    rhs,
                    |a, y, x| {
                        let (func, args) = (MathFunc::Atan2, vec![y, x]);
                        a.add(ExprNode::FunctionCall { func, args })
                    },
                )
            };
            let m = row(angle);
            let body = m.constraints[0].body;
            let mut c = PointCheck::new(&m).unwrap();
            let v = c.value(1, &p);
            assert!((v - angle).abs() <= 1e-15 * angle.abs(), "{v} at {p:?}");
            assert_eq!(v, m.evaluate_expr(body, &p));
            assert_eq!(v, m.arena.evaluate(body, &p));
            c.gradient(1);
            let r = p[0] * p[0] + p[1] * p[1];
            assert!((c.grad[0] - p[1] / r).abs() <= 1e-15);
            assert!((c.grad[1] + p[0] / r).abs() <= 1e-15);
            assert!(c.check(&p).is_ok(), "{p:?}");
            let other = row(angle + 1e-2);
            assert!(PointCheck::new(&other).unwrap().check(&p).is_err());
        }
    }

    /// `min`, `max` and `sign` of what has no value have none, here and in the model's own
    /// evaluator, whichever argument it is.
    #[test]
    fn a_missing_value_is_never_passed_over() {
        for func in [MathFunc::Min, MathFunc::Max, MathFunc::Sign] {
            for turned in [false, true] {
                let m = model(
                    VarType::Continuous,
                    [(-9.0, 9.0), (-9.0, 9.0)],
                    ConstraintSense::Le,
                    0.0,
                    |a, x, y| {
                        let log = call(a, MathFunc::Log, x);
                        let args = match (func, turned) {
                            (MathFunc::Sign, _) => return call(a, func, log),
                            (_, false) => vec![log, y],
                            (_, true) => vec![y, log],
                        };
                        a.add(ExprNode::FunctionCall { func, args })
                    },
                );
                let body = m.constraints[0].body;
                let mut c = PointCheck::new(&m).unwrap();
                for x in [[-1.0, 2.0], [-1.0, -2.0]] {
                    assert!(c.value(1, &x).is_nan(), "{func:?} {turned}");
                    assert!(m.evaluate_expr(body, &x).is_nan(), "{func:?} {turned}");
                    assert!(m.arena.evaluate(body, &x).is_nan(), "{func:?} {turned}");
                }
                let x = [0.5, 0.25];
                assert_eq!(c.value(1, &x), m.evaluate_expr(body, &x));
            }
        }
    }

    #[test]
    fn a_point_outside_a_functions_domain_is_rejected() {
        type Body = fn(&mut ExprArena, ExprId) -> ExprId;
        let bodies: [Body; 5] = [
            |a, x| call(a, MathFunc::Log, x),
            |a, x| call(a, MathFunc::Sqrt, x),
            |a, x| call(a, MathFunc::Entropy, x),
            |a, x| {
                let p = a.add(ExprNode::Constant(1.5));
                bin(a, BinOp::Pow, x, p)
            },
            |a, x| {
                let one = a.add(ExprNode::Constant(1.0));
                let x1 = bin(a, BinOp::Add, x, one);
                bin(a, BinOp::Div, one, x1)
            },
        ];
        for body in bodies {
            let m = model(
                VarType::Continuous,
                [(-2.0, 1.0), (0.0, 1.0)],
                ConstraintSense::Le,
                9.0,
                |a, x, _| body(a, x),
            );
            let mut c = PointCheck::new(&m).unwrap();
            assert!(c.check(&[-1.0, 0.0]).unwrap_err().contains("finite"));
            assert!(c.check(&[0.5, 0.0]).is_ok());
        }
    }

    /// Rows of `u = x + y - 2` that miss by a lot next to the edge of a domain or to a pole. The
    /// tangent is steep there, and by it a move of `1e-6` would do. No such move does: `1 / u`
    /// is negative as long as `u` is.
    #[test]
    fn a_row_out_of_reach_is_not_judged_by_its_tangent_2942() {
        type Body = fn(&mut ExprArena, ExprId, ExprId) -> ExprId;
        fn shift(a: &mut ExprArena, x: ExprId, y: ExprId, by: f64) -> ExprId {
            let sum = bin(a, BinOp::Add, x, y);
            let by = a.add(ExprNode::Constant(by));
            bin(a, BinOp::Sub, sum, by)
        }
        fn power(a: &mut ExprArena, x: ExprId, y: ExprId, p: f64) -> ExprId {
            let u = shift(a, x, y, 2.0);
            let p = a.add(ExprNode::Constant(p));
            bin(a, BinOp::Pow, u, p)
        }
        let quotient: Body = |a, x, y| {
            let u = shift(a, x, y, 2.0);
            bin(a, BinOp::Div, x, u)
        };
        let log: Body = |a, x, y| {
            let u = shift(a, x, y, 2.0);
            call(a, MathFunc::Log, u)
        };
        let tan: Body = |a, x, y| {
            let u = shift(a, x, y, 2.0);
            call(a, MathFunc::Tan, u)
        };
        let half = std::f64::consts::FRAC_PI_2;
        use ConstraintSense::{Eq, Ge, Le};
        // The body, sense and right-hand side, `u`, and whether the point is one.
        let rows: [(&str, Body, ConstraintSense, f64, f64, bool); 14] = [
            ("x/u >=", quotient, Ge, 0.1, -1e-7, false),
            ("x/u >=, right side", quotient, Ge, 0.1, 1e-7, true),
            ("x/u <=", quotient, Le, 0.7, 1e-7, false),
            ("x/u ==", quotient, Eq, 0.1, -1e-7, false),
            (
                "cube",
                |a, x, y| power(a, x, y, -3.0),
                Ge,
                0.1,
                -1e-7,
                false,
            ),
            (
                "square",
                |a, x, y| power(a, x, y, -2.0),
                Ge,
                0.1,
                -1e-7,
                true,
            ),
            ("root", |a, x, y| power(a, x, y, 0.3), Ge, 1.0, 1e-9, false),
            ("log", log, Ge, -1.01, 1e-9, false),
            ("log ==", log, Eq, -1.01, 1e-9, false),
            // The logarithm goes from -13 to -oo in the move.
            ("log <=", log, Le, -30.0, 1e-9, true),
            ("tan >=", tan, Ge, 0.1, half + 1e-7, false),
            ("tan <=", tan, Le, 0.1, half - 1e-7, false),
            ("tan <=, right side", tan, Le, 0.1, half + 1e-7, true),
            // A steep tangent that is right to the size of the move.
            (
                "smooth",
                |a, x, y| power(a, x, y, -1.0),
                Le,
                1e4,
                1e-4 * (1.0 - 1e-9),
                true,
            ),
        ];
        for (name, body, sense, rhs, u, holds) in rows {
            let ends = [(-3.0, 3.0), (-3.0, 3.0)];
            let m = model(VarType::Continuous, ends, sense, rhs, body);
            let mut c = PointCheck::new(&m).unwrap();
            let at = [1.9, 0.1 + u];
            let got = c.check(&at);
            assert_eq!(got.is_ok(), holds, "{name}: {got:?}");
            // A box of this point only is then empty, not one to look at again.
            let region = c.region(&at, &at);
            assert_eq!(region == Region::Empty, !holds, "{name}: {region:?}");
        }
    }

    /// The side of a pole is that of the point looked at, also where a row before it ends the
    /// check of the point: the last point with a value there may be on the other side.
    #[test]
    fn the_side_of_a_pole_is_not_that_of_the_point_before() {
        let quotient = |a: &mut ExprArena, x, y| {
            let sum = bin(a, BinOp::Add, x, y);
            let two = a.add(ExprNode::Constant(2.0));
            let u = bin(a, BinOp::Sub, sum, two);
            bin(a, BinOp::Div, x, u)
        };
        // `x / u >= 1.9e7 + 100` holds at `x = 1.9` for a `u` a little below 1e-7.
        let ends = [(-3.0, 3.0), (-3.0, 3.0)];
        let (at, rhs) = ([1.9, 0.1 + 1e-7], 1.9e7 + 100.0);
        let mut m = model(
            VarType::Continuous,
            ends,
            ConstraintSense::Ge,
            rhs,
            quotient,
        );
        let ExprNode::BinaryOp { left: x, .. } = *m.arena.get(m.constraints[0].body) else {
            unreachable!()
        };
        // `x / 1000 <= 0.0019 - 5e-7`: missed at 1.9, by less than what settles a box.
        let slope = m.arena.add(ExprNode::Constant(1e-3));
        let first = ConstraintRepr {
            body: bin(&mut m.arena, BinOp::Mul, slope, x),
            sense: ConstraintSense::Le,
            rhs: 1.9e-3 - 5e-7,
            name: None,
        };
        m.constraints.insert(0, first);
        let mut c = PointCheck::new(&m).unwrap();
        assert_eq!(c.region(&at, &at), Region::Open);
        assert!(c.check(&[1.8, 0.2 - 1e-7]).is_err()); // on the other side
        assert_eq!(c.region(&at, &at), Region::Open);
    }

    /// Feasible-point sampling of [`PointCheck::out_of_reach`]: no point is refused with one
    /// near, on its side, that keeps the row.
    #[test]
    fn a_row_with_a_point_near_is_never_out_of_reach_2942() {
        let mut state = 2942u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut refused, mut kept) = (0, 0);
        for k in 0..6000 {
            let ends = [(-3.0, 3.0), (-3.0, 3.0)];
            let wrap = k % 6;
            let body = |a: &mut ExprArena, x: ExprId, y: ExprId| {
                let u = bin(a, BinOp::Add, x, y);
                let n = a.add(ExprNode::Constant([-1.0, -3.0, -0.5, 0.3, 1.5, -2.0][wrap]));
                match wrap {
                    0 => bin(a, BinOp::Div, x, u),
                    1 | 5 => bin(a, BinOp::Pow, u, n),
                    2 => {
                        let f = call(a, MathFunc::Log, u);
                        bin(a, BinOp::Mul, f, x)
                    }
                    3 => call(a, MathFunc::Sqrt, u),
                    _ => bin(a, BinOp::Pow, u, n),
                }
            };
            let u = 10f64.powf(-9.0 + 5.0 * unit()) * if unit() < 0.5 { -1.0 } else { 1.0 };
            let x = -2.0 + 4.0 * unit();
            let at = [x, u - x];
            let near = |f: f64, g: f64| {
                let w = [1e-6 * at[0].abs().max(1.0), 1e-6 * at[1].abs().max(1.0)];
                [
                    at[0] + (2.0 * f - 1.0) * w[0],
                    at[1] + (2.0 * g - 1.0) * w[1],
                ]
            };
            // The row is one that a point near keeps, on the same side of `u = 0`.
            let q = near(unit(), unit());
            if (q[0] + q[1]) * (at[0] + at[1]) <= 0.0 {
                continue;
            }
            let m = model(VarType::Continuous, ends, ConstraintSense::Ge, 0.0, body);
            let mut c = PointCheck::new(&m).unwrap();
            let (value, here) = (c.value(1, &q), c.value(1, &at));
            if !value.is_finite() || !here.is_finite() {
                continue;
            }
            for sense in [
                ConstraintSense::Le,
                ConstraintSense::Ge,
                ConstraintSense::Eq,
            ] {
                let m = model(VarType::Continuous, ends, sense, value, body);
                let mut c = PointCheck::new(&m).unwrap();
                c.value(1, &at);
                c.correct(1);
                assert!(!c.out_of_reach(0, &at), "{wrap} at {at:?} near {q:?}");
                kept += 1;
            }
            let far = model(
                VarType::Continuous,
                ends,
                ConstraintSense::Eq,
                here + 1e30,
                body,
            );
            let mut c = PointCheck::new(&far).unwrap();
            c.value(1, &at);
            c.correct(1);
            refused += usize::from(c.out_of_reach(0, &at));
        }
        assert!(kept > 5000 && refused > 1000, "{kept} {refused}");
    }

    /// Floating point goes on from a pole to a finite value; the model has none there. A
    /// value that only overflows on the way is one.
    /// The distance to a pole reads what is below its divisor and nothing else: MINLPLib
    /// elec200, with 19,900 in one sum, took 35 s for each point.
    #[test]
    fn a_pole_is_looked_at_by_itself() {
        let divisors = std::cell::RefCell::new(Vec::new());
        let ends = [(0.0, 1e4), (0.0, 1.0)];
        let m = model(
            VarType::Continuous,
            ends,
            ConstraintSense::Le,
            1e9,
            |a, x, y| {
                let one = a.add(ExprNode::Constant(1.0));
                let mut sum = one;
                for k in 1..=50 {
                    let c = a.add(ExprNode::Constant(f64::from(k)));
                    let own = bin(a, BinOp::Mul, c, x);
                    let own = bin(a, BinOp::Mul, own, x);
                    let t = bin(a, BinOp::Add, own, y); // k x^2 + y
                    divisors.borrow_mut().push(t);
                    let term = bin(a, BinOp::Div, one, t);
                    sum = bin(a, BinOp::Add, sum, term);
                }
                sum
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        assert!(c.order[1].len() > 250);
        c.value(1, &[3.0, 0.5]);
        for (k, t) in (1..=50).zip(divisors.into_inner()) {
            let below = c.below(t);
            assert_eq!(below.len(), 6); // x, y, k, k x, k x^2 and the sum
            assert!(below.is_sorted());
            let k = f64::from(k);
            assert_eq!(c.gradient_over(&below), [0, 1]);
            assert_eq!(c.grad[..2], [6.0 * k, 1.0]);
            assert_eq!(c.distance_from_pole(t, 0.0), (9.0 * k + 0.5) / (6.0 * k));
        }
        assert!(c.seen.iter().all(|seen| !seen));
    }

    #[test]
    fn a_point_at_a_pole_is_rejected() {
        type Body = fn(&mut ExprArena, ExprId) -> ExprId;
        fn power(a: &mut ExprArena, x: ExprId, p: f64) -> ExprId {
            let p = a.add(ExprNode::Constant(p));
            bin(a, BinOp::Pow, x, p)
        }
        let poles: [(Body, &[f64]); 8] = [
            (|a, x| bin(a, BinOp::Div, x, x), &[0.0, -0.0]),
            (|a, x| power(a, x, -1.0), &[0.0, -0.0]),
            (|a, x| power(a, x, -0.5), &[0.0, -0.0]),
            (|a, x| call(a, MathFunc::Log, x), &[0.0, -0.0]),
            (|a, x| call(a, MathFunc::Log2, x), &[0.0]),
            (|a, x| call(a, MathFunc::Log10, x), &[0.0]),
            (|a, x| call(a, MathFunc::Log1p, x), &[-1.0]),
            (|a, x| call(a, MathFunc::Atanh, x), &[-1.0, 1.0]),
        ];
        let round: [Body; 4] = [
            |a, f| {
                let low = a.add(ExprNode::Constant(-5.0));
                let (func, args) = (MathFunc::Max, vec![f, low]);
                a.add(ExprNode::FunctionCall { func, args })
            },
            |a, f| call(a, MathFunc::Tanh, f),
            |a, f| {
                let one = a.add(ExprNode::Constant(1.0));
                bin(a, BinOp::Div, one, f)
            },
            |a, f| power(a, f, 0.0),
        ];
        let of = |body: &dyn Fn(&mut ExprArena, ExprId) -> ExprId| {
            let ends = [(-2.0, 2.0), (0.0, 1.0)];
            let build = |a: &mut ExprArena, x, _| body(a, x);
            model(VarType::Continuous, ends, ConstraintSense::Le, 9.0, build)
        };
        for (f, at) in poles {
            for g in round {
                let m = of(&|a, x| {
                    let inner = f(a, x);
                    g(a, inner)
                });
                let mut c = PointCheck::new(&m).unwrap();
                for &x in at {
                    let why = c.check(&[x, 0.0]).unwrap_err();
                    assert!(why.contains("no finite value"), "{x}: {why}");
                    assert_eq!(c.region(&[x, 0.0], &[x, 1.0]), Region::Empty);
                }
                assert!(c.check(&[0.5, 0.0]).is_ok());
                assert_eq!(c.region(&[-2.0, 0.0], &[2.0, 1.0]), Region::Open);
            }
        }
        let logistic = of(&|a, x| {
            let steep = a.add(ExprNode::Constant(800.0));
            let t = bin(a, BinOp::Mul, steep, x);
            let grown = call(a, MathFunc::Exp, t);
            let one = a.add(ExprNode::Constant(1.0));
            let below = bin(a, BinOp::Add, one, grown);
            bin(a, BinOp::Div, one, below)
        });
        let mut c = PointCheck::new(&logistic).unwrap();
        assert!(c.check(&[2.0, 0.0]).is_ok());
    }

    /// `body(x, y) <sense> rhs` and `x <= slope * y`, both variables in `[0, 1]`.
    fn beside(
        sense: ConstraintSense,
        rhs: f64,
        slope: f64,
        with: ConstraintSense,
        body: impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId,
    ) -> ModelRepr {
        let at = std::cell::Cell::new(None);
        let both = |a: &mut ExprArena, x, y| {
            at.set(Some((x, y)));
            body(a, x, y)
        };
        let mut m = model(VarType::Continuous, [(0.0, 1.0); 2], sense, rhs, both);
        let (x, y) = at.get().unwrap();
        let k = m.arena.add(ExprNode::Constant(slope));
        let ky = bin(&mut m.arena, BinOp::Mul, k, y);
        m.constraints.push(ConstraintRepr {
            body: bin(&mut m.arena, BinOp::Sub, x, ky),
            sense: with,
            rhs: 0.0,
            name: Some("beside".into()),
        });
        m
    }

    /// `x <= y` misses `(2e-15, 1e-15)` by `1e-15`, and that is what `x / y >= 2` holds by. No
    /// point of the model does. As a power, by logarithms and in the objective.
    #[test]
    fn the_rows_near_a_pole_are_judged_together() {
        use ConstraintSense::{Eq, Ge, Le};
        let power = |p: f64| {
            move |a: &mut ExprArena, x: ExprId, y: ExprId| {
                let k = a.add(ExprNode::Constant(p));
                let of_y = bin(a, BinOp::Pow, y, k);
                bin(a, BinOp::Mul, x, of_y)
            }
        };
        let logs = |a: &mut ExprArena, x: ExprId, y: ExprId| {
            let (u, v) = (call(a, MathFunc::Log, x), call(a, MathFunc::Log, y));
            bin(a, BinOp::Sub, u, v)
        };
        let share = |a: &mut ExprArena, x, y| bin(a, BinOp::Div, x, y);
        let whole = |a: &mut ExprArena, x, y| bin(a, BinOp::Add, x, y);
        let models = [
            beside(Ge, 2.0, 1.0, Le, share),
            beside(Eq, 2.0, 1.0, Le, share),
            beside(Ge, 2.0, 1.0, Eq, share),
            beside(Ge, 2.0, 1.0, Le, power(-1.0)),
            beside(Ge, 0.6, 1.0, Le, logs),
        ];
        for (k, m) in models.iter().enumerate() {
            let mut c = PointCheck::new(m).unwrap();
            for y in [1e-9, 1e-12, 1e-15, 1e-18] {
                assert!(c.judge(&[2.0 * y, y]).is_ok(), "{k} {y}: each row holds");
                let why = c.check(&[2.0 * y, y]).unwrap_err();
                assert!(
                    why.contains("constraint 0 is near a pole"),
                    "{k} {y}: {why}"
                );
                let mut lone = |on| c.undecided(&[2.0 * y, y], &[0.0; 2], &[1.0; 2], on);
                assert_eq!(lone(None), Some(why.clone()));
                assert_eq!(lone(Some(&[true, true])), Some(why));
                // Without the other row, or without its own, nothing is left open.
                assert_eq!(lone(Some(&[true, false])), None);
                assert_eq!(lone(Some(&[false, true])), None);
                // The steps from there lead nearer to the pole, and to no point of the model.
                let p = c.judge(&[2.0 * y, y]).unwrap();
                assert!(c.cleaned(&p).is_none() && c.settled(&p).is_none());
            }
        }
        // `min -x / y` is -1 and not -2. The point moves onto the row.
        let mut m = beside(Le, 9.0, 1.0, Le, whole);
        let (x, y) = (ExprId(0), ExprId(1));
        let quotient = share(&mut m.arena, x, y);
        m.objective = m.arena.add(ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand: quotient,
        });
        let p = PointCheck::new(&m).unwrap().check(&[2e-12, 1e-12]).unwrap();
        assert!((p.objective + 1.0).abs() < 1e-9, "{}", p.objective);
    }

    /// A small divisor is no fault: the points of the model next to its pole pass as they are,
    /// and one that has a point of the model beside it is moved there.
    #[test]
    fn a_point_near_a_pole_that_keeps_its_rows_passes() {
        use ConstraintSense::{Eq, Ge, Le};
        let share = |a: &mut ExprArena, x, y| bin(a, BinOp::Div, x, y);
        let mut at = 0;
        for k in 0..60 {
            let y = 0.3f64.powi(k) * 0.7;
            for (x, with) in [(0.75 * y, Le), (y, Le), (y, Eq)] {
                let m = beside(Ge, 0.5, 1.0, with, share);
                let p = PointCheck::new(&m).unwrap().check(&[x, y]).unwrap();
                assert_eq!(p.x, [x, y]);
                at += 1;
            }
        }
        assert_eq!(at, 180);
        // `x / y >= 0.5` holds for sure, but by how much is open: 1e-9 of 1e-7.
        let m = beside(Ge, 0.5, 0.75, Eq, share);
        let p = PointCheck::new(&m)
            .unwrap()
            .check(&[0.76e-7, 1e-7])
            .unwrap();
        assert!((p.x[0] / p.x[1] - 0.75).abs() < 1e-9, "{:?}", p.x);
        // `y^0.8` has an infinite slope at 0, and `1e-13` more of `y` is nothing to it.
        let root = |a: &mut ExprArena, x: ExprId, y: ExprId| {
            let k = a.add(ExprNode::Constant(0.8));
            let small = a.add(ExprNode::Constant(0.01));
            let (up, down) = (bin(a, BinOp::Pow, y, k), bin(a, BinOp::Add, x, small));
            bin(a, BinOp::Div, up, down)
        };
        let m = beside(Le, 3.0, 1.0, Eq, root);
        assert!(PointCheck::new(&m).unwrap().check(&[1e-13, 0.0]).is_ok());
    }

    /// A divisor of 0.006 that is a mesh width is far from its pole: no column is within 0.1 of
    /// it. As in `pack-comp1-8`, which was not proved while the size of the divisor counted.
    #[test]
    fn a_small_divisor_far_from_its_pole_is_like_any_other() {
        use ConstraintSense::{Eq, Le};
        for (width, y, far) in [
            (1.0 / 16.0, 0.7, true),
            (1.0 / 16.0, 0.6 + 1e-3, false),
            (1.0, 0.6 + 1e-3, false),
            (1e4, 0.6 + 1e-5, false),
        ] {
            // `x / (width * (y - 0.6))`, with `x == 0.02 * y` missed by 1e-4.
            let share = |a: &mut ExprArena, x: ExprId, y: ExprId| {
                let w = a.add(ExprNode::Constant(width));
                let c = a.add(ExprNode::Constant(0.6));
                let from = bin(a, BinOp::Sub, y, c);
                let by = bin(a, BinOp::Mul, w, from);
                bin(a, BinOp::Div, x, by)
            };
            let m = beside(Le, 1.0, 0.02, Eq, share);
            let mut c = PointCheck::new(&m).unwrap();
            let why = c.undecided(&[0.02 * y - 1e-4, y], &[0.0; 2], &[1.0; 2], None);
            assert_eq!(why.is_none(), far, "{width} {y}: {why:?}");
        }
    }

    /// `x / (y - 0.6) >= 2` with `x <= y - 0.6`: the pole is not at 0, and the slope times `y`
    /// is far larger than the quotient.
    #[test]
    fn a_pole_need_not_be_at_zero() {
        use ConstraintSense::{Ge, Le};
        let share = |a: &mut ExprArena, x: ExprId, y: ExprId| {
            let c = a.add(ExprNode::Constant(0.6));
            let by = bin(a, BinOp::Sub, y, c);
            bin(a, BinOp::Div, x, by)
        };
        let mut m = beside(Ge, 2.0, 1.0, Le, share);
        m.constraints[1].rhs = -0.6;
        for k in 9..16 {
            let y = 0.6 + 10f64.powi(-k);
            let mut c = PointCheck::new(&m).unwrap();
            assert!(
                c.judge(&[2.0 * (y - 0.6), y]).is_ok(),
                "{k}: each row holds"
            );
            let why = c.check(&[2.0 * (y - 0.6), y]).unwrap_err();
            assert!(why.contains("constraint 0 is near a pole"), "{k}: {why}");
        }
        m.constraints[0].rhs = 0.5;
        for k in 1..9 {
            let y = 0.6 + 10f64.powi(-k);
            let x = [0.75 * (y - 0.6), y];
            assert_eq!(PointCheck::new(&m).unwrap().check(&x).unwrap().x, x);
        }
        // By logarithms, and the other way round: `x == y - 0.6`, and that row is missed by 1.
        let logs = |a: &mut ExprArena, x: ExprId, y: ExprId| {
            let c = a.add(ExprNode::Constant(0.6));
            let by = bin(a, BinOp::Sub, y, c);
            let (top, bottom) = (call(a, MathFunc::Log, x), call(a, MathFunc::Log, by));
            bin(a, BinOp::Sub, top, bottom)
        };
        let mut m = beside(Ge, 1.0, 1.0, Le, logs);
        m.constraints[1].rhs = -0.6;
        let mut c = PointCheck::new(&m).unwrap();
        for k in 7..10 {
            let y = 0.6 + 10f64.powi(-k);
            c.judge(&[y - 0.6, y]).expect("within a small move");
            let why = c.check(&[y - 0.6, y]).unwrap_err();
            assert!(why.contains("constraint 0 is near a pole"), "{k}: {why}");
        }
    }

    /// `ln y <= -30` at `y = 1e-9` is missed by 9, and a move of `9e-9` repairs it where no
    /// other row holds `y` back. A row without `y` does not, whatever it is.
    #[test]
    fn a_row_near_a_pole_with_room_to_repair_it_passes() {
        use ConstraintSense::{Eq, Ge, Le};
        let log = |a: &mut ExprArena, _: ExprId, y: ExprId| call(a, MathFunc::Log, y);
        for (with, rhs, x, alone, holds) in [
            (Eq, 0.5, 0.5, true, true),
            (Eq, 0.0, 1e-9, false, false),
            (Le, 0.0, 1e-9, false, false),
            (Le, 0.5, 1e-9, false, true),
            (Ge, 0.0, 1e-9, false, true),
        ] {
            let mut m = beside(Le, -30.0, 1.0, with, log);
            m.constraints[1].rhs = rhs;
            if alone {
                let ExprNode::BinaryOp { left: x, .. } = *m.arena.get(m.constraints[1].body) else {
                    unreachable!()
                };
                m.constraints[1].body = x;
            }
            // `y = 0` is the bound: 1e-9 leaves no room for 9e-9, and with one of -1 it does.
            for low in [0.0, -1.0] {
                m.variables[1].lb = vec![low];
                let mut c = PointCheck::new(&m).unwrap();
                let why = c.undecided(&[x, 1e-9], &[0.0, low], &[1.0; 2], None);
                let holds = holds && low < 0.0;
                assert_eq!(why.is_none(), holds, "{with:?} {rhs} {low}: {why:?}");
            }
        }
    }

    /// One point left: it is judged, and refused for good only where it misses a row by more
    /// than any point may.
    #[test]
    fn a_box_of_one_point_is_judged() {
        let ends = [(0.0, 4.0), (0.0, 4.0)];
        let of = |rhs| {
            let m = model(
                VarType::Integer,
                ends,
                ConstraintSense::Le,
                rhs,
                |a, x, y| bin(a, BinOp::Add, x, y),
            );
            PointCheck::new(&m)
                .unwrap()
                .region(&[2.0, 3.0], &[2.0, 3.0])
        };
        let Region::Point(p) = of(5.0) else {
            panic!("2 + 3 <= 5")
        };
        assert_eq!((p.objective, p.x), (6.0, vec![2.0, 3.0]));
        assert!(matches!(of(5.0 - 1e-9), Region::Point(_)));
        assert_eq!(of(4.9), Region::Empty);
        // An integer's box is the integers in it.
        let m = model(
            VarType::Integer,
            ends,
            ConstraintSense::Le,
            9.0,
            |a, x, y| bin(a, BinOp::Mul, x, y),
        );
        let mut c = PointCheck::new(&m).unwrap();
        let of = |r| match r {
            Region::Point(p) => p.x[1],
            r => panic!("{r:?}"),
        };
        assert_eq!(of(c.region(&[2.0, 2.4], &[2.0, 3.6])), 3.0);
        assert_eq!(c.region(&[2.0, 2.4], &[2.0, 4.0]), Region::Open);
        assert_eq!(c.region(&[2.0, 3.0], &[2.5, 3.0]), Region::Open);
    }

    /// Where a box is said to hold no value, no point tried has one, over random models.
    #[test]
    fn a_box_without_a_value_is_a_proof() {
        use MathFunc::*;
        let funcs = [
            Log, Log2, Log10, Sqrt, Entropy, Log1p, Atanh, Asin, Acos, Acosh, Abs, Exp, Atan, Sign,
            Min,
        ];
        let state = std::cell::Cell::new(7u64);
        let draw = |n: usize| {
            let mut s = state.get();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            state.set(s);
            (s >> 20) as usize % n
        };
        let (mut said, mut held) = (0, 0);
        for _ in 0..6000 {
            let build = |a: &mut ExprArena, x: ExprId, y: ExprId| {
                let mut ids = vec![x, y];
                for _ in 0..1 + draw(5) {
                    let constant = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0][draw(8)];
                    let c = a.add(ExprNode::Constant(constant));
                    let (left, other) = (ids[draw(ids.len())], ids[draw(ids.len())]);
                    let id = match draw(10) {
                        0 => a.add(ExprNode::SumOver {
                            terms: vec![left, other, c],
                        }),
                        k @ 1..=5 => {
                            let ops = [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Pow];
                            let right = if k == 5 || draw(3) == 0 { c } else { other };
                            bin(a, ops[k - 1], left, right)
                        }
                        _ => {
                            let func = funcs[draw(funcs.len())];
                            let args = match func {
                                Min => vec![left, other],
                                _ => vec![left],
                            };
                            a.add(ExprNode::FunctionCall { func, args })
                        }
                    };
                    ids.push(id);
                }
                ids[ids.len() - 1]
            };
            let end = || draw(9) as f64 * 0.5 - 2.0;
            let sides = || {
                let (u, v) = (end(), end());
                (u.min(v), u.max(v))
            };
            let boxed = [sides(), sides()];
            let m = model(VarType::Continuous, boxed, ConstraintSense::Le, 0.0, build);
            let mut c = PointCheck::new(&m).unwrap();
            c.set_box(&boxed);
            let said_none = c.defined_nowhere();
            said += usize::from(said_none);
            for k in 0..81 {
                let at = |b: (f64, f64), k: usize| b.0 + (b.1 - b.0) * k as f64 / 8.0;
                let x = [at(boxed[0], k / 9), at(boxed[1], k % 9)];
                let v = c.value(1, &x);
                if said_none {
                    assert!(v.is_nan(), "{v} at {x:?}: {:?}", m.arena);
                } else {
                    held += usize::from(v.is_finite());
                }
            }
        }
        assert!(said > 500 && held > 100_000, "{said} {held}");
    }

    /// `ln(u^p)` and `ln(1 / u)` of a tiny `u`: the slope of the inner function is no number, and
    /// that of the whole is small.
    #[test]
    fn a_slope_past_all_numbers_inside_of_a_small_one() {
        let call = |a: &mut ExprArena, func, t| {
            let args = vec![t];
            a.add(ExprNode::FunctionCall { func, args })
        };
        let mut compared = 0;
        for p in [-0.5, -1.0, -1.5, 0.0] {
            for x in [1.0, 20.0, 300.0, 450.0] {
                let sides = [(0.0, 700.0), (0.0, 1.0)];
                let at = |rhs| {
                    model(
                        VarType::Continuous,
                        sides,
                        ConstraintSense::Le,
                        rhs,
                        |a, x, _| {
                            let minus = a.add(ExprNode::UnaryOp {
                                op: UnOp::Neg,
                                operand: x,
                            });
                            let tiny = call(a, MathFunc::Exp, minus);
                            let inner = if p == 0.0 {
                                let one = a.add(ExprNode::Constant(1.0));
                                bin(a, BinOp::Div, one, tiny)
                            } else {
                                let p = a.add(ExprNode::Constant(p));
                                bin(a, BinOp::Pow, tiny, p)
                            };
                            call(a, MathFunc::Log, inner)
                        },
                    )
                };
                let rate = if p == 0.0 { 1.0 } else { -p };
                let m = at(rate * x);
                let (value, slopes) = PointCheck::new(&m).unwrap().linearize(Some(0), &[x, 0.5]);
                assert!(
                    (value - rate * x).abs() <= 1e-12 * value,
                    "{p} {x}: {value}"
                );
                let slope = slopes.iter().find(|s| s.0 == 0).expect("it reads `x`").1;
                assert!((slope - rate).abs() <= 1e-12, "{p} {x}: {slope}");
                PointCheck::new(&m).unwrap().check(&[x, 0.5]).unwrap();
                let m = at(0.99 * rate * x);
                PointCheck::new(&m).unwrap().check(&[x, 0.5]).unwrap_err();
                compared += 1;
            }
        }
        assert_eq!(compared, 16);
    }

    /// A root of `e^t` where that is too small for a number: the infinite slope of the root is
    /// that of nothing, and the other terms decide.
    #[test]
    fn the_root_of_what_has_no_digit_left_does_not_move() {
        let mut compared = 0;
        for func in [MathFunc::Exp, MathFunc::NormCdf, MathFunc::Sigmoid] {
            for root in [0.5, 0.25] {
                let m = model(
                    VarType::Continuous,
                    [(0.0, 5000.0), (0.0, 9.0)],
                    ConstraintSense::Eq,
                    3.0,
                    |a, x, y| {
                        let minus = a.add(ExprNode::UnaryOp {
                            op: UnOp::Neg,
                            operand: x,
                        });
                        let args = vec![minus];
                        let tiny = a.add(ExprNode::FunctionCall { func, args });
                        let p = a.add(ExprNode::Constant(root));
                        let root = bin(a, BinOp::Pow, tiny, p);
                        bin(a, BinOp::Add, root, y)
                    },
                );
                let mut c = PointCheck::new(&m).unwrap();
                let (value, slopes) = c.linearize(Some(0), &[4000.0, 3.0]);
                assert_eq!((value, slopes), (3.0, vec![(0, 0.0), (1, 1.0)]));
                c.check(&[4000.0, 3.0 + 1e-9]).unwrap();
                c.check(&[4000.0, 3.01]).unwrap_err();
                compared += 1;
            }
        }
        assert_eq!(compared, 6);
    }
}
