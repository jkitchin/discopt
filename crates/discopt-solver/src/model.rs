//! A model built in memory, edited and solved again.

use crate::again::{answer_again, solve_again};
use crate::cases::{by_cases, By, Refusal, Way};
use crate::conditions::{as_cases, solve_with, Conditions};
use crate::disjunct::{Parts, Writing};
use crate::formula::{Formula, Node};
use crate::kept::{Kept, Part, Places};
use crate::logic::{name_rows, Group, Logic, LogicRow, Lowered};
use crate::poly::exact;
use crate::pounce_local::{check_options, OptionFault};
use crate::relaxation::{solve_after, First};
use discopt_core::bnb::elementary::Elementary;
use discopt_core::bnb::point_check::{is_decimal, pole};
use discopt_core::bnb::search_memory::SearchMemory;
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{Log, Solution, SolveOptions, SolveStatus};
use discopt_core::clock::Instant;
use discopt_core::expr::{
    atan2, centropy, xlogx, BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode,
    MathFunc, ModelRepr, ObjectiveSense, UnOp, VarInfo, VarType,
};
use discopt_core::operator::{Operator, OperatorId, Registration};
use discopt_core::signed_power::SignedPower;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::f64::consts::{LN_10, LN_2};
use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// The solver reads a number of this size as infinite, so a finite one is refused.
const INF: f64 = 1e20;

// ---------------------------------------------------------------------------
// Handles and errors
// ---------------------------------------------------------------------------

/// A variable of one [`Model`]. It stays valid until that variable is deleted, whatever
/// else is added or deleted, and is never given to another variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Var {
    pub(crate) model: u64,
    pub(crate) slot: usize,
}

/// A constraint of one [`Model`], stable in the same way as [`Var`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Constr {
    pub(crate) model: u64,
    pub(crate) slot: usize,
}

/// Why a call on a [`Model`] or an [`Outcome`] failed. A failed call changes nothing.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ModelError {
    /// The handle belongs to another model, or is newer than the outcome asked.
    ForeignHandle,
    /// What the handle stood for was deleted.
    DeletedHandle,
    /// NaN, an infinite coefficient, a finite number of 1e20 or more, or a side that
    /// no value can meet.
    BadNumber(String),
    /// A lower end above its upper end.
    Crossed {
        /// The lower end.
        lower: f64,
        /// The upper end.
        upper: f64,
    },
    /// The variable is read by the named part of the model, so it cannot be deleted.
    InUse(String),
    /// An indicator's switch, the name of a case and the variables of a formula must be
    /// variables that only take 0 and 1.
    NotBinary,
    /// The outcome is of another model, or of this one before an edit.
    Outdated,
    /// A file that cannot be read as a model.
    BadFile(String),
    /// An SOS constraint or the parts for `split` name a variable twice, or a disjunction two
    /// of its cases by one.
    Repeated,
    /// An SOS or either-or constraint has no sides and no coefficients to change.
    NoSides,
    /// There is no option of this name.
    UnknownOption(String),
    /// The option does not take this value.
    BadOption {
        /// The option.
        name: String,
        /// The value it was given.
        value: String,
        /// What is wrong with it, where there is more to say.
        why: String,
    },
    /// An indicator, either-or or SOS constraint needs a finite bound that neither the
    /// declared bounds nor the other constraints imply, or a value where a function has
    /// none. Nothing is guessed in its place. The ways to solve branch on such a condition
    /// instead; this is for one that cannot be branched on.
    NoFiniteBound(String),
    /// The solver does not cover this model.
    Refused(BuildRefusal),
    /// A row of a disjunction that [`Model::set_split_parts`] has no part for.
    NoPart(String),
    /// Why [`Model::combine_disjunctions`] does not take these.
    NotCombined(String),
    /// The model of a file has strict inequalities, which only [`Model::solve`] takes.
    Strict,
    /// The solve found no point.
    NoPoint,
    /// The call is for a linear model, or for one with integers beside; this is the part of
    /// the model that it does not take.
    NotLinear(String),
    /// There is no optimal basis, or it has no such part.
    NoBasis(String),
    /// Arrays whose lengths or indices do not fit together, or with an entry given twice.
    BadArrays(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::ForeignHandle => f.write_str("the handle belongs to another model"),
            ModelError::DeletedHandle => f.write_str("the handle's object was deleted"),
            ModelError::BadNumber(what) => write!(f, "not a usable number: {what}"),
            ModelError::Crossed { lower, upper } => {
                write!(f, "the lower end {lower} is above the upper end {upper}")
            }
            ModelError::InUse(by) => write!(f, "the variable is used by {by}"),
            ModelError::NotBinary => {
                f.write_str("a switch, a name or a variable of a formula is not binary")
            }
            ModelError::Outdated => f.write_str("the model was edited after that solve"),
            ModelError::BadFile(why) => f.write_str(why),
            ModelError::Repeated => f.write_str(
                "a variable appears twice in one SOS constraint, disjunction or choice of parts",
            ),
            ModelError::Strict => f.write_str(
                "the model has strict inequalities or a `not equal`, which only `solve` takes",
            ),
            ModelError::NoSides => f.write_str("the constraint has no sides or coefficients"),
            ModelError::UnknownOption(name) => write!(f, "there is no option {name:?}"),
            ModelError::BadOption { name, value, why } => {
                write!(f, "the option {name:?} does not take {value}")?;
                match why.is_empty() {
                    true => Ok(()),
                    false => write!(f, ": {why}"),
                }
            }
            ModelError::NoFiniteBound(what) => write!(f, "no finite bound for {what}"),
            ModelError::Refused(why) => write!(f, "refused: {why}"),
            ModelError::NoPart(why) => write!(f, "not split: {why}"),
            ModelError::NotCombined(why) => write!(f, "disjunctions not combined: {why}"),
            ModelError::NoPoint => f.write_str("the solve found no point"),
            ModelError::NotLinear(what) => write!(f, "not a linear program: {what}"),
            ModelError::NoBasis(why) => write!(f, "no basis: {why}"),
            ModelError::BadArrays(why) => write!(f, "not a model as arrays: {why}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl ModelError {
    /// A stable identifier of the kind of error, for a program to act on. A refusal has
    /// the name of its [`RefusalKind`](crate::RefusalKind).
    pub fn code(&self) -> &'static str {
        match self {
            ModelError::ForeignHandle => "foreign_handle",
            ModelError::DeletedHandle => "deleted_handle",
            ModelError::BadNumber(_) => "bad_number",
            ModelError::Crossed { .. } => "crossed",
            ModelError::InUse(_) => "in_use",
            ModelError::NotBinary => "not_binary",
            ModelError::Outdated => "outdated",
            ModelError::BadFile(_) => "bad_file",
            ModelError::Repeated => "repeated",
            ModelError::Strict => "strict",
            ModelError::NoSides => "no_sides",
            ModelError::UnknownOption(_) => "unknown_option",
            ModelError::BadOption { .. } => "bad_option",
            ModelError::NoPart(_) => "no_part",
            ModelError::NoFiniteBound(_) => "no_finite_bound",
            ModelError::Refused(why) => why.kind.name(),
            ModelError::NotCombined(_) => "not_combined",
            ModelError::NoPoint => "no_point",
            ModelError::NotLinear(_) => "not_linear",
            ModelError::NoBasis(_) => "no_basis",
            ModelError::BadArrays(_) => "bad_arrays",
        }
    }
}

/// The value of an option: a number or a word.
#[derive(Clone, Debug, PartialEq)]
pub enum OptionValue {
    /// A number.
    Number(f64),
    /// A word.
    Text(String),
}

impl From<f64> for OptionValue {
    fn from(v: f64) -> Self {
        OptionValue::Number(v)
    }
}

impl From<i32> for OptionValue {
    fn from(v: i32) -> Self {
        OptionValue::Number(v.into())
    }
}

impl From<&str> for OptionValue {
    fn from(v: &str) -> Self {
        OptionValue::Text(v.into())
    }
}

impl fmt::Display for OptionValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OptionValue::Number(v) => v.fmt(f),
            OptionValue::Text(v) => v.fmt(f),
        }
    }
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) enum Token {
    Const(f64),
    Var(Var),
    Neg,
    Bin(BinOp),
    Call(MathFunc),
    /// A function of two: `Min`, `Max`, `Centropy` or `Atan2`.
    Pick(MathFunc),
    /// A function of the caller's. The expression keeps it registered.
    Own(Function),
}

/// A function of the caller's own, for use in any [`Expr`].
///
/// Every expression and model that uses it holds on to it, so it may go out of scope.
///
/// ```
/// use discopt_solver::{Function, Model, ObjectiveSense, Operator, VarType};
///
/// /// `e^(-t^2)`
/// struct Bell;
/// impl Operator for Bell {
///     fn value(&self, t: f64) -> f64 {
///         (-t * t).exp()
///     }
///     fn derivative(&self, t: f64) -> f64 {
///         -2.0 * t * self.value(t)
///     }
///     fn second_derivative(&self, t: f64) -> f64 {
///         (4.0 * t * t - 2.0) * self.value(t)
///     }
///     fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
///         let (a, b) = (self.value(lower), self.value(upper));
///         let top = if lower <= 0.0 && 0.0 <= upper { 1.0 } else { a.max(b) };
///         (a.min(b), top)
///     }
/// }
///
/// discopt_solver::check_operator(&Bell, -3.0, 3.0, 200).unwrap();
/// let bell = Function::new(Bell);
/// let mut m = Model::new();
/// let x = m.add_var(VarType::Continuous, -2.0, 2.0)?;
/// m.set_objective(ObjectiveSense::Maximize, bell.of(x - 1.0) + 0.1 * x)?;
/// let s = m.solve()?;
/// assert!((s.value(x)? - 1.05).abs() < 1e-2);
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Function(Arc<Registration>);

impl Function {
    /// Register `operator`.
    pub fn new(operator: impl Operator + 'static) -> Self {
        Function(Arc::new(Registration::new(operator)))
    }

    /// This function of `argument`.
    pub fn of(&self, argument: impl Into<Expr>) -> Expr {
        argument.into().then(Token::Own(self.clone()))
    }

    pub(crate) fn id(&self) -> OperatorId {
        self.0.id()
    }

    fn func(&self) -> MathFunc {
        MathFunc::Custom(self.0.id())
    }
}

/// An expression over variables, built with `+ - * /` and the methods here from
/// [`Var`]s and numbers.
///
/// It is held in postfix order, so a sum of any length nests nothing. `sum = sum + t`
/// and `sum += t` append.
#[derive(Clone, Debug)]
pub struct Expr {
    pub(crate) tokens: Vec<Token>,
}

impl From<f64> for Expr {
    fn from(v: f64) -> Self {
        Expr {
            tokens: vec![Token::Const(v)],
        }
    }
}

impl From<Var> for Expr {
    fn from(v: Var) -> Self {
        Expr {
            tokens: vec![Token::Var(v)],
        }
    }
}

impl From<&Expr> for Expr {
    fn from(e: &Expr) -> Self {
        e.clone()
    }
}

impl Expr {
    /// Whether it is written as the number 0.
    pub(crate) fn is_zero(&self) -> bool {
        matches!(self.tokens[..], [Token::Const(0.0)])
    }

    fn then(mut self, t: Token) -> Expr {
        self.tokens.push(t);
        self
    }

    fn join(mut self, op: BinOp, right: Expr) -> Expr {
        self.tokens.extend(right.tokens);
        self.then(Token::Bin(op))
    }

    /// `func` of this. The logarithm of a [`Expr::norm_cdf`] is a function of its own.
    fn call(mut self, func: MathFunc) -> Expr {
        let of_base = match func {
            MathFunc::Log => 1.0,
            MathFunc::Log2 => LN_2,
            MathFunc::Log10 => LN_10,
            _ => return self.then(Token::Call(func)),
        };
        match self.tokens.last_mut() {
            Some(Token::Call(last @ MathFunc::NormCdf)) => *last = MathFunc::LogNormCdf,
            _ => return self.then(Token::Call(func)),
        }
        match func {
            MathFunc::Log => self,
            _ => self / of_base,
        }
    }
}

macro_rules! operators {
    ($($trait:ident $method:ident $op:expr;)*) => {$(
        impl<R: Into<Expr>> $trait<R> for Expr {
            type Output = Expr;
            fn $method(self, right: R) -> Expr {
                self.join($op, right.into())
            }
        }
        impl<R: Into<Expr>> $trait<R> for Var {
            type Output = Expr;
            fn $method(self, right: R) -> Expr {
                Expr::from(self).join($op, right.into())
            }
        }
        impl $trait<Expr> for f64 {
            type Output = Expr;
            fn $method(self, right: Expr) -> Expr {
                Expr::from(self).join($op, right)
            }
        }
        impl $trait<Var> for f64 {
            type Output = Expr;
            fn $method(self, right: Var) -> Expr {
                Expr::from(self).join($op, right.into())
            }
        }
    )*};
}

operators! {
    Add add BinOp::Add;
    Sub sub BinOp::Sub;
    Mul mul BinOp::Mul;
    Div div BinOp::Div;
}

impl<R: Into<Expr>> AddAssign<R> for Expr {
    fn add_assign(&mut self, right: R) {
        self.tokens.extend(right.into().tokens);
        self.tokens.push(Token::Bin(BinOp::Add));
    }
}

impl<R: Into<Expr>> SubAssign<R> for Expr {
    fn sub_assign(&mut self, right: R) {
        self.tokens.extend(right.into().tokens);
        self.tokens.push(Token::Bin(BinOp::Sub));
    }
}

impl<T: Into<Expr>> std::iter::Sum<T> for Expr {
    fn sum<I: Iterator<Item = T>>(terms: I) -> Expr {
        let mut total = Expr::from(0.0);
        for t in terms {
            total += t;
        }
        total
    }
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident $func:expr;)*) => {
        impl Expr {
            /// `self ^ p` for a constant `p`.
            pub fn pow(self, p: f64) -> Expr {
                self.join(BinOp::Pow, p.into())
            }
            /// `self ^ p` for any `p`, where `self` cannot be negative.
            pub fn powf(self, p: impl Into<Expr>) -> Expr {
                self.join(BinOp::Pow, p.into())
            }
            /// The larger of the two.
            pub fn max(mut self, other: impl Into<Expr>) -> Expr {
                self.tokens.extend(other.into().tokens);
                self.then(Token::Pick(MathFunc::Max))
            }
            /// The smaller of the two.
            pub fn min(mut self, other: impl Into<Expr>) -> Expr {
                self.tokens.extend(other.into().tokens);
                self.then(Token::Pick(MathFunc::Min))
            }
            /// `self * ln(self / other)`, the relative entropy, which is 0 where `self` is. It
            /// has no value where `self` is negative or `other` is not positive.
            pub fn centropy(mut self, other: impl Into<Expr>) -> Expr {
                self.tokens.extend(other.into().tokens);
                self.then(Token::Pick(MathFunc::Centropy))
            }
            /// The angle of the point `(x, self)`, `atan2(self, x)`, from `-pi` to `pi`. It jumps
            /// where `self` is 0 and `x` is negative, and a model in which the bounds and rows
            /// leave room for that is refused: they must give `x > 0` or a sign of `self`.
            pub fn atan2(mut self, x: impl Into<Expr>) -> Expr {
                self.tokens.extend(x.into().tokens);
                self.then(Token::Pick(MathFunc::Atan2))
            }
            /// `sign(self) |self|^p` for a constant `p > 0`: a power that keeps the sign, as
            /// in the loss of pressure along a pipe, `signed_pow(1.852)` of the flow. For an odd
            /// whole `p` it is [`Expr::pow`]. Any other `p` than a positive number is refused
            /// where the expression is used.
            pub fn signed_pow(self, p: f64) -> Expr {
                match SignedPower::new(p) {
                    Some(f) if p % 2.0 != 1.0 => self.then(Token::Call(MathFunc::SignedPower(f))),
                    Some(_) => self.pow(p),
                    None if p == 1.0 => self,
                    None => self.pow(f64::NAN),
                }
            }
            /// The cube root, which is negative where `self` is.
            pub fn cbrt(self) -> Expr {
                self.signed_pow(1.0 / 3.0)
            }
            /// `2 ^ self`
            pub fn exp2(self) -> Expr {
                (std::f64::consts::LN_2 * self).exp()
            }
            /// `-self * ln(self)`, which is 0 at 0: the other sign of [`Expr::xlogx`].
            pub fn entropy(self) -> Expr {
                -self.xlogx()
            }
            $($(#[$doc])* pub fn $name(self) -> Expr {
                self.call($func)
            })*
        }
        impl Var {
            /// `self ^ p` for a constant `p`.
            pub fn pow(self, p: f64) -> Expr {
                Expr::from(self).pow(p)
            }
            /// `self ^ p` for any `p`, where `self` cannot be negative.
            pub fn powf(self, p: impl Into<Expr>) -> Expr {
                Expr::from(self).powf(p)
            }
            /// `sign(self) |self|^p` for a constant `p > 0`, see [`Expr::signed_pow`].
            pub fn signed_pow(self, p: f64) -> Expr {
                Expr::from(self).signed_pow(p)
            }
            /// The cube root, which is negative where `self` is.
            pub fn cbrt(self) -> Expr {
                Expr::from(self).cbrt()
            }
            /// `2 ^ self`
            pub fn exp2(self) -> Expr {
                Expr::from(self).exp2()
            }
            /// `-self * ln(self)`, see [`Expr::entropy`].
            pub fn entropy(self) -> Expr {
                Expr::from(self).entropy()
            }
            /// The larger of the two.
            pub fn max(self, other: impl Into<Expr>) -> Expr {
                Expr::from(self).max(other)
            }
            /// The smaller of the two.
            pub fn min(self, other: impl Into<Expr>) -> Expr {
                Expr::from(self).min(other)
            }
            /// The angle of the point `(x, self)`, see [`Expr::atan2`].
            pub fn atan2(self, x: impl Into<Expr>) -> Expr {
                Expr::from(self).atan2(x)
            }
            /// `self * ln(self / other)`, see [`Expr::centropy`].
            pub fn centropy(self, other: impl Into<Expr>) -> Expr {
                Expr::from(self).centropy(other)
            }
            $($(#[$doc])* pub fn $name(self) -> Expr {
                Expr::from(self).$name()
            })*
        }
    };
}

functions! {
    /// `e ^ self`
    exp MathFunc::Exp;
    /// The natural logarithm.
    log MathFunc::Log;
    /// The logarithm to base 2.
    log2 MathFunc::Log2;
    /// The logarithm to base 10.
    log10 MathFunc::Log10;
    /// `self * ln(self)`, which is 0 at 0. Written as a product it has no value there.
    xlogx MathFunc::Entropy;
    /// The square root.
    sqrt MathFunc::Sqrt;
    /// The sine.
    sin MathFunc::Sin;
    /// The cosine.
    cos MathFunc::Cos;
    /// The hyperbolic tangent.
    tanh MathFunc::Tanh;
    /// The error function.
    erf MathFunc::Erf;
    /// The tangent.
    tan MathFunc::Tan;
    /// The inverse sine.
    asin MathFunc::Asin;
    /// The inverse cosine.
    acos MathFunc::Acos;
    /// The inverse tangent.
    atan MathFunc::Atan;
    /// The hyperbolic sine.
    sinh MathFunc::Sinh;
    /// The hyperbolic cosine.
    cosh MathFunc::Cosh;
    /// The inverse hyperbolic sine.
    asinh MathFunc::Asinh;
    /// The inverse hyperbolic cosine.
    acosh MathFunc::Acosh;
    /// The inverse hyperbolic tangent.
    atanh MathFunc::Atanh;
    /// `ln(1 + self)`
    log1p MathFunc::Log1p;
    /// `e ^ self - 1`
    expm1 MathFunc::Expm1;
    /// `1 / (1 + e ^ -self)`
    sigmoid MathFunc::Sigmoid;
    /// `ln(1 + e ^ self)`
    softplus MathFunc::Softplus;
    /// The distribution function of the standard normal distribution, `(1 + erf(self / sqrt(2)))
    /// / 2`, with all its digits also where it is small. The distribution function of a normal
    /// distribution with a mean and a deviation is that of `(self - mean) / deviation`.
    norm_cdf MathFunc::NormCdf;
    /// The natural logarithm of [`Expr::norm_cdf`]. It is concave, and it has a value also where
    /// `norm_cdf` is too small for a number. The logarithms of a `norm_cdf` are made from it.
    log_norm_cdf MathFunc::LogNormCdf;
    /// -1, 0 or 1 by the sign.
    sign MathFunc::Sign;
    /// The absolute value.
    abs MathFunc::Abs;
}

impl Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        self.then(Token::Neg)
    }
}

impl Neg for Var {
    type Output = Expr;
    fn neg(self) -> Expr {
        -Expr::from(self)
    }
}

/// The value of a function of a constant.
fn fold(func: MathFunc, v: f64) -> f64 {
    match func {
        MathFunc::Exp => v.exp(),
        MathFunc::Log => v.ln(),
        MathFunc::Log2 => v.log2(),
        MathFunc::Log10 => v.log10(),
        MathFunc::Entropy => xlogx(v),
        MathFunc::Sqrt => v.sqrt(),
        MathFunc::Sin => v.sin(),
        MathFunc::Cos => v.cos(),
        MathFunc::Tanh => v.tanh(),
        MathFunc::Erf => libm::erf(v),
        MathFunc::Custom(op) => op.get().value(v),
        MathFunc::Abs => v.abs(),
        MathFunc::Expm1 => v.exp_m1(),
        MathFunc::SignedPower(f) => f.value(v),
        _ => Elementary::of(func).map_or(f64::NAN, |e| e.f(v)),
    }
}

/// `sum terms + constant + nonlinear`: a constraint's body or the objective. The
/// linear part is held apart so its coefficients can be changed.
#[derive(Clone, Debug, Default)]
pub(crate) struct Body {
    /// Coefficients by variable slot, each slot once, none zero.
    pub(crate) terms: Vec<(usize, f64)>,
    pub(crate) constant: f64,
    pub(crate) nonlinear: Option<Expr>,
    /// What rounding took from coefficients and, last, from the constant, where that is more
    /// than [`LOST`]: `1e16 x + x` is `1e16 x` and 1 of this.
    pub(crate) lost: (Vec<(usize, f64)>, f64),
}

/// Most that is left out of a coefficient without a word.
const LOST: f64 = 1e-15;

impl Body {
    /// Read `expr`, whose variables have been checked. Its numbers are folded in floating
    /// point, and exactly where that loses one: `x + 2^53 + 1 - 2^53` is `x + 1`.
    fn of(expr: &Expr) -> Result<Body, ModelError> {
        let body = (Self::read::<Near>(expr, true))
            .or_else(|| Self::read::<Exact>(expr, true))
            .or_else(|| Self::read::<Exact>(expr, false))
            .expect("exact numbers are not rough");
        if body.terms.iter().any(|t| !usable(t.1)) || !usable(body.constant) {
            return Err(ModelError::BadNumber("a coefficient".into()));
        }
        Ok(body)
    }

    /// `None` if a number of the body is rough. A function of a number is one too with
    /// `functions`, and else a part of the nonlinear rest.
    fn read<N: Number>(expr: &Expr, functions: bool) -> Option<Body> {
        /// A subexpression: where its tokens start, and its split.
        struct Part<N> {
            start: usize,
            terms: Vec<(usize, N)>,
            constant: N,
            nonlinear: Option<Expr>,
        }
        impl<N: Number> Part<N> {
            /// `Some(None)` for what is no number, `None` for a rough one.
            fn number(&self) -> Option<Option<N>> {
                if !self.terms.is_empty() || self.nonlinear.is_some() {
                    return Some(None);
                }
                (!self.constant.rough()).then(|| Some(self.constant.clone()))
            }
            /// Apply `f` to every coefficient and `tail` to the nonlinear rest.
            fn map(mut self, f: impl Fn(&N) -> N, tail: &[Token]) -> Self {
                self.constant = f(&self.constant);
                self.terms.iter_mut().for_each(|t| t.1 = f(&t.1));
                if let Some(e) = &mut self.nonlinear {
                    e.tokens.extend_from_slice(tail);
                }
                self
            }
        }
        let value = |start: usize, constant: N| Part {
            start,
            terms: Vec::new(),
            constant,
            nonlinear: None,
        };
        let whole = |from: usize, to: usize| Part {
            nonlinear: Some(Expr {
                tokens: expr.tokens[from..=to].to_vec(),
            }),
            ..value(from, N::of(0.0))
        };
        let called = |start: usize, k: usize, v: f64| match functions && v.is_finite() {
            true => value(start, N::rounded(v)),
            false => whole(start, k),
        };
        let mut stack: Vec<Part<N>> = Vec::new();
        let pop = |stack: &mut Vec<Part<N>>| stack.pop().expect("a well-formed expression");
        for (k, token) in expr.tokens.iter().enumerate() {
            let part = match *token {
                Token::Const(v) => value(k, N::of(v)),
                Token::Var(v) => {
                    let mut p = value(k, N::of(0.0));
                    p.terms.push((v.slot, N::of(1.0)));
                    p
                }
                Token::Neg => pop(&mut stack).map(N::minus, &[Token::Neg]),
                Token::Call(_) | Token::Own(_) => {
                    let func = match token {
                        Token::Call(func) => *func,
                        Token::Own(own) => own.func(),
                        _ => unreachable!("the arm above"),
                    };
                    let arg = pop(&mut stack);
                    match arg.number()? {
                        Some(v) => called(arg.start, k, fold(func, v.value())),
                        None => whole(arg.start, k),
                    }
                }
                Token::Pick(func) => {
                    let (r, l) = (pop(&mut stack), pop(&mut stack));
                    match (l.number()?, r.number()?) {
                        (Some(a), Some(b)) if func == MathFunc::Centropy => {
                            called(l.start, k, centropy(a.value(), b.value()))
                        }
                        (Some(y), Some(x)) if func == MathFunc::Atan2 => {
                            called(l.start, k, atan2(y.value(), x.value()))
                        }
                        (Some(a), Some(b)) => {
                            let most = func == MathFunc::Max;
                            value(l.start, if a.below(&b) == most { b } else { a })
                        }
                        _ => whole(l.start, k),
                    }
                }
                Token::Bin(op @ (BinOp::Add | BinOp::Sub)) => {
                    let r = match op {
                        BinOp::Sub => pop(&mut stack).map(N::minus, &[Token::Neg]),
                        _ => pop(&mut stack),
                    };
                    let mut sum = pop(&mut stack);
                    sum.constant = sum.constant.plus(&r.constant);
                    sum.terms.extend(r.terms);
                    sum.nonlinear = match (sum.nonlinear, r.nonlinear) {
                        (Some(a), Some(b)) => Some(a.join(BinOp::Add, b)),
                        (a, b) => a.or(b),
                    };
                    sum
                }
                Token::Bin(op) => {
                    let (r, l) = (pop(&mut stack), pop(&mut stack));
                    let start = l.start;
                    let factor = |c: &N| [Token::Const(c.value()), Token::Bin(BinOp::Mul)];
                    let mut part = match (op, l.number()?, r.number()?) {
                        // A nonlinear part times zero keeps its domain.
                        (BinOp::Mul, Some(c), _) if !c.is(0.0) || r.nonlinear.is_none() => {
                            r.map(|v| v.times(&c), &factor(&c))
                        }
                        (BinOp::Mul, _, Some(c)) if !c.is(0.0) || l.nonlinear.is_none() => {
                            l.map(|v| v.times(&c), &factor(&c))
                        }
                        (BinOp::Div, _, Some(c)) if !c.is(0.0) => {
                            let tail = [Token::Const(c.value()), Token::Bin(BinOp::Div)];
                            l.map(|v| v.over(&c), &tail)
                        }
                        (BinOp::Pow, _, Some(p)) if p.is(1.0) => l,
                        (BinOp::Pow, Some(a), Some(p)) => {
                            called(start, k, a.value().powf(p.value()))
                        }
                        _ => whole(start, k),
                    };
                    part.start = start;
                    part
                }
            };
            stack.push(part);
        }
        let last = pop(&mut stack);
        let terms = merged(last.terms);
        if last.constant.rough() || terms.iter().any(|t| t.1.rough()) {
            return None;
        }
        let lost = (terms.iter())
            .map(|(slot, c)| (*slot, c.lost()))
            .filter(|t| t.1 != 0.0)
            .collect();
        let terms = terms.into_iter().map(|(slot, c)| (slot, c.value()));
        Some(Body {
            terms: terms.filter(|t| t.1 != 0.0).collect(),
            lost: (lost, last.constant.lost()),
            constant: last.constant.value(),
            nonlinear: last.nonlinear,
        })
    }

    /// Whether the linear part with rounded numbers is another one to more than `by` for
    /// variables of at most `size`.
    pub(crate) fn is_rounded(&self, size: impl Fn(usize) -> f64, by: f64) -> bool {
        let terms = self.lost.0.iter().map(|&(slot, v)| v.abs() * size(slot));
        terms.sum::<f64>() + self.lost.1.abs() > by
    }

    fn set(&mut self, slot: usize, value: f64) {
        self.lost.0.retain(|t| t.0 != slot);
        self.terms.retain(|t| t.0 != slot || value != 0.0);
        match self.terms.iter_mut().find(|t| t.0 == slot) {
            Some(t) => t.1 = value,
            None if value != 0.0 => self.terms.push((slot, value)),
            None => {}
        }
    }

    /// Whether this reads a function of the caller's.
    fn has_own(&self) -> bool {
        let own = |e: &Expr| e.tokens.iter().any(|t| matches!(t, Token::Own(_)));
        self.nonlinear.as_ref().is_some_and(own)
    }

    fn reads(&self, slot: usize) -> bool {
        self.terms.iter().any(|t| t.0 == slot)
            || self.nonlinear.as_ref().is_some_and(|e| {
                let is_it = |t: &Token| matches!(t, Token::Var(v) if v.slot == slot);
                e.tokens.iter().any(is_it)
            })
    }

    /// This body in `arena`; `node` holds each slot's variable.
    pub(crate) fn lower(&self, arena: &mut ExprArena, node: &[Option<ExprId>]) -> ExprId {
        let var = |slot: usize| node[slot].expect("a used variable is not deleted");
        let mut terms = Vec::with_capacity(self.terms.len() + self.lost.0.len() + 3);
        for &(slot, c) in self.terms.iter().chain(&self.lost.0) {
            terms.push(scaled(arena, c, var(slot)));
        }
        if let Some(e) = &self.nonlinear {
            // A chain of `+` becomes one sum, so its length is not depth.
            let mut stack: Vec<Vec<ExprId>> = Vec::new();
            for token in &e.tokens {
                let mut pop = |arena: &mut ExprArena| {
                    let parts = stack.pop().expect("a well-formed expression");
                    sum_of(arena, parts)
                };
                let entry = match *token {
                    Token::Const(v) => vec![arena.add(ExprNode::Constant(v))],
                    Token::Var(v) => vec![var(v.slot)],
                    Token::Neg => {
                        let (op, operand) = (UnOp::Neg, pop(arena));
                        vec![arena.add(ExprNode::UnaryOp { op, operand })]
                    }
                    Token::Own(ref own) => {
                        let (func, args) = (own.func(), vec![pop(arena)]);
                        vec![arena.add(ExprNode::FunctionCall { func, args })]
                    }
                    Token::Pick(func) => {
                        let (b, a) = (pop(arena), pop(arena));
                        let args = vec![a, b];
                        vec![arena.add(ExprNode::FunctionCall { func, args })]
                    }
                    Token::Call(func) => {
                        let args = vec![pop(arena)];
                        vec![arena.add(ExprNode::FunctionCall { func, args })]
                    }
                    Token::Bin(op @ (BinOp::Add | BinOp::Sub)) => {
                        let mut right = stack.pop().expect("a well-formed expression");
                        if op == BinOp::Sub {
                            let (op, operand) = (UnOp::Neg, sum_of(arena, right));
                            right = vec![arena.add(ExprNode::UnaryOp { op, operand })];
                        }
                        let mut left = stack.pop().expect("a well-formed expression");
                        left.extend(right);
                        left
                    }
                    Token::Bin(op) => {
                        let right = pop(arena);
                        let left = pop(arena);
                        vec![arena.add(ExprNode::BinaryOp { op, left, right })]
                    }
                };
                stack.push(entry);
            }
            terms.extend(stack.pop().expect("a well-formed expression"));
        }
        if self.constant != 0.0 || terms.is_empty() {
            terms.push(arena.add(ExprNode::Constant(self.constant)));
        }
        if self.lost.1 != 0.0 {
            terms.push(arena.add(ExprNode::Constant(self.lost.1)));
        }
        sum_of(arena, terms)
    }
}

/// `coefficient * x`
pub(crate) fn scaled(arena: &mut ExprArena, coefficient: f64, x: ExprId) -> ExprId {
    if coefficient == 1.0 {
        return x;
    }
    let left = arena.add(ExprNode::Constant(coefficient));
    arena.add(ExprNode::BinaryOp {
        op: BinOp::Mul,
        left,
        right: x,
    })
}

pub(crate) fn sum_of(arena: &mut ExprArena, terms: Vec<ExprId>) -> ExprId {
    match terms[..] {
        [one] => one,
        _ => arena.add(ExprNode::SumOver { terms }),
    }
}

/// `terms` with each slot once, in first-seen order.
fn merged<N: Number>(terms: Vec<(usize, N)>) -> Vec<(usize, N)> {
    let mut at: HashMap<usize, usize> = HashMap::with_capacity(terms.len());
    let mut out: Vec<(usize, N)> = Vec::with_capacity(terms.len());
    for (slot, v) in terms {
        match at.get(&slot) {
            Some(&k) => out[k].1 = out[k].1.plus(&v),
            None => {
                at.insert(slot, out.len());
                out.push((slot, v));
            }
        }
    }
    out
}

/// A coefficient while an expression is read.
trait Number: Clone {
    fn of(v: f64) -> Self;
    /// `v` as the value of a function, which is rounded.
    fn rounded(v: f64) -> Self;
    fn plus(&self, other: &Self) -> Self;
    fn minus(&self) -> Self;
    fn times(&self, other: &Self) -> Self;
    fn over(&self, other: &Self) -> Self;
    fn below(&self, other: &Self) -> bool;
    fn is(&self, v: f64) -> bool;
    /// Whether what it may be off by counts next to it.
    fn rough(&self) -> bool;
    fn value(&self) -> f64;
    /// What [`Self::value`] leaves out, or 0 if that is no more than [`LOST`] or than what the
    /// decimal numbers in it leave open.
    fn lost(&self) -> f64;
}

/// `lost` for a number with decimal parts of `decimal` in all.
fn worth_a_word(lost: f64, decimal: f64) -> f64 {
    let open = 4.0 * f64::EPSILON / 2.0 * decimal;
    if lost.abs() > LOST.max(open) {
        lost
    } else {
        0.0
    }
}

/// The part of a number that rounding may take.
const ROUGH: f64 = 1e-13;

/// A floating-point number, and what rounding may have cost.
#[derive(Clone, Copy)]
struct Near {
    v: f64,
    /// What `v` misses, to twice its digits.
    low: f64,
    /// Most that it may be off by.
    off: f64,
    /// The decimal numbers in it, by their share.
    decimal: f64,
}

impl Near {
    /// The rounded `v` of the exact `v + own`, and what the parts leave out.
    fn new(v: f64, own: f64, low: f64, off: f64, decimal: f64) -> Self {
        let rounding = if own == 0.0 {
            0.0
        } else {
            v.abs() * f64::EPSILON
        };
        Near {
            v,
            low: own + low,
            off: off + rounding,
            decimal,
        }
    }
}

fn decimal_part(v: f64) -> f64 {
    if is_decimal(v) {
        v.abs()
    } else {
        0.0
    }
}

impl Number for Near {
    fn of(v: f64) -> Self {
        Near::new(v, 0.0, 0.0, 0.0, decimal_part(v))
    }
    fn rounded(v: f64) -> Self {
        Near::new(v, 0.0, 0.0, 2.0 * v.abs() * f64::EPSILON, v.abs())
    }
    fn plus(&self, o: &Self) -> Self {
        let v = self.v + o.v;
        // The error of a sum, by Knuth.
        let from = v - self.v;
        let own = (self.v - (v - from)) + (o.v - from);
        let (low, off) = (self.low + o.low, self.off + o.off);
        Near::new(v, own, low, off, self.decimal + o.decimal)
    }
    fn minus(&self) -> Self {
        Near {
            v: -self.v,
            low: -self.low,
            ..*self
        }
    }
    fn times(&self, o: &Self) -> Self {
        let v = self.v * o.v;
        let own = self.v.mul_add(o.v, -v);
        let low = self.v * o.low + o.v * self.low;
        let off = self.v.abs() * o.off + o.v.abs() * self.off + self.off * o.off;
        let decimal = self.v.abs() * o.decimal + o.v.abs() * self.decimal;
        Near::new(v, own, low, off, decimal)
    }
    fn over(&self, o: &Self) -> Self {
        let v = self.v / o.v;
        let own = -v.mul_add(o.v, -self.v) / o.v;
        let low = (self.low - v * o.low) / o.v;
        // The divisor is not rough, so this is the first order and more.
        let off = 2.0 * (self.off + v.abs() * o.off) / o.v.abs();
        let decimal = (self.decimal + v.abs() * o.decimal) / o.v.abs();
        Near::new(v, own, low, off, decimal)
    }
    fn below(&self, o: &Self) -> bool {
        self.v < o.v
    }
    fn is(&self, v: f64) -> bool {
        self.v == v
    }
    fn rough(&self) -> bool {
        self.off > ROUGH * self.v.abs()
    }
    fn value(&self) -> f64 {
        self.v
    }
    fn lost(&self) -> f64 {
        worth_a_word(self.low, self.decimal)
    }
}

/// An exact number, but for the functions in it.
#[derive(Clone)]
struct Exact {
    v: BigRational,
    off: f64,
    /// As that of [`Near`].
    decimal: f64,
}

impl Number for Exact {
    fn of(v: f64) -> Self {
        Exact {
            v: exact(v).expect("a number of an expression is finite"),
            off: 0.0,
            decimal: decimal_part(v),
        }
    }
    fn rounded(v: f64) -> Self {
        Exact {
            off: 2.0 * v.abs() * f64::EPSILON,
            decimal: v.abs(),
            ..Exact::of(v)
        }
    }
    fn plus(&self, o: &Self) -> Self {
        Exact {
            v: &self.v + &o.v,
            off: self.off + o.off,
            decimal: self.decimal + o.decimal,
        }
    }
    fn minus(&self) -> Self {
        Exact {
            v: -&self.v,
            ..*self
        }
    }
    fn times(&self, o: &Self) -> Self {
        let (a, b) = (self.value().abs(), o.value().abs());
        Exact {
            v: &self.v * &o.v,
            off: match self.off + o.off {
                0.0 => 0.0,
                _ => a * o.off + b * self.off + self.off * o.off,
            },
            decimal: a * o.decimal + b * self.decimal,
        }
    }
    fn over(&self, o: &Self) -> Self {
        let v = &self.v / &o.v;
        let size = v.to_f64().unwrap_or(f64::INFINITY).abs();
        let by = o.value().abs();
        Exact {
            v,
            off: match self.off + o.off {
                0.0 => 0.0,
                _ => 2.0 * (self.off + size * o.off) / by,
            },
            decimal: (self.decimal + size * o.decimal) / by,
        }
    }
    fn below(&self, o: &Self) -> bool {
        self.v < o.v
    }
    fn is(&self, v: f64) -> bool {
        self.v == Exact::of(v).v
    }
    fn rough(&self) -> bool {
        self.off > 0.0 && self.off > ROUGH * self.value().abs()
    }
    fn value(&self) -> f64 {
        self.v.to_f64().unwrap_or(f64::INFINITY)
    }
    fn lost(&self) -> f64 {
        let near = exact(self.value()).map(|v| &self.v - v);
        let lost = near.and_then(|v| v.to_f64()).unwrap_or(0.0);
        worth_a_word(lost, self.decimal)
    }
}

pub(crate) fn usable(v: f64) -> bool {
    v.abs() < INF
}

/// One alternative of [`Model::add_disjunction`]: constraints that hold together, and further
/// disjunctions that hold with them.
#[derive(Clone, Debug, Default)]
pub struct Case {
    rows: Vec<(f64, Expr, f64)>,
    within: Vec<Vec<Case>>,
    name: Option<Var>,
}

impl Case {
    /// An alternative without conditions.
    pub fn new() -> Self {
        Case::default()
    }

    /// With `lower <= body <= upper`.
    pub fn row(mut self, lower: f64, body: impl Into<Expr>, upper: f64) -> Self {
        self.rows.push((lower, body.into(), upper));
        self
    }

    /// Give the case a name: a 0/1 variable that is 1 where the case is the chosen one, and 0
    /// where it is not. So [`Model::add_logic`], the rows and the objective can speak of it.
    ///
    /// With a name on any of its cases, one case of a disjunction is chosen and not more. The
    /// rows of the others may hold all the same. Of cases inside another one, one is chosen
    /// where that is, and none where it is not.
    ///
    /// ```
    /// use discopt_solver::{Case, Formula, Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 9.0)?;
    /// let y = m.add_var(VarType::Continuous, 0.0, 9.0)?;
    /// let [a, b, c, d] = [0; 4].map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
    /// for (v, low, high) in [(x, a, b), (y, c, d)] {
    ///     m.add_disjunction(vec![
    ///         Case::new().named(low).row(1.0, v, 2.0),
    ///         Case::new().named(high).row(6.0, v, 7.0),
    ///     ])?;
    /// }
    /// m.add_logic(Formula::from(a).implies(d))?;
    /// m.set_objective(ObjectiveSense::Minimize, 2.0 * x + y + 1.5 * d)?;
    /// let s = m.solve()?;
    /// assert_eq!((s.objective, s.value(d)), (Some(9.5), Ok(1.0)));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn named(mut self, name: Var) -> Self {
        self.name = Some(name);
        self
    }

    /// With at least one of `cases`.
    pub fn either(mut self, cases: Vec<Case>) -> Self {
        self.within.push(cases);
        self
    }
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) struct VarData {
    pub(crate) kind: VarType,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

/// Constraints whose limits are left out, which are strict inequalities of a file.
#[derive(Debug)]
struct Strict {
    /// Those with the limits in.
    slots: Vec<usize>,
    parts: Vec<ConstrData>,
    reads: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) enum ConstrData {
    /// `lower <= body <= upper`
    Row(Body, f64, f64),
    /// The row holds when the variable takes the value.
    Indicator(usize, bool, Body, f64, f64),
    /// All rows of at least one of these lists in each group hold.
    Either(Cases),
    /// The formula, over slots, is true.
    Formula(Node<usize>),
    /// At most this many neighbours in the list are not zero.
    Sos(usize, Vec<usize>),
}

/// The cases of a disjunction and of those in it.
#[derive(Clone, Debug)]
pub(crate) struct Cases {
    pub(crate) lists: Vec<Vec<(Body, f64, f64)>>,
    pub(crate) groups: Vec<Group>,
    /// The variable that names each case, by slot.
    pub(crate) names: Vec<Option<usize>>,
}

impl Cases {
    /// The rows of case `k` and those that say by the names that it is the chosen one.
    pub(crate) fn whole(&self, k: usize) -> Vec<(Body, f64, f64)> {
        let mut rows = self.lists[k].clone();
        for (slot, value) in name_rows(&self.groups, &self.names, k) {
            let mut body = Body::default();
            body.terms.push((slot, 1.0));
            rows.push((body, value, value));
        }
        rows
    }
}

/// An optimisation model in memory.
///
/// Variables and constraints are added, changed and deleted by handle, before or
/// between solves; [`solve`](Self::solve) leaves the model as it is. An objective is
/// optional, and without one any feasible point is optimal.
///
/// The form the solver reads stays in memory after a solve, and the next solve writes
/// only what was changed. So does what the search learned. A linear model starts its first
/// LP from the last basis, whatever was changed. If the changes only took feasible points
/// away and left the objective alone (none at all, a tighter bound or side, a new
/// constraint, a variable made integer), the last answer is used where it still holds, and
/// the search for a nonconvex model goes on in the regions the last one left open: solve
/// with a limit, raise it, and solve again. [`forget`](Self::forget) drops all of it, and
/// the option `keep_search` turns it off.
///
/// ```
/// use discopt_solver::{Model, ObjectiveSense, SolveStatus, VarType};
///
/// let mut m = Model::new();
/// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
/// let n = m.add_var(VarType::Integer, 0.0, 3.0)?;
/// m.add_constraint(f64::NEG_INFINITY, x * n, 5.0)?;
/// m.set_objective(ObjectiveSense::Maximize, x + 2.0 * n)?;
/// let s = m.solve()?;
/// assert_eq!(s.status, SolveStatus::Optimal);
/// assert_eq!(s.value(n)?, 3.0); // with x = 5/3
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
#[derive(Debug)]
pub struct Model {
    pub(crate) id: u64,
    pub(crate) vars: Vec<Option<VarData>>,
    pub(crate) constraints: Vec<Option<ConstrData>>,
    /// Strict inequalities of a file, whose limits are in `constraints`.
    strict: Vec<Strict>,
    /// Names by slot, where one was given.
    pub(crate) names: HashMap<usize, String>,
    pub(crate) row_names: HashMap<usize, String>,
    pub(crate) objective: Body,
    pub(crate) sense: ObjectiveSense,
    pub(crate) start: HashMap<usize, f64>,
    pub(crate) options: SolveOptions,
    pub(crate) seed: u64,
    disjunctions: Writing,
    /// Lists of slots for `split`, or the option `split_parts`.
    parts: Vec<Vec<usize>>,
    most_parts: usize,
    relaxation: First,
    /// The working copy of the last solve.
    pub(crate) kept: Mutex<Option<Kept>>,
    /// What the last search left. A solve takes it out, so that another at the same time
    /// begins without.
    pub(crate) memory: Mutex<Option<SearchMemory>>,
    pub(crate) keep_search: bool,
    /// Edits so far.
    pub(crate) edits: u64,
}

impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn check_ends(lower: f64, upper: f64) -> Result<(), ModelError> {
    let past = |v: f64| v.is_finite() && !usable(v);
    if lower.is_nan() || upper.is_nan() || past(lower) || past(upper) {
        return Err(ModelError::BadNumber(format!("[{lower}, {upper}]")));
    }
    if lower == f64::INFINITY || upper == f64::NEG_INFINITY {
        return Err(ModelError::BadNumber(format!("[{lower}, {upper}]")));
    }
    if lower > upper {
        return Err(ModelError::Crossed { lower, upper });
    }
    Ok(())
}

impl Model {
    /// An empty model that minimises 0.
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Model {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            vars: Vec::new(),
            constraints: Vec::new(),
            strict: Vec::new(),
            names: HashMap::new(),
            row_names: HashMap::new(),
            objective: Body::default(),
            sense: ObjectiveSense::Minimize,
            start: HashMap::new(),
            options: SolveOptions::default(),
            seed: 0,
            disjunctions: Writing::BigM,
            parts: Vec::new(),
            most_parts: usize::MAX,
            relaxation: First::Off,
            kept: Mutex::new(None),
            memory: Mutex::new(None),
            keep_search: true,
            edits: 0,
        }
    }

    // --- variables ---

    /// Add a variable with `lower <= x <= upper`; either end may be infinite. A binary
    /// variable is also held to 0 and 1.
    pub fn add_var(&mut self, kind: VarType, lower: f64, upper: f64) -> Result<Var, ModelError> {
        check_ends(lower, upper)?;
        self.vars.push(Some(VarData { kind, lower, upper }));
        self.touch(Part::Variable(self.vars.len() - 1));
        Ok(Var {
            model: self.id,
            slot: self.vars.len() - 1,
        })
    }

    /// Change both bounds of a variable.
    pub fn set_bounds(&mut self, v: Var, lower: f64, upper: f64) -> Result<(), ModelError> {
        check_ends(lower, upper)?;
        let slot = self.var(v)?;
        let data = self.vars[slot].as_mut().expect("checked");
        (data.lower, data.upper) = (lower, upper);
        self.touch(Part::Variable(slot));
        Ok(())
    }

    /// Change the type of a variable. Its bounds stay as they were given.
    pub fn set_type(&mut self, v: Var, kind: VarType) -> Result<(), ModelError> {
        let slot = self.var(v)?;
        self.vars[slot].as_mut().expect("checked").kind = kind;
        self.touch(Part::Variable(slot));
        Ok(())
    }

    /// Delete a variable that nothing reads any more. A coefficient set to 0 does not
    /// count as reading it.
    pub fn delete_var(&mut self, v: Var) -> Result<(), ModelError> {
        let slot = self.var(v)?;
        if self.objective.reads(slot) {
            return Err(ModelError::InUse("the objective".into()));
        }
        for (k, c) in self.constraints.iter().enumerate() {
            let reads = match c {
                None => false,
                Some(ConstrData::Row(body, ..)) => body.reads(slot),
                Some(ConstrData::Indicator(z, _, body, ..)) => *z == slot || body.reads(slot),
                Some(ConstrData::Either(cases)) => {
                    cases.names.contains(&Some(slot))
                        || cases.lists.iter().flatten().any(|r| r.0.reads(slot))
                }
                Some(ConstrData::Formula(node)) => node.reads(&|&s| s == slot),
                Some(ConstrData::Sos(_, members)) => members.contains(&slot),
            };
            if reads {
                return Err(ModelError::InUse(format!("constraint {k}")));
            }
        }
        if self.strict.iter().any(|s| s.reads.contains(&slot)) {
            return Err(ModelError::InUse("a strict inequality".into()));
        }
        self.vars[slot] = None;
        self.touch(Part::Variable(slot));
        self.start.remove(&slot);
        self.parts.iter_mut().for_each(|p| p.retain(|&s| s != slot));
        Ok(())
    }

    // --- constraints ---

    /// Add `lower <= body <= upper`, linear or not; an infinite end is no constraint,
    /// equal ends make an equation.
    pub fn add_constraint(
        &mut self,
        lower: f64,
        body: impl Into<Expr>,
        upper: f64,
    ) -> Result<Constr, ModelError> {
        check_ends(lower, upper)?;
        let body = self.body(&body.into())?;
        Ok(self.push(ConstrData::Row(body, lower, upper)))
    }

    /// [`add_constraint`](Self::add_constraint) for each, or for none.
    pub(crate) fn add_each(
        &mut self,
        rows: impl Iterator<Item = (f64, Expr, f64)>,
    ) -> Result<Vec<Constr>, ModelError> {
        let mut read = Vec::new();
        for (lower, body, upper) in rows {
            check_ends(lower, upper)?;
            read.push(ConstrData::Row(self.body(&body)?, lower, upper));
        }
        Ok(read.into_iter().map(|row| self.push(row)).collect())
    }

    /// Add "`switch` at 1 (`when` true) or at 0 (`when` false) implies
    /// `lower <= body <= upper`", for a binary `switch`.
    ///
    /// It is solved as a row that a finite bound on `body` switches off. That bound comes
    /// from the variables' bounds and the model's other constraints. Where there is none,
    /// or where `body` has no value at some point of those bounds, as `log(x)` at 0,
    /// [`solve`](Self::solve) branches on the switch instead, which is slower. The other ways
    /// to solve are then called for one case after the other: those with a bound until it is
    /// that of the model, those without one for the cases nearest to the start.
    /// [`solve_lp`](Self::solve_lp) takes no conditions.
    pub fn add_indicator(
        &mut self,
        switch: Var,
        when: bool,
        lower: f64,
        body: impl Into<Expr>,
        upper: f64,
    ) -> Result<Constr, ModelError> {
        check_ends(lower, upper)?;
        let slot = self.switch(switch)?;
        let body = self.body(&body.into())?;
        Ok(self.push(ConstrData::Indicator(slot, when, body, lower, upper)))
    }

    /// Add "all constraints of at least one of `alternatives` hold", each constraint
    /// written `(lower, body, upper)`. Its bodies need bounds as those of
    /// [`add_indicator`](Self::add_indicator) do.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// // x <= 2 or 5 <= x <= 7
    /// m.add_either(vec![vec![(0.0, x.into(), 2.0)], vec![(5.0, x.into(), 7.0)]])?;
    /// m.set_objective(ObjectiveSense::Minimize, (x - 4.0).pow(2.0))?;
    /// assert!((m.solve()?.value(x)? - 5.0).abs() < 1e-3);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn add_either(
        &mut self,
        alternatives: Vec<Vec<(f64, Expr, f64)>>,
    ) -> Result<Constr, ModelError> {
        let case = |rows| Case {
            rows,
            ..Case::default()
        };
        self.add_disjunction(alternatives.into_iter().map(case).collect())
    }

    /// Add "at least one of `cases` holds", where a [`Case`] can ask the same of cases of
    /// its own, to any depth. Its bodies need bounds as those of
    /// [`add_indicator`](Self::add_indicator) do.
    ///
    /// ```
    /// use discopt_solver::{Case, Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// let y = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// // x <= 2, or x >= 6 and then y = 1 or y >= 3
    /// m.add_disjunction(vec![
    ///     Case::new().row(0.0, x, 2.0),
    ///     Case::new().row(6.0, x, 10.0).either(vec![
    ///         Case::new().row(1.0, y, 1.0),
    ///         Case::new().row(3.0, y, 10.0),
    ///     ]),
    /// ])?;
    /// m.set_objective(ObjectiveSense::Minimize, (x - 7.0).pow(2.0) + (y - 2.5).pow(2.0))?;
    /// let s = m.solve()?;
    /// assert!((s.value(x)? - 7.0).abs() < 1e-3 && (s.value(y)? - 3.0).abs() < 1e-3);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn add_disjunction(&mut self, cases: Vec<Case>) -> Result<Constr, ModelError> {
        let (mut lists, mut groups, mut names) = (Vec::new(), Vec::new(), Vec::new());
        let mut open = VecDeque::from([(None, cases)]);
        while let Some((under, cases)) = open.pop_front() {
            let mut members = Vec::with_capacity(cases.len());
            for case in cases {
                let k = lists.len();
                members.push(k);
                let mut rows = Vec::with_capacity(case.rows.len());
                for (lower, body, upper) in case.rows {
                    check_ends(lower, upper)?;
                    rows.push((self.body(&body)?, lower, upper));
                }
                lists.push(rows);
                let name = case.name.map(|z| self.switch(z)).transpose()?;
                if name.is_some() && members.iter().any(|&m: &usize| names.get(m) == Some(&name)) {
                    return Err(ModelError::Repeated);
                }
                names.push(name);
                open.extend(case.within.into_iter().map(|cases| (Some(k), cases)));
            }
            groups.push(Group { under, members });
        }
        Ok(self.push(ConstrData::Either(Cases {
            lists,
            groups,
            names,
        })))
    }

    /// [`add_logic`](Self::add_logic).
    pub(crate) fn push_formula(&mut self, formula: Formula) -> Result<Constr, ModelError> {
        let node = formula.0.map(&mut |&v| self.switch(v))?;
        Ok(self.push(ConstrData::Formula(node)))
    }

    /// The slot of a variable that is 0 or 1.
    pub(crate) fn switch(&self, v: Var) -> Result<usize, ModelError> {
        let slot = self.var(v)?;
        match self.is_switch(slot) {
            true => Ok(slot),
            false => Err(ModelError::NotBinary),
        }
    }

    /// Hold `v` to 0 or `lower..=upper`, whatever its own bounds allow besides.
    pub fn add_semicontinuous(
        &mut self,
        v: Var,
        lower: f64,
        upper: f64,
    ) -> Result<Constr, ModelError> {
        self.add_either(vec![
            vec![(0.0, v.into(), 0.0)],
            vec![(lower, v.into(), upper)],
        ])
    }

    /// Add "`lower <= x <= upper` and `body` complement each other": `body >= 0` where
    /// `x = lower`, `body <= 0` where `x = upper`, and `body = 0` between. With
    /// `lower = 0` and no upper end that is `x >= 0`, `body >= 0`, `x * body = 0`.
    ///
    /// It is the constraint `min(x - lower, max(x - upper, body)) = 0`.
    pub fn add_complementarity(
        &mut self,
        lower: f64,
        x: impl Into<Expr>,
        upper: f64,
        body: impl Into<Expr>,
    ) -> Result<Constr, ModelError> {
        check_ends(lower, upper)?;
        let (x, mut relation) = (x.into(), body.into());
        if upper.is_finite() {
            relation = (x.clone() - upper).max(relation);
        }
        if lower.is_finite() {
            relation = (x - lower).min(relation);
        }
        self.add_constraint(0.0, relation, 0.0)
    }

    /// Add `sqrt(sum of terms^2) <= bound`, a second-order cone.
    pub fn add_norm<E: Into<Expr>>(
        &mut self,
        terms: impl IntoIterator<Item = E>,
        bound: impl Into<Expr>,
    ) -> Result<Constr, ModelError> {
        let squares: Expr = terms.into_iter().map(|t| t.into().pow(2.0)).sum();
        self.add_constraint(f64::NEG_INFINITY, squares.sqrt() - bound.into(), 0.0)
    }

    /// Add `sum of terms^2 <= 2 u v` with `u >= 0` and `v >= 0`, a rotated second-order cone.
    ///
    /// Its row is `sqrt(sum of (2 terms)^2 + (2 u - v)^2) - (2 u + v) <= 0`, the same set: the
    /// difference of the squares is four times that of the sides above. A multiplier
    /// ([`Outcome::duals`], [`Multipliers`](crate::Multipliers)) is the one of this row.
    pub fn add_rotated_norm<E: Into<Expr>>(
        &mut self,
        terms: impl IntoIterator<Item = E>,
        u: impl Into<Expr>,
        v: impl Into<Expr>,
    ) -> Result<Constr, ModelError> {
        let (u, v) = (2.0 * u.into(), v.into());
        let twice = terms.into_iter().map(|t| 2.0 * t.into());
        let all: Vec<Expr> = twice.chain([u.clone() - v.clone()]).collect();
        self.add_norm(all, u + v)
    }

    /// Add "at most one of `vars` is not zero". One without finite bounds is
    /// slower, as in [`add_indicator`](Self::add_indicator).
    pub fn add_sos1(&mut self, vars: &[Var]) -> Result<Constr, ModelError> {
        self.add_sos(1, vars)
    }

    /// Add "at most two of `vars` are not zero, and two are neighbours in this order".
    /// One without finite bounds is slower, as in
    /// [`add_indicator`](Self::add_indicator).
    pub fn add_sos2(&mut self, vars: &[Var]) -> Result<Constr, ModelError> {
        self.add_sos(2, vars)
    }

    fn add_sos(&mut self, most: usize, vars: &[Var]) -> Result<Constr, ModelError> {
        let members = vars
            .iter()
            .map(|&v| self.var(v))
            .collect::<Result<Vec<usize>, _>>()?;
        let mut sorted = members.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(ModelError::Repeated);
        }
        Ok(self.push(ConstrData::Sos(most, members)))
    }

    /// Change both sides of a constraint, or of the one an indicator implies.
    pub fn set_sides(&mut self, c: Constr, lower: f64, upper: f64) -> Result<(), ModelError> {
        check_ends(lower, upper)?;
        match self.constr(c)? {
            ConstrData::Row(_, l, u) | ConstrData::Indicator(_, _, _, l, u) => {
                (*l, *u) = (lower, upper);
            }
            ConstrData::Sos(..) | ConstrData::Either(..) | ConstrData::Formula(..) => {
                return Err(ModelError::NoSides)
            }
        }
        self.loosen(c.slot);
        self.touch(Part::Sides(c.slot));
        Ok(())
    }

    /// Set the coefficient of `v` in the linear part of a constraint. In a nonlinear
    /// constraint that is the sum of the terms `number * v`: 3 in `3 v + v * w`.
    pub fn set_coefficient(&mut self, c: Constr, v: Var, value: f64) -> Result<(), ModelError> {
        let slot = self.var(v)?;
        if !usable(value) {
            return Err(ModelError::BadNumber(format!("{value}")));
        }
        match self.constr(c)? {
            ConstrData::Row(body, ..) | ConstrData::Indicator(_, _, body, ..) => {
                body.set(slot, value);
            }
            ConstrData::Sos(..) | ConstrData::Either(..) | ConstrData::Formula(..) => {
                return Err(ModelError::NoSides)
            }
        }
        self.loosen(c.slot);
        self.touch(Part::Constraint(c.slot));
        Ok(())
    }

    /// Delete a constraint of any kind.
    pub fn delete_constraint(&mut self, c: Constr) -> Result<(), ModelError> {
        let own = match self.constr(c)? {
            ConstrData::Row(body, ..) | ConstrData::Indicator(_, _, body, ..) => body.has_own(),
            ConstrData::Either(cases) => cases.lists.iter().flatten().any(|r| r.0.has_own()),
            ConstrData::Sos(..) | ConstrData::Formula(..) => false,
        };
        self.constraints[c.slot] = None;
        self.loosen(c.slot);
        self.touch(if own {
            Part::All
        } else {
            Part::Constraint(c.slot)
        });
        Ok(())
    }

    // --- objective ---

    /// Replace the objective.
    pub fn set_objective(
        &mut self,
        sense: ObjectiveSense,
        objective: impl Into<Expr>,
    ) -> Result<(), ModelError> {
        let body = self.body(&objective.into())?;
        self.replace_objective(sense, body);
        Ok(())
    }

    pub(crate) fn replace_objective(&mut self, sense: ObjectiveSense, body: Body) {
        let own = std::mem::replace(&mut self.objective, body).has_own();
        self.sense = sense;
        self.touch(if own { Part::All } else { Part::Objective });
    }

    /// Set the coefficient of `v` in the linear part of the objective, as
    /// [`set_coefficient`](Self::set_coefficient) does in a constraint.
    pub fn set_objective_coefficient(&mut self, v: Var, value: f64) -> Result<(), ModelError> {
        let slot = self.var(v)?;
        if !usable(value) {
            return Err(ModelError::BadNumber(format!("{value}")));
        }
        self.objective.set(slot, value);
        self.touch(Part::Objective);
        Ok(())
    }

    // --- controls ---

    /// Replace the start point; variables not named have no value, and an empty slice
    /// removes the start.
    ///
    /// A complete start that satisfies the model is the first incumbent. Otherwise the
    /// solver fixes the given integers and looks for the rest, starting at the values
    /// given (a linear model does not need those of continuous variables). A start
    /// that is wrong costs that attempt and nothing else.
    pub fn set_start(&mut self, values: &[(Var, f64)]) -> Result<(), ModelError> {
        let mut start = HashMap::with_capacity(values.len());
        for &(v, x) in values {
            let slot = self.var(v)?;
            if !x.is_finite() {
                return Err(ModelError::BadNumber(format!("a start of {x}")));
            }
            start.insert(slot, x);
        }
        self.start = start;
        Ok(())
    }

    /// Set an option for the solves that follow.
    ///
    /// | name | default | |
    /// |---|---|---|
    /// | `time_limit` | infinite | seconds for one solve; repairing the last point can take one more |
    /// | `rel_gap` | 1e-4 | relative gap at which a solve is optimal |
    /// | `abs_gap` | 1e-6 | absolute gap that is enough by itself |
    /// | `max_nodes` | infinite | nodes for one solve |
    /// | `threads` | 0 | threads of the tree search of a linear model, and of the MILPs a convex one is solved by; 0 is one per CPU, at most four |
    /// | `deterministic` | 0 | 1 makes the path of a solve a function of the model and the options, not of the machine's speed, see below |
    /// | `random_seed` | 0 | any other whole number shuffles the order of variables and constraints |
    /// | `keep_search` | 1 | 0 starts every solve from nothing, see [`Model`] |
    /// | `disjunctions` | `big_m` | how disjunctions are written as rows, see below |
    /// | `split_parts` | infinite | most parts of a row with `split`, 1 or more |
    /// | `pattern_bounds` | 0 | 1 tightens a nonlinear model's box by the shape of whole rows first |
    /// | `open_sides` | 1 | 0 does not do so for a model with an open side either |
    /// | `curvature` | 0 | 1 proves more models convex, by the Hessians of small terms and rows |
    /// | `split_terms` | 1 | 0 leaves a function of a sum in one piece in the convex method |
    /// | `root_cuts` | 0 | 1 cuts the relaxation of a nonconvex model before its tree |
    /// | `log_space` | 0 | 1 searches sums of products of powers in the logarithms first |
    /// | `near_points` | 1 | 0 starts no local search because the relaxation's point is nearly feasible |
    /// | `plunge` | 0 | 1 goes on with a child of the last node while the gap is wide, in the spatial search |
    /// | `shrink` | 1 | 0 searches a nonlinear model as it is, without fixed and implied columns and rows taken out first |
    /// | `lp_dive` | 1 | 0 leaves out the dive through the relaxation's linear programs, for a model with integers that has no point after the first look for one |
    /// | `relaxation_milp` | 1 | 0 leaves out the MILP of the relaxation, which a search with integers and an objective solves beside its tree for a bound and points |
    /// | `faces` | 1 | 0 searches the box of a nonconvex model with at most 8 continuous variables also where all of it grows with a power of a factor on them, and so the faces of the box would do |
    /// | `semidefinite` | 1 | 0 tries no semidefinite relaxations on a quadratic model that is given in polar coordinates, as `v w cos(s - t)`, or has quadratic parts that 0/1 variables switch on, and none amid the search of a continuous one |
    /// | `one_sided` | 1 | 0 tries no bound from the convex sides of the rows alone, at the multipliers of the best point, on a model whose equations have one each |
    /// | `timestep` | 1 | 0 does not divide out a variable that only sets the scale of others, such as the step in a model of the least time |
    /// | `stages` | 1 | 0 tries no dynamic programming on a model of stages whose states are linear for a given control, such as a reactor with a choice of catalyst along its length |
    /// | `ratios` | 1 | 0 gets no ends of variables from the ratios of neighbours that stand in products with each other, as in the outline of a cam |
    /// | `pairs` | 1 | 0 tries no proof by one local solve on a continuous quadratic model in which no product joins more than two variables, such as an optimal control problem |
    /// | `running_sums` | 1 | 0 makes no table over one number for a model whose cost weighs a running sum by what one row adds up, such as the height of a chain by its length |
    /// | `second_order` | 1 | 0 tries no proof by one local solve and one matrix on a continuous model of at most 400 variables, such as one that is convex only in the few variables that the others follow from |
    /// | `sphere` | 1 | 0 bounds points on a sphere that keep apart or repel each other by the search alone, without the polynomials that are positive on it |
    /// | `tanks` | 1 | 0 does not bound a network of stirred tanks by the best that a row of as many tanks could make |
    /// | `whole_rows` | 1 | 0 tries no tree over the at most 8 variables that the others of a model follow from, with each row of many terms bounded as a whole, such as a trained surrogate |
    /// | `places` | 1 | 0 does not put facilities whose distance is a sum over the coordinates on the grid of its kinks |
    /// | `layers` | 1 | 0 tries no tree over the few inputs of a model of sums of functions of one variable in layers, such as a trained network of splines |
    /// | `orders` | 1 | 0 does not bound an order of things whose cost depends on what lies between what, such as a layout in one row, by one small semidefinite matrix for each thing |
    /// | `strips` | 1 | 0 does not bound a quadratic function of 0/1 variables that each meet only near ones, such as spins on a grid, by strips of its graph |
    /// | `assignments` | 1 | 0 does not bound a quadratic assignment problem by one small assignment problem for each choice, with a tree over the places |
    /// | `lists` | 1 | 0 does not replace nonlinear parts in whole numbers that meet only in sums, such as cutting patterns and how often each is run, by the list of their points |
    /// | `facilities` | 1 | 0 does not take the shares of the customers out of a model of facilities to open with costs that are squares of the shares |
    /// | `dense_squares` | 1 | 0 does not write a dense convex square part as a sum of squares with a column each |
    /// | `relaxation` | `off` | what a nonconvex model is tried with before the search, see below |
    /// | `nlp.NAME` | POUNCE's | the option `NAME` of the NLP solver, a number or a word |
    ///
    /// `disjunctions` is a choice between small and tight. `big_m` has one number per row;
    /// `multiple_big_m` one per other case, from an LP each; `hull` a copy of the variables
    /// per case, for the linear rows and, where the whole model stays convex, the convex ones;
    /// `whole_hull` as `hull` with the other nonlinear rows as well, as polynomials of a higher
    /// degree or with a function moved to a point of its case, each case with the bounds its own
    /// rows leave; `split` the hull with a new variable for each part of a nonlinear row, a
    /// part being the terms with variables in common, or those of
    /// [`set_split_parts`](Self::set_split_parts). These three
    /// need both ends of each variable in such a row, and write `big_m` without.
    ///
    /// Two need no bounds at all. `products` has the switch times the row. `weights` has no
    /// switches, and averages over the ways to take a row from each case, up to 1024 of them and
    /// `products` beyond. Both make a linear model nonlinear. In the Python package, where both
    /// come from, `weights` was slower than the others on every model it was measured on.
    ///
    /// `relaxation` gives [`solve_relaxation`](Self::solve_relaxation) up to a quarter of the
    /// time first, and the search what it found: `shor` with Shor's relaxation, `linear` with
    /// every kind of linear row, `cycles` with the rows for cycles of products only. The
    /// search keeps the rows that the last two found to matter.
    ///
    /// Every other search runs on one thread whatever `threads` says. Set it to 1 when running many solves at once.
    ///
    /// With `deterministic` every share of the time a stage of the search is given (the
    /// heuristics, the searches near the best point, the root's cuts and reductions, the
    /// local solves) is replaced by the counts that stage stops at anyway: iterations, nodes,
    /// rounds and the work of its factorizations. Only `time_limit` is still read from the
    /// clock, and it stops the solve as it does without it. Every tree runs on one thread.
    /// That covers the MILP engine's shares as well (central rounding, the pump, the
    /// completion LP, symmetry detection, the noise probe) and the logic route's settling.
    /// A stage with no count of its own (the logarithmic form of `log_space`, which then
    /// takes all of the time) runs to the time limit; the reductions before the search
    /// (rows over products, bounds from whole rows, the halving by symmetry, one-sided rows)
    /// end on their rounds and sizes. The MILP of the relaxation that a nonconvex search
    /// solves beside its tree (`relaxation_milp`) and the dive of the relaxation after a
    /// look for a point are left out, as they end on shares of the time and nothing else.
    /// A solve then takes the same path on a slow machine or a loaded one, up to its time
    /// limit; it may take longer than without, as a stage no longer gives up early.
    ///
    /// Random choices start from a fixed seed, so for a linear or convex model the same
    /// calls on a new model lead to the same solve, up to a time limit and with `threads`
    /// set (0 depends on the machine). For any other model the searches near the best
    /// point take a share of the time spent, so the path can differ between two runs and
    /// between machines; what is proved holds on each. Two equal models that were edited and solved on
    /// different ways to it may take different paths, because an edit after a solve is
    /// written at the end of what is in memory. A seed gives another order, and with it another path to
    /// the same answer: solve with several to see how much of a time is luck. Setting it
    /// also drops what is kept from earlier solves.
    ///
    /// The NLP solver only looks for feasible points, so its options change the time a
    /// solve takes and never what it proves. It takes them all but those that make it
    /// write to the terminal or a file and `max_wall_time`. This crate's defaults differ
    /// from POUNCE's in `bound_relax_factor` (0) and `constr_viol_tol` (1e-8).
    pub fn set_option(
        &mut self,
        name: &str,
        value: impl Into<OptionValue>,
    ) -> Result<(), ModelError> {
        let given: OptionValue = value.into();
        let fault = |why: &str| ModelError::BadOption {
            name: name.into(),
            value: given.to_string(),
            why: why.into(),
        };
        if let Some(theirs) = name.strip_prefix("nlp.") {
            let mut all = self.options.local_options.clone();
            all.retain(|(n, _)| !n.eq_ignore_ascii_case(theirs));
            all.push((theirs.into(), given.to_string()));
            check_options(&all).map_err(|why| match why {
                OptionFault::Unknown => ModelError::UnknownOption(name.into()),
                OptionFault::Value(why) => fault(&why),
            })?;
            self.options.local_options = all;
            return Ok(());
        }
        if name == "disjunctions" {
            self.disjunctions = Writing::named(&given.to_string()).ok_or_else(|| {
                fault("it is big_m, multiple_big_m, hull, whole_hull, split, products or weights")
            })?;
            return Ok(());
        }
        if name == "relaxation" {
            self.relaxation = First::named(&given.to_string())
                .ok_or_else(|| fault("it is off, shor, linear or cycles"))?;
            return Ok(());
        }
        // A word is no value of the options below, and NaN is none either.
        let value = match given {
            OptionValue::Number(v) => v,
            OptionValue::Text(_) => f64::NAN,
        };
        let bad = || fault("");
        let count = |least: f64| {
            let whole = value.fract() == 0.0 && value >= least && value < 9e15;
            whole.then_some(value as usize).ok_or_else(bad)
        };
        let on = || {
            (value == 0.0 || value == 1.0)
                .then_some(value == 1.0)
                .ok_or_else(bad)
        };
        let o = &mut self.options;
        match name {
            "time_limit" if value == f64::INFINITY => o.time_limit = None,
            "time_limit" => {
                o.time_limit = Some(Duration::try_from_secs_f64(value).map_err(|_| bad())?)
            }
            "rel_gap" | "abs_gap" if !(value >= 0.0 && value.is_finite()) => return Err(bad()),
            "rel_gap" => o.rel_gap = value,
            "abs_gap" => o.abs_gap = value,
            "max_nodes" if value == f64::INFINITY => o.max_nodes = usize::MAX,
            "max_nodes" => o.max_nodes = count(0.0)?,
            "threads" => {
                o.threads = count(0.0)?;
                o.one_thread = o.threads == 1;
            }
            "deterministic" => o.deterministic = on()?,
            "split_parts" if value == f64::INFINITY => self.most_parts = usize::MAX,
            "split_parts" => self.most_parts = count(1.0)?,
            "random_seed" => {
                self.seed = count(0.0)? as u64;
                self.forget();
            }
            "keep_search" => {
                self.keep_search = match count(0.0)? {
                    0 => false,
                    1 => true,
                    _ => return Err(bad()),
                };
                self.forget();
            }
            _ => match o.extra.switch(name) {
                Some(switch) => *switch = on()?,
                None => return Err(ModelError::UnknownOption(name.into())),
            },
        }
        Ok(())
    }

    /// Choose the parts of the rows that `split` (option `disjunctions`) writes: the terms over
    /// variables of one list are one part. Every variable of a nonlinear row in a disjunction
    /// has to be in a list, and those of one term in the same; the solve refuses other models
    /// with [`ModelError::NoPart`]. Linear terms outside a function need no list. Without lists
    /// the terms with variables in common are a part, and the option `split_parts`
    /// limits their number.
    ///
    /// Few parts have few new variables, many the tighter rows (Kronqvist, Misener and Tsay
    /// 2021).
    pub fn set_split_parts(&mut self, parts: &[Vec<Var>]) -> Result<(), ModelError> {
        let mut seen = BTreeSet::new();
        let mut own = Vec::with_capacity(parts.len());
        for list in parts {
            let slots = list.iter().map(|&v| self.var(v));
            own.push(slots.collect::<Result<Vec<usize>, _>>()?);
            if !own[own.len() - 1].iter().all(|&s| seen.insert(s)) {
                return Err(ModelError::Repeated);
            }
        }
        self.parts = own;
        Ok(())
    }

    /// Watch `flag` during solves: once it is `true`, a solve ends as at a time limit, in
    /// the root too, with [`SolveStatus::Interrupted`], the best point and a valid bound.
    /// The solver never clears the flag. `None` stops watching. Of two limits
    /// reached at once, another, such as the nodes, may be the one reported.
    pub fn set_interrupt(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.options.interrupt = flag;
    }

    /// Send the log of later solves to `log`, or nowhere. The crate itself prints
    /// nothing, and a log does not change the search.
    pub fn set_log(&mut self, log: Option<Log>) {
        self.options.log = log;
    }

    /// An empty model with the options `options`.
    pub(crate) fn with_options(options: SolveOptions) -> Model {
        Model {
            options,
            ..Model::new()
        }
    }

    pub(crate) fn into_options(self) -> SolveOptions {
        self.options
    }

    pub(crate) fn relaxation(&self) -> First {
        self.relaxation
    }

    // --- solving ---

    /// Solve the model to global optimality.
    ///
    /// A condition such as an [indicator](Self::add_indicator) becomes rows if the bounds for
    /// that are finite, and otherwise a choice that the search branches on, which is slower.
    pub fn solve(&self) -> Result<Outcome, ModelError> {
        let row = |c: &ConstrData| matches!(c, ConstrData::Row(..));
        let plain = self.constraints.iter().flatten().all(row) && self.strict().next().is_none();
        let search = |model: &_, opts: &_| solve_after(model, opts, self.relaxation);
        if !plain {
            return self.solve_conditions(&search);
        }
        let Some(memory) = self.remembered() else {
            return self.solve_by(search);
        };
        let out = self.solve_by(|model, opts| solve_again(model, opts, &memory, search));
        self.remember(memory);
        out
    }

    /// [`solve`](Self::solve) where some constraints are no rows. An earlier answer is compared
    /// with the conditions themselves: the rows for them change with any bound.
    fn solve_conditions(
        &self,
        search: &dyn Fn(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
    ) -> Result<Outcome, ModelError> {
        let begun = Instant::now();
        let (mut base, places) = Kept::of(self, self.kept()).split();
        let all = (self.constraints.iter().enumerate()).filter_map(|(k, c)| Some((k, c.as_ref()?)));
        let logic = self.conditions(all, false, &mut base.arena, &places)?.logic;
        let strict = self.strict().flat_map(|s| &s.parts).enumerate();
        let tight = self.conditions(strict, true, &mut base.arena, &places)?;
        let start = (!self.start.is_empty()).then(|| self.start_of(&places));
        self.log_size();
        let opts = SolveOptions {
            start,
            time_limit: (self.options.time_limit).map(|t| t.saturating_sub(begun.elapsed())),
            ..self.options.clone()
        };
        let full = RefCell::new(None);
        let by = |model: &ModelRepr, opts: &SolveOptions| {
            let found = search(model, opts)?;
            full.replace(found.x.clone());
            Ok(found)
        };
        let found = match self.remembered() {
            None => solve_with(&base, &logic, tight, &opts, &by),
            Some(memory) => {
                // The answer is one of the rows and of every condition.
                let all = Conditions {
                    rows: tight.rows.clone(),
                    logic: [&logic[..], &tight.logic[..]].concat(),
                };
                let mut marked = base.clone();
                all.mark(&mut marked);
                let check = |x: &[f64]| all.check(&base, x);
                let mut own = None;
                let found = answer_again(&marked, &opts, &memory, &check, |opts| {
                    let found = solve_with(&base, &logic, tight, opts, &by)?;
                    own = found.x.clone();
                    Ok(found)
                });
                // The choices of the search are those of its own point.
                if !found.as_ref().is_ok_and(|f| f.x == own) {
                    full.replace(None);
                }
                self.remember(memory);
                found
            }
        };
        let found = found.map_err(|why| match why {
            Refusal::NoFiniteBound(what) => ModelError::NoFiniteBound(what),
            Refusal::Model(why) => ModelError::Refused(why),
        })?;
        let mut outcome = self.outcome(&places, found, full.into_inner());
        self.keep(Kept::join(base, places));
        self.ended(&mut outcome, begun);
        Ok(outcome)
    }

    /// Take what earlier solves left. Without `keep_search` there is only a basis that was
    /// given, if any.
    fn remembered(&self) -> Option<SearchMemory> {
        let mut held = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
        let memory = held.take();
        let memory = memory.or_else(|| self.keep_search.then(SearchMemory::default))?;
        memory.turn();
        Some(memory)
    }

    /// Leave `memory` for the next solve.
    fn remember(&self, memory: SearchMemory) {
        if self.keep_search {
            *self.memory.lock().unwrap_or_else(PoisonError::into_inner) = Some(memory);
        }
    }

    /// Why [`solve`](Self::solve) refuses this model for a function that has to stay in a part
    /// of its domain, without solving: an angle ([`Expr::atan2`]) that the bounds and rows do not
    /// keep off its jump, or a power with a variable exponent ([`Expr::powf`]) of what can be
    /// negative. `None` where there is no such function, or nothing against it.
    ///
    /// It goes by the model as it is, and any other reason to refuse one is that of the solve
    /// alone.
    pub fn refusal(&self) -> Result<Option<BuildRefusal>, ModelError> {
        let (mut base, places) = Kept::of(self, None).split();
        let logic = self.logic(&mut base.arena, &places)?;
        let (lowered, _) = first_part(base, logic)?;
        Ok(crate::forms::refusal(lowered.model()))
    }

    /// Drop what earlier solves left in memory: the next one starts from nothing.
    pub fn forget(&mut self) {
        *self.kept.get_mut().unwrap_or_else(PoisonError::into_inner) = None;
        *self
            .memory
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Lower the model, give it to `by`, and read its answer back.
    pub(crate) fn solve_by(
        &self,
        by: impl FnMut(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
    ) -> Result<Outcome, ModelError> {
        self.solve_way(Way::Bound, by)
    }

    /// [`solve_by`](Self::solve_by) for `by` that gives what `way` says.
    pub(crate) fn solve_way(
        &self,
        way: Way,
        mut by: impl FnMut(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
    ) -> Result<Outcome, ModelError> {
        self.solve_placed(way, |model, opts, _| by(model, opts))
    }

    /// [`solve_by`](Self::solve_by) for one that needs to know which column and rows a
    /// variable or constraint became. Conditions without finite bounds become cases, each with
    /// its rows after those of the model, and `by` is called for as many as `way` asks for.
    pub(crate) fn solve_placed(
        &self,
        way: Way,
        mut by: impl FnMut(&ModelRepr, &SolveOptions, &Places) -> Result<Solution, BuildRefusal>,
    ) -> Result<Outcome, ModelError> {
        // A model whose reading took all the time is no model that is not taken.
        let mut by = |model: &ModelRepr, opts: &SolveOptions, places: &Places| {
            by(model, opts, places).or_else(|why| match why.kind {
                crate::RefusalKind::Deadline => Ok(crate::unstarted(model, opts)),
                _ => Err(why),
            })
        };
        let begun = Instant::now();
        // Taken out, so that a solve at the same time writes its own.
        let kept = self.kept();
        let (mut base, places) = Kept::of(self, kept).split();
        let deadline = self.options.time_limit.and_then(|t| begun.checked_add(t));
        let logic = self.logic(&mut base.arena, &places)?;
        let left = || deadline.map(|d| d.saturating_duration_since(Instant::now()));
        let spare = (way != Way::Rows && !logic.is_empty()).then(|| (base.clone(), logic.clone()));
        let lowered = match (Lowered::new(base, logic, deadline), spare) {
            (Ok(lowered), _) => lowered,
            (Err(what), None) => return Err(ModelError::NoFiniteBound(what)),
            (Err(what), Some((base, logic))) => {
                self.log_size();
                let start = self.start_of(&places);
                let whole = !self.start.is_empty() && start.iter().all(|x| !x.is_nan());
                let start = whole.then_some(&start[..]);
                let opts = SolveOptions {
                    time_limit: left(),
                    ..self.options.clone()
                };
                let by = RefCell::new(by);
                let part = |m: &ModelRepr, o: &SolveOptions| (by.borrow_mut())(m, o, &places);
                let part: &By = &part;
                let found = by_cases(&base, logic, what, &opts, Some(part), |s| match way {
                    Way::Bound | Way::Rows => s.run(),
                    Way::Point | Way::Samples => s.look(start, way),
                });
                let found = found.map_err(|why| match why {
                    Refusal::NoFiniteBound(what) => ModelError::NoFiniteBound(what),
                    Refusal::Model(why) => ModelError::Refused(why),
                })?;
                let mut outcome = self.outcome(&places, found, None);
                self.keep(Kept::join(base, places));
                self.ended(&mut outcome, begun);
                return Ok(outcome);
            }
        };
        self.log_size();
        let opts = SolveOptions {
            start: (!self.start.is_empty()).then(|| lowered.extend(self.start_of(&places))),
            time_limit: left(),
            ..self.options.clone()
        };
        let found = by(lowered.model(), &opts, &places).map_err(ModelError::Refused)?;
        let full = found.x.clone();
        let found = lowered.judge(found, &self.options, deadline);
        let mut outcome = self.outcome(&places, found, full);
        self.keep(Kept::join(lowered.into_base(), places));
        self.ended(&mut outcome, begun);
        Ok(outcome)
    }

    /// The start by column, with NaN for what it does not say.
    fn start_of(&self, places: &Places) -> Vec<f64> {
        let at = |slot: &usize| match self.vars[*slot] {
            Some(_) => self.start.get(slot).copied().unwrap_or(f64::NAN),
            None => 0.0,
        };
        places.columns.iter().map(at).collect()
    }

    fn log_size(&self) {
        if let Some(log) = &self.options.log {
            log.line(&format!(
                "solving a model with {} variables and {} constraints",
                self.vars.iter().flatten().count(),
                self.constraints.iter().flatten().count()
            ));
        }
    }

    /// `found`, about this model by column, as the caller reads it.
    pub(crate) fn outcome(
        &self,
        places: &Places,
        found: Solution,
        full: Option<Vec<f64>>,
    ) -> Outcome {
        let values = found.x.map(|x| {
            let mut values = vec![None; self.vars.len()];
            for (&slot, v) in places.columns.iter().zip(x) {
                values[slot] = self.vars[slot].and(Some(v));
            }
            values
        });
        Outcome {
            status: found.status,
            objective: found.objective,
            bound: found.bound,
            nodes: found.nodes,
            local_solves: found.local_calls,
            nlp_iterations: found.local_iterations,
            solutions: found.solutions,
            time: Duration::ZERO,
            model: self.id,
            edits: self.edits,
            values,
            full,
            steered: Vec::new(),
            warning: (found.warning).filter(|_| found.status == SolveStatus::Optimal),
        }
    }

    /// Time and log the end of a solve.
    pub(crate) fn ended(&self, outcome: &mut Outcome, begun: Instant) {
        outcome.time = begun.elapsed();
        if let Some(log) = &self.options.log {
            let show = |v: Option<f64>| v.map_or("-".into(), |v| format!("{v:.9e}"));
            log.line(&format!(
                "{} objective {} bound {} nodes {} time {:.3} s",
                outcome.status.name(),
                show(outcome.objective),
                show(outcome.bound),
                outcome.nodes,
                outcome.time.as_secs_f64()
            ));
        }
    }

    // --- internals ---

    /// Note that a part of the model is not what the working copy says.
    pub(crate) fn touch(&mut self, part: Part) {
        self.edits += 1;
        if let Part::All = part {
            return self.forget();
        }
        let kept = self.kept.get_mut().unwrap_or_else(PoisonError::into_inner);
        kept.iter_mut().for_each(|k| k.touch(part));
    }

    /// Give `v` a name for messages, the trace and the [debugger](crate::debug); without
    /// one it is `x` and a number there.
    pub fn set_var_name(&mut self, v: Var, name: impl Into<String>) -> Result<(), ModelError> {
        let slot = self.var(v)?;
        self.names.insert(slot, name.into());
        self.forget_copy();
        Ok(())
    }

    /// As [`set_var_name`](Self::set_var_name), for a constraint.
    pub fn set_constraint_name(
        &mut self,
        c: Constr,
        name: impl Into<String>,
    ) -> Result<(), ModelError> {
        let slot = self.row(c)?;
        self.row_names.insert(slot, name.into());
        self.forget_copy();
        Ok(())
    }

    /// What the variable of a slot is called in the solver.
    pub(crate) fn column_name(&self, slot: usize) -> String {
        let name = self.names.get(&slot).cloned();
        name.unwrap_or_else(|| format!("x{slot}"))
    }

    /// As [`Self::column_name`], for a constraint.
    pub(crate) fn row_name(&self, slot: usize) -> String {
        let name = self.row_names.get(&slot).cloned();
        name.unwrap_or_else(|| format!("c{slot}"))
    }

    /// The next solve writes its working copy anew.
    fn forget_copy(&mut self) {
        *self.kept.get_mut().unwrap_or_else(PoisonError::into_inner) = None;
    }

    pub(crate) fn var(&self, v: Var) -> Result<usize, ModelError> {
        if v.model != self.id {
            return Err(ModelError::ForeignHandle);
        }
        match self.vars[v.slot] {
            Some(_) => Ok(v.slot),
            None => Err(ModelError::DeletedHandle),
        }
    }

    fn constr(&mut self, c: Constr) -> Result<&mut ConstrData, ModelError> {
        if c.model != self.id {
            return Err(ModelError::ForeignHandle);
        }
        self.constraints[c.slot]
            .as_mut()
            .ok_or(ModelError::DeletedHandle)
    }

    /// The slot of a constraint.
    pub(crate) fn row(&self, c: Constr) -> Result<usize, ModelError> {
        if c.model != self.id {
            return Err(ModelError::ForeignHandle);
        }
        match self.constraints[c.slot] {
            Some(_) => Ok(c.slot),
            None => Err(ModelError::DeletedHandle),
        }
    }

    pub(crate) fn push(&mut self, c: ConstrData) -> Constr {
        self.constraints.push(Some(c));
        self.touch(Part::Constraint(self.constraints.len() - 1));
        Constr {
            model: self.id,
            slot: self.constraints.len() - 1,
        }
    }

    fn keep(&self, copy: Kept) {
        *self.kept.lock().unwrap_or_else(PoisonError::into_inner) = Some(copy);
    }

    pub(crate) fn kept(&self) -> Option<Kept> {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.take()
    }

    /// Take the constraints from slot `from` on out again, and hold them, together with those
    /// in `slots`, as their form without the limits of strict inequalities. `reads` are the
    /// variables in them.
    pub(crate) fn hold_strictly(&mut self, from: usize, slots: Vec<usize>, reads: Vec<Var>) {
        let parts = self.constraints.split_off(from);
        self.strict.push(Strict {
            slots,
            parts: parts.into_iter().flatten().collect(),
            reads: reads.into_iter().map(|v| v.slot).collect(),
        });
        self.touch(Part::All);
    }

    /// Forget the strict form of the constraint in `slot`, which is another one now.
    fn loosen(&mut self, slot: usize) {
        self.strict.retain(|s| !s.slots.contains(&slot));
    }

    /// The strict inequalities whose constraints are all in the model.
    fn strict(&self) -> impl Iterator<Item = &Strict> {
        let there = |s: &usize| self.constraints[*s].is_some();
        self.strict
            .iter()
            .filter(move |s| s.slots.iter().all(there))
    }

    /// Only [`solve`](Self::solve) knows strict inequalities.
    pub(crate) fn no_strict(&self) -> Result<(), ModelError> {
        match self.strict().next() {
            Some(_) => Err(ModelError::Strict),
            None => Ok(()),
        }
    }

    /// The body of a constraint, if the three make one.
    pub(crate) fn checked_body(
        &self,
        lower: f64,
        e: &Expr,
        upper: f64,
    ) -> Result<Body, ModelError> {
        check_ends(lower, upper)?;
        self.body(e)
    }

    /// Why `body` is no row that the engine takes as it is: it is not linear, or rounding its
    /// coefficients makes another row of it.
    pub(crate) fn no_row(&self, body: &Body) -> Option<&'static str> {
        // An integer without a bound is taken for one of at most a million.
        let size = |slot: usize| {
            let v = self.vars[slot].expect("a used variable is not deleted");
            match v.lower.abs().max(v.upper.abs()) {
                size if size < INF => size,
                _ => 1e6,
            }
        };
        if body.nonlinear.is_some() {
            Some("a nonlinear body")
        } else if body.is_rounded(size, 1e-7) {
            Some("a coefficient that is no floating-point number")
        } else {
            None
        }
    }

    fn body(&self, e: &Expr) -> Result<Body, ModelError> {
        for t in &e.tokens {
            match *t {
                Token::Var(v) => {
                    self.var(v)?;
                }
                Token::Const(v) if !usable(v) => {
                    return Err(ModelError::BadNumber(format!("{v}")));
                }
                _ => {}
            }
        }
        Body::of(e)
    }

    /// Whether a variable can only be 0 or 1.
    pub(crate) fn is_switch(&self, slot: usize) -> bool {
        self.vars[slot].is_some_and(|v| match v.kind {
            VarType::Binary => true,
            VarType::Integer => v.lower >= 0.0 && v.upper <= 1.0,
            VarType::Continuous => false,
        })
    }

    /// The constraints that are no rows, over columns.
    pub(crate) fn logic(
        &self,
        arena: &mut ExprArena,
        places: &Places,
    ) -> Result<Vec<Logic>, ModelError> {
        self.no_strict()?;
        let all = (self.constraints.iter().enumerate()).filter_map(|(k, c)| Some((k, c.as_ref()?)));
        Ok(self.conditions(all, false, arena, places)?.logic)
    }

    /// `of`, with a number for each, over columns. Those that are rows are left out unless
    /// `rows`.
    fn conditions<'a>(
        &self,
        of: impl Iterator<Item = (usize, &'a ConstrData)>,
        rows: bool,
        arena: &mut ExprArena,
        places: &Places,
    ) -> Result<Conditions, ModelError> {
        let column = &places.column;
        let mut plain = Vec::new();
        let mut row = |body: &Body, lower: f64, upper: f64| LogicRow {
            terms: body.terms.iter().map(|&(s, a)| (column[s], a)).collect(),
            rest: {
                let rest = Body {
                    nonlinear: body.nonlinear.clone(),
                    lost: body.lost.clone(),
                    ..Body::default()
                };
                let any = rest.nonlinear.is_some() || rest.is_rounded(|_| 1.0, 0.0);
                any.then(|| rest.lower(arena, &places.node))
            },
            lower: lower - body.constant,
            upper: upper - body.constant,
        };
        // The type of a variable may have changed.
        let switch = |slot: usize| match self.is_switch(slot) {
            true => Ok(column[slot]),
            false => Err(ModelError::NotBinary),
        };
        let parts = match self.parts.is_empty() {
            true => Parts::Most(self.most_parts),
            false => {
                let at = |list: &Vec<usize>| list.iter().map(|&s| column[s]).collect();
                Parts::Of(self.parts.iter().map(at).collect())
            }
        };
        let mut out = Vec::new();
        for (k, c) in of {
            match c {
                ConstrData::Row(body, lower, upper) if rows => {
                    plain.push(row(body, *lower, *upper));
                }
                ConstrData::Indicator(z, when, body, lower, upper) => {
                    out.push(Logic::Indicator {
                        name: format!("indicator constraint {k}"),
                        switch: switch(*z)?,
                        when: *when,
                        row: row(body, *lower, *upper),
                    });
                }
                ConstrData::Either(cases) => out.push(Logic::Either {
                    groups: cases.groups.clone(),
                    how: self.disjunctions,
                    name: format!("either-or constraint {k}"),
                    alternatives: (cases.lists.iter())
                        .map(|rows| rows.iter().map(|(b, l, u)| row(b, *l, *u)).collect())
                        .collect(),
                    names: (cases.names.iter())
                        .map(|z| z.map(switch).transpose())
                        .collect::<Result<_, _>>()?,
                    parts: parts.clone(),
                }),
                ConstrData::Formula(node) => out.push(Logic::Formula {
                    name: format!("logic constraint {k}"),
                    node: node.map(&mut |&s| switch(s))?,
                }),
                ConstrData::Sos(most, members) if members.len() > *most => {
                    out.push(Logic::Sos {
                        name: format!("SOS constraint {k}"),
                        most: *most,
                        members: members.iter().map(|&s| column[s]).collect(),
                    });
                }
                _ => {}
            }
        }
        if self.disjunctions == Writing::Split {
            for item in &out {
                let Logic::Either {
                    name, alternatives, ..
                } = item
                else {
                    continue;
                };
                if !alternatives.iter().flatten().all(|r| parts.has(arena, r)) {
                    let why = format!("a term of {name} is over no list of variables");
                    return Err(ModelError::NoPart(why));
                }
            }
        }
        Ok(Conditions {
            rows: plain,
            logic: out,
        })
    }
}

/// The numbers below `n`, in order for seed 0 and in one that `seed` picks otherwise.
pub(crate) fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    if seed != 0 {
        let mut state = seed;
        for k in (1..n).rev() {
            // SplitMix64 (Steele, Lea, Flood 2014).
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            order.swap(k, (z % (k as u64 + 1)) as usize);
        }
    }
    order
}

/// Append a scalar variable and its node.
pub(crate) fn add_column(
    arena: &mut ExprArena,
    variables: &mut Vec<VarInfo>,
    name: String,
    v: VarData,
) -> ExprId {
    let index = variables.len();
    variables.push(VarInfo {
        name: name.clone(),
        var_type: v.kind,
        offset: index,
        size: 1,
        shape: vec![],
        lb: vec![v.lower],
        ub: vec![v.upper],
    });
    arena.add(ExprNode::Variable {
        name,
        index,
        size: 1,
        shape: vec![],
    })
}

/// Append `lower <= body <= upper` as the one or two rows it takes.
pub(crate) fn push_sides(
    rows: &mut Vec<ConstraintRepr>,
    body: ExprId,
    lower: f64,
    upper: f64,
    name: &str,
) {
    let mut push = |sense, rhs| {
        rows.push(ConstraintRepr {
            body,
            sense,
            rhs,
            name: Some(name.into()),
        })
    };
    if lower == upper {
        return push(ConstraintSense::Eq, lower);
    }
    if lower.is_finite() {
        push(ConstraintSense::Ge, lower);
    }
    if upper.is_finite() {
        push(ConstraintSense::Le, upper);
    }
}

/// The value of `e` where each variable has the value `at` gives. NaN where a function or a
/// quotient in it has none, as [`PointCheck`](discopt_core::bnb::point_check::PointCheck)
/// reads a row: the logarithm of 0 is not `-inf`, which would keep `log(x) <= 2`.
pub(crate) fn evaluate(
    e: &Expr,
    at: impl Fn(Var) -> Result<f64, ModelError>,
) -> Result<f64, ModelError> {
    let mut stack: Vec<f64> = Vec::new();
    for token in &e.tokens {
        let mut pop = || stack.pop().expect("a well-formed expression");
        let v = match token {
            Token::Const(v) => *v,
            Token::Var(v) => at(*v)?,
            Token::Neg => -pop(),
            Token::Call(func) => match pop() {
                t if pole(*func, t) => f64::NAN,
                t => fold(*func, t),
            },
            Token::Own(own) => fold(own.func(), pop()),
            Token::Pick(func) => {
                let (b, a) = (pop(), pop());
                match func {
                    // `f64::max` drops a NaN.
                    _ if a.is_nan() || b.is_nan() => f64::NAN,
                    MathFunc::Max => a.max(b),
                    MathFunc::Centropy => centropy(a, b),
                    MathFunc::Atan2 => atan2(a, b),
                    _ => a.min(b),
                }
            }
            Token::Bin(op) => {
                let (b, a) = (pop(), pop());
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
        };
        stack.push(v);
    }
    Ok(stack.pop().expect("a well-formed expression"))
}

/// What a solve ended with.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// How it ended. `Optimal` and `Unbounded` come with a point, `Infeasible` with
    /// neither a point nor a bound, `InfeasibleOrUnbounded` with no point, and every other status with what was found.
    pub status: SolveStatus,
    /// The objective at the best point found.
    pub objective: Option<f64>,
    /// No feasible point is better than this. `None` when nothing is proved.
    pub bound: Option<f64>,
    /// Nodes searched.
    pub nodes: usize,
    /// Calls to the local solver, nonlinear models only.
    pub local_solves: usize,
    /// Iterations of the local solver in all those calls.
    pub nlp_iterations: usize,
    /// Feasible points that were the best so far, the start among them if it was one. For
    /// a linear model only the start and the last one are counted.
    pub solutions: usize,
    /// Wall-clock time of the call.
    pub time: Duration,
    /// Commands with which someone changed the search in the [`debug`](crate::debug)ger. A
    /// solve that has some does not show what a plain one does.
    pub steered: Vec<String>,
    /// What to know beside the status, in a sentence: that it holds only up to rounding, where
    /// the exact check of a linear model was too much work.
    pub warning: Option<&'static str>,
    pub(crate) model: u64,
    /// By variable slot; `None` where the variable was deleted before the solve.
    pub(crate) values: Option<Vec<Option<f64>>>,
    /// [`Model::edits`] at the solve.
    pub(crate) edits: u64,
    /// The search's point by column, extra binaries included. `None` where no search for it
    /// had some.
    pub(crate) full: Option<Vec<f64>>,
}

impl Outcome {
    /// The value of `v` at the best point. That point satisfies the model within the
    /// tolerances of [`PointCheck`](discopt_core::bnb::point_check::PointCheck), with
    /// integers exact.
    pub fn value(&self, v: Var) -> Result<f64, ModelError> {
        if v.model != self.model {
            return Err(ModelError::ForeignHandle);
        }
        let values = self.values.as_ref().ok_or(ModelError::NoPoint)?;
        match values.get(v.slot) {
            None => Err(ModelError::ForeignHandle),
            Some(None) => Err(ModelError::DeletedHandle),
            Some(Some(x)) => Ok(*x),
        }
    }

    /// The value of `e` at the best point, NaN if a function or a quotient in it has none
    /// there.
    pub fn evaluate(&self, e: &Expr) -> Result<f64, ModelError> {
        evaluate(e, |v| self.value(v))
    }

    /// The gap between objective and bound, relative to the larger of the two.
    pub fn gap(&self) -> Option<f64> {
        let (v, b) = (self.objective?, self.bound?);
        let scale = v.abs().max(b.abs());
        Some(if v == b { 0.0 } else { (v - b).abs() / scale })
    }
}

/// `base` with those of `logic` that have finite bounds as rows, and the others as cases.
pub(crate) fn first_part(
    base: ModelRepr,
    logic: Vec<Logic>,
) -> Result<(Lowered, Vec<Logic>), ModelError> {
    if logic.is_empty() {
        let lowered = Lowered::new(base, logic, None).map_err(ModelError::NoFiniteBound)?;
        return Ok((lowered, Vec::new()));
    }
    if let Ok(lowered) = Lowered::new(base.clone(), logic.clone(), None) {
        return Ok((lowered, Vec::new()));
    }
    let (open, rest) = as_cases(&base, logic, None);
    let lowered = Lowered::new(base, rest, None).map_err(ModelError::NoFiniteBound)?;
    Ok((lowered, open))
}
