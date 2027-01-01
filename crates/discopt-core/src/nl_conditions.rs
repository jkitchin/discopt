//! The logic of a `.nl` file: logical constraints, and the operators whose value depends on
//! a condition (`if`, the remainder, the counting operators).
//!
//! An expression of the IR has no conditions. They are kept next to it, as a list of
//! [`NlCondition`] that the solver crate writes as constraints, and a value that depends on
//! one is a column of its own, which a condition ties to what it is.

use crate::expr::{BinOp, ExprArena, ExprId, ExprNode, MathFunc, UnOp, VarType};
use crate::nl_parser::NlParseError;

/// How deep conditions may be in each other: they are walked by recursion.
const MAX_DEPTH: usize = 400;
/// Most operands of an operator that compares each of them with each other one.
const MAX_ALL_PAIRS: usize = 200;

/// How the two sides of a comparison are related.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlCompare {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `=`
    Eq,
    /// `>=`
    Ge,
    /// `>`
    Gt,
    /// `!=`
    Ne,
}

impl NlCompare {
    /// Whether `left` and `right` are so related.
    pub fn holds(self, left: f64, right: f64) -> bool {
        match self {
            NlCompare::Lt => left < right,
            NlCompare::Le => left <= right,
            NlCompare::Eq => left == right,
            NlCompare::Ge => left >= right,
            NlCompare::Gt => left > right,
            NlCompare::Ne => left != right,
        }
    }
}

/// A condition of a `.nl` file. Others are named by their place in
/// [`ParsedNl::conditions`](crate::nl_parser::ParsedNl::conditions), and come before it.
#[derive(Debug, Clone, PartialEq)]
pub enum NlCondition {
    /// Always or never.
    Const(bool),
    /// A comparison of two numbers.
    Compare {
        /// The relation.
        op: NlCompare,
        /// Its left side.
        left: ExprId,
        /// Its right side.
        right: ExprId,
        /// The conditions that tie the columns of its sides to what they stand for. They
        /// hold wherever the comparison is made, and also where it is negated.
        defs: Vec<usize>,
    },
    /// The opposite.
    Not(usize),
    /// Each of them.
    All(Vec<usize>),
    /// At least one of them.
    Any(Vec<usize>),
}

/// What an expression of the file is.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Is {
    Number(ExprId),
    Condition(usize),
}

/// The value of an expression.
#[derive(Debug, Clone)]
pub(crate) struct Value {
    pub(crate) is: Is,
    /// The conditions that hold where the value is used. Only a number has some: those of a
    /// condition are in it.
    pub(crate) defs: Vec<usize>,
}

impl Value {
    pub(crate) fn number(id: ExprId) -> Value {
        Value {
            is: Is::Number(id),
            defs: Vec::new(),
        }
    }

    fn condition(id: usize) -> Value {
        Value {
            is: Is::Condition(id),
            defs: Vec::new(),
        }
    }
}

/// An operator on or of conditions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LogicOp {
    Compare(NlCompare),
    Not,
    /// `and`, as two operands or as a list.
    And {
        list: bool,
    },
    Or {
        list: bool,
    },
    /// Its condition, what follows from it, and what follows from its opposite.
    Implies,
    Iff,
    /// The number of the conditions that hold.
    Count,
    /// How many of the others are equal to the first.
    NumberOf,
    AllDiff,
    /// Two of them are equal.
    SomeSame,
    /// Its condition, and then the value where it holds and the one where it does not.
    If,
    /// `x - y * trunc(x / y)`, as the `fmod` of C.
    Rem,
}

impl LogicOp {
    /// The number of operands. `None` where it is on the line after the opcode.
    pub(crate) fn operands(self) -> Option<usize> {
        match self {
            LogicOp::Not => Some(1),
            LogicOp::Compare(_) | LogicOp::Iff | LogicOp::Rem => Some(2),
            LogicOp::And { list: false } | LogicOp::Or { list: false } => Some(2),
            LogicOp::Implies | LogicOp::If => Some(3),
            _ => None,
        }
    }

    /// Opcodes from `opcode.hd` of the ASL. Those that compare a count (`o62` to `o69`) have
    /// the number on the left and an `o59` on the right.
    pub(crate) fn of(opcode: i32) -> Option<LogicOp> {
        use LogicOp::{
            AllDiff, And, Compare, Count, If, Iff, Implies, Not, NumberOf, Or, Rem, SomeSame,
        };
        Some(match opcode {
            4 => Rem,
            20 => Or { list: false },
            21 => And { list: false },
            22 => Compare(NlCompare::Lt),
            23 => Compare(NlCompare::Le),
            24 => Compare(NlCompare::Eq),
            28 => Compare(NlCompare::Ge),
            29 => Compare(NlCompare::Gt),
            30 => Compare(NlCompare::Ne),
            34 => Not,
            35 => If,
            59 => Count,
            60 => NumberOf,
            // `atleast`, `atmost`, `exactly`, and the opposite of each.
            62 => Compare(NlCompare::Le),
            63 => Compare(NlCompare::Ge),
            66 => Compare(NlCompare::Eq),
            67 => Compare(NlCompare::Gt),
            68 => Compare(NlCompare::Lt),
            69 => Compare(NlCompare::Ne),
            70 => And { list: true },
            71 => Or { list: true },
            72 => Implies,
            73 => Iff,
            74 => AllDiff,
            75 => SomeSame,
            _ => return None,
        })
    }
}

/// The conditions of a file while it is read.
pub(crate) struct Conditions {
    pub(crate) nodes: Vec<NlCondition>,
    /// The type of each column, those of the file first.
    pub(crate) kinds: Vec<VarType>,
    /// Why a reader without conditions refuses the file.
    pub(crate) refusal: Option<NlParseError>,
}

impl Conditions {
    pub(crate) fn new(kinds: Vec<VarType>) -> Conditions {
        Conditions {
            nodes: Vec::new(),
            kinds,
            refusal: None,
        }
    }

    fn node(&mut self, node: NlCondition) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn all(&mut self, parts: Vec<usize>) -> usize {
        self.list(parts, true)
    }

    fn any(&mut self, parts: Vec<usize>) -> usize {
        self.list(parts, false)
    }

    /// `All` or `Any` of `parts`, those that are such a list themselves written out.
    fn list(&mut self, parts: Vec<usize>, all: bool) -> usize {
        let mut flat = Vec::with_capacity(parts.len());
        for part in parts {
            match &self.nodes[part] {
                NlCondition::Const(c) if *c == all => {}
                NlCondition::Const(_) => return part,
                NlCondition::All(inner) if all => flat.extend_from_slice(inner),
                NlCondition::Any(inner) if !all => flat.extend_from_slice(inner),
                _ => flat.push(part),
            }
        }
        match flat[..] {
            [] => self.node(NlCondition::Const(all)),
            [one] => one,
            _ if all => self.node(NlCondition::All(flat)),
            _ => self.node(NlCondition::Any(flat)),
        }
    }

    fn not(&mut self, of: usize) -> usize {
        match self.nodes[of] {
            NlCondition::Const(c) => self.node(NlCondition::Const(!c)),
            NlCondition::Not(inner) => inner,
            _ => self.node(NlCondition::Not(of)),
        }
    }

    fn compare(
        &mut self,
        arena: &ExprArena,
        op: NlCompare,
        left: ExprId,
        right: ExprId,
        mut defs: Vec<usize>,
    ) -> usize {
        if let (ExprNode::Constant(a), ExprNode::Constant(b)) = (arena.get(left), arena.get(right))
        {
            let holds = op.holds(*a, *b);
            return self.node(NlCondition::Const(holds));
        }
        defs.sort_unstable();
        defs.dedup();
        self.node(NlCondition::Compare {
            op,
            left,
            right,
            defs,
        })
    }

    /// `value` as a condition: a number is one that is not zero.
    pub(crate) fn condition(&mut self, arena: &mut ExprArena, value: Value) -> usize {
        match value.is {
            Is::Condition(c) => c,
            Is::Number(id) => {
                let zero = arena.intern(ExprNode::Constant(0.0));
                self.compare(arena, NlCompare::Ne, id, zero, value.defs)
            }
        }
    }

    /// `value` as a number: a condition is 1 where it holds and 0 where not.
    pub(crate) fn number(
        &mut self,
        arena: &mut ExprArena,
        value: Value,
    ) -> Result<(ExprId, Vec<usize>), NlParseError> {
        match value.is {
            Is::Number(id) => Ok((id, value.defs)),
            Is::Condition(c) => {
                let one = Value::number(arena.intern(ExprNode::Constant(1.0)));
                let zero = Value::number(arena.intern(ExprNode::Constant(0.0)));
                let value = self.either(arena, c, one, zero)?;
                self.number(arena, value)
            }
        }
    }

    /// A column more.
    fn column(&mut self, arena: &mut ExprArena, kind: VarType) -> ExprId {
        let index = self.kinds.len();
        self.kinds.push(kind);
        arena.add(ExprNode::Variable {
            name: format!("x{index}"),
            index,
            size: 1,
            shape: vec![],
        })
    }

    fn integral(&self, arena: &ExprArena, id: ExprId) -> bool {
        is_integral(arena, id, &|j| self.kinds[j] != VarType::Continuous)
    }

    /// `then` where `condition` holds and `otherwise` where not. Each of them is evaluated
    /// in its own case only, such as the logarithm in `if x > 0 then log(x) else 0`.
    fn either(
        &mut self,
        arena: &mut ExprArena,
        condition: usize,
        then: Value,
        otherwise: Value,
    ) -> Result<Value, NlParseError> {
        if let NlCondition::Const(holds) = self.nodes[condition] {
            return Ok(if holds { then } else { otherwise });
        }
        let (a, a_defs) = self.number(arena, then)?;
        let (b, b_defs) = self.number(arena, otherwise)?;
        let constant = |id: ExprId| match arena.get(id) {
            ExprNode::Constant(v) => Some(*v),
            _ => None,
        };
        let kind = match (constant(a), constant(b)) {
            (Some(a), Some(b)) if (a == 0.0 && b == 1.0) || (a == 1.0 && b == 0.0) => {
                VarType::Binary
            }
            _ if self.integral(arena, a) && self.integral(arena, b) => VarType::Integer,
            _ => VarType::Continuous,
        };
        self.refusal.get_or_insert(NlParseError::UnsupportedOpcode {
            name: "if",
            opcode: 35,
        });
        let value = self.column(arena, kind);
        let mut cases = Vec::with_capacity(2);
        let other = self.not(condition);
        for (condition, mut parts, of) in [(condition, a_defs, a), (other, b_defs, b)] {
            parts.insert(0, condition);
            parts.push(self.compare(arena, NlCompare::Eq, value, of, Vec::new()));
            cases.push(self.all(parts));
        }
        let def = self.any(cases);
        Ok(Value {
            is: Is::Number(value),
            defs: vec![def],
        })
    }

    /// The remainder of `x` by `y`: of the sign of `x`, and nearer to zero than `y`.
    fn remainder(
        &mut self,
        arena: &mut ExprArena,
        x: ExprId,
        y: ExprId,
        defs: Vec<usize>,
    ) -> Value {
        if let (ExprNode::Constant(a), ExprNode::Constant(b)) = (arena.get(x), arena.get(y)) {
            let rest = a % b;
            if rest.is_finite() {
                return Value::number(arena.intern(ExprNode::Constant(rest)));
            }
        }
        self.refusal.get_or_insert(NlParseError::UnsupportedOpcode {
            name: "rem",
            opcode: 4,
        });
        let kind = match self.integral(arena, x) && self.integral(arena, y) {
            true => VarType::Integer,
            false => VarType::Continuous,
        };
        let quotient = self.column(arena, VarType::Integer);
        let rest = self.column(arena, kind);
        let zero = arena.intern(ExprNode::Constant(0.0));
        let size = match arena.get(y) {
            ExprNode::Constant(v) => ExprNode::Constant(v.abs()),
            _ => ExprNode::FunctionCall {
                func: MathFunc::Abs,
                args: vec![y],
            },
        };
        let size = arena.intern(size);
        let mut binary = |op, left, right| arena.intern(ExprNode::BinaryOp { op, left, right });
        let product = binary(BinOp::Mul, y, quotient);
        let whole = binary(BinOp::Add, rest, product);
        let above = binary(BinOp::Sub, size, rest);
        let below = binary(BinOp::Add, size, rest);
        let mut parts = defs;
        let none = Vec::new;
        parts.push(self.compare(arena, NlCompare::Eq, x, whole, none()));
        let mut cases = Vec::with_capacity(2);
        for (side, room) in [(NlCompare::Ge, above), (NlCompare::Le, below)] {
            let case = vec![
                self.compare(arena, side, x, zero, none()),
                self.compare(arena, side, rest, zero, none()),
                self.compare(arena, NlCompare::Gt, room, zero, none()),
            ];
            cases.push(self.all(case));
        }
        parts.push(self.any(cases));
        Value {
            is: Is::Number(rest),
            defs: vec![self.all(parts)],
        }
    }

    /// How many of `conditions` hold.
    fn count(
        &mut self,
        arena: &mut ExprArena,
        conditions: Vec<usize>,
    ) -> Result<Value, NlParseError> {
        let mut terms = Vec::with_capacity(conditions.len());
        let mut defs = Vec::new();
        for condition in conditions {
            let (term, of_term) = self.number(arena, Value::condition(condition))?;
            terms.push(term);
            defs.extend(of_term);
        }
        Ok(Value {
            is: Is::Number(arena.intern(ExprNode::SumOver { terms })),
            defs,
        })
    }

    /// Two of `args` compared by `op`, for each two.
    fn pairs(
        &mut self,
        arena: &mut ExprArena,
        op: NlCompare,
        args: Vec<Value>,
    ) -> Result<Vec<usize>, NlParseError> {
        if args.len() > MAX_ALL_PAIRS {
            return Err(NlParseError::Parse(format!(
                "{} operands that are all compared with each other: at most {MAX_ALL_PAIRS} are \
                 read",
                args.len()
            )));
        }
        let numbers: Vec<(ExprId, Vec<usize>)> = (args.into_iter())
            .map(|v| self.number(arena, v))
            .collect::<Result<_, _>>()?;
        let mut out = Vec::new();
        for (k, (a, a_defs)) in numbers.iter().enumerate() {
            for (b, b_defs) in &numbers[..k] {
                let defs = [&a_defs[..], &b_defs[..]].concat();
                out.push(self.compare(arena, op, *b, *a, defs));
            }
        }
        Ok(out)
    }

    pub(crate) fn build(
        &mut self,
        op: LogicOp,
        args: Vec<Value>,
        arena: &mut ExprArena,
    ) -> Result<Value, NlParseError> {
        let condition = match op {
            LogicOp::Compare(_) | LogicOp::Rem => {
                let mut sides = args.into_iter();
                let mut next = || {
                    let side = sides.next().expect("two operands");
                    self.number(arena, side)
                };
                let (left, mut defs) = next()?;
                let (right, more) = next()?;
                defs.extend(more);
                match op {
                    LogicOp::Compare(op) => self.compare(arena, op, left, right, defs),
                    _ => return Ok(self.remainder(arena, left, right, defs)),
                }
            }
            LogicOp::If => {
                let mut args = args.into_iter();
                let mut next = || args.next().expect("three operands");
                let (condition, then, otherwise) = (next(), next(), next());
                let condition = self.condition(arena, condition);
                return self.either(arena, condition, then, otherwise);
            }
            LogicOp::NumberOf => {
                let mut args = args.into_iter();
                let first = args.next().expect("a list is not empty");
                let (value, defs) = self.number(arena, first)?;
                let mut equal = Vec::new();
                for other in args {
                    let (other, mut of_other) = self.number(arena, other)?;
                    of_other.extend_from_slice(&defs);
                    equal.push(self.compare(arena, NlCompare::Eq, other, value, of_other));
                }
                return self.count(arena, equal);
            }
            LogicOp::AllDiff => {
                let pairs = self.pairs(arena, NlCompare::Ne, args)?;
                self.all(pairs)
            }
            LogicOp::SomeSame => {
                let pairs = self.pairs(arena, NlCompare::Eq, args)?;
                self.any(pairs)
            }
            _ => {
                let parts: Vec<usize> = (args.into_iter())
                    .map(|v| self.condition(arena, v))
                    .collect();
                match op {
                    LogicOp::Not => self.not(parts[0]),
                    LogicOp::And { .. } => self.all(parts),
                    LogicOp::Or { .. } => self.any(parts),
                    LogicOp::Count => return self.count(arena, parts),
                    // `(not c or a) and (c or b)`
                    LogicOp::Implies => self.choice(parts[0], parts[1], parts[2]),
                    _ => {
                        let other = self.not(parts[1]);
                        self.choice(parts[0], parts[1], other)
                    }
                }
            }
        };
        Ok(Value::condition(condition))
    }

    /// `then` where `condition` holds and `otherwise` where not.
    fn choice(&mut self, condition: usize, then: usize, otherwise: usize) -> usize {
        let other = self.not(condition);
        let parts = vec![
            self.any(vec![other, then]),
            self.any(vec![condition, otherwise]),
        ];
        self.all(parts)
    }

    /// An error where the conditions are nested too deep to walk.
    pub(crate) fn check_depth(&self) -> Result<(), NlParseError> {
        let mut depth: Vec<usize> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let inner = match node {
                NlCondition::Const(_) => &[][..],
                NlCondition::Not(inner) => std::slice::from_ref(inner),
                NlCondition::Compare { defs: inner, .. }
                | NlCondition::All(inner)
                | NlCondition::Any(inner) => inner,
            };
            let deepest = inner.iter().map(|&k| depth[k] + 1).max().unwrap_or(0);
            if deepest > MAX_DEPTH {
                return Err(NlParseError::Parse(format!(
                    "conditions nested more than {MAX_DEPTH} deep"
                )));
            }
            depth.push(deepest);
        }
        Ok(())
    }
}

/// Whether `id` is an integer at every point with an integer value for each variable that is `whole`.
pub fn is_integral(arena: &ExprArena, id: ExprId, whole: &dyn Fn(usize) -> bool) -> bool {
    let mut stack = vec![id];
    // Shared parts are walked again: no longer than a row is worth.
    let mut steps = 0;
    while let Some(id) = stack.pop() {
        steps += 1;
        let fine = steps <= 10_000
            && match arena.get(id) {
                ExprNode::Constant(v) => v.fract() == 0.0 && v.abs() < 1e15,
                ExprNode::Variable { index, .. } => whole(*index),
                ExprNode::BinaryOp {
                    op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                    left,
                    right,
                } => {
                    stack.extend([*left, *right]);
                    true
                }
                ExprNode::UnaryOp {
                    op: UnOp::Neg | UnOp::Abs,
                    operand,
                } => {
                    stack.push(*operand);
                    true
                }
                ExprNode::SumOver { terms } => {
                    stack.extend_from_slice(terms);
                    true
                }
                ExprNode::FunctionCall {
                    func: MathFunc::Min | MathFunc::Max | MathFunc::Abs,
                    args,
                } => {
                    stack.extend_from_slice(args);
                    true
                }
                _ => false,
            };
        if !fine {
            return false;
        }
    }
    true
}
