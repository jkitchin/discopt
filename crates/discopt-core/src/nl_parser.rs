//! .nl file parser — reads AMPL .nl (text) format into [`ModelRepr`].
//!
//! Supports the text-mode .nl format produced by AMPL with `option nl_comments 0;`.
//! Parses the header, expression DAG segments (C, O), variable/constraint bounds
//! (b, r), linear Jacobian/gradient terms (J, G), and initial point (x).
//!
//! # Constraint numbering (C-12)
//!
//! A range constraint `l <= body <= u` is split into two [`ConstraintRepr`] rows
//! (`body >= l` and `body <= u`), and any constraint with two finite bounds not
//! flagged as an explicit range is likewise split. As a result, the index of a
//! constraint in [`ModelRepr::constraints`] does **not** in general equal its
//! original row index in the source `.nl` file: every split shifts all subsequent
//! constraints by one. The model is internally self-consistent — bodies, senses,
//! and RHS values are correct — so nothing in the current solver path depends on
//! source-index alignment. This note exists because any *future* feature that maps
//! results back to source rows by index (e.g. AMPL constraint duals, `.sol`
//! suffixes, or a round-trip writer) must first thread a `source_row` field through
//! `ConstraintRepr` at each split site here, rather than assuming a 1:1 mapping.
//! Tracked as correctness-issue C-12 (P3, hygiene — no current mis-certification).
//!
//! # Example
//! ```
//! use discopt_core::nl_parser::parse_nl;
//! let nl = "g3 1 1 0\n 2 1 1 0 0\n 0 0\n 0 0 0\n 0 0 0\n 0 0 0 1\n 0 0\n 2 2\n 0 0\n 0 0 0 0 0\nO0 0\nn0\nC0\nn0\nx2\n0 0\n1 0\nr\n1 10\nb\n0 0 10\n0 0 10\nk1\n1\nJ0 2\n0 1\n1 1\nG0 2\n0 2\n1 3\n";
//! let model = parse_nl(nl).unwrap();
//! assert_eq!(model.n_vars, 2);
//! ```

use crate::expr::{
    BinOp, ComplementarityRepr, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode,
    MathFunc, ModelRepr, ObjectiveSense, UnOp, VarInfo, VarType,
};
use crate::nl_conditions::{Conditions, Is, LogicOp, NlCondition, Value};
use crate::operator::OperatorId;
use std::collections::BTreeMap;
use std::fmt;

// ─────────────────────────────────────────────────────────────
// Error type
// ─────────────────────────────────────────────────────────────

/// Errors arising during .nl file parsing.
#[derive(Debug)]
pub enum NlParseError {
    /// Unexpected end of input.
    UnexpectedEof,
    /// Invalid or unrecognised header.
    InvalidHeader(String),
    /// An expression opcode was not recognised.
    UnknownOpcode(i32),
    /// A recognised opcode maps to an operator that has no sound representation
    /// in the IR (e.g. floor/ceil/round/trunc/intdiv). Carries the operator name
    /// and the numeric opcode. We refuse loudly rather than silently substituting
    /// a different operator (identity / real division), which would solve a
    /// different problem than the user posed. See correctness issue C-5.
    UnsupportedOpcode {
        /// Human-readable operator name (e.g. "floor").
        name: &'static str,
        /// The numeric .nl opcode (e.g. 13 for `o13`).
        opcode: i32,
    },
    /// An expression calls an AMPL external (imported) function. Its code is in a library
    /// outside the file, so there is nothing here to bound or to differentiate (#3031).
    ExternalFunction {
        /// The name the file declares it by, if it does.
        name: Option<String>,
        /// Its number in the file (e.g. 0 for `f0`).
        index: usize,
    },
    /// The file uses the binary (`b`) .nl encoding, which is not supported.
    BinaryUnsupported,
    /// General parse error with a human-readable message.
    Parse(String),
}

impl fmt::Display for NlParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NlParseError::UnexpectedEof => write!(f, "unexpected end of .nl input"),
            NlParseError::InvalidHeader(msg) => write!(f, "invalid .nl header: {msg}"),
            NlParseError::UnknownOpcode(op) => write!(f, "unknown .nl opcode: o{op}"),
            NlParseError::UnsupportedOpcode { name, opcode } => write!(
                f,
                "unsupported .nl operator '{name}' (opcode o{opcode}): this operator has no \
                 sound representation in the solver IR. Parsing is refused rather than \
                 silently substituting a different operator (e.g. identity or real division), \
                 which would solve a different problem than the one posed. Reformulate the \
                 model without '{name}', or file a feature request for real IR + relaxation \
                 support for it."
            ),
            NlParseError::ExternalFunction { name, index } => {
                write!(
                    f,
                    "AMPL external functions are not supported: the model calls "
                )?;
                match name {
                    Some(name) => write!(f, "'{name}' (f{index})")?,
                    None => write!(f, "f{index}")?,
                }
                write!(
                    f,
                    ", whose code is outside the .nl file, where the solver can neither bound nor \
                     differentiate it. Write the function as an algebraic expression, or build the \
                     model in Python with a `dm.external` block."
                )
            }
            NlParseError::BinaryUnsupported => write!(
                f,
                "binary .nl format not supported: file uses the binary ('b') encoding, \
                 but only the text/ASCII ('g') format is supported. Re-export the model \
                 in text .nl format (e.g. AMPL `write g<stub>;` rather than `write b<stub>;`)"
            ),
            NlParseError::Parse(msg) => write!(f, ".nl parse error: {msg}"),
        }
    }
}

impl std::error::Error for NlParseError {}

// ─────────────────────────────────────────────────────────────
// Header
// ─────────────────────────────────────────────────────────────

/// Parsed .nl file header (the first 10 lines).
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct NlHeader {
    n_vars: usize,
    n_constraints: usize,
    n_objectives: usize,
    n_ranges: usize,
    n_eqns: usize,
    n_nonlinear_constraints: usize,
    n_nonlinear_objectives: usize,
    // Line 4: nonlinear var counts
    n_nl_vars_in_cons: usize,
    n_nl_vars_in_objs: usize,
    n_nl_vars_in_both: usize,
    // Line 6: discrete var counts
    n_linear_binary_vars: usize,
    n_linear_integer_vars: usize,
    n_nl_integer_vars_in_cons: usize,
    n_nl_integer_vars_in_objs: usize,
    n_nl_integer_vars_in_both: usize,
    // Line 7: sparsity
    n_nonzeros_jacobian: usize,
    n_nonzeros_obj_gradient: usize,
    n_logical: usize,
    // Line 9: common expressions
    n_common_exprs_b_c: usize,
    n_common_exprs_c1: usize,
    n_common_exprs_o1: usize,
    n_common_exprs_c2: usize,
    n_common_exprs_o2: usize,
}

// ─────────────────────────────────────────────────────────────
// Line iterator helper
// ─────────────────────────────────────────────────────────────

struct LineReader<'a> {
    lines: Vec<&'a str>,
    pos: usize,
}

impl<'a> LineReader<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            lines: input.lines().map(without_comment).collect(),
            pos: 0,
        }
    }

    fn next_line(&mut self) -> Result<&'a str, NlParseError> {
        if self.pos >= self.lines.len() {
            return Err(NlParseError::UnexpectedEof);
        }
        let line = self.lines[self.pos];
        self.pos += 1;
        Ok(line)
    }

    fn has_more(&self) -> bool {
        self.pos < self.lines.len()
    }

    /// How many lines are to follow, by the count `s` of the file. Not more than there are:
    /// a count is also what gets allocated.
    fn count(&self, s: &str) -> Result<usize, NlParseError> {
        let (count, left) = (parse_usize(s)?, self.lines.len() - self.pos);
        if count > left {
            return Err(NlParseError::Parse(format!(
                "{count} entries announced and {left} lines left: the file is cut short or damaged"
            )));
        }
        Ok(count)
    }

    /// The name of the external function `index`, wherever in the file its segment
    /// `F<index> <type> <arguments> <name>` is.
    fn function_name(&self, index: usize) -> Option<String> {
        self.lines.iter().find_map(|line| {
            let mut parts = line.strip_prefix('F')?.split_whitespace();
            let declared = parts.next()?.parse::<usize>().ok()?;
            (declared == index).then(|| parts.nth(2))?.map(String::from)
        })
    }

    /// `count` lines of an index below `end` and a number, the entries of `what`.
    fn pairs(
        &mut self,
        count: usize,
        end: usize,
        what: &str,
    ) -> Result<Vec<(usize, f64)>, NlParseError> {
        (0..count)
            .map(|_| {
                let line = self.next_line()?;
                let [index, value] = split_ws(line)[..] else {
                    return Err(malformed(what, line));
                };
                Ok((parse_index(index, end, what)?, parse_finite(value)?))
            })
            .collect()
    }
}

/// `line` up to a comment, which AMPL and Pyomo write on request.
fn without_comment(line: &str) -> &str {
    let starts = |&(at, _): &(usize, &str)| {
        (line[..at].chars().next_back()).is_none_or(|before| before.is_whitespace())
    };
    let at = line.match_indices('#').find(starts);
    at.map_or(line, |(at, _)| &line[..at])
}

fn malformed(what: &str, line: &str) -> NlParseError {
    NlParseError::Parse(format!("{what}: malformed line '{line}'"))
}

// ─────────────────────────────────────────────────────────────
// Parsing helpers
// ─────────────────────────────────────────────────────────────

fn parse_usize(s: &str) -> Result<usize, NlParseError> {
    s.trim()
        .parse::<usize>()
        .map_err(|_| NlParseError::Parse(format!("expected usize, got '{s}'")))
}

fn parse_i32(s: &str) -> Result<i32, NlParseError> {
    s.trim()
        .parse::<i32>()
        .map_err(|_| NlParseError::Parse(format!("expected i32, got '{s}'")))
}

/// A number or an infinity.
fn parse_f64(s: &str) -> Result<f64, NlParseError> {
    match s.trim().parse::<f64>() {
        Ok(v) if !v.is_nan() => Ok(v),
        _ => Err(NlParseError::Parse(format!("expected f64, got '{s}'"))),
    }
}

fn parse_finite(s: &str) -> Result<f64, NlParseError> {
    match parse_f64(s)? {
        v if v.is_finite() => Ok(v),
        _ => Err(NlParseError::Parse(format!(
            "'{s}' where a finite number is needed"
        ))),
    }
}

fn parse_index(s: &str, end: usize, what: &str) -> Result<usize, NlParseError> {
    match parse_usize(s)? {
        index if index < end => Ok(index),
        index => Err(NlParseError::Parse(format!(
            "{what}: index {index} out of range, there are {end}"
        ))),
    }
}

fn split_ws(line: &str) -> Vec<&str> {
    line.split_whitespace().collect()
}

// ─────────────────────────────────────────────────────────────
// Header parsing
// ─────────────────────────────────────────────────────────────

fn parse_header(reader: &mut LineReader<'_>) -> Result<NlHeader, NlParseError> {
    // Line 0: "g3 1 1 0" or similar. The leading char selects the encoding of
    // the file body: 'g' = text/ASCII, 'b' = binary. Only text is supported.
    let line0 = reader.next_line()?;
    let l0 = line0.trim();
    if l0.starts_with('b') {
        return Err(NlParseError::BinaryUnsupported);
    }
    if !l0.starts_with('g') {
        return Err(NlParseError::InvalidHeader(format!(
            "expected 'g' (text) prefix, got: {l0}"
        )));
    }

    // Line 1: n_vars n_constraints n_objectives n_ranges n_eqns
    let l1 = reader.next_line()?;
    let t1 = split_ws(l1);
    if t1.len() < 5 {
        return Err(NlParseError::InvalidHeader(format!(
            "line 1 needs 5 values, got: {l1}"
        )));
    }
    let n_vars = parse_usize(t1[0])?;
    let n_constraints = parse_usize(t1[1])?;
    let n_objectives = parse_usize(t1[2])?;
    let n_ranges = parse_usize(t1[3])?;
    let n_eqns = parse_usize(t1[4])?;
    let n_logical = t1.get(5).map_or(Ok(0), |n| parse_usize(n))?;

    // Line 2: n_nonlinear_constraints n_nonlinear_objectives
    let l2 = reader.next_line()?;
    let t2 = split_ws(l2);
    let n_nonlinear_constraints = if !t2.is_empty() {
        parse_usize(t2[0])?
    } else {
        0
    };
    let n_nonlinear_objectives = if t2.len() >= 2 {
        parse_usize(t2[1])?
    } else {
        0
    };

    // Line 3: network constraints (ignored)
    let _l3 = reader.next_line()?;

    // Line 4: nonlinear var counts
    let l4 = reader.next_line()?;
    let t4 = split_ws(l4);
    let n_nl_vars_in_cons = if !t4.is_empty() {
        parse_usize(t4[0])?
    } else {
        0
    };
    let n_nl_vars_in_objs = if t4.len() >= 2 {
        parse_usize(t4[1])?
    } else {
        0
    };
    let n_nl_vars_in_both = if t4.len() >= 3 {
        parse_usize(t4[2])?
    } else {
        0
    };

    // Line 5: flags (ignored)
    let _l5 = reader.next_line()?;

    // Line 6: discrete vars — can be 2, 3, or 5 values
    let l6 = reader.next_line()?;
    let t6 = split_ws(l6);
    let n_linear_binary_vars = if !t6.is_empty() {
        parse_usize(t6[0])?
    } else {
        0
    };
    let n_linear_integer_vars = if t6.len() >= 2 {
        parse_usize(t6[1])?
    } else {
        0
    };
    let n_nl_integer_vars_in_both = if t6.len() >= 3 {
        parse_usize(t6[2])?
    } else {
        0
    };
    let n_nl_integer_vars_in_cons = if t6.len() >= 4 {
        parse_usize(t6[3])?
    } else {
        0
    };
    let n_nl_integer_vars_in_objs = if t6.len() >= 5 {
        parse_usize(t6[4])?
    } else {
        0
    };

    // Line 7: sparsity
    let l7 = reader.next_line()?;
    let t7 = split_ws(l7);
    let n_nonzeros_jacobian = if !t7.is_empty() {
        parse_usize(t7[0])?
    } else {
        0
    };
    let n_nonzeros_obj_gradient = if t7.len() >= 2 {
        parse_usize(t7[1])?
    } else {
        0
    };

    // Line 8: max name lengths (ignored)
    let _l8 = reader.next_line()?;

    // Line 9: common expressions
    let l9 = reader.next_line()?;
    let t9 = split_ws(l9);
    let n_common_exprs_b_c = if !t9.is_empty() {
        parse_usize(t9[0])?
    } else {
        0
    };
    let n_common_exprs_c1 = if t9.len() >= 2 {
        parse_usize(t9[1])?
    } else {
        0
    };
    let n_common_exprs_o1 = if t9.len() >= 3 {
        parse_usize(t9[2])?
    } else {
        0
    };
    let n_common_exprs_c2 = if t9.len() >= 4 {
        parse_usize(t9[3])?
    } else {
        0
    };
    let n_common_exprs_o2 = if t9.len() >= 5 {
        parse_usize(t9[4])?
    } else {
        0
    };

    Ok(NlHeader {
        n_vars,
        n_constraints,
        n_objectives,
        n_ranges,
        n_eqns,
        n_nonlinear_constraints,
        n_nonlinear_objectives,
        n_nl_vars_in_cons,
        n_nl_vars_in_objs,
        n_nl_vars_in_both,
        n_linear_binary_vars,
        n_linear_integer_vars,
        n_nl_integer_vars_in_cons,
        n_nl_integer_vars_in_objs,
        n_nl_integer_vars_in_both,
        n_nonzeros_jacobian,
        n_nonzeros_obj_gradient,
        n_logical,
        n_common_exprs_b_c,
        n_common_exprs_c1,
        n_common_exprs_o1,
        n_common_exprs_c2,
        n_common_exprs_o2,
    })
}

// ─────────────────────────────────────────────────────────────
// Expression DAG parsing
// ─────────────────────────────────────────────────────────────

/// What an opcode builds from its operands.
#[derive(Clone, Copy)]
enum Operator {
    Unary(UnOp),
    Binary(BinOp),
    /// `base ^ 2`, the 2 not written.
    Square,
    Call(MathFunc),
    /// The least or greatest of a list. `Min` and `Max` of the IR are binary: a list is a
    /// tree of them that leans left.
    Fold(MathFunc),
    Sum,
    /// One that the IR has no node for. See [`Conditions`].
    Logic(LogicOp),
}

impl Operator {
    /// The number of operands. `None` where it is on the line after the opcode.
    fn operands(self) -> Option<usize> {
        match self {
            Operator::Unary(_) | Operator::Square | Operator::Call(_) => Some(1),
            Operator::Binary(_) => Some(2),
            Operator::Logic(op) => op.operands(),
            Operator::Fold(_) | Operator::Sum => None,
        }
    }

    /// Opcodes from Gay, "Writing .nl Files", 2005, Table 4; o76 to o78 as in Couenne's
    /// nl2e.cpp (OP1POW, OP2POW, OPCPOW).
    fn of(opcode: i32) -> Result<Operator, NlParseError> {
        use Operator::{Binary, Call, Fold, Logic, Square, Sum, Unary};
        if let Some(op) = LogicOp::of(opcode) {
            return Ok(Logic(op));
        }
        let refused = |name| Err(NlParseError::UnsupportedOpcode { name, opcode });
        // No sound form in the IR: refused, and not replaced by another operator.
        Ok(match opcode {
            0 => Binary(BinOp::Add),
            1 => Binary(BinOp::Sub),
            2 => Binary(BinOp::Mul),
            3 => Binary(BinOp::Div),
            5 | 76 | 78 => Binary(BinOp::Pow),
            11 => Fold(MathFunc::Min),
            12 => Fold(MathFunc::Max),
            13 => return refused("floor"),
            14 => return refused("ceil"),
            15 => Call(MathFunc::Abs),
            16 => Unary(UnOp::Neg),
            37 => Call(MathFunc::Tanh),
            38 => Call(MathFunc::Tan),
            39 => Call(MathFunc::Sqrt),
            40 => Call(MathFunc::Sinh),
            41 => Call(MathFunc::Sin),
            42 => Call(MathFunc::Log10),
            43 => Call(MathFunc::Log),
            44 => Call(MathFunc::Exp),
            45 => Call(MathFunc::Cosh),
            46 => Call(MathFunc::Cos),
            47 => Call(MathFunc::Atanh),
            48 => return refused("atan2"),
            49 => Call(MathFunc::Atan),
            50 => Call(MathFunc::Asinh),
            51 => Call(MathFunc::Asin),
            52 => Call(MathFunc::Acosh),
            53 => Call(MathFunc::Acos),
            54 => Sum,
            55 => return refused("intdiv"),
            57 => return refused("round"),
            58 => return refused("trunc"),
            61 => return refused("numberof of strings"),
            64 => return refused("piecewise-linear term"),
            65 => return refused("if of strings"),
            77 => Square,
            _ => return Err(NlParseError::UnknownOpcode(opcode)),
        })
    }

    fn build(self, args: Vec<ExprId>, arena: &mut ExprArena) -> ExprId {
        let node = match self {
            Operator::Unary(op) => ExprNode::UnaryOp {
                op,
                operand: args[0],
            },
            Operator::Binary(op) => ExprNode::BinaryOp {
                op,
                left: args[0],
                right: args[1],
            },
            Operator::Square => ExprNode::BinaryOp {
                op: BinOp::Pow,
                left: args[0],
                right: arena.intern(ExprNode::Constant(2.0)),
            },
            Operator::Call(func) => ExprNode::FunctionCall { func, args },
            Operator::Fold(_) => return args[0],
            Operator::Sum => ExprNode::SumOver { terms: args },
            Operator::Logic(_) => unreachable!("built by `Conditions`"),
        };
        arena.intern(node)
    }
}

/// What the expressions of a file are built of, besides the arena.
struct Names<'a> {
    /// The value of each `v`: the variables and then the defined ones.
    vars: Vec<Value>,
    /// The functions of the `F` segments.
    functions: BTreeMap<usize, String>,
    /// Those that the caller has.
    known: &'a [(&'a str, OperatorId)],
    conditions: Conditions,
}

impl Names<'_> {
    /// The operator of a call `f<index> <count>`. Only the caller can have the values of an
    /// imported function, whose code is in a library outside the file.
    fn call(&self, line: &str, reader: &LineReader<'_>) -> Result<Operator, NlParseError> {
        let [index, count] = split_ws(&line[1..])[..] else {
            return Err(malformed("call of a function", line));
        };
        let (index, count) = (parse_usize(index)?, parse_usize(count)?);
        // Its segment is before the first call in the files of the ASL, but need not be.
        let declared = self.functions.get(&index).cloned();
        let name = declared.or_else(|| reader.function_name(index));
        let known = (self.known.iter()).find(|(known, _)| Some(*known) == name.as_deref());
        match known {
            Some((_, id)) if count == 1 => Ok(Operator::Call(MathFunc::Custom(*id))),
            Some((name, _)) => Err(NlParseError::Parse(format!(
                "the file calls the imported function '{name}' with {count} arguments, and only \
                 1 is supported"
            ))),
            None => Err(NlParseError::ExternalFunction { name, index }),
        }
    }
}

/// Parse one expression from the opcode stream: reads lines from `reader`, inserts nodes
/// into `arena` and returns the root. The operators that are open are on a list and not on
/// the call stack, which a deep expression overflows.
fn parse_expr(
    reader: &mut LineReader<'_>,
    arena: &mut ExprArena,
    names: &mut Names<'_>,
) -> Result<Value, NlParseError> {
    // Each with the number of operands to come and those read.
    let mut open: Vec<(Operator, usize, Vec<Value>)> = Vec::new();
    loop {
        let line = reader.next_line()?.trim();
        let mut value = if let Some(rest) = line.strip_prefix('n') {
            Value::number(arena.intern(ExprNode::Constant(parse_finite(rest)?)))
        } else if let Some(rest) = line.strip_prefix(['s', 'l']) {
            // An integer constant of 16 or 32 bits, which the ASL reads in a text file too.
            let v = parse_i32(rest)?;
            if line.starts_with('s') && i16::try_from(v).is_err() {
                return Err(NlParseError::Parse(format!("'{line}' is not 16 bits")));
            }
            Value::number(arena.intern(ExprNode::Constant(f64::from(v))))
        } else if let Some(rest) = line.strip_prefix('v') {
            names.vars[parse_index(rest, names.vars.len(), "a variable of an expression")?].clone()
        } else if line.starts_with(['o', 'f']) {
            let operator = match line.strip_prefix('o') {
                Some(opcode) => Operator::of(parse_i32(opcode)?)?,
                None => names.call(line, reader)?,
            };
            let count = match operator.operands() {
                Some(count) => count,
                None => {
                    let line = reader.next_line()?;
                    reader.count(line)?
                }
            };
            if count > 0 {
                open.push((operator, count, Vec::with_capacity(count)));
                continue;
            }
            if !matches!(operator, Operator::Sum) {
                return Err(NlParseError::Parse(format!(
                    "a list ({line}) with zero arguments"
                )));
            }
            Value::number(operator.build(Vec::new(), arena))
        } else {
            return Err(NlParseError::Parse(format!(
                "unexpected expression line: '{line}'"
            )));
        };
        // `value` may be the last operand of the operator it is in, and that one of the next.
        loop {
            let Some((operator, left, args)) = open.last_mut() else {
                return Ok(value);
            };
            match (operator, &mut args[..]) {
                (&mut Operator::Fold(func), [acc]) => {
                    let both = [acc.clone(), value];
                    *acc = numeric(both, arena, &mut names.conditions, |args, arena| {
                        arena.intern(ExprNode::FunctionCall { func, args })
                    })?;
                }
                _ => args.push(value),
            }
            *left -= 1;
            if *left > 0 {
                break;
            }
            let (operator, _, args) = open.pop().expect("just seen");
            value = match operator {
                Operator::Logic(op) => names.conditions.build(op, args, arena)?,
                _ => numeric(args, arena, &mut names.conditions, |args, arena| {
                    operator.build(args, arena)
                })?,
            };
        }
    }
}

/// What `build` makes of `args` as numbers.
fn numeric(
    args: impl IntoIterator<Item = Value>,
    arena: &mut ExprArena,
    conditions: &mut Conditions,
    build: impl FnOnce(Vec<ExprId>, &mut ExprArena) -> ExprId,
) -> Result<Value, NlParseError> {
    let mut numbers = Vec::new();
    let mut defs = Vec::new();
    for arg in args {
        let (number, of_arg) = conditions.number(arena, arg)?;
        numbers.push(number);
        defs.extend(of_arg);
    }
    Ok(Value {
        is: Is::Number(build(numbers, arena)),
        defs,
    })
}

fn logical_constraint() -> NlParseError {
    NlParseError::Parse(
        "the file has logical constraints (`L` segments), which this reader does not support; \
         without them it would be another model"
            .to_string(),
    )
}

// ─────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────

/// Parse a text-mode .nl file and produce a [`ModelRepr`].
///
/// The input should be the full text content of an .nl file (not binary).
/// Complementarity (type-5) rows are recovered but discarded here; use
/// [`parse_nl_with_complementarity`] to also receive the recovered pairs.
pub fn parse_nl(content: &str) -> Result<ModelRepr, NlParseError> {
    parse_nl_full(content)?.plain().map(|parsed| parsed.model)
}

/// Everything a text-mode `.nl` file carries, including the parts that are
/// deliberately **not** fields of [`ModelRepr`].
///
/// `ModelRepr` is the input to every presolve transform, and those transforms
/// remove, fix and reindex columns. Data indexed *by column* — the `x` segment's
/// starting point — would therefore be silently invalidated by any of them, so
/// it rides alongside the model rather than inside it and cannot be carried
/// through a transform by accident (the same reason `complementarities` lives
/// out here; see `ModelRepr`'s own note).
pub struct ParsedNl {
    /// The model itself.
    pub model: ModelRepr,
    /// Complementarity (type-5) relations recovered from the `r` segment. Their
    /// `body` ids reference `model.arena`.
    pub complementarities: Vec<ComplementarityRepr>,
    /// `(column, value)` pairs from the `x` segment, sorted by column with one
    /// entry per column. Sparse on purpose: the segment is a *partial* map (AMPL
    /// writes `x2` for a 5-column problem in `ex1221.nl`), and a dense vector
    /// cannot tell "starting value 0.0" from "no starting value". Empty when the
    /// file has no `x` segment.
    pub initial_point: Vec<(usize, f64)>,
    /// Every `S` (suffix) segment, in file order (#1921). Kept verbatim and
    /// indexed by the file's own numbering (column / row / objective), for the
    /// same reason as `initial_point`: the indices are invalidated by any
    /// presolve transform, so they ride alongside the model. The caller decides
    /// which suffixes it interprets — and must refuse the ones that change the
    /// model's meaning but that it does not interpret (e.g. SOS sets), rather
    /// than reading past them.
    pub suffixes: Vec<NlSuffix>,
    /// The conditions of the file, each after those it is made of.
    pub conditions: Vec<NlCondition>,
    /// The places in `conditions` of those that must hold: the logical constraints (`L`
    /// segments), and what ties the columns past `own_vars` to what they stand for.
    /// `model` without them is a relaxation of the file.
    pub hold: Vec<usize>,
    /// The number of variables of the file. Further columns of `model` are the values of
    /// expressions with a condition.
    pub own_vars: usize,
    /// Why [`ParsedNl::plain`] refuses it.
    refusal: Option<NlParseError>,
}

impl ParsedNl {
    /// The file, if `model` says all of it but the complementarities and suffixes: an error
    /// that names what does not, where it has conditions.
    pub fn plain(self) -> Result<ParsedNl, NlParseError> {
        match self.refusal {
            Some(why) => Err(why),
            None => Ok(self),
        }
    }
}

/// One `.nl` suffix segment: `S<kind> <count> <name>` followed by `count`
/// `<index> <value>` lines.
#[derive(Debug, Clone, PartialEq)]
pub struct NlSuffix {
    /// The raw `kind` field. `kind & 3` is the entity (0 variable, 1 constraint,
    /// 2 objective, 3 problem); `kind & 4` marks real (vs integer) values.
    pub kind: i32,
    /// The suffix name, e.g. `sosno` or `ref`.
    pub name: String,
    /// `(index, value)` entries in file order. Integer suffix values are
    /// stored exactly as `f64` (any `i32` is representable).
    pub entries: Vec<(usize, f64)>,
}

/// Parse a text-mode .nl file, returning the model together with any
/// complementarity (type-5) relations recovered from the `r` (constraint
/// bounds) segment.
///
/// The returned [`ComplementarityRepr`] entries reference arena nodes owned by
/// the accompanying [`ModelRepr`]; the complementarity rows themselves are *not*
/// present in `ModelRepr::constraints` (they are consumed by the relation).
pub fn parse_nl_with_complementarity(
    content: &str,
) -> Result<(ModelRepr, Vec<ComplementarityRepr>), NlParseError> {
    let parsed = parse_nl_full(content)?.plain()?;
    Ok((parsed.model, parsed.complementarities))
}

/// The sum of `coeff * node(index)`, `None` where nothing is left of it.
fn build_linear(
    terms: &[(usize, f64)],
    arena: &mut ExprArena,
    node: impl Fn(usize) -> ExprId,
) -> Option<ExprId> {
    let mut lin_terms: Vec<ExprId> = Vec::with_capacity(terms.len());
    for &(vi, coeff) in terms.iter().filter(|term| term.1 != 0.0) {
        let var = node(vi);
        lin_terms.push(if coeff == 1.0 {
            var
        } else if coeff == -1.0 {
            arena.intern(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand: var,
            })
        } else {
            let c = arena.intern(ExprNode::Constant(coeff));
            arena.intern(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: c,
                right: var,
            })
        });
    }
    match lin_terms.len() {
        0 => None,
        1 => Some(lin_terms[0]),
        _ => Some(arena.intern(ExprNode::SumOver { terms: lin_terms })),
    }
}

/// A line of the `b` or the `r` segment.
struct Bounds {
    kind: u8,
    lb: f64,
    ub: f64,
}

impl Bounds {
    fn of(line: &str, what: &str) -> Result<Bounds, NlParseError> {
        let (inf, number) = (f64::INFINITY, parse_f64);
        let (lb, ub) = match split_ws(line)[..] {
            ["0", lb, ub] => (number(lb)?, number(ub)?),
            ["1", ub] => (-inf, number(ub)?),
            ["2", lb] => (number(lb)?, inf),
            ["3"] => (-inf, inf),
            ["4", value] => (number(value)?, number(value)?),
            _ => return Err(malformed(what, line)),
        };
        Ok(Bounds {
            kind: line.trim().as_bytes()[0],
            lb,
            ub,
        })
    }
}

/// Parse a text-mode .nl file into a [`ParsedNl`] — the model plus the
/// column-indexed and relation data that does not belong inside `ModelRepr`.
pub fn parse_nl_full(content: &str) -> Result<ParsedNl, NlParseError> {
    parse_nl_with(content, &[])
}

/// [`parse_nl_full`] of a file that may call the imported `functions`, each of one argument,
/// by their names in the file.
pub fn parse_nl_with(
    content: &str,
    functions: &[(&str, OperatorId)],
) -> Result<ParsedNl, NlParseError> {
    let mut reader = LineReader::new(content);
    let header = parse_header(&mut reader)?;

    let n_vars = header.n_vars;
    let n_constraints = header.n_constraints;
    let n_objectives = header.n_objectives;
    // Each has a line of its own, at least the one that starts its segment.
    if n_vars.max(n_constraints).max(n_objectives) > reader.lines.len() {
        return Err(NlParseError::InvalidHeader(format!(
            "{n_vars} variables, {n_constraints} constraints and {n_objectives} objectives in a \
             file of {} lines",
            reader.lines.len()
        )));
    }

    let mut arena = ExprArena::with_capacity(n_vars + n_constraints * 2 + 64);

    // Create variable nodes upfront — one per scalar variable.
    let mut var_nodes = Vec::with_capacity(n_vars);
    for i in 0..n_vars {
        let id = arena.add(ExprNode::Variable {
            name: format!("x{i}"),
            index: i,
            size: 1,
            shape: vec![],
        });
        var_nodes.push(id);
    }

    // Phase 4 CSE (hash-consing): intern expression nodes as they are built so
    // that structurally-identical subexpressions (AMPL emits many — bounds
    // constants, repeated products, shared nonlinear terms) collapse to a single
    // arena node. Seeded from the variable nodes above (interning trivially by
    // block index). Semantic-preserving by construction (see `ExprArena::intern`).
    // Disabled again before the model leaves the parser so downstream mutating
    // passes (presolve/reformulation) keep plain append semantics.
    //
    // `DISCOPT_DISABLE_CSE` is a measurement/escape hatch: when set, the arena is
    // built with plain append (pre-CSE behavior). Because interning only ever
    // merges structurally-identical nodes, the two builds are evaluation-identical;
    // the flag exists to quantify the node-count lever and as a safety fallback.
    let cse_enabled = std::env::var_os("DISCOPT_DISABLE_CSE").is_none();
    if cse_enabled {
        arena.enable_interning();
    }

    // Storage for parsed nonlinear constraint/objective expressions.
    // Initialize to None; filled when C/O segments appear.
    let mut nl_con_exprs: Vec<Option<ExprId>> = vec![None; n_constraints];
    let mut logical: BTreeMap<usize, usize> = BTreeMap::new();
    let mut hold: Vec<usize> = Vec::new();
    let mut nl_obj_exprs: Vec<Option<ExprId>> = vec![None; n_objectives.max(1)];
    let mut obj_sense = ObjectiveSense::Minimize; // default

    // Variable bounds (default: free)
    let mut var_lb = vec![f64::NEG_INFINITY; n_vars];
    let mut var_ub = vec![f64::INFINITY; n_vars];

    // Constraint bounds storage: (sense, lb, ub) per constraint.
    // We store raw bound info and convert to ConstraintRepr at the end.
    #[derive(Clone)]
    struct ConBound {
        lb: f64,
        ub: f64,
        is_range: bool,
        is_eq: bool,
        /// For a complementarity (type-5) row: `Some((flag, comp_var_1based))`.
        /// `flag` is the AMPL MP `ComplInfo` bound flag; `comp_var_1based` is the
        /// 1-based index of the variable the body is complementary to. When set,
        /// the row is *not* emitted as an ordinary constraint (see the build
        /// loop) — it is surfaced as a `ComplementarityRepr` instead.
        compl: Option<(usize, usize)>,
    }
    let mut con_bounds: Vec<ConBound> = vec![
        ConBound {
            lb: f64::NEG_INFINITY,
            ub: f64::INFINITY,
            is_range: false,
            is_eq: false,
            compl: None,
        };
        n_constraints
    ];

    // Linear terms for constraints (Jacobian) and objective (gradient).
    // Map: constraint_index -> Vec<(var_index, coefficient)>
    let mut j_terms: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_constraints];
    // Map: objective_index -> Vec<(var_index, coefficient)>
    let mut g_terms: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_objectives.max(1)];

    // Initial point
    // `x` segment entries, sparse `(column, value)`: see `ParsedNl::initial_point`
    // for why this is not a dense `vec![0.0; n_vars]` (which is what it used to be,
    // discarded under a leading underscore — the initial point never left the
    // parser, so a round-trip dropped it; #1225).
    let mut initial_point: Vec<(usize, f64)> = Vec::new();
    let mut suffixes: Vec<NlSuffix> = Vec::new();

    // Determine variable types from header counts.
    // In .nl format the variables are ordered:
    //   [nonlinear vars in both obj+cons | nl in cons only | nl in objs only | linear vars]
    // And within linear vars:
    //   [arcs | other linear | linear binary | linear integer]
    // The integer/binary counts in header line 6 refer to linear discrete vars
    // located at the end of the variable ordering.
    let _n_total_nl_int = header.n_nl_integer_vars_in_both
        + header.n_nl_integer_vars_in_cons
        + header.n_nl_integer_vars_in_objs;
    let mut var_types = vec![VarType::Continuous; n_vars];

    // Mark linear binary vars: last (n_linear_binary + n_linear_integer) vars
    // with binary first then integer.
    let misfit = |group: &str| {
        Err(NlParseError::InvalidHeader(format!(
            "more integer variables than variables {group}"
        )))
    };
    let n_discrete = (header.n_linear_binary_vars).saturating_add(header.n_linear_integer_vars);
    if n_discrete > n_vars {
        return misfit("in all");
    }
    if n_discrete > 0 {
        let start_binary = n_vars - n_discrete;
        for vt in var_types
            .iter_mut()
            .skip(start_binary)
            .take(header.n_linear_binary_vars)
        {
            *vt = VarType::Binary;
        }
        let start_integer = start_binary + header.n_linear_binary_vars;
        for vt in var_types
            .iter_mut()
            .skip(start_integer)
            .take(header.n_linear_integer_vars)
        {
            *vt = VarType::Integer;
        }
    }

    // Mark nonlinear integer vars (from line 6 extended format).
    // Per the AMPL .nl spec, nonlinear integer variables are the LAST
    // ones in each variable group:
    //   - Last nlvbi of the nlvb group (vars in both cons + objs)
    //   - Last nlvci of the (nlvc - nlvb) group (vars in cons only)
    //   - Last nlvoi of the (nlvo - nlvb) group (vars in objs only)
    let nlvb = header.n_nl_vars_in_both;
    let nlvc = header.n_nl_vars_in_cons;
    let nlvo = header.n_nl_vars_in_objs;
    let nlvbi = header.n_nl_integer_vars_in_both;
    let nlvci = header.n_nl_integer_vars_in_cons;
    let nlvoi = header.n_nl_integer_vars_in_objs;
    if nlvb.max(nlvc).max(nlvo) > n_vars {
        return Err(NlParseError::InvalidHeader(
            "more nonlinear variables than variables".to_string(),
        ));
    }

    // Last nlvbi of the nlvb group
    if nlvbi > nlvb {
        return misfit("in both objectives and constraints");
    }
    if nlvbi > 0 {
        let start = nlvb - nlvbi;
        for vt in var_types.iter_mut().skip(start).take(nlvbi) {
            *vt = VarType::Integer;
        }
    }

    // Last nlvci of the (nlvc - nlvb) group (starts at nlvb)
    if nlvci > nlvc.saturating_sub(nlvb) {
        return misfit("in constraints only");
    }
    for vt in var_types.iter_mut().skip(nlvc - nlvci).take(nlvci) {
        *vt = VarType::Integer;
    }

    // Last nlvoi of the objective-only nonlinear group. The group's bounds depend
    // on whether more nonlinear variables live in objectives than in constraints:
    //   * nlvc >= nlvo (common): block = [max(nlvc,nlvb), max(nlvc,nlvb)+(nlvo-nlvb))
    //   * nlvo  >  nlvc (AMPL edge case): the whole nonlinear block is [0, nlvo) and
    //     the objective-only group is [nlvc, nlvo); its integer tail is
    //     [nlvo-nlvoi, nlvo).  The old `(nlvo - nlvb)`-sized formula placed that tail
    //     out of range here, silently leaving the variables continuous — which on
    //     ex1252a relaxed its 3 binaries (b22..b24) to [0,1], enlarging the feasible
    //     set and yielding a *false-feasible* incumbent below the true optimum.
    if nlvoi > nlvo.saturating_sub(nlvb) {
        return misfit("in objectives only");
    }
    if nlvoi > 0 {
        let (obj_only_start, obj_only_end) = if nlvo > nlvc {
            (nlvc, nlvo)
        } else {
            let s = std::cmp::max(nlvc, nlvb);
            (s, s + (nlvo - nlvb))
        };
        let group_size = obj_only_end.saturating_sub(obj_only_start);
        if group_size < nlvoi || obj_only_end > n_vars {
            return misfit("in objectives only");
        }
        let start = obj_only_end - nlvoi;
        for vt in var_types.iter_mut().skip(start).take(nlvoi) {
            *vt = VarType::Integer;
        }
    }

    let mut names = Names {
        vars: var_nodes.iter().copied().map(Value::number).collect(),
        functions: BTreeMap::new(),
        known: functions,
        conditions: Conditions::new(var_types.clone()),
    };

    // Nonzeros of the `J` and `G` segments, for the counts of the header.
    let mut nonzeros = [0usize; 2];
    let mut bounds_seen = [false; 2];

    // Parse remaining segments. One that is not known, or not whole, is an error: what is
    // left out makes another model, and its optimum is no answer to this one.
    while reader.has_more() {
        let line = reader.next_line()?.trim();
        if line.is_empty() {
            continue;
        }
        let kind = line.as_bytes()[0];
        let parts = split_ws(line.get(1..).unwrap_or_default());
        let part = |k: usize| {
            parts
                .get(k)
                .copied()
                .ok_or_else(|| malformed("segment", line))
        };

        match kind {
            b'C' => {
                // Constraint nonlinear expression: C<index>
                let at = &mut nl_con_exprs[parse_index(part(0)?, n_constraints, "`C` segment")?];
                if at.is_some() {
                    return Err(malformed("second expression of a constraint", line));
                }
                let value = parse_expr(&mut reader, &mut arena, &mut names)?;
                let (body, defs) = names.conditions.number(&mut arena, value)?;
                *at = Some(body);
                hold.extend(defs);
            }
            b'L' => {
                // Logical constraint: L<index>
                let index = parse_index(part(0)?, header.n_logical, "`L` segment")?;
                let value = parse_expr(&mut reader, &mut arena, &mut names)?;
                let condition = names.conditions.condition(&mut arena, value);
                if logical.insert(index, condition).is_some() {
                    return Err(malformed("second expression of a logical constraint", line));
                }
            }
            b'O' => {
                // Objective expression: O<index> <sense>
                // sense: 0 = minimize, 1 = maximize
                let index = parse_index(part(0)?, nl_obj_exprs.len(), "`O` segment")?;
                let sense = match part(1)? {
                    "0" => ObjectiveSense::Minimize,
                    "1" => ObjectiveSense::Maximize,
                    _ => return Err(malformed("sense of an objective", line)),
                };
                // The first objective is the one that is solved, whatever the others want.
                if index == 0 {
                    obj_sense = sense;
                }
                if nl_obj_exprs[index].is_some() {
                    return Err(malformed("second expression of an objective", line));
                }
                let value = parse_expr(&mut reader, &mut arena, &mut names)?;
                let (body, defs) = names.conditions.number(&mut arena, value)?;
                nl_obj_exprs[index] = Some(body);
                if index == 0 {
                    hold.extend(defs);
                }
            }
            b'x' => {
                // Initial point: x<count>. An out-of-range column cannot be represented;
                // ASL ignores it too.
                let count = reader.count(part(0)?)?;
                let point = reader.pairs(count, usize::MAX, "`x` segment")?;
                initial_point.extend(point.into_iter().filter(|&(column, _)| column < n_vars));
            }
            b'r' => {
                // Constraint bounds: r
                bounds_seen[0] = true;
                for cb in con_bounds.iter_mut() {
                    let line = reader.next_line()?;
                    if let ["5", flag, column, ..] = split_ws(line)[..] {
                        // Complementarity: `5 k i`. `k` is the AMPL MP
                        // `ComplInfo` bound flag and `i` is the *1-based index
                        // of the complementary variable* — NEITHER is a numeric
                        // bound. Record the pair and leave lb/ub free so the
                        // build loop emits a `ComplementarityRepr` rather than a
                        // fabricated `k <= body <= i` range constraint (#658).
                        cb.compl = Some((parse_usize(flag)?, parse_usize(column)?));
                        continue;
                    }
                    let bounds = Bounds::of(line, "bounds of a constraint")?;
                    (cb.is_range, cb.is_eq) = (bounds.kind == b'0', bounds.kind == b'4');
                    (cb.lb, cb.ub) = (bounds.lb, bounds.ub);
                }
            }
            b'b' => {
                // Variable bounds: b
                bounds_seen[1] = true;
                for (lb, ub) in var_lb.iter_mut().zip(&mut var_ub) {
                    let bounds = Bounds::of(reader.next_line()?, "bounds of a variable")?;
                    (*lb, *ub) = (bounds.lb, bounds.ub);
                }
            }
            b'k' | b'K' => {
                // Jacobian column counts: k<n_vars-1>. Not needed for building the
                // model since J segments are explicit.
                for _ in 0..reader.count(part(0)?)? {
                    parse_usize(reader.next_line()?)?;
                }
            }
            b'J' => {
                // Jacobian: J<constraint_index> <count>
                let row = parse_index(part(0)?, n_constraints, "`J` segment")?;
                let count = reader.count(part(1)?)?;
                nonzeros[0] += count;
                j_terms[row].extend(reader.pairs(count, n_vars, "`J` segment")?);
            }
            b'G' => {
                // Gradient: G<objective_index> <count>
                let row = parse_index(part(0)?, g_terms.len(), "`G` segment")?;
                let count = reader.count(part(1)?)?;
                nonzeros[1] += count;
                g_terms[row].extend(reader.pairs(count, n_vars, "`G` segment")?);
            }
            b'V' => {
                // Common (defined) variables: V<index> <n_linear> <k>
                //   <var_index> <coeff>   (n_linear lines: the linear part)
                //   <nonlinear expression tree>
                // The defined variable's value is `linear_part + nonlinear_body`.
                // Its index is `n_vars + position` and references to it (`v<idx>`
                // with idx >= n_vars) appear in later C/O/V segments. (C-7)
                //
                // We INLINE it: build the defining expression and push it onto
                // `var_nodes` at its index, so a later `v<idx>` resolves to the
                // subexpression. Defined vars only ever reference *earlier* vars /
                // defined vars, so parsing the body before the push is sound.
                // (CSE/sharing is a separate performance upgrade; inlining is the
                // correctness fix — it makes AMPL/Pyomo common-subexpression .nl
                // parse instead of erroring on the reference.)
                let vi = parse_usize(part(0)?)?;
                // .nl numbers defined vars sequentially from n_vars, matching
                // var_nodes' next slot. Any other index would silently mis-map
                // later references.
                if vi != names.vars.len() {
                    return Err(NlParseError::Parse(format!(
                        "defined variable V{vi} is out of sequence (expected index {})",
                        names.vars.len()
                    )));
                }
                let n_linear = reader.count(part(1)?)?;
                let linear = reader.pairs(n_linear, names.vars.len(), "`V` segment")?;
                // The nonlinear body may reference earlier defined vars.
                let body = parse_expr(&mut reader, &mut arena, &mut names)?;
                if linear.iter().all(|&(_, coeff)| coeff == 0.0) {
                    names.vars.push(body);
                    continue;
                }
                let (body, mut defs) = names.conditions.number(&mut arena, body)?;
                let mut nodes = BTreeMap::new();
                for &(vi, _) in &linear {
                    let (node, of_node) =
                        (names.conditions).number(&mut arena, names.vars[vi].clone())?;
                    nodes.insert(vi, node);
                    defs.extend(of_node);
                }
                let linear = build_linear(&linear, &mut arena, |vi| nodes[&vi])
                    .expect("a coefficient that is not zero");
                // Dropping a zero-constant body keeps a purely-linear defined var clean.
                let defined = if is_zero_constant(&arena, body) {
                    linear
                } else {
                    arena.intern(ExprNode::BinaryOp {
                        op: BinOp::Add,
                        left: body,
                        right: linear,
                    })
                };
                names.vars.push(Value {
                    is: Is::Number(defined),
                    defs,
                });
            }
            b'S' => {
                // Suffix: S<kind> <count> <name>, then `count` lines `<index> <value>`.
                // Captured rather than read past (#1921): some suffixes (`sosno`/`ref`)
                // carry constraints, and the caller must see them to honour or refuse
                // them.
                let suffix_kind = parse_i32(part(0)?)?;
                let count = reader.count(part(1)?)?;
                let name = parts.get(2).map(|s| s.to_string()).unwrap_or_default();
                let mut entries = Vec::with_capacity(count);
                for _ in 0..count {
                    let line = reader.next_line()?;
                    let [index, value, ..] = split_ws(line)[..] else {
                        return Err(malformed(&format!("suffix '{name}'"), line));
                    };
                    entries.push((parse_usize(index)?, parse_f64(value)?));
                }
                suffixes.push(NlSuffix {
                    kind: suffix_kind,
                    name,
                    entries,
                });
            }
            b'd' => {
                // Dual initial values: d<count>
                for _ in 0..reader.count(part(0)?)? {
                    reader.next_line()?;
                }
            }
            b'F' => {
                // Imported function: F<index> <type> <number of arguments> <name>
                let index = parse_usize(part(0)?)?;
                names.functions.insert(index, part(3)?.to_string());
            }
            _ => {
                return Err(NlParseError::Parse(format!(
                    "unknown segment, or an entry past the count of one: '{line}'"
                )));
            }
        }
    }

    // A file cut short, as far as its header tells.
    let given = |exprs: &[Option<ExprId>]| exprs.iter().flatten().count();
    for (said, read, what) in [
        (header.n_nonzeros_jacobian, nonzeros[0], "`J` entries"),
        (header.n_nonzeros_obj_gradient, nonzeros[1], "`G` entries"),
        (
            header.n_nonlinear_constraints,
            given(&nl_con_exprs),
            "nonlinear constraints",
        ),
        (
            header.n_nonlinear_objectives,
            given(&nl_obj_exprs),
            "nonlinear objectives",
        ),
        (header.n_logical, logical.len(), "logical constraints"),
    ] {
        if read < said {
            return Err(NlParseError::Parse(format!(
                "the header announces {said} {what} and the file has {read}: it is cut short or \
                 damaged"
            )));
        }
    }
    for (seen, n, segment) in [
        (bounds_seen[0], n_constraints, "r"),
        (bounds_seen[1], n_vars, "b"),
    ] {
        if !seen && n > 0 {
            return Err(NlParseError::Parse(format!(
                "no `{segment}` segment for {n} rows or columns"
            )));
        }
    }

    // Build the full expressions by combining nonlinear + linear parts.

    // Build objective expression: nonlinear + linear parts.
    let obj_expr = {
        let nl_part = nl_obj_exprs[0];
        let lin_part = build_linear(&g_terms[0], &mut arena, |vi| var_nodes[vi]);

        match (nl_part, lin_part) {
            (Some(nl), Some(lin)) => {
                // Check if nl is just a zero constant — if so, use linear only.
                if is_zero_constant(&arena, nl) {
                    lin
                } else {
                    arena.intern(ExprNode::BinaryOp {
                        op: BinOp::Add,
                        left: nl,
                        right: lin,
                    })
                }
            }
            (Some(nl), None) => nl,
            (None, Some(lin)) => lin,
            (None, None) => arena.intern(ExprNode::Constant(0.0)),
        }
    };

    // Build constraint expressions and ConstraintRepr.
    let mut constraints = Vec::with_capacity(n_constraints);
    let mut complementarities: Vec<ComplementarityRepr> = Vec::new();
    for ci in 0..n_constraints {
        let nl_part = nl_con_exprs[ci];
        let lin_part = build_linear(&j_terms[ci], &mut arena, |vi| var_nodes[vi]);

        let body_expr = match (nl_part, lin_part) {
            (Some(nl), Some(lin)) => {
                if is_zero_constant(&arena, nl) {
                    lin
                } else {
                    arena.intern(ExprNode::BinaryOp {
                        op: BinOp::Add,
                        left: nl,
                        right: lin,
                    })
                }
            }
            (Some(nl), None) => nl,
            (None, Some(lin)) => lin,
            (None, None) => arena.intern(ExprNode::Constant(0.0)),
        };

        let cb = &con_bounds[ci];
        if let Some((flag, comp_var_1based)) = cb.compl {
            // Complementarity (type-5) row: surface the `body ⊥ x` relation and do
            // NOT emit an ordinary constraint. The row is consumed by the relation;
            // fabricating a bound from `(flag, index)` here would be the #658 bug.
            if comp_var_1based == 0 || comp_var_1based > n_vars {
                return Err(NlParseError::Parse(format!(
                    "complementarity constraint {ci} references variable index \
                     {comp_var_1based} (1-based), out of range 1..={n_vars}"
                )));
            }
            complementarities.push(ComplementarityRepr {
                body: body_expr,
                var_index: comp_var_1based - 1,
                flag,
            });
            continue;
        }
        if cb.is_eq {
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Eq,
                rhs: cb.lb,
                name: None,
            });
        } else if cb.is_range {
            // Range constraint: lb <= body <= ub
            // Split into two: body >= lb and body <= ub
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Ge,
                rhs: cb.lb,
                name: None,
            });
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Le,
                rhs: cb.ub,
                name: None,
            });
        } else if cb.lb.is_finite() && !cb.ub.is_finite() {
            // body >= lb
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Ge,
                rhs: cb.lb,
                name: None,
            });
        } else if cb.ub.is_finite() && !cb.lb.is_finite() {
            // body <= ub
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Le,
                rhs: cb.ub,
                name: None,
            });
        } else if cb.lb.is_finite() && cb.ub.is_finite() {
            // Both finite but not marked as range — treat as range
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Ge,
                rhs: cb.lb,
                name: None,
            });
            constraints.push(ConstraintRepr {
                body: body_expr,
                sense: ConstraintSense::Le,
                rhs: cb.ub,
                name: None,
            });
        }
        // else: free constraint, no bound
    }

    // Build VarInfo.
    let mut variables = Vec::with_capacity(n_vars);
    for i in 0..n_vars {
        let vt = var_types[i];
        let (lb, ub) = match vt {
            VarType::Binary => (0.0_f64.max(var_lb[i]), 1.0_f64.min(var_ub[i])),
            _ => (var_lb[i], var_ub[i]),
        };
        variables.push(VarInfo {
            name: format!("x{i}"),
            var_type: vt,
            offset: i,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        });
    }

    let Names { conditions, .. } = names;
    conditions.check_depth()?;
    for (index, &kind) in conditions.kinds.iter().enumerate().skip(n_vars) {
        let (lb, ub) = match kind {
            VarType::Binary => (0.0, 1.0),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        };
        variables.push(VarInfo {
            name: format!("x{index}"),
            var_type: kind,
            offset: index,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        });
    }
    let refusal = match logical.is_empty() {
        true => conditions.refusal,
        false => Some(logical_constraint()),
    };
    hold.extend(logical.into_values());
    hold.sort_unstable();
    hold.dedup();

    // Construction is complete: drop the intern table so downstream passes that
    // append nodes via `arena.add` (presolve, reformulation) see plain, unshared
    // append semantics — no lingering hash-consing behavior.
    arena.disable_interning();

    let model = ModelRepr {
        arena,
        objective: obj_expr,
        objective_sense: obj_sense,
        constraints,
        n_vars: variables.len(),
        variables,
    };
    // One entry per column, ordered. The segment is a write sequence, so a
    // repeated column takes its LAST value; `sort_by_key` is stable, which keeps
    // the duplicates in file order for the fold below.
    initial_point.sort_by_key(|&(vi, _)| vi);
    let mut unique: Vec<(usize, f64)> = Vec::with_capacity(initial_point.len());
    for entry in initial_point {
        match unique.last_mut() {
            Some(last) if last.0 == entry.0 => *last = entry,
            _ => unique.push(entry),
        }
    }

    Ok(ParsedNl {
        model,
        complementarities,
        initial_point: unique,
        suffixes,
        conditions: conditions.nodes,
        hold,
        own_vars: n_vars,
        refusal,
    })
}

/// Check if an ExprId is a zero constant. Exactly zero (#1817): a constant
/// below an absolute threshold is part of the model and is kept.
fn is_zero_constant(arena: &ExprArena, id: ExprId) -> bool {
    matches!(arena.get(id), ExprNode::Constant(v) if *v == 0.0)
}

// ─────────────────────────────────────────────────────────────
// Binary ('b') .nl → text ('g') transcoder
// ─────────────────────────────────────────────────────────────
//
// AMPL's binary .nl encoding (`b<k> …` header) carries the *identical* model as
// the text ('g') encoding — same header lines, same segment grammar, same opcode
// stream — differing only in how numbers are lexed: the text format writes each
// token on its own whitespace-delimited line, while the binary format packs
// integers as 4-byte little-endian `i32` and reals as 8-byte little-endian
// IEEE-754 `f64`, with the single-letter segment/record prefixes (`b r C O V x k
// J G S d n v o`) still stored as ASCII bytes and the bound/constraint *type*
// codes as ASCII digits.
//
// Rather than duplicate the whole recursive-descent parser against a byte cursor
// (a second source of truth that could silently diverge), we TRANSCODE the binary
// body into the exact text-token stream the proven text parser consumes, then feed
// it to `parse_nl`. This reuses 100 % of the model-building / opcode / soundness
// logic, so a correctly-transcoded binary file is guaranteed to build the same
// `ModelRepr` as its text twin (verified by round-trip in the tests). The
// transcoder only knows number lexing; both readers take the operands of an opcode
// from `Operator`.

/// Cursor over the binary body with little-endian primitive reads.
struct BinCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn has_more(&self) -> bool {
        // Trailing whitespace (a final newline) is not a real record.
        self.bytes[self.pos..]
            .iter()
            .any(|b| !b.is_ascii_whitespace())
    }

    /// Read one non-whitespace prefix byte (segment / record / node marker).
    fn read_marker(&mut self) -> Result<u8, NlParseError> {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return Err(NlParseError::UnexpectedEof);
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    /// Read a single ASCII byte (e.g. a bound-type digit), no whitespace skip.
    fn read_byte(&mut self) -> Result<u8, NlParseError> {
        if self.pos >= self.bytes.len() {
            return Err(NlParseError::UnexpectedEof);
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_i16(&mut self) -> Result<i16, NlParseError> {
        Ok(i16::from_le_bytes([self.read_byte()?, self.read_byte()?]))
    }

    /// A text with its length before it.
    fn read_text(&mut self) -> Result<String, NlParseError> {
        let length = usize::try_from(self.read_i32()?).unwrap_or(usize::MAX);
        let end = self.pos.checked_add(length);
        let Some(bytes) = end.and_then(|end| self.bytes.get(self.pos..end)) else {
            return Err(NlParseError::UnexpectedEof);
        };
        self.pos += length;
        match std::str::from_utf8(bytes) {
            Ok(text) if !text.contains(['\n', '\r']) => Ok(text.to_string()),
            _ => Err(NlParseError::Parse(
                "a name that is not one line of text".to_string(),
            )),
        }
    }

    fn read_i32(&mut self) -> Result<i32, NlParseError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(NlParseError::UnexpectedEof);
        }
        let arr: [u8; 4] = self.bytes[self.pos..self.pos + 4].try_into().unwrap();
        self.pos += 4;
        Ok(i32::from_le_bytes(arr))
    }

    fn read_f64(&mut self) -> Result<f64, NlParseError> {
        if self.pos + 8 > self.bytes.len() {
            return Err(NlParseError::UnexpectedEof);
        }
        let arr: [u8; 8] = self.bytes[self.pos..self.pos + 8].try_into().unwrap();
        self.pos += 8;
        Ok(f64::from_le_bytes(arr))
    }
}

/// Emit an `f64` as a text token that re-parses to the identical bit pattern.
/// `{:?}` on `f64` uses Rust's shortest round-trip formatting (Ryū), so the
/// re-lexed value equals the original — keeping the transcode bound-neutral.
fn fmt_f64(v: f64) -> String {
    if v == v.trunc() && v.is_finite() && v.abs() < 1e15 {
        // Integral value: emit without a fractional part (matches AMPL text `n0`).
        format!("{}", v as i64)
    } else {
        format!("{v:?}")
    }
}

fn operand_count(count: i32, of: &str) -> Result<usize, NlParseError> {
    usize::try_from(count)
        .map_err(|_| NlParseError::Parse(format!("negative operand count {count} for {of}")))
}

/// Transcode one binary expression into text lines appended to `out`.
fn transcode_expr(cur: &mut BinCursor<'_>, out: &mut String) -> Result<(), NlParseError> {
    // Operands to come of all the operators that are open.
    let mut left = 1usize;
    while left > 0 {
        left -= 1;
        let marker = cur.read_marker()?;
        out.push(marker as char);
        match marker {
            b'n' => out.push_str(&fmt_f64(cur.read_f64()?)),
            b's' => out.push_str(&cur.read_i16()?.to_string()),
            b'l' => out.push_str(&cur.read_i32()?.to_string()),
            b'h' => {
                let text = cur.read_text()?;
                out.push_str(&format!("{}:{text}", text.len()));
            }
            b'f' => {
                let (index, count) = (cur.read_i32()?, cur.read_i32()?);
                out.push_str(&format!("{index} {count}"));
                left += operand_count(count, "a function")?;
            }
            b'v' => out.push_str(&cur.read_i32()?.to_string()),
            b'o' => {
                let opcode = cur.read_i32()?;
                out.push_str(&opcode.to_string());
                left += match Operator::of(opcode)?.operands() {
                    Some(count) => count,
                    None => {
                        // n-ary: count then that many operands.
                        let count = cur.read_i32()?;
                        out.push_str(&format!("\n{count}"));
                        operand_count(count, &format!("o{opcode}"))?
                    }
                };
            }
            other => {
                return Err(NlParseError::Parse(format!(
                    "unexpected binary expression marker 0x{other:02x} ('{}')",
                    other as char
                )));
            }
        }
        out.push('\n');
    }
    Ok(())
}

/// Number of `f64` values that follow a bound/constraint type digit.
fn bound_value_count(type_digit: u8) -> Result<usize, NlParseError> {
    match type_digit {
        b'0' => Ok(2), // range / bounded: lb, ub
        b'1' | b'2' | b'4' => Ok(1),
        b'3' => Ok(0), // free
        // Complementarity (type 5) carries two *integer* operands, not doubles;
        // the `r` transcode loop reads them directly (see #658). This arity is
        // retained only for completeness — the f64 read path must not be used.
        b'5' => Ok(2),
        _ => Err(NlParseError::Parse(format!(
            "unknown bound type digit '{}' in binary .nl",
            type_digit as char
        ))),
    }
}

/// Transcode the binary body of a `b`-encoding .nl into text `g`-encoding lines.
/// `header` is the already-parsed header (giving n_vars / n_constraints);
/// `body` is the raw bytes after the 10 text header lines.
fn transcode_binary_body(
    header: &NlHeader,
    body: &[u8],
    out: &mut String,
) -> Result<(), NlParseError> {
    let mut cur = BinCursor::new(body, 0);
    let n_vars = header.n_vars;
    let n_cons = header.n_constraints;

    while cur.has_more() {
        let seg = cur.read_marker()?;
        match seg {
            b'C' => {
                let idx = cur.read_i32()?;
                out.push_str(&format!("C{idx}\n"));
                transcode_expr(&mut cur, out)?;
            }
            b'L' => {
                let idx = cur.read_i32()?;
                out.push_str(&format!("L{idx}\n"));
                transcode_expr(&mut cur, out)?;
            }
            b'F' => {
                let [idx, kind, args] = [cur.read_i32()?, cur.read_i32()?, cur.read_i32()?];
                let name = cur.read_text()?;
                out.push_str(&format!("F{idx} {kind} {args} {name}\n"));
            }
            b'O' => {
                let idx = cur.read_i32()?;
                let sense = cur.read_i32()?;
                out.push_str(&format!("O{idx} {sense}\n"));
                transcode_expr(&mut cur, out)?;
            }
            b'V' => {
                // V<idx> <n_linear> <k>  then n_linear (int,double) pairs, then body.
                let idx = cur.read_i32()?;
                let n_lin = cur.read_i32()?;
                let k = cur.read_i32()?;
                out.push_str(&format!("V{idx} {n_lin} {k}\n"));
                for _ in 0..n_lin.max(0) {
                    let vi = cur.read_i32()?;
                    let coeff = cur.read_f64()?;
                    out.push_str(&format!("{vi} {}\n", fmt_f64(coeff)));
                }
                transcode_expr(&mut cur, out)?;
            }
            b'x' => {
                let count = cur.read_i32()?;
                out.push_str(&format!("x{count}\n"));
                for _ in 0..count.max(0) {
                    let vi = cur.read_i32()?;
                    let val = cur.read_f64()?;
                    out.push_str(&format!("{vi} {}\n", fmt_f64(val)));
                }
            }
            b'd' => {
                let count = cur.read_i32()?;
                out.push_str(&format!("d{count}\n"));
                for _ in 0..count.max(0) {
                    let ci = cur.read_i32()?;
                    let val = cur.read_f64()?;
                    out.push_str(&format!("{ci} {}\n", fmt_f64(val)));
                }
            }
            b'r' => {
                out.push_str("r\n");
                for _ in 0..n_cons {
                    let t = cur.read_byte()?;
                    out.push(t as char);
                    if t == b'5' {
                        // Complementarity: `5 k i`. In binary these two operands are
                        // 4-byte ints (a bound flag and a 1-based variable index),
                        // NOT 8-byte doubles — reading them as f64 would desync the
                        // whole stream (#658). Emit them as plain integers.
                        for _ in 0..2 {
                            let v = cur.read_i32()?;
                            out.push(' ');
                            out.push_str(&v.to_string());
                        }
                    } else {
                        for _ in 0..bound_value_count(t)? {
                            let v = cur.read_f64()?;
                            out.push(' ');
                            out.push_str(&fmt_f64(v));
                        }
                    }
                    out.push('\n');
                }
            }
            b'b' => {
                out.push_str("b\n");
                for _ in 0..n_vars {
                    let t = cur.read_byte()?;
                    out.push(t as char);
                    for _ in 0..bound_value_count(t)? {
                        let v = cur.read_f64()?;
                        out.push(' ');
                        out.push_str(&fmt_f64(v));
                    }
                    out.push('\n');
                }
            }
            b'k' => {
                let count = cur.read_i32()?;
                out.push_str(&format!("k{count}\n"));
                for _ in 0..count.max(0) {
                    let c = cur.read_i32()?;
                    out.push_str(&format!("{c}\n"));
                }
            }
            b'J' => {
                let ci = cur.read_i32()?;
                let count = cur.read_i32()?;
                out.push_str(&format!("J{ci} {count}\n"));
                for _ in 0..count.max(0) {
                    let vi = cur.read_i32()?;
                    let coeff = cur.read_f64()?;
                    out.push_str(&format!("{vi} {}\n", fmt_f64(coeff)));
                }
            }
            b'G' => {
                let oi = cur.read_i32()?;
                let count = cur.read_i32()?;
                out.push_str(&format!("G{oi} {count}\n"));
                for _ in 0..count.max(0) {
                    let vi = cur.read_i32()?;
                    let coeff = cur.read_f64()?;
                    out.push_str(&format!("{vi} {}\n", fmt_f64(coeff)));
                }
            }
            b'S' => {
                // Suffix: S<kind> <count> <name>. `kind` and `count` are ints; the
                // name is an ASCII token terminated by newline in text; in binary it
                // follows the two ints as raw bytes up to a newline. The text parser
                // only skips `count` following lines, so emit a matching shape.
                let kind = cur.read_i32()?;
                let count = cur.read_i32()?;
                // Read the name: bytes up to the next newline.
                let mut name = String::new();
                while cur.pos < cur.bytes.len() {
                    let b = cur.read_byte()?;
                    if b == b'\n' {
                        break;
                    }
                    name.push(b as char);
                }
                out.push_str(&format!("S{kind} {count} {}\n", name.trim()));
                // Each suffix entry is (int index, value). The value is a double for
                // real suffixes (kind & 4) and an int otherwise.
                let real = (kind & 4) != 0;
                for _ in 0..count.max(0) {
                    let ix = cur.read_i32()?;
                    if real {
                        let v = cur.read_f64()?;
                        out.push_str(&format!("{ix} {}\n", fmt_f64(v)));
                    } else {
                        let v = cur.read_i32()?;
                        out.push_str(&format!("{ix} {v}\n"));
                    }
                }
            }
            other => {
                return Err(NlParseError::Parse(format!(
                    "unexpected binary .nl segment marker 0x{other:02x} ('{}')",
                    other as char
                )));
            }
        }
    }
    Ok(())
}

/// Transcode a full binary ('b') .nl byte buffer into an equivalent text ('g')
/// .nl string. The header (first 10 lines) is ASCII in both encodings; only the
/// body is re-lexed. Returns a `Parse`/`Binary` error on a malformed stream.
fn transcode_binary_nl(bytes: &[u8]) -> Result<String, NlParseError> {
    // The header is text in the binary format too. Find the end of the 10th line.
    let mut newlines = 0usize;
    let mut header_end = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            newlines += 1;
            if newlines == 10 {
                header_end = i + 1;
                break;
            }
        }
    }
    if newlines < 10 {
        return Err(NlParseError::InvalidHeader(
            "binary .nl header has fewer than 10 lines".to_string(),
        ));
    }
    let header_text = std::str::from_utf8(&bytes[..header_end]).map_err(|e| {
        NlParseError::InvalidHeader(format!("binary .nl header is not valid ASCII: {e}"))
    })?;

    // Rewrite the magic 'b<rest>' → 'g<rest>' on the first header line FIRST, so
    // the produced text is a valid 'g' .nl and `parse_header` (which refuses a 'b'
    // prefix) accepts it. The header body (lines 1..9) is byte-identical between
    // the encodings.
    let first_line_end = header_text.find('\n').unwrap_or(header_text.len());
    let first_line = &header_text[..first_line_end];
    let rest_of_first = first_line
        .trim_start()
        .strip_prefix('b')
        .ok_or_else(|| NlParseError::InvalidHeader("binary header missing 'b' magic".into()))?;

    let mut out = String::new();
    out.push('g');
    out.push_str(rest_of_first);
    out.push('\n');
    // Header lines 1..=9 verbatim.
    out.push_str(&header_text[first_line_end + 1..]);

    // Parse the *rewritten* ('g') header to learn n_vars / n_constraints.
    let mut hreader = LineReader::new(&out);
    let header = parse_header(&mut hreader)?;

    transcode_binary_body(&header, &bytes[header_end..], &mut out)?;
    Ok(out)
}

/// Parse a .nl file from a file path.
///
/// Reads the file as raw bytes and inspects the leading magic character to
/// select the encoding: `g` = text/ASCII (supported), `b` = binary (not
/// supported — yields an explicit [`NlParseError::BinaryUnsupported`] rather
/// than a confusing UTF-8 decode error, since binary bodies embed raw IEEE-754
/// doubles that are not valid UTF-8).
pub fn parse_nl_file(path: &str) -> Result<ModelRepr, NlParseError> {
    parse_nl_file_full(path)?.plain().map(|parsed| parsed.model)
}

/// Parse a .nl file, returning the model together with any complementarity
/// (type-5) relations recovered from the `r` segment. See
/// [`parse_nl_with_complementarity`] for the shape of the returned pairs.
pub fn parse_nl_file_with_complementarity(
    path: &str,
) -> Result<(ModelRepr, Vec<ComplementarityRepr>), NlParseError> {
    let parsed = parse_nl_file_full(path)?.plain()?;
    Ok((parsed.model, parsed.complementarities))
}

/// Parse a `.nl` file (text or binary) into a [`ParsedNl`]. Binary input is
/// transcoded to text first, so both encodings yield the same `ParsedNl` —
/// including the `x` segment, which the transcoder already carries over.
pub fn parse_nl_file_full(path: &str) -> Result<ParsedNl, NlParseError> {
    let bytes = std::fs::read(path)
        .map_err(|e| NlParseError::Parse(format!("failed to read file '{path}': {e}")))?;
    parse_nl_bytes(&bytes)
}

/// [`parse_nl_file_full`] on the contents of a file.
pub fn parse_nl_bytes(bytes: &[u8]) -> Result<ParsedNl, NlParseError> {
    parse_nl_bytes_with(bytes, &[])
}

/// [`parse_nl_with`] on the contents of a file, text or binary.
pub fn parse_nl_bytes_with(
    bytes: &[u8],
    functions: &[(&str, OperatorId)],
) -> Result<ParsedNl, NlParseError> {
    // Detect the format from the first non-whitespace byte: 'b' = binary (David
    // Gay's binary .nl encoding), 'g' = text/ASCII. Binary is transcoded into the
    // equivalent text token stream and then parsed by the same text parser, so the
    // two encodings of one model build byte-identical `ModelRepr`s.
    if let Some(b'b') = bytes.iter().find(|b| !b.is_ascii_whitespace()) {
        let text = transcode_binary_nl(bytes)?;
        return parse_nl_with(&text, functions);
    }

    let content = std::str::from_utf8(bytes)
        .map_err(|e| NlParseError::Parse(format!("not valid UTF-8 text .nl ({e})")))?;
    parse_nl_with(content, functions)
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // #1817: a linear coefficient within 1e-15 of +-1 was snapped to +-1, and a
    // nonlinear part below 1e-15 was treated as zero. Written by discopt's own
    // `.nl` exporter, with `C0`'s nonlinear part set to `n1e-17`.
    #[test]
    fn coefficients_near_one_and_tiny_constants_are_exact() {
        let a = 1.0 - 2.0_f64.powi(-52);
        let text = "g3 1 1 0\n 2 2 1 0 2\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1 0\n \
                    0 0 0 0 0\n 4 2\n 0 0\n 0 0 0 0 0\nC0\nn1e-17\nC1\nn0\nO0 0\n\
                    n0\nr\n4 0.5\n4 -0.5\nb\n0 0.0 1.0\n0 0.0 1.0\nk1\n2\nJ0 2\n\
                    0 0.9999999999999998\n1 1e-17\nJ1 2\n0 -0.9999999999999998\n1 -1.0\n\
                    G0 2\n0 0.9999999999999998\n1 -0.9999999999999998\n";
        let m = parse_nl(text).expect("parses");
        let c0 = m.constraints[0].body;
        let c1 = m.constraints[1].body;
        // Snapping `a` to 1 would give exactly 1.0 / -1.0 here.
        assert_eq!(m.arena.evaluate(c1, &[1.0, 0.0]), -a);
        assert_eq!(m.evaluate_objective(&[0.0, 1.0]), -a);
        // Dropping the 1e-17 nonlinear part would give exactly 0.0 here.
        assert_eq!(m.arena.evaluate(c0, &[0.0, 0.0]), 1e-17);
        assert_eq!(m.arena.evaluate(c0, &[1.0, 0.0]), a + 1e-17);
    }

    /// Generate a simple linear .nl file:
    /// min 2*x + 3*y  s.t. x + y <= 10,  0 <= x <= 100, 0 <= y <= 100
    fn linear_nl() -> String {
        // 2 vars, 1 constraint, 1 objective, 0 ranges, 0 eqns
        // 0 nonlinear constraints, 0 nonlinear objectives
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 0 0\n"); // n_vars=2, n_cons=1, n_obj=1
        s.push_str(" 0 0\n"); // nonlinear: 0 cons, 0 obj
        s.push_str(" 0 0 0\n"); // network
        s.push_str(" 0 0 0\n"); // nl var counts
        s.push_str(" 0 0 0 1\n"); // flags
        s.push_str(" 0 0\n"); // discrete vars
        s.push_str(" 2 2\n"); // nnz jacobian=2, nnz gradient=2
        s.push_str(" 0 0\n"); // max name lengths
        s.push_str(" 0 0 0 0 0\n"); // common expressions
                                    // O0: minimize, expression = 0 (linear part in G)
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        // C0: constraint expression = 0 (linear part in J)
        s.push_str("C0\n");
        s.push_str("n0\n");
        // x: initial point
        s.push_str("x2\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        // r: constraint bounds: body <= 10
        s.push_str("r\n");
        s.push_str("1 10\n");
        // b: variable bounds
        s.push_str("b\n");
        s.push_str("0 0 100\n");
        s.push_str("0 0 100\n");
        // k: cumulative column counts
        s.push_str("k1\n");
        s.push_str("1\n");
        // J0: constraint 0 linear terms: 1*x0 + 1*x1
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        // G0: objective 0 linear terms: 2*x0 + 3*x1
        s.push_str("G0 2\n");
        s.push_str("0 2\n");
        s.push_str("1 3\n");
        s
    }

    /// Generate a quadratic .nl file:
    /// min x^2 + y^2  s.t. x + y >= 1,  -10 <= x <= 10, -10 <= y <= 10
    fn quadratic_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 0 0\n");
        s.push_str(" 1 1\n"); // 1 nonlinear constraint, 1 nonlinear objective
        s.push_str(" 0 0\n");
        s.push_str(" 2 2 2\n"); // 2 nl vars in cons, 2 in objs, 2 in both
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: minimize, x^2 + y^2
        s.push_str("O0 0\n");
        s.push_str("o0\n"); // add
        s.push_str("o5\n"); // pow
        s.push_str("v0\n"); // x
        s.push_str("n2\n"); // 2
        s.push_str("o5\n"); // pow
        s.push_str("v1\n"); // y
        s.push_str("n2\n"); // 2
                            // C0: nonlinear part of constraint = 0 (pure linear)
        s.push_str("C0\n");
        s.push_str("n0\n");
        // x
        s.push_str("x2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        // r: constraint bound: body >= 1
        s.push_str("r\n");
        s.push_str("2 1\n");
        // b
        s.push_str("b\n");
        s.push_str("0 -10 10\n");
        s.push_str("0 -10 10\n");
        // k
        s.push_str("k1\n");
        s.push_str("1\n");
        // J0: x + y
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        // G0: no linear part in objective (all nonlinear)
        s.push_str("G0 2\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        s
    }

    /// Generate a nonlinear .nl file:
    /// min exp(x) + log(y)  s.t. x + y <= 5,  0.1 <= x <= 10, 0.1 <= y <= 10
    fn nonlinear_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 0 0\n");
        s.push_str(" 0 1\n"); // 0 nonlinear constraints, 1 nonlinear objective
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n"); // 0 nl vars in cons, 2 in objs
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 2 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: minimize, exp(x) + log(y)
        s.push_str("O0 0\n");
        s.push_str("o0\n"); // add
        s.push_str("o44\n"); // exp
        s.push_str("v0\n"); // x
        s.push_str("o43\n"); // log
        s.push_str("v1\n"); // y
                            // C0: linear constraint (nl part = 0)
        s.push_str("C0\n");
        s.push_str("n0\n");
        // x
        s.push_str("x2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        // r: x + y <= 5
        s.push_str("r\n");
        s.push_str("1 5\n");
        // b
        s.push_str("b\n");
        s.push_str("0 0.1 10\n");
        s.push_str("0 0.1 10\n");
        // k
        s.push_str("k1\n");
        s.push_str("1\n");
        // J0: 1*x + 1*y
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        // G0: no linear gradient terms
        s
    }

    /// Generate a .nl file with binary/integer variables:
    /// min x + 2*y + 3*z  s.t. x + y + z >= 1
    /// x in {0,1}, y integer in [0,5], z continuous in [0,10]
    fn mixed_integer_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 3 1 1 0 0\n"); // 3 vars
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 1 1\n"); // 1 binary, 1 integer (linear)
        s.push_str(" 3 3\n"); // nnz
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: minimize, linear
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        // C0: linear
        s.push_str("C0\n");
        s.push_str("n0\n");
        // x
        s.push_str("x3\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        s.push_str("2 0\n");
        // r: x + y + z >= 1
        s.push_str("r\n");
        s.push_str("2 1\n");
        // b: z continuous [0,10], x binary [0,1], y integer [0,5]
        // Variable order: z (continuous), x (binary), y (integer)
        // because linear discrete vars go at the end
        s.push_str("b\n");
        s.push_str("0 0 10\n"); // z continuous
        s.push_str("0 0 1\n"); // x binary
        s.push_str("0 0 5\n"); // y integer
                               // k
        s.push_str("k2\n");
        s.push_str("1\n");
        s.push_str("2\n");
        // J0: 3*z + 1*x + 2*y
        s.push_str("J0 3\n");
        s.push_str("0 3\n"); // z
        s.push_str("1 1\n"); // x
        s.push_str("2 2\n"); // y
                             // G0: same as J0
        s.push_str("G0 3\n");
        s.push_str("0 3\n");
        s.push_str("1 1\n");
        s.push_str("2 2\n");
        s
    }

    /// Equality constraint:
    /// min x + y  s.t. x + y == 5,  0 <= x, 0 <= y
    fn equality_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 0 1\n"); // 0 ranges, 1 eqn
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 2 2\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        s.push_str("C0\n");
        s.push_str("n0\n");
        s.push_str("x2\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        s.push_str("r\n");
        s.push_str("4 5\n"); // equality: body == 5
        s.push_str("b\n");
        s.push_str("2 0\n"); // x >= 0
        s.push_str("2 0\n"); // y >= 0
        s.push_str("k1\n");
        s.push_str("1\n");
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        s.push_str("G0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        s
    }

    /// Range constraint:
    /// min x  s.t. 2 <= x + y <= 8,  0 <= x <= 10, 0 <= y <= 10
    fn range_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 1 0\n"); // 1 range
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 2 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        s.push_str("C0\n");
        s.push_str("n0\n");
        s.push_str("x2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        s.push_str("r\n");
        s.push_str("0 2 8\n"); // range: 2 <= body <= 8
        s.push_str("b\n");
        s.push_str("0 0 10\n");
        s.push_str("0 0 10\n");
        s.push_str("k1\n");
        s.push_str("1\n");
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        s.push_str("G0 1\n");
        s.push_str("0 1\n");
        s
    }

    /// Small MPCC with a complementarity (type-5) constraint bound:
    /// The `r` row `5 2 2` is: type 5, flag=2, complementary variable index 2
    /// (1-based) = y. The body is the linear expression `x`. This is a parser-only
    /// fixture: AMPL MP reads flag 2 as "variable upper bound finite" and would
    /// write flag 3 for `y in [0,10]`, so `from_nl` refuses it as malformed
    /// (#2056). The parser records the raw flag either way.
    fn complementarity_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 0 0\n"); // 2 vars, 1 con, 1 obj, 0 ranges, 0 eqns
        s.push_str(" 0 1\n"); // 0 nl cons, 1 nl obj
        s.push_str(" 0 0\n"); // network
        s.push_str(" 0 2 0\n"); // nlvc, nlvo, nlvb
        s.push_str(" 0 0 0 1\n"); // flags
        s.push_str(" 0 0\n"); // discrete
        s.push_str(" 1 0\n"); // nnz jacobian=1, gradient=0
        s.push_str(" 0 0\n"); // max name lengths
        s.push_str(" 0 0 0 0 0\n"); // common exprs
                                    // O0: minimize (x-1)^2 + (y-1)^2
        s.push_str("O0 0\n");
        s.push_str("o0\n"); // add
        s.push_str("o5\n"); // pow
        s.push_str("o1\n"); // sub
        s.push_str("v0\n"); // x
        s.push_str("n1\n"); // 1
        s.push_str("n2\n"); // 2
        s.push_str("o5\n"); // pow
        s.push_str("o1\n"); // sub
        s.push_str("v1\n"); // y
        s.push_str("n1\n"); // 1
        s.push_str("n2\n"); // 2
                            // C0: linear body (nl part = 0)
        s.push_str("C0\n");
        s.push_str("n0\n");
        s.push_str("x2\n");
        s.push_str("0 0.5\n");
        s.push_str("1 0.5\n");
        // r: complementarity — raw flag 2, complements var #2 (y).
        s.push_str("r\n");
        s.push_str("5 2 2\n");
        // b: 0 <= x <= 10,  0 <= y <= 10
        s.push_str("b\n");
        s.push_str("0 0 10\n");
        s.push_str("0 0 10\n");
        s.push_str("k1\n");
        s.push_str("1\n");
        // J0: constraint body = 1*x0
        s.push_str("J0 1\n");
        s.push_str("0 1\n");
        s
    }

    /// Maximization problem:
    /// max 3*x + 5*y  s.t. x + y <= 10
    fn maximize_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 1 1 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 2 2\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 1\n"); // 1 = maximize
        s.push_str("n0\n");
        s.push_str("C0\n");
        s.push_str("n0\n");
        s.push_str("x2\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        s.push_str("r\n");
        s.push_str("1 10\n");
        s.push_str("b\n");
        s.push_str("0 0 100\n");
        s.push_str("0 0 100\n");
        s.push_str("k1\n");
        s.push_str("1\n");
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        s.push_str("G0 2\n");
        s.push_str("0 3\n");
        s.push_str("1 5\n");
        s
    }

    /// Sumlist expression: min sum(x_i^2) for i=0..3
    fn sumlist_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 4 0 1 0 0\n"); // 4 vars, 0 constraints
        s.push_str(" 0 1\n"); // 1 nonlinear objective
        s.push_str(" 0 0\n");
        s.push_str(" 0 4 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: sum of x_i^2 using o54 (sumlist)
        s.push_str("O0 0\n");
        s.push_str("o54\n"); // sumlist
        s.push_str("4\n"); // 4 terms
        s.push_str("o5\n");
        s.push_str("v0\n");
        s.push_str("n2\n");
        s.push_str("o5\n");
        s.push_str("v1\n");
        s.push_str("n2\n");
        s.push_str("o5\n");
        s.push_str("v2\n");
        s.push_str("n2\n");
        s.push_str("o5\n");
        s.push_str("v3\n");
        s.push_str("n2\n");
        // b: all free
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s
    }

    // ─── Test: header parsing ─────────────────────────────

    // ─── Tests: the `x` segment (initial point), #1225 ────

    // ─── Tests: suffix segments are captured, not read past (#1921) ────

    #[test]
    fn test_suffixes_are_captured() {
        let mut nl = linear_nl();
        nl.push_str("S0 2 sosno\n0 1\n1 -3\nS4 1 ref\n1 2.5\n");
        let parsed = parse_nl_full(&nl).unwrap();
        assert_eq!(
            parsed.suffixes,
            vec![
                NlSuffix {
                    kind: 0,
                    name: "sosno".into(),
                    entries: vec![(0, 1.0), (1, -3.0)],
                },
                NlSuffix {
                    kind: 4,
                    name: "ref".into(),
                    entries: vec![(1, 2.5)],
                },
            ]
        );
    }

    #[test]
    fn test_binary_suffix_segment_transcodes_to_the_text_form() {
        // An integer and a real suffix in the binary body encoding.
        let mut body: Vec<u8> = vec![b'S'];
        for v in [0i32, 2] {
            body.extend_from_slice(&v.to_le_bytes());
        }
        body.extend_from_slice(b"sosno\n");
        for v in [0i32, 1, 1, -1] {
            body.extend_from_slice(&v.to_le_bytes());
        }
        body.push(b'S');
        for v in [4i32, 1] {
            body.extend_from_slice(&v.to_le_bytes());
        }
        body.extend_from_slice(b"ref\n");
        body.extend_from_slice(&1i32.to_le_bytes());
        body.extend_from_slice(&2.5f64.to_le_bytes());

        let nl = linear_nl();
        let mut reader = LineReader::new(&nl);
        let header = parse_header(&mut reader).unwrap();
        let mut out = String::new();
        transcode_binary_body(&header, &body, &mut out).unwrap();
        let mut text = nl.clone();
        text.push_str(&out);
        let parsed = parse_nl_full(&text).unwrap();
        assert_eq!(parsed.suffixes.len(), 2);
        assert_eq!(parsed.suffixes[0].entries, vec![(0, 1.0), (1, -1.0)]);
        assert_eq!(parsed.suffixes[1].entries, vec![(1, 2.5)]);
    }

    #[test]
    fn test_malformed_suffix_entry_errors() {
        let mut nl = linear_nl();
        nl.push_str("S0 1 sosno\n0\n");
        assert!(parse_nl_full(&nl).is_err());
    }

    #[test]
    fn test_initial_point_is_captured_sparsely() {
        // linear_nl()'s x segment gives BOTH columns the value 0.0 — the case a
        // dense `vec![0.0; n_vars]` could not tell from "no starting value".
        let parsed = parse_nl_full(&linear_nl()).unwrap();
        assert_eq!(parsed.initial_point, vec![(0, 0.0), (1, 0.0)]);
    }

    #[test]
    fn test_initial_point_empty_when_segment_absent() {
        let nl = linear_nl().replace("x2\n0 0\n1 0\n", "");
        assert!(!nl.contains("x2"), "fixture still carries an x segment");
        let parsed = parse_nl_full(&nl).unwrap();
        assert!(parsed.initial_point.is_empty());
    }

    #[test]
    fn test_initial_point_partial_segment_names_only_its_columns() {
        let nl = linear_nl().replace("x2\n0 0\n1 0\n", "x1\n1 2.5\n");
        let parsed = parse_nl_full(&nl).unwrap();
        assert_eq!(parsed.initial_point, vec![(1, 2.5)]);
    }

    #[test]
    fn test_initial_point_repeated_column_takes_the_last_value() {
        // The segment is a write sequence, so a later line wins.
        let nl = linear_nl().replace("x2\n0 0\n1 0\n", "x3\n1 1\n0 7\n1 9\n");
        let parsed = parse_nl_full(&nl).unwrap();
        assert_eq!(parsed.initial_point, vec![(0, 7.0), (1, 9.0)]);
    }

    #[test]
    fn test_initial_point_out_of_range_column_dropped() {
        // Column 5 does not exist in a 2-variable problem; ASL ignores it too.
        let nl = linear_nl().replace("x2\n0 0\n1 0\n", "x2\n5 3\n1 4\n");
        let parsed = parse_nl_full(&nl).unwrap();
        assert_eq!(parsed.initial_point, vec![(1, 4.0)]);
    }

    #[test]
    fn test_parse_linear_header() {
        let nl = linear_nl();
        let model = parse_nl(&nl).unwrap();
        assert_eq!(model.n_vars, 2);
        assert_eq!(model.constraints.len(), 1);
        assert_eq!(model.objective_sense, ObjectiveSense::Minimize);
    }

    // ─── Test: linear model evaluation ────────────────────

    #[test]
    fn test_linear_objective_eval() {
        let nl = linear_nl();
        let model = parse_nl(&nl).unwrap();
        // Objective: 2*x + 3*y
        let val = model.evaluate_objective(&[1.0, 2.0]);
        assert!((val - 8.0).abs() < 1e-12, "expected 8.0, got {val}");
    }

    #[test]
    fn test_linear_constraint_eval() {
        let nl = linear_nl();
        let model = parse_nl(&nl).unwrap();
        // Constraint body: x + y (should be <= 10)
        let val = model.evaluate_expr(model.constraints[0].body, &[3.0, 4.0]);
        assert!((val - 7.0).abs() < 1e-12, "expected 7.0, got {val}");
        assert_eq!(model.constraints[0].sense, ConstraintSense::Le);
        assert!((model.constraints[0].rhs - 10.0).abs() < 1e-12);
    }

    #[test]
    fn test_linear_var_bounds() {
        let nl = linear_nl();
        let model = parse_nl(&nl).unwrap();
        assert!((model.variables[0].lb[0] - 0.0).abs() < 1e-12);
        assert!((model.variables[0].ub[0] - 100.0).abs() < 1e-12);
        assert!((model.variables[1].lb[0] - 0.0).abs() < 1e-12);
        assert!((model.variables[1].ub[0] - 100.0).abs() < 1e-12);
    }

    // ─── Test: quadratic ──────────────────────────────────

    #[test]
    fn test_quadratic_objective_eval() {
        let nl = quadratic_nl();
        let model = parse_nl(&nl).unwrap();
        // Objective: x^2 + y^2 at (3, 4) = 25
        let val = model.evaluate_objective(&[3.0, 4.0]);
        assert!((val - 25.0).abs() < 1e-12, "expected 25.0, got {val}");
    }

    #[test]
    fn test_quadratic_constraint_eval() {
        let nl = quadratic_nl();
        let model = parse_nl(&nl).unwrap();
        // Constraint body: x + y (linear, nl part is 0)
        let val = model.evaluate_expr(model.constraints[0].body, &[3.0, 4.0]);
        assert!((val - 7.0).abs() < 1e-12, "expected 7.0, got {val}");
        assert_eq!(model.constraints[0].sense, ConstraintSense::Ge);
        assert!((model.constraints[0].rhs - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_quadratic_structure() {
        let nl = quadratic_nl();
        let model = parse_nl(&nl).unwrap();
        assert!(model.arena.is_quadratic(model.objective));
        assert!(!model.arena.is_linear(model.objective));
    }

    // ─── Test: nonlinear ──────────────────────────────────

    #[test]
    fn test_nonlinear_objective_eval() {
        let nl = nonlinear_nl();
        let model = parse_nl(&nl).unwrap();
        // Objective: exp(x) + log(y) at (1, e) = e + 1
        let val = model.evaluate_objective(&[1.0, std::f64::consts::E]);
        let expected = std::f64::consts::E + 1.0;
        assert!(
            (val - expected).abs() < 1e-12,
            "expected {expected}, got {val}"
        );
    }

    #[test]
    fn test_nonlinear_structure() {
        let nl = nonlinear_nl();
        let model = parse_nl(&nl).unwrap();
        assert!(!model.arena.is_linear(model.objective));
        assert!(!model.arena.is_quadratic(model.objective));
    }

    // ─── Test: mixed integer ──────────────────────────────

    #[test]
    fn test_mixed_integer_var_types() {
        let nl = mixed_integer_nl();
        let model = parse_nl(&nl).unwrap();
        assert_eq!(model.n_vars, 3);
        // Variable order: z (continuous), x (binary), y (integer)
        assert_eq!(model.variables[0].var_type, VarType::Continuous);
        assert_eq!(model.variables[1].var_type, VarType::Binary);
        assert_eq!(model.variables[2].var_type, VarType::Integer);
    }

    #[test]
    fn test_mixed_integer_binary_bounds() {
        let nl = mixed_integer_nl();
        let model = parse_nl(&nl).unwrap();
        // Binary var should have bounds [0, 1]
        assert!((model.variables[1].lb[0] - 0.0).abs() < 1e-12);
        assert!((model.variables[1].ub[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_mixed_integer_eval() {
        let nl = mixed_integer_nl();
        let model = parse_nl(&nl).unwrap();
        // Objective: 3*z + 1*x + 2*y at (z=2, x=1, y=3) = 6+1+6 = 13
        let val = model.evaluate_objective(&[2.0, 1.0, 3.0]);
        assert!((val - 13.0).abs() < 1e-12, "expected 13.0, got {val}");
    }

    // ─── Test: equality constraint ────────────────────────

    #[test]
    fn test_equality_constraint() {
        let nl = equality_nl();
        let model = parse_nl(&nl).unwrap();
        assert_eq!(model.constraints.len(), 1);
        assert_eq!(model.constraints[0].sense, ConstraintSense::Eq);
        assert!((model.constraints[0].rhs - 5.0).abs() < 1e-12);
    }

    // ─── Test: range constraint ───────────────────────────

    #[test]
    fn test_range_constraint() {
        let nl = range_nl();
        let model = parse_nl(&nl).unwrap();
        // Range constraint splits into 2 constraints
        assert_eq!(model.constraints.len(), 2);
        // body >= 2
        assert_eq!(model.constraints[0].sense, ConstraintSense::Ge);
        assert!((model.constraints[0].rhs - 2.0).abs() < 1e-12);
        // body <= 8
        assert_eq!(model.constraints[1].sense, ConstraintSense::Le);
        assert!((model.constraints[1].rhs - 8.0).abs() < 1e-12);
    }

    // ─── Test: complementarity (type-5) ───────────────────

    #[test]
    fn test_complementarity_recovered_not_fabricated() {
        // #658: a type-5 (complementarity) `r` row must be surfaced as a
        // ComplementarityRepr, NOT misread into a fabricated `k <= body <= i`
        // range constraint.
        let nl = complementarity_nl();
        let (model, compl) = parse_nl_with_complementarity(&nl).unwrap();

        // The complementarity row is consumed by the relation — it is NOT an
        // ordinary constraint. Regression for the fabricated-range bug: the old
        // parser produced two bogus range constraints here.
        assert_eq!(
            model.constraints.len(),
            0,
            "complementarity row must not become an ordinary constraint"
        );

        // Exactly one complementarity, complementing variable index 1 (y, the
        // 0-based form of the 1-based `2`), with the AMPL MP flag 2 (body >= 0).
        assert_eq!(compl.len(), 1);
        assert_eq!(compl[0].var_index, 1);
        assert_eq!(compl[0].flag, 2);

        // The recovered body is the linear expression `x` (variable index 0),
        // and its arena id is valid.
        assert!(compl[0].body.0 < model.arena.len());
        assert!(matches!(
            model.arena.get(compl[0].body),
            ExprNode::Variable { index: 0, .. }
        ));
    }

    #[test]
    fn test_complementarity_not_range_via_parse_nl() {
        // `parse_nl` (the complementarity-discarding wrapper) must still drop the
        // fabricated range — the bug was in the model, not just the side channel.
        let model = parse_nl(&complementarity_nl()).unwrap();
        assert_eq!(model.constraints.len(), 0);
        assert_eq!(model.n_vars, 2);
    }

    // ─── Test: maximize ───────────────────────────────────

    #[test]
    fn test_maximize_sense() {
        let nl = maximize_nl();
        let model = parse_nl(&nl).unwrap();
        assert_eq!(model.objective_sense, ObjectiveSense::Maximize);
    }

    #[test]
    fn test_maximize_eval() {
        let nl = maximize_nl();
        let model = parse_nl(&nl).unwrap();
        // Objective: 3*x + 5*y at (2, 3) = 21
        let val = model.evaluate_objective(&[2.0, 3.0]);
        assert!((val - 21.0).abs() < 1e-12, "expected 21.0, got {val}");
    }

    // ─── Test: sumlist ────────────────────────────────────

    #[test]
    fn test_sumlist_eval() {
        let nl = sumlist_nl();
        let model = parse_nl(&nl).unwrap();
        // sum(x_i^2) at (1,2,3,4) = 1+4+9+16 = 30
        let val = model.evaluate_objective(&[1.0, 2.0, 3.0, 4.0]);
        assert!((val - 30.0).abs() < 1e-12, "expected 30.0, got {val}");
    }

    // ─── Test: n_vars consistency ─────────────────────────

    #[test]
    fn test_n_vars_equals_variables_len() {
        for (name, nl_fn) in [
            ("linear", linear_nl as fn() -> String),
            ("quadratic", quadratic_nl),
            ("nonlinear", nonlinear_nl),
            ("mixed_integer", mixed_integer_nl),
            ("equality", equality_nl),
            ("range", range_nl),
            ("maximize", maximize_nl),
            ("sumlist", sumlist_nl),
        ] {
            let model =
                parse_nl(&nl_fn()).unwrap_or_else(|e| panic!("failed to parse {name}: {e}"));
            assert_eq!(
                model.n_vars,
                model.variables.len(),
                "{name}: n_vars mismatch"
            );
        }
    }

    // ─── Test: variable offsets ───────────────────────────

    #[test]
    fn test_variable_offsets_sequential() {
        let nl = linear_nl();
        let model = parse_nl(&nl).unwrap();
        for (i, var) in model.variables.iter().enumerate() {
            assert_eq!(var.offset, i, "var {i} offset should be {i}");
        }
    }

    // ─── Test: empty content error ────────────────────────

    #[test]
    fn test_empty_content_error() {
        let result = parse_nl("");
        assert!(result.is_err());
    }

    // ─── Test: bad header error ───────────────────────────

    #[test]
    fn test_bad_header_error() {
        let result = parse_nl("not a valid nl file\n");
        assert!(result.is_err());
    }

    // ─── Test: unary negation ─────────────────────────────

    #[test]
    fn test_unary_negation() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("o16\n"); // unary neg
        s.push_str("v0\n"); // -x
        s.push_str("b\n");
        s.push_str("3\n"); // free
        let model = parse_nl(&s).unwrap();
        // -x at x=5 should be -5
        let val = model.evaluate_objective(&[5.0]);
        assert!((val - (-5.0)).abs() < 1e-12);
    }

    // ─── Test: multiply expression ────────────────────────

    #[test]
    fn test_multiply_expression() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: x * y
        s.push_str("O0 0\n");
        s.push_str("o2\n"); // multiply
        s.push_str("v0\n");
        s.push_str("v1\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        let model = parse_nl(&s).unwrap();
        // x*y at (3, 7) = 21
        let val = model.evaluate_objective(&[3.0, 7.0]);
        assert!((val - 21.0).abs() < 1e-12);
    }

    // ─── Test: divide expression ──────────────────────────

    #[test]
    fn test_divide_expression() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: x / y
        s.push_str("O0 0\n");
        s.push_str("o3\n"); // divide
        s.push_str("v0\n");
        s.push_str("v1\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        let model = parse_nl(&s).unwrap();
        // x/y at (10, 4) = 2.5
        let val = model.evaluate_objective(&[10.0, 4.0]);
        assert!((val - 2.5).abs() < 1e-12);
    }

    // ─── Test: sin/cos expression ─────────────────────────

    #[test]
    fn test_sin_cos_expression() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: sin(x) + cos(y)
        s.push_str("O0 0\n");
        s.push_str("o0\n");
        s.push_str("o41\n"); // sin
        s.push_str("v0\n");
        s.push_str("o46\n"); // cos
        s.push_str("v1\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        let model = parse_nl(&s).unwrap();
        let x = std::f64::consts::FRAC_PI_2;
        let y = 0.0;
        // sin(pi/2) + cos(0) = 1 + 1 = 2
        let val = model.evaluate_objective(&[x, y]);
        assert!((val - 2.0).abs() < 1e-12, "expected 2.0, got {val}");
    }

    // ─── Test: sqrt expression ────────────────────────────

    #[test]
    fn test_sqrt_expression() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("o39\n"); // sqrt
        s.push_str("v0\n");
        s.push_str("b\n");
        s.push_str("2 0\n"); // x >= 0
        let model = parse_nl(&s).unwrap();
        // sqrt(9) = 3
        let val = model.evaluate_objective(&[9.0]);
        assert!((val - 3.0).abs() < 1e-12);
    }

    // ─── Test: fixed variable bound ───────────────────────

    #[test]
    fn test_fixed_variable_bound() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        s.push_str("b\n");
        s.push_str("4 3.14\n"); // x fixed at 3.14
        s.push_str("1 100\n"); // y <= 100 (upper bound only)
        s.push_str("G0 1\n");
        s.push_str("0 1\n");
        let model = parse_nl(&s).unwrap();
        assert!((model.variables[0].lb[0] - 3.14).abs() < 1e-12);
        assert!((model.variables[0].ub[0] - 3.14).abs() < 1e-12);
        assert!(model.variables[1].lb[0].is_infinite() && model.variables[1].lb[0] < 0.0);
        assert!((model.variables[1].ub[0] - 100.0).abs() < 1e-12);
    }

    // ─── Files that hold more than is read, or less than they say ────

    /// `min x` with `x >= 3` a row, `x` in `[1, 10]`.
    const SMALL: &str = "g3 1 1 0\n 1 1 1 0 0\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n 1 1\n \
                         0 0\n 0 0 0 0 0\nC0\nn0\nO0 0\nn0\nr\n2 3\nb\n0 1 10\nk0\nG0 1\n0 1\n\
                         J0 1\n0 1\n";

    fn refused(text: &str) -> String {
        match parse_nl(text) {
            Ok(_) => panic!("read as a model:\n{text}"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn a_file_cut_short_is_refused() {
        assert_eq!(parse_nl(SMALL).unwrap().constraints.len(), 1);
        let ends = SMALL.match_indices('\n').map(|(at, _)| at + 1);
        for end in ends.filter(|&end| end < SMALL.len()) {
            refused(&SMALL[..end]);
        }
    }

    #[test]
    fn a_segment_that_is_not_understood_is_refused() {
        let with = |from: &str, to: &str| {
            assert!(SMALL.contains(from));
            refused(&SMALL.replacen(from, to, 1))
        };
        // A row without its bound was free, a second entry past the count was left out.
        with("2 3\n", "2\n");
        with("0 1 10\n", "0 1\n");
        with("J0 1\n0 1\n", "J0 1\n0 1\n0 5\n");
        with("J0 1\n0 1\n", "J0 1\n0\n");
        with("J0 1\n0 1\n", "J1 1\n0 1\n");
        with("J0 1\n0 1\n", "J0 1\n1 1\n");
        with("J0 1\n0 1\n", "J0 1\n0 nan\n");
        with("J0 1\n0 1\n", "J0 1\n0 1e999\n");
        with("J0 1\n0 1\n", "J0 99999999999\n0 1\n");
        with("2 3\n", "2 nan\n");
        with("C0\nn0\n", "C7\nn0\n");
        with("O0 0\n", "O0\n");
        with("k0\n", "k0\nS0 88888888888 a\n");
        with("k0\n", "k0\nV9 0 0\nn0\n");
        with("C0\nn0\n", "C0\no54\n77777777777\nn0\n");
        with(" 1 1 1 0 0\n", " 99999999999999 1 1 0 0\n");
        // More integers than variables left `x` continuous.
        with(" 0 0 0 0 0\n 1 1\n", " 0 3 0 0 0\n 1 1\n");
        with(" 0 0 0 0 0\n 1 1\n", " 0 0 0 0 1\n 1 1\n");
    }

    #[test]
    fn logical_constraints_are_refused() {
        // `x >= 5 or x <= 2`, with and without the count in the header.
        let rows = "J0 1\n0 1\nL0\no20\no28\nv0\nn5\no23\nv0\nn2\n";
        let text = SMALL.replace("J0 1\n0 1\n", rows);
        assert!(refused(&text).contains("`L` segment"));
        let text = text.replace(" 1 1 1 0 0\n", " 1 1 1 0 0 1\n");
        assert!(refused(&text).contains("logical constraints"));
    }

    #[test]
    fn the_first_objective_keeps_its_sense() {
        let second = |sense: &str, other: &str| {
            let text = (SMALL.replace(" 1 1 1 0 0\n", " 1 1 2 0 0\n"))
                .replace("O0 0\nn0\n", &format!("O0 {sense}\nn0\nO1 {other}\nn0\n"));
            parse_nl(&text).unwrap().objective_sense
        };
        assert_eq!(second("0", "1"), ObjectiveSense::Minimize);
        assert_eq!(second("1", "0"), ObjectiveSense::Maximize);
    }

    #[test]
    fn comments_are_left_out() {
        let text = (SMALL.replace("C0\n", "C0\t#row\n"))
            .replace("J0 1\n", "J0 1\t#row 2\n")
            .replace(
                " 1 1 1 0 0\n",
                " 1 1 1 0 0\t# vars, rows, objectives, ranges, eqns\n",
            )
            .replace("n0\n", "n0 #zero\n");
        let model = parse_nl(&text).unwrap();
        assert_eq!(model.constraints[0].rhs, 3.0);
    }

    #[test]
    fn integer_constants_are_read() {
        let objective = |line: &str| parse_nl(&SMALL.replace("O0 0\nn0\n", line));
        for (line, value) in [
            ("s-32768", -32768.0),
            ("s7", 7.0),
            ("l2147483647", 2147483647.0),
        ] {
            let model = objective(&format!("O0 0\n{line}\n")).unwrap();
            assert_eq!(model.evaluate_objective(&[0.0]), value, "{line}");
        }
        for line in ["s", "s1.5", "s40000", "l1e3", "l99999999999"] {
            assert!(objective(&format!("O0 0\n{line}\n")).is_err(), "{line}");
        }
    }

    #[test]
    fn a_deep_expression_does_not_overflow_the_stack() {
        let depth = 300_000;
        let deep = format!("O0 0\n{}v0\n", "o16\n".repeat(depth));
        let model = parse_nl(&SMALL.replace("O0 0\nn0\n", &deep)).unwrap();
        assert!(model.arena.len() > depth);
        let list = format!("O0 0\no12\n5\n{}", "v0\n".repeat(5));
        let model = parse_nl(&SMALL.replace("O0 0\nn0\nr", &format!("{list}r"))).unwrap();
        assert_eq!(model.evaluate_objective(&[4.0]), 8.0);
    }

    // ─── Test: no-constraint model ────────────────────────

    #[test]
    fn test_no_constraints() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("G0 1\n");
        s.push_str("0 1\n");
        let model = parse_nl(&s).unwrap();
        assert_eq!(model.n_vars, 1);
        assert!(model.constraints.is_empty());
        let val = model.evaluate_objective(&[7.0]);
        assert!((val - 7.0).abs() < 1e-12);
    }

    // ─── Test: log10 expression ───────────────────────────

    #[test]
    fn test_log10_expression() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("o42\n"); // log10
        s.push_str("v0\n");
        s.push_str("b\n");
        s.push_str("2 0.001\n");
        let model = parse_nl(&s).unwrap();
        // log10(100) = 2
        let val = model.evaluate_objective(&[100.0]);
        assert!((val - 2.0).abs() < 1e-12);
    }

    // ─── Test: nested expression ──────────────────────────

    #[test]
    fn test_nested_expression() {
        // exp(x^2 + y) at x=1, y=2 => exp(3)
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("o44\n"); // exp
        s.push_str("o0\n"); // add
        s.push_str("o5\n"); // pow
        s.push_str("v0\n"); // x
        s.push_str("n2\n"); // 2
        s.push_str("v1\n"); // y
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        let model = parse_nl(&s).unwrap();
        let val = model.evaluate_objective(&[1.0, 2.0]);
        let expected = (3.0_f64).exp();
        assert!(
            (val - expected).abs() < 1e-10,
            "expected {expected}, got {val}"
        );
    }

    // ─── Test: multiple constraints ───────────────────────

    #[test]
    fn test_multiple_constraints() {
        // min x + y  s.t. x + y <= 10, x - y >= -2
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 2 1 0 0\n"); // 2 constraints
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 4 2\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        s.push_str("C0\n");
        s.push_str("n0\n");
        s.push_str("C1\n");
        s.push_str("n0\n");
        s.push_str("x2\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        s.push_str("r\n");
        s.push_str("1 10\n"); // c0: body <= 10
        s.push_str("2 -2\n"); // c1: body >= -2
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s.push_str("k1\n");
        s.push_str("2\n");
        s.push_str("J0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        s.push_str("J1 2\n");
        s.push_str("0 1\n");
        s.push_str("1 -1\n");
        s.push_str("G0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 1\n");
        let model = parse_nl(&s).unwrap();
        assert_eq!(model.constraints.len(), 2);
        // c0: x + y at (3, 4) = 7
        let val0 = model.evaluate_expr(model.constraints[0].body, &[3.0, 4.0]);
        assert!((val0 - 7.0).abs() < 1e-12);
        assert_eq!(model.constraints[0].sense, ConstraintSense::Le);
        // c1: x - y at (3, 4) = -1
        let val1 = model.evaluate_expr(model.constraints[1].body, &[3.0, 4.0]);
        assert!((val1 - (-1.0)).abs() < 1e-12);
        assert_eq!(model.constraints[1].sense, ConstraintSense::Ge);
    }

    // ─── Test: parse_nl_file error on missing file ────────

    #[test]
    fn test_parse_nl_file_missing() {
        let result = parse_nl_file("/nonexistent/path/to/file.nl");
        assert!(result.is_err());
    }

    // ─── Test: binary .nl format yields explicit diagnostic ───

    #[test]
    fn test_binary_string_rejected() {
        // A 'b'-prefixed *string* still refuses: a real binary body embeds raw
        // IEEE-754 doubles that are not valid UTF-8, so it can never arrive as a
        // `&str`. Binary is handled only at the byte-level `parse_nl_file` entry
        // (which transcodes); the string API stays sound-or-refuse.
        let err = parse_nl("b3 1 1 0\n").unwrap_err();
        assert!(matches!(err, NlParseError::BinaryUnsupported));
        let msg = err.to_string();
        assert!(msg.contains("binary .nl format not supported"), "{msg}");
    }

    #[test]
    fn test_parse_nl_file_binary_malformed_errors() {
        // A truncated/garbage binary body must fail loudly (not silently produce a
        // wrong model). Fewer than 10 header lines → InvalidHeader.
        let dir = std::env::temp_dir();
        let path = dir.join(format!("discopt_binary_bad_{}.nl", std::process::id()));
        std::fs::write(&path, b"b3 0 1 0\t# problem\n\x00\xf0\x3f").unwrap();
        let result = parse_nl_file(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);
        assert!(result.is_err(), "malformed binary must error");
    }

    // ─── TAIL-1b: binary ('b') .nl round-trips to the same model as text ───

    /// The transcoded binary model must be byte-for-byte equivalent to the text
    /// model built from the *same* source .gms (st_miqp5, generated by GAMS
    /// CONVERT into both encodings). This is the bound-neutral capability check:
    /// a binary .nl produces the SAME `ModelRepr` as its text twin.
    #[test]
    fn test_binary_nl_roundtrips_to_text_model() {
        let bin_bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixture_st_miqp5_bin.nl"
        ))
        .unwrap();
        let text_str = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixture_st_miqp5_text.nl"
        ))
        .unwrap();

        let transcoded = transcode_binary_nl(&bin_bytes).expect("transcode must succeed");
        // The transcoded header must be 'g' (text) encoding.
        assert!(transcoded.starts_with('g'), "transcoded header must be 'g'");

        let bin_model = parse_nl(&transcoded).expect("transcoded binary parses");
        let text_model = parse_nl(&text_str).expect("text parses");

        // Structural equivalence.
        assert_eq!(bin_model.n_vars, text_model.n_vars, "n_vars");
        assert_eq!(
            bin_model.constraints.len(),
            text_model.constraints.len(),
            "n_constraints"
        );
        assert_eq!(
            bin_model.objective_sense, text_model.objective_sense,
            "objective sense"
        );

        // Numeric equivalence: the objective evaluates identically at several
        // probe points (the nonlinear objective exercises the transcoded opcode
        // stream — o54 sumlist, o2 mult, n constants, v refs).
        let n = bin_model.n_vars;
        for seed in 0..5u64 {
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((seed.wrapping_mul(2654435761).wrapping_add(i as u64)) % 97) as f64;
                    t / 13.0 - 3.0
                })
                .collect();
            let vb = bin_model.evaluate_objective(&x);
            let vt = text_model.evaluate_objective(&x);
            assert!(
                (vb - vt).abs() <= 1e-9 * (1.0 + vt.abs()),
                "objective mismatch at probe {seed}: bin={vb} text={vt}"
            );
        }
    }

    /// The real minlplib snapshot binary (independent provenance from the
    /// GAMS-CONVERT fixture) also transcodes and parses, and matches the text
    /// model numerically — guards against over-fitting to one writer's byte
    /// layout.
    #[test]
    fn test_binary_nl_minlplib_snapshot_parses() {
        let bin_bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixture_st_miqp5_minlplib_bin.nl"
        ))
        .unwrap();
        let text_str = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixture_st_miqp5_text.nl"
        ))
        .unwrap();
        let transcoded = transcode_binary_nl(&bin_bytes).expect("snapshot transcodes");
        let bin_model = parse_nl(&transcoded).expect("snapshot parses");
        let text_model = parse_nl(&text_str).expect("text parses");
        assert_eq!(bin_model.n_vars, text_model.n_vars);
        assert_eq!(bin_model.constraints.len(), text_model.constraints.len());
        // Objective agrees at the origin-ish probe.
        let x = vec![0.5_f64; bin_model.n_vars];
        let vb = bin_model.evaluate_objective(&x);
        let vt = text_model.evaluate_objective(&x);
        assert!(
            (vb - vt).abs() <= 1e-9 * (1.0 + vt.abs()),
            "bin={vb} text={vt}"
        );
    }

    // ─── Test: coefficient -1 optimization ────────────────

    #[test]
    fn test_neg_coefficient() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("n0\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        // G0: 1*x + (-1)*y
        s.push_str("G0 2\n");
        s.push_str("0 1\n");
        s.push_str("1 -1\n");
        let model = parse_nl(&s).unwrap();
        // x - y at (5, 3) = 2
        let val = model.evaluate_objective(&[5.0, 3.0]);
        assert!((val - 2.0).abs() < 1e-12);
    }

    // ─── Test: subtraction expression ─────────────────────

    #[test]
    fn test_subtraction_expression() {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: x - y
        s.push_str("O0 0\n");
        s.push_str("o1\n"); // subtract
        s.push_str("v0\n");
        s.push_str("v1\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        let model = parse_nl(&s).unwrap();
        let val = model.evaluate_objective(&[10.0, 3.0]);
        assert!((val - 7.0).abs() < 1e-12);
    }

    // ─── C-5: floor/ceil/round/trunc/intdiv must REFUSE, not silently misparse ───
    //
    // Before this fix each of these opcodes was silently rewritten to a different
    // operator: floor/ceil/round/trunc → identity, intdiv → real division. That made
    // the parser accept a *different* problem than the file encoded, and the solver
    // then certified the wrong optimum. The sound behavior (no IR/relaxation support
    // exists) is a loud refusal. These tests fail on the pre-fix code (parse_nl
    // returns Ok with a wrong expression) and pass after (parse_nl returns the
    // UnsupportedOpcode error naming the operator).

    /// #3031: an expression that calls an external function is refused by its name, wherever
    /// the call is, and not as a line that nobody expected.
    #[test]
    fn external_function_call_is_refused_by_name() {
        let call = |nl: &str| match parse_nl(nl).unwrap_err() {
            NlParseError::ExternalFunction { name, index } => (name, index),
            other => panic!("expected ExternalFunction, got {other:?}"),
        };
        let nl = nl_with_unary_obj("f0 1\n");
        let declared = nl.replacen("O0 0\n", "F1 0 1 other\nF0 1 -1 my_square\nO0 0\n", 1);
        assert_ne!(nl, declared);
        // As an operand, as Pyomo writes it, with arguments that are strings.
        let inside = declared.replacen("f0 1\n", "o0\nv0\nf0 3\nh4:data\nn2\n", 1);
        // Declared after the call.
        let after = format!("{nl}F0 0 1 my_square\n");
        for nl in [&declared, &inside, &after] {
            assert_eq!(call(nl), (Some("my_square".into()), 0));
            let message = parse_nl(nl).unwrap_err().to_string();
            assert!(
                message.contains("AMPL external functions are not supported")
                    && message.contains("'my_square' (f0)"),
                "{message}"
            );
        }
        // Not declared: only its number is known.
        assert_eq!(call(&nl), (None, 0));
        assert!(parse_nl(&nl).unwrap_err().to_string().contains("calls f0,"));
        // Not a call at all.
        for line in ["f\n", "fx 1\n", "f-1 1\n"] {
            let err = parse_nl(&nl_with_unary_obj(line)).unwrap_err();
            assert!(matches!(err, NlParseError::Parse(_)), "{line:?}: {err:?}");
        }
    }

    /// A function that is declared and that nothing calls leaves the model as it is.
    #[test]
    fn external_function_without_a_call_is_no_obstacle() {
        let nl = nl_with_unary_obj("o16\n");
        let declared = nl.replacen("O0 0\n", "F0 1 -1 my_square\nO0 0\n", 1);
        assert_ne!(nl, declared);
        let (plain, with) = (parse_nl(&nl).unwrap(), parse_nl(&declared).unwrap());
        for x in [-2.0, 0.5] {
            assert_eq!(
                plain.arena.evaluate(plain.objective, &[x]),
                with.arena.evaluate(with.objective, &[x])
            );
        }
    }

    /// The same diagnostic for the binary encoding.
    #[test]
    fn external_function_in_a_binary_file_is_refused_as_such() {
        let header = linear_nl().replacen('g', "b", 1);
        let header: String = header.lines().take(10).map(|l| format!("{l}\n")).collect();
        let int = |v: i32| v.to_le_bytes();
        let call = [&b"C"[..], &int(0), b"f", &int(3), &int(1), b"v", &int(0)].concat();
        let declares = [&b"F"[..], &int(3), &int(0), &int(1), &int(2), b"sq"].concat();
        let both = [&declares[..], &call].concat();
        for (body, known) in [(call, None), (both, Some("sq"))] {
            let file = [header.as_bytes(), &body].concat();
            match parse_nl_bytes(&file).err().expect("a refusal") {
                NlParseError::ExternalFunction { name, index } => {
                    assert_eq!((name.as_deref(), index), (known, 3));
                }
                other => panic!("expected ExternalFunction, got {other:?}"),
            }
        }
    }

    /// Build a single-objective .nl whose objective is `<unary-op>(v0)`.
    fn nl_with_unary_obj(opcode_line: &str) -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str(opcode_line);
        s.push_str("v0\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s
    }

    /// Build a single-objective .nl whose objective is `<binary-op>(v0, v1)`.
    fn nl_with_binary_obj(opcode_line: &str) -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str(opcode_line);
        s.push_str("v0\n");
        s.push_str("v1\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s
    }

    fn assert_unsupported(content: &str, expect_name: &str, expect_opcode: i32) {
        let err = parse_nl(content)
            .err()
            .unwrap_or_else(|| panic!("expected UnsupportedOpcode for o{expect_opcode}, got Ok"));
        match err {
            NlParseError::UnsupportedOpcode { name, opcode } => {
                assert_eq!(name, expect_name, "operator name");
                assert_eq!(opcode, expect_opcode, "opcode number");
            }
            other => panic!("expected UnsupportedOpcode({expect_name}), got {other:?}"),
        }
        // The Display message must name the operator so the failure is actionable.
        let msg = parse_nl(content).unwrap_err().to_string();
        assert!(
            msg.contains(expect_name) && msg.contains("unsupported"),
            "message should name '{expect_name}' and say unsupported, got: {msg}"
        );
    }

    #[test]
    fn test_floor_opcode_refused_not_identity() {
        // o13 floor: pre-fix parsed to identity (floor(v0) == v0 == 1.7 at v0=1.7).
        assert_unsupported(&nl_with_unary_obj("o13\n"), "floor", 13);
    }

    #[test]
    fn test_ceil_opcode_refused_not_identity() {
        // o14 ceil: pre-fix parsed to identity.
        assert_unsupported(&nl_with_unary_obj("o14\n"), "ceil", 14);
    }

    #[test]
    fn test_round_opcode_refused_not_identity() {
        // o57 round (binary): pre-fix returned the left operand (identity).
        assert_unsupported(&nl_with_binary_obj("o57\n"), "round", 57);
    }

    #[test]
    fn test_trunc_opcode_refused_not_identity() {
        // o58 trunc (binary): pre-fix returned the left operand (identity).
        assert_unsupported(&nl_with_binary_obj("o58\n"), "trunc", 58);
    }

    #[test]
    fn test_intdiv_opcode_refused_not_real_div() {
        // o55 intdiv: pre-fix rewrote to real Div (7 intdiv 2 -> 3.5 instead of 3).
        assert_unsupported(&nl_with_binary_obj("o55\n"), "intdiv", 55);
    }

    // ─── C-8: common opcodes o76/o77/o78 (power forms), o11/o12 (min/max),
    //          o48 (atan2 — refuse), o35 (if — refuse, but for a number) ───
    //
    // Pre-fix, every one of these hit the `_ => UnknownOpcode` fallthrough and the
    // parse aborted with a bare "unknown opcode" error, rejecting a large slice of
    // AMPL/Pyomo-exported .nl (AMPL emits o77 for `x**2` routinely, o76 for `x**n`).
    // Fixed opcodes now parse to the correct IR; genuinely unrepresentable ones
    // (atan2, an if on a variable) refuse loudly via UnsupportedOpcode (never silent misparse).

    /// Build a single-objective .nl whose objective is an n-ary op over v0..v{n-1}.
    /// `opcode` is e.g. "o11" (minlist) or "o12" (maxlist).
    fn nl_with_nary_obj(opcode: &str, n: usize) -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(&format!(" {n} 0 1 0 0\n"));
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(&format!(" 0 {n} 0\n"));
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str(opcode);
        s.push('\n');
        s.push_str(&format!("{n}\n")); // n-ary count line
        for i in 0..n {
            s.push_str(&format!("v{i}\n"));
        }
        s.push_str("b\n");
        for _ in 0..n {
            s.push_str("3\n");
        }
        s
    }

    #[test]
    fn test_o77_2pow_is_square_not_unknown() {
        // o77 (OP2POW): unary `x^2`. Pre-fix: UnknownOpcode(77) -> parse fails.
        // Post-fix: parses to Pow(v0, 2); (3)^2 = 9.
        let model = parse_nl(&nl_with_unary_obj("o77\n")).expect("o77 must parse");
        let val = model.evaluate_objective(&[3.0]);
        assert!(
            (val - 9.0).abs() < 1e-12,
            "o77 x^2 at 3 must be 9, got {val}"
        );
    }

    #[test]
    fn test_o76_1pow_is_power_with_constant_exponent() {
        // o76 (OP1POW): `base ^ const`. Stream: o76, <base expr>, n<const>.
        // Build min x^3 as objective: o76 / v0 / n3. (2)^3 = 8.
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("o76\n");
        s.push_str("v0\n");
        s.push_str("n3\n");
        s.push_str("b\n");
        s.push_str("3\n");
        let model = parse_nl(&s).expect("o76 must parse");
        let val = model.evaluate_objective(&[2.0]);
        assert!(
            (val - 8.0).abs() < 1e-12,
            "o76 x^3 at 2 must be 8, got {val}"
        );
    }

    #[test]
    fn test_o78_cpow_is_constant_base_to_var_power() {
        // o78 (OPCPOW): `const ^ exp`. Stream: o78, n<const>, <exp expr>.
        // Build min 2^x: o78 / n2 / v0. 2^3 = 8.
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str("o78\n");
        s.push_str("n2\n");
        s.push_str("v0\n");
        s.push_str("b\n");
        s.push_str("3\n");
        let model = parse_nl(&s).expect("o78 must parse");
        let val = model.evaluate_objective(&[3.0]);
        assert!(
            (val - 8.0).abs() < 1e-12,
            "o78 2^x at 3 must be 8, got {val}"
        );
    }

    #[test]
    fn test_o11_minlist_is_minimum() {
        // o11 (MINLIST): n-ary min. min over {v0,v1,v2} at (5,2,8) = 2.
        let model = parse_nl(&nl_with_nary_obj("o11", 3)).expect("o11 must parse");
        let val = model.evaluate_objective(&[5.0, 2.0, 8.0]);
        assert!((val - 2.0).abs() < 1e-12, "o11 min must be 2, got {val}");
    }

    #[test]
    fn test_o12_maxlist_is_maximum() {
        // o12 (MAXLIST): n-ary max. max over {v0,v1,v2} at (5,2,8) = 8.
        let model = parse_nl(&nl_with_nary_obj("o12", 3)).expect("o12 must parse");
        let val = model.evaluate_objective(&[5.0, 2.0, 8.0]);
        assert!((val - 8.0).abs() < 1e-12, "o12 max must be 8, got {val}");
    }

    #[test]
    fn test_o48_atan2_refused_not_misparsed() {
        // o48 (atan2): binary; no Atan2 in the IR. Must refuse loudly rather than
        // silently drop an operand or misuse single-arg atan.
        assert_unsupported(&nl_with_binary_obj("o48\n"), "atan2", 48);
    }

    #[test]
    fn test_o35_if_refused_not_misparsed() {
        // o35 (OPIFnl): if-then-else; not representable. Refuse loudly, whatever the
        // condition is made of (o29 is `>`), and name the `if`.
        for condition in ["v0", "o0\nv0\nn1", "o29\nv0\nn0", "o0\no29\nv0\nn0\nn1"] {
            assert_unsupported(&nl_with_if_obj(condition, "v1", "v2"), "if", 35);
        }
        // In an operand of an `if` that is read, it is the operator itself.
        assert_unsupported(&nl_with_if_obj("n1", "v1", "o13\nv2"), "floor", 13);
        let inner = "o35\nv0\nv1\nv2";
        assert_unsupported(&nl_with_if_obj("n1", "v1", inner), "if", 35);
    }

    /// #3021: the condition is a number, so the `if` is one of its two operands.
    #[test]
    fn test_o35_if_with_a_number_is_its_branch() {
        let mut read = 0;
        for (condition, holds) in [
            ("n1", true),
            ("n-0.5", true),
            ("s3", true),
            ("l1", true),
            ("n0", false),
            ("n-0", false),
            ("s0", false),
        ] {
            // Not linear where the other operand is read.
            let model = parse_nl(&nl_with_if_obj(condition, "v0", "o2\nv1\nv1")).unwrap();
            let value = model.evaluate_objective(&[5.0, 3.0, 0.0]);
            assert_eq!(value, if holds { 5.0 } else { 9.0 }, "{condition}");
            assert_eq!(model.arena.is_linear(model.objective), holds, "{condition}");
            read += 1;
        }
        assert_eq!(read, 7);
        // The operand that is not used is read to its end, and the operators around the `if`
        // and in it get what is theirs: `v2 - (if 0 then .. else (if 1 then v0 else v1)) * 2`.
        let inner = "o35\nn1\nv0\nv1";
        let mut s = nl_with_if_obj("n0", "o54\n3\nv0\nv1\nv2", inner);
        s = s.replacen("o35\n", "o1\nv2\no2\no35\n", 1);
        s = s.replace("b\n3\n", "n2\nb\n3\n");
        let model = parse_nl(&s).unwrap();
        assert_eq!(model.evaluate_objective(&[5.0, 3.0, 100.0]), 90.0);
    }

    /// The same in the binary format.
    #[test]
    fn test_o35_if_transcodes_with_three_operands() {
        let mut bytes: Vec<u8> = Vec::new();
        let number = |v: f64| [&b"n"[..], &v.to_le_bytes()].concat();
        let int = |c: u8, v: i32| [&[c][..], &v.to_le_bytes()].concat();
        for part in [int(b'o', 35), number(1.0), int(b'v', 0), int(b'v', 1)] {
            bytes.extend(part);
        }
        let mut out = String::new();
        let mut cur = BinCursor::new(&bytes, 0);
        transcode_expr(&mut cur, &mut out).unwrap();
        assert!(!cur.has_more());
        assert_eq!(out, "o35\nn1\nv0\nv1\n");
    }

    /// An objective `if condition then a else b` over `v0`, `v1` and `v2`.
    fn nl_with_if_obj(condition: &str, a: &str, b: &str) -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 3 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 3 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        s.push_str("O0 0\n");
        s.push_str(&format!("o35\n{condition}\n{a}\n{b}\n"));
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s
    }

    // ─── C-7: defined variables (V segments) are inlined, not discarded ─────
    //
    // Pre-fix, a V segment was parsed then dropped (never pushed to `var_nodes`),
    // so any later `v<idx>` reference to a defined var (idx >= n_vars) hit the
    // "variable index out of range" error and the whole instance failed to parse.
    // Post-fix, the defined var's expression (linear part + nonlinear body) is
    // inlined into `var_nodes` so references resolve to the subexpression.

    /// A .nl with one defined variable `V2 = 2*v0 + v1^2` (n_vars=2, so the
    /// defined var occupies index 2), referenced by the objective as `min v2`.
    ///   objective(x, y) = 2x + y^2
    fn defined_var_nl() -> String {
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 2 0 1 0 0\n"); // 2 real vars, 0 cons, 1 obj
        s.push_str(" 0 1\n"); // 0 nl cons, 1 nl obj
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0\n"); // 2 nl vars in objs
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0 0 0\n"); // 1 common expr (defined var referenced in objs)
                                    // V2: defined var, 1 linear term (2*v0), then nonlinear body v1^2.
        s.push_str("V2 1 0\n");
        s.push_str("0 2\n"); // linear part: coeff 2 on v0
        s.push_str("o5\n"); // nonlinear body: pow
        s.push_str("v1\n");
        s.push_str("n2\n");
        // O0: minimize, objective = v2 (the defined variable)
        s.push_str("O0 0\n");
        s.push_str("v2\n");
        s.push_str("b\n");
        s.push_str("3\n");
        s.push_str("3\n");
        s
    }

    #[test]
    fn test_defined_variable_inlined_and_evaluated() {
        // Pre-fix: parse_nl errors ("variable index 2 out of range").
        // Post-fix: v2 inlines to 2*v0 + v1^2; at (x=3, y=4): 6 + 16 = 22.
        let model = parse_nl(&defined_var_nl()).expect("defined-var .nl must parse");
        let val = model.evaluate_objective(&[3.0, 4.0]);
        assert!(
            (val - 22.0).abs() < 1e-12,
            "defined var 2*x + y^2 at (3,4) must be 22, got {val}"
        );
        // Independent-evaluation cross-check at two more points.
        let v2 = model.evaluate_objective(&[0.0, 5.0]); // 0 + 25
        assert!((v2 - 25.0).abs() < 1e-12, "at (0,5) expected 25, got {v2}");
        let v3 = model.evaluate_objective(&[-1.0, 2.0]); // -2 + 4
        assert!((v3 - 2.0).abs() < 1e-12, "at (-1,2) expected 2, got {v3}");
    }

    #[test]
    fn test_defined_variable_chained_reference() {
        // A defined var referencing an EARLIER defined var must resolve.
        // n_vars=1 (v0). V1 = v0 + 1 (index 1). V2 = v1 * v1 (index 2, refs v1).
        // objective = v2 = (v0 + 1)^2. At v0=3: 16.
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 1 0 1 0 0\n");
        s.push_str(" 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 1 0\n");
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 2 0 0 0\n"); // 2 common exprs
                                    // V1 = v0 + 1  (0 linear terms; nonlinear body o0 v0 n1)
        s.push_str("V1 0 0\n");
        s.push_str("o0\n");
        s.push_str("v0\n");
        s.push_str("n1\n");
        // V2 = v1 * v1  (references the earlier defined var v1)
        s.push_str("V2 0 0\n");
        s.push_str("o2\n");
        s.push_str("v1\n");
        s.push_str("v1\n");
        s.push_str("O0 0\n");
        s.push_str("v2\n");
        s.push_str("b\n");
        s.push_str("3\n");
        let model = parse_nl(&s).expect("chained defined-var .nl must parse");
        let val = model.evaluate_objective(&[3.0]);
        assert!(
            (val - 16.0).abs() < 1e-12,
            "(v0+1)^2 at 3 must be 16, got {val}"
        );
    }

    // ─── C-9: objective-only nonlinear integer block when nlvo > nlvc ───────
    //
    // AMPL edge case (ex1252a): when more nonlinear vars live in objectives than
    // constraints (nlvb < nlvc < nlvo), the objective-only nonlinear group is
    // [nlvc, nlvo) and its integer tail is the LAST nlvoi of that group. The old
    // `(nlvo - nlvb)`-sized formula placed the tail out of range, silently leaving
    // those variables Continuous — relaxing integrality, enlarging the feasible set,
    // and admitting a false-feasible incumbent below the true optimum. Locked here.
    #[test]
    fn test_nlvo_gt_nlvc_objective_only_integer_block_typed() {
        // Header shape: nlvb=1 < nlvc=2 < nlvo=4, nlvoi=2 (last 2 of the obj-only
        // group [2,4) are integer). n_vars=4. Expect vars 2,3 Integer; 0,1 Continuous.
        let mut s = String::new();
        s.push_str("g3 1 1 0\n");
        s.push_str(" 4 1 1 0 0\n"); // 4 vars, 1 con, 1 obj
        s.push_str(" 1 1\n"); // 1 nl con, 1 nl obj
        s.push_str(" 0 0\n");
        s.push_str(" 2 4 1\n"); // nlvc=2, nlvo=4, nlvb=1
        s.push_str(" 0 0 0 1\n");
        s.push_str(" 0 0 0 0 2\n"); // line 6: ... nlvoi=2 (obj-only nl integers)
        s.push_str(" 0 0\n");
        s.push_str(" 0 0\n");
        s.push_str(" 0 0 0 0 0\n");
        // O0: minimize v0 + v1 + v2 + v3 (nl so the vars register as nonlinear)
        s.push_str("O0 0\n");
        s.push_str("o54\n");
        s.push_str("4\n");
        s.push_str("v0\n");
        s.push_str("v1\n");
        s.push_str("v2\n");
        s.push_str("v3\n");
        // C0: nl part references v0,v1 (nlvc=2)
        s.push_str("C0\n");
        s.push_str("o0\n");
        s.push_str("v0\n");
        s.push_str("v1\n");
        s.push_str("x4\n");
        s.push_str("0 0\n");
        s.push_str("1 0\n");
        s.push_str("2 0\n");
        s.push_str("3 0\n");
        s.push_str("r\n");
        s.push_str("1 10\n");
        s.push_str("b\n");
        s.push_str("0 0 5\n");
        s.push_str("0 0 5\n");
        s.push_str("0 0 5\n");
        s.push_str("0 0 5\n");
        let model = parse_nl(&s).expect("nlvo>nlvc .nl must parse");
        assert_eq!(model.variables[0].var_type, VarType::Continuous, "v0");
        assert_eq!(model.variables[1].var_type, VarType::Continuous, "v1");
        assert_eq!(
            model.variables[2].var_type,
            VarType::Integer,
            "v2 must be integer (obj-only nl integer tail); regression would leave it Continuous"
        );
        assert_eq!(model.variables[3].var_type, VarType::Integer, "v3");
    }

    // ─── Corpus regression: all in-repo MINLPLib .nl still parse ────────────
    #[test]
    fn test_minlplib_corpus_all_parse() {
        // Zero-regression guard for the parser changes (C-7/C-8): every .nl in the
        // 61-file corpus must still parse. Path is resolved relative to the crate.
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        let entries =
            std::fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read corpus dir {dir}: {e}"));
        let mut n_parsed = 0usize;
        for entry in entries {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("nl") {
                continue;
            }
            let p = path.to_string_lossy().to_string();
            parse_nl_file(&p).unwrap_or_else(|e| panic!("corpus file {p} failed to parse: {e}"));
            n_parsed += 1;
        }
        assert!(
            n_parsed >= 61,
            "expected >= 61 corpus .nl, parsed {n_parsed}"
        );
    }
}
