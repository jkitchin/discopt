//! Models read from files: MPS, CPLEX-LP and AMPL's `.nl`.

use crate::logic::Logic;
use crate::model::Token;
use crate::nl::{sos_sets, with_complementarity};
use crate::{Constr, Expr, Model, ModelError, Var};
use discopt_core::expr::{
    ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, VarType,
};
use discopt_core::lp_file::{read_lp_bytes, LpFileModel};
use discopt_core::mps::read_mps_str;
use discopt_core::nl_parser::{parse_nl_bytes, parse_nl_full, ParsedNl};
use std::path::Path;

/// Longest an expression of a `.nl` file may get when its shared parts are written out
/// where they are read. [`solve_nl`](crate::solve_nl) shares them and has no such limit.
const MAX_TOKENS: usize = 20_000_000;

/// A [`Model`] read from a file, with the handles of what is in it.
///
/// ```
/// use discopt_solver::ModelFile;
///
/// let text = "max\n obj: 2 x + 3 y\nst\n c: x + y <= 4\nbounds\n x <= 3\ngeneral\n y\nend\n";
/// let mut file = ModelFile::from_lp(text)?;
/// let s = file.model.solve()?;
/// assert_eq!(s.objective, Some(12.0));
/// let y = file.var("y").unwrap();
/// assert_eq!(s.value(y)?, 4.0);
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
#[derive(Debug)]
pub struct ModelFile {
    /// The model.
    pub model: Model,
    /// The variables with their names, in the order of the file. `.nl` files name none:
    /// theirs are `x0`, `x1` and so on.
    pub vars: Vec<(String, Var)>,
    /// The constraints with their names, in the order of the file.
    pub constraints: Vec<(String, Constr)>,
}

pub(crate) fn bad(why: impl ToString) -> ModelError {
    ModelError::BadFile(why.to_string())
}

impl ModelFile {
    /// Read `path`, by its ending: `.mps`, `.lp` or `.nl`, the last as text or binary.
    pub fn read(path: impl AsRef<Path>) -> Result<ModelFile, ModelError> {
        let path = path.as_ref();
        let ending = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let ending = ending.to_ascii_lowercase();
        if !["mps", "lp", "nl"].contains(&ending.as_str()) {
            return Err(bad(format!("{}: not .mps, .lp or .nl", path.display())));
        }
        let bytes = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        match ending.as_str() {
            "mps" => Self::from_mps(&String::from_utf8_lossy(&bytes)),
            "lp" => Self::from_lp(&String::from_utf8_lossy(&bytes)),
            _ => Self::from_parsed(&parse_nl_bytes(&bytes).map_err(bad)?),
        }
    }

    /// Read the text of an MPS file in free format, as HiGHS does: an integer column between
    /// markers with no bounds of its own is in `[0, 1]`. One with a quadratic objective is
    /// refused.
    pub fn from_mps(text: &str) -> Result<ModelFile, ModelError> {
        let f = read_mps_str(text).map_err(bad)?;
        if f.has_hessian {
            return Err(bad("the quadratic objective of an MPS file is not read"));
        }
        // The two readers return the same parts.
        Self::from_columns(LpFileModel {
            num_row: f.num_row,
            num_col: f.num_col,
            a_start: f.a_start,
            a_index: f.a_index,
            a_value: f.a_value,
            col_cost: f.col_cost,
            offset: f.offset,
            maximize: f.maximize,
            col_lower: f.col_lower,
            col_upper: f.col_upper,
            row_lower: f.row_lower,
            row_upper: f.row_upper,
            integrality: f.integrality,
            col_names: f.col_names,
            row_names: f.row_names,
            objective_name: String::new(),
            hessian: None,
        })
    }

    /// Read the text of a CPLEX-LP file, as HiGHS does, a quadratic objective included.
    pub fn from_lp(text: &str) -> Result<ModelFile, ModelError> {
        Self::from_columns(read_lp_bytes(text.as_bytes()).map_err(bad)?)
    }

    fn from_columns(f: LpFileModel) -> Result<ModelFile, ModelError> {
        let mut model = Model::new();
        let name = |names: &[String], k: usize, letter: &str| match names.get(k) {
            Some(name) => name.clone(),
            None => format!("{letter}{k}"),
        };
        let mut vars = Vec::with_capacity(f.num_col);
        for j in 0..f.num_col {
            let kind = f.integrality.get(j).copied().unwrap_or(0);
            let (lower, upper) = (f.col_lower[j], f.col_upper[j]);
            let ty = match kind {
                0 | 2 => VarType::Continuous,
                _ => VarType::Integer,
            };
            // 2 and 3 are zero or within the bounds.
            let v = if kind >= 2 {
                let v = model.add_var(ty, lower.min(0.0), upper.max(0.0))?;
                model.add_semicontinuous(v, lower, upper)?;
                v
            } else {
                model.add_var(ty, lower, upper)?
            };
            let name = name(&f.col_names, j, "x");
            model.set_var_name(v, &name)?;
            vars.push((name, v));
        }
        let mut rows = vec![Expr::from(0.0); f.num_row];
        let mut objective = Expr::from(f.offset);
        for (j, &(_, v)) in vars.iter().enumerate() {
            for k in f.a_start[j]..f.a_start[j + 1] {
                rows[f.a_index[k]] += f.a_value[k] * v;
            }
            objective += f.col_cost[j] * v;
        }
        if let Some(h) = &f.hessian {
            // `x'Hx / 2` from the lower triangle.
            for j in 0..h.dim {
                for k in h.start[j]..h.start[j + 1] {
                    let (i, a) = (h.index[k], h.value[k]);
                    let (x, y) = (vars[i].1, vars[j].1);
                    if a != 0.0 {
                        objective += match i == j {
                            true => (0.5 * a) * x.pow(2.0),
                            false => a * (x * y),
                        };
                    }
                }
            }
        }
        let mut constraints = Vec::with_capacity(f.num_row);
        for (i, row) in rows.into_iter().enumerate() {
            let c = model.add_constraint(f.row_lower[i], row, f.row_upper[i])?;
            let name = name(&f.row_names, i, "c");
            model.set_constraint_name(c, &name)?;
            constraints.push((name, c));
        }
        let sense = match f.maximize {
            true => ObjectiveSense::Maximize,
            false => ObjectiveSense::Minimize,
        };
        model.set_objective(sense, objective)?;
        Ok(ModelFile {
            model,
            vars,
            constraints,
        })
    }

    /// Read the text of an AMPL `.nl` file, its complementarity relations, SOS sets and
    /// start point included.
    pub fn from_nl(text: &str) -> Result<ModelFile, ModelError> {
        Self::from_parsed(&parse_nl_full(text).map_err(bad)?)
    }

    fn from_parsed(nl: &ParsedNl) -> Result<ModelFile, ModelError> {
        let sets = sos_sets(&nl.suffixes, nl.model.n_vars).map_err(bad)?;
        let source = with_complementarity(&nl.model, &nl.complementarities).map_err(bad)?;
        let mut model = Model::new();
        let mut vars = Vec::with_capacity(source.n_vars);
        for (j, v) in source.variables.iter().enumerate() {
            if v.size != 1 {
                return Err(bad(format!("{} is an array", v.name)));
            }
            let open = |b: f64| {
                if b.abs() >= 1e20 {
                    b.signum() * f64::INFINITY
                } else {
                    b
                }
            };
            let handle = model.add_var(v.var_type, open(v.lb[0]), open(v.ub[0]))?;
            vars.push((format!("x{j}"), handle));
        }
        let handles: Vec<Var> = vars.iter().map(|v| v.1).collect();
        model.set_objective(
            source.objective_sense,
            expression(&source, source.objective, &handles)?,
        )?;
        let mut constraints = Vec::with_capacity(source.constraints.len());
        for (k, c) in source.constraints.iter().enumerate() {
            let body = expression(&source, c.body, &handles)?;
            let (lower, upper) = match c.sense {
                ConstraintSense::Le => (f64::NEG_INFINITY, c.rhs),
                ConstraintSense::Ge => (c.rhs, f64::INFINITY),
                ConstraintSense::Eq => (c.rhs, c.rhs),
            };
            let handle = model.add_constraint(lower, body, upper)?;
            let name = c.name.clone().unwrap_or(format!("c{k}"));
            model.set_constraint_name(handle, &name)?;
            constraints.push((name, handle));
        }
        for set in sets {
            if let Logic::Sos {
                name,
                most,
                members,
            } = set
            {
                let members: Vec<Var> = members.iter().map(|&j| handles[j]).collect();
                let c = match most {
                    1 => model.add_sos1(&members)?,
                    _ => model.add_sos2(&members)?,
                };
                constraints.push((name, c));
            }
        }
        let start: Vec<(Var, f64)> = (nl.initial_point.iter())
            .map(|&(j, v)| (handles[j], v))
            .collect();
        model.set_start(&start)?;
        Ok(ModelFile {
            model,
            vars,
            constraints,
        })
    }

    /// The first variable of this name.
    pub fn var(&self, name: &str) -> Option<Var> {
        self.vars.iter().find(|v| v.0 == name).map(|v| v.1)
    }

    /// The first constraint of this name.
    pub fn constraint(&self, name: &str) -> Option<Constr> {
        self.constraints.iter().find(|c| c.0 == name).map(|c| c.1)
    }
}

/// `root` as an [`Expr`], its shared parts written out.
fn expression(model: &ModelRepr, root: ExprId, vars: &[Var]) -> Result<Expr, ModelError> {
    enum Step {
        Visit(ExprId),
        Emit(Token),
    }
    let mut tokens = Vec::new();
    let mut stack = vec![Step::Visit(root)];
    while let Some(step) = stack.pop() {
        if tokens.len() + stack.len() > MAX_TOKENS {
            return Err(bad(
                "an expression too long with its shared parts written out",
            ));
        }
        let id = match step {
            Step::Emit(t) => {
                tokens.push(t);
                continue;
            }
            Step::Visit(id) => id,
        };
        // `first`, then each of the others joined to what is there.
        let mut chain = |ids: &[ExprId], join: &Token| {
            for &id in ids.iter().skip(1).rev() {
                stack.push(Step::Emit(join.clone()));
                stack.push(Step::Visit(id));
            }
            stack.push(Step::Visit(ids[0]));
        };
        match model.arena.get(id) {
            ExprNode::Constant(v) => tokens.push(Token::Const(*v)),
            ExprNode::Variable { index, .. } => tokens.push(Token::Var(vars[*index])),
            ExprNode::BinaryOp { op, left, right } => chain(&[*left, *right], &Token::Bin(*op)),
            ExprNode::UnaryOp { op, operand } => {
                stack.push(Step::Emit(match op {
                    discopt_core::expr::UnOp::Neg => Token::Neg,
                    discopt_core::expr::UnOp::Abs => Token::Call(MathFunc::Abs),
                }));
                stack.push(Step::Visit(*operand));
            }
            ExprNode::SumOver { terms } if terms.is_empty() => tokens.push(Token::Const(0.0)),
            ExprNode::SumOver { terms } => {
                chain(terms, &Token::Bin(discopt_core::expr::BinOp::Add))
            }
            ExprNode::FunctionCall { func, args } => match (func, args.as_slice()) {
                (MathFunc::Min | MathFunc::Max, args) if !args.is_empty() => {
                    chain(args, &Token::Pick(*func))
                }
                (MathFunc::Custom(_), _) => return Err(bad("a function of the caller's")),
                (func, [one]) => {
                    stack.push(Step::Emit(Token::Call(*func)));
                    stack.push(Step::Visit(*one));
                }
                (func, _) => return Err(bad(format!("{func:?} of several arguments"))),
            },
            _ => return Err(bad("an expression over arrays")),
        }
    }
    Ok(Expr { tokens })
}
