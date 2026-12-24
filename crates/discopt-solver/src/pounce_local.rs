//! POUNCE as the search's local solver.
//!
//! The model's expressions are translated once into `pounce-nl`'s, which gives exact
//! gradients and Hessians; each solve is then the same problem with another box and
//! another start. Nothing here is trusted: the search checks every returned point on
//! the model itself.

use discopt_core::bnb::spatial_build::Func;
use discopt_core::bnb::spatial_solve::LocalSolver;
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, ModelRepr, ObjectiveSense, UnOp,
};
use pounce_nl::nl_reader::{
    BinOp as PBin, Expr, NlProblem, NlProblemParts, NlTnlp, NlVariation, UnaryOp as PUn,
};
use pounce_rs::pounce_algorithm::application::{
    default_backend_factory, feral_config_from_options, Ma57Config,
};
use pounce_rs::pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_rs::pounce_restoration::resto_inner_solver::{
    make_default_restoration_factory_provider, InnerBackendFactoryFactory,
};
use pounce_rs::{ApplicationReturnStatus, IpoptApplication, TNLP};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

/// POUNCE reads a bound of this size as absent.
const OPEN: f64 = 1e20;
/// Half the width an equality gets when POUNCE will not take it as one; half the
/// smallest violation the point check allows.
const EQUALITY_WIDTH: f64 = 5e-7;

/// A model prepared for POUNCE.
pub struct PounceLocal {
    nlp: NlTnlp,
}

impl PounceLocal {
    /// Translate `model`. `Err` names an expression that has no translation here.
    pub fn new(model: &ModelRepr) -> Result<Self, String> {
        let roots: Vec<ExprId> = std::iter::once(model.objective)
            .chain(model.constraints.iter().map(|c| c.body))
            .collect();
        let mut bodies = translate(model, &roots)?;
        let constraints = bodies.split_off(1);
        let objective = bodies.pop().expect("one body per root");
        let side = |open: f64, when: fn(ConstraintSense) -> bool| -> Vec<f64> {
            let value = |s, rhs| if when(s) { rhs } else { open };
            model
                .constraints
                .iter()
                .map(|c| value(c.sense, c.rhs))
                .collect()
        };
        let problem = NlProblem::from_expressions(NlProblemParts {
            minimize: model.objective_sense == ObjectiveSense::Minimize,
            objective,
            obj_constant: 0.0,
            constraints,
            // Every solve brings its own box and start.
            x_l: vec![-OPEN; model.n_vars],
            x_u: vec![OPEN; model.n_vars],
            x0: vec![0.0; model.n_vars],
            g_l: side(-OPEN, |s| s != ConstraintSense::Le),
            g_u: side(OPEN, |s| s != ConstraintSense::Ge),
            var_names: Vec::new(),
            con_names: Vec::new(),
        })?;
        Ok(PounceLocal {
            nlp: NlTnlp::try_new(problem)?,
        })
    }
}

impl LocalSolver for PounceLocal {
    fn solve(&mut self, x0: &[f64], lo: &[f64], hi: &[f64], time: Duration) -> Option<Vec<f64>> {
        let closed = |v: &[f64]| v.iter().map(|b| b.clamp(-OPEN, OPEN)).collect::<Vec<_>>();
        let mut case = NlVariation {
            x0: Some(x0.to_vec()),
            x_l: Some(closed(lo)),
            x_u: Some(closed(hi)),
            ..NlVariation::default()
        };
        let (mut status, mut x) = self.run(&case, time);
        if status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom {
            // POUNCE does not start when equalities outnumber the free variables, as
            // redundant rows and fixed integers make them. A narrow range is not
            // counted, and any point in it is one the model accepts.
            let (mut below, mut above) = {
                let p = self.nlp.problem();
                (p.g_l.clone(), p.g_u.clone())
            };
            for (l, u) in below.iter_mut().zip(&mut above).filter(|(l, u)| l == u) {
                *l -= EQUALITY_WIDTH;
                *u += EQUALITY_WIDTH;
            }
            (case.g_l, case.g_u) = (Some(below), Some(above));
            (status, x) = self.run(&case, time);
        }
        assert!(
            !matches!(
                status,
                ApplicationReturnStatus::InvalidOption
                    | ApplicationReturnStatus::InvalidProblemDefinition
            ),
            "POUNCE refused the problem it was given: {status:?}"
        );
        // Any other status is fine: the caller checks the last point itself.
        x
    }
}

impl PounceLocal {
    fn run(
        &self,
        case: &NlVariation,
        time: Duration,
    ) -> (ApplicationReturnStatus, Option<Vec<f64>>) {
        let nlp = self
            .nlp
            .variant(case)
            .expect("a case has one entry per variable and row");
        let mut app = IpoptApplication::new();
        let options = app.options_mut();
        let accepted = [
            options.set_integer_value("print_level", 0, true, true),
            // The point is the product: keep it inside the declared bounds and rows.
            options.set_numeric_value("bound_relax_factor", 0.0, true, true),
            options.set_numeric_value("constr_viol_tol", 1e-8, true, true),
            options.set_numeric_value("max_wall_time", time.as_secs_f64().max(1e-3), true, true),
        ];
        for r in accepted {
            r.unwrap_or_else(|e| panic!("POUNCE rejected an option: {}", e.message));
        }
        app.initialize()
            .unwrap_or_else(|e| panic!("POUNCE failed to initialise: {}", e.message));
        // A bare application has no feasibility restoration: it gives up at the first
        // step the line search rejects. POUNCE's own frontends install it like this.
        let feral = feral_config_from_options(app.options());
        let backend = move || -> InnerBackendFactoryFactory {
            let feral = feral.clone();
            Box::new(move || default_backend_factory(feral.clone(), Ma57Config::default()))
        };
        app.set_restoration_factory_provider(make_default_restoration_factory_provider(
            RestoAlgorithmBuilder::new(),
            app.algorithm_builder_from_options(),
            backend,
        ));
        let nlp = Rc::new(RefCell::new(nlp));
        let status = app.optimize_tnlp(Rc::clone(&nlp) as Rc<RefCell<dyn TNLP>>);
        let x = nlp.borrow().final_x().map(<[f64]>::to_vec);
        (status, x)
    }
}

/// The expressions of `roots`. A node several parents read becomes one shared
/// subexpression, so a shared DAG stays the size it is.
fn translate(model: &ModelRepr, roots: &[ExprId]) -> Result<Vec<Expr>, String> {
    let arena = &model.arena;
    let mut uses = vec![0u32; arena.len()];
    let mut stack: Vec<ExprId> = roots.to_vec();
    while let Some(id) = stack.pop() {
        uses[id.0] += 1;
        if uses[id.0] == 1 {
            stack.extend(operands(arena.get(id))?);
        }
    }
    // The arena stores operands before their operators, so one ascending pass has
    // every operand ready, with no recursion on a long sum.
    let mut done: Vec<Option<Expr>> = vec![None; arena.len()];
    for k in 0..arena.len() {
        if uses[k] == 0 {
            continue;
        }
        let e = build(arena.get(ExprId(k)), model, &mut |id| {
            take(&mut done, &uses, id)
        })?;
        let leaf = matches!(e, Expr::Const(_) | Expr::Var(_));
        done[k] = Some(if uses[k] > 1 && !leaf {
            Expr::Cse(Arc::new(e))
        } else {
            e
        });
    }
    roots.iter().map(|&r| take(&mut done, &uses, r)).collect()
}

/// A finished operand: moved out at its only use, else another reference to it.
fn take(done: &mut [Option<Expr>], uses: &[u32], id: ExprId) -> Result<Expr, String> {
    let slot = &mut done[id.0];
    let e = if uses[id.0] == 1 {
        slot.take()
    } else {
        slot.clone()
    };
    e.ok_or_else(|| "an expression that precedes its operands".into())
}

fn operands(node: &ExprNode) -> Result<Vec<ExprId>, String> {
    Ok(match node {
        ExprNode::Constant(_) | ExprNode::Variable { size: 1, .. } => vec![],
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            vec![]
        }
        ExprNode::BinaryOp { left, right, .. } => vec![*left, *right],
        ExprNode::UnaryOp { operand, .. } => vec![*operand],
        ExprNode::SumOver { terms } => terms.clone(),
        ExprNode::FunctionCall { func, args } if Func::of(*func).is_some() && args.len() == 1 => {
            args.clone()
        }
        ExprNode::FunctionCall { func, .. } => return Err(format!("the function {func:?}")),
        _ => return Err("an array-valued expression".into()),
    })
}

fn build(
    node: &ExprNode,
    model: &ModelRepr,
    take: &mut dyn FnMut(ExprId) -> Result<Expr, String>,
) -> Result<Expr, String> {
    Ok(match node {
        ExprNode::Constant(v) => Expr::Const(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => Expr::Const(v[0]),
        ExprNode::Variable { index, .. } => Expr::Var(model.variables[*index].offset),
        ExprNode::BinaryOp { op, left, right } => {
            let (l, r) = (take(*left)?, take(*right)?);
            // A left-leaning chain becomes one flat sum, however long.
            let sum = |l: Expr, r: Expr| match l {
                Expr::Sum(mut terms) => {
                    terms.push(r);
                    Expr::Sum(terms)
                }
                l => Expr::Sum(vec![l, r]),
            };
            let bin = |op, l, r| Expr::Binary(op, Box::new(l), Box::new(r));
            match op {
                BinOp::Add => sum(l, r),
                BinOp::Sub => sum(l, Expr::Unary(PUn::Neg, Box::new(r))),
                BinOp::Mul => bin(PBin::Mul, l, r),
                BinOp::Div => bin(PBin::Div, l, r),
                BinOp::Pow => bin(PBin::Pow, l, r),
            }
        }
        ExprNode::UnaryOp { op, operand } => {
            let op = match op {
                UnOp::Neg => PUn::Neg,
                UnOp::Abs => PUn::Abs,
            };
            Expr::Unary(op, Box::new(take(*operand)?))
        }
        ExprNode::FunctionCall { func, args } => {
            let un = |op, e| Expr::Unary(op, Box::new(e));
            let t = take(args[0])?;
            match Func::of(*func).expect("checked by `operands`") {
                Func::Exp => un(PUn::Exp, t),
                Func::Expm1 => Expr::Sum(vec![un(PUn::Exp, t), Expr::Const(-1.0)]),
                Func::Log => un(PUn::Log, t),
                Func::Log2 => Expr::Binary(
                    PBin::Mul,
                    Box::new(Expr::Const(std::f64::consts::LOG2_E)),
                    Box::new(un(PUn::Log, t)),
                ),
                Func::Log10 => un(PUn::Log10, t),
                Func::Sqrt => un(PUn::Sqrt, t),
                Func::Sin => un(PUn::Sin, t),
                Func::Cos => un(PUn::Cos, t),
                Func::Tanh => un(PUn::Tanh, t),
                Func::Abs => un(PUn::Abs, t),
                Func::Entropy => un(PUn::XLogX, t),
            }
        }
        ExprNode::SumOver { terms } => {
            Expr::Sum(terms.iter().map(|&t| take(t)).collect::<Result<_, _>>()?)
        }
        _ => unreachable!("`operands` refused it"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use discopt_core::bnb::point_check::PointCheck;
    use discopt_core::expr::MathFunc;
    use discopt_core::nl_parser::{parse_nl, parse_nl_file};

    fn corpus() -> Vec<(String, ModelRepr)> {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "nl"))
            .collect();
        files.sort();
        files
            .iter()
            .map(|p| {
                let name = p.file_stem().unwrap().to_string_lossy().into_owned();
                (name, parse_nl_file(p.to_str().unwrap()).unwrap())
            })
            .collect()
    }

    /// Every expression means the same to POUNCE as to the model's own evaluator.
    #[test]
    fn the_translation_keeps_every_value() {
        let (mut models, mut compared) = (0, 0);
        for (name, m) in corpus() {
            let Ok(mut local) = PounceLocal::new(&m) else {
                continue;
            };
            models += 1;
            for t in [0.3, 1.0, 1.7] {
                let x: Vec<f64> = (0..m.n_vars).map(|j| t + 0.01 * (j % 7) as f64).collect();
                let same = |a: f64, b: f64| {
                    let scale = a.abs().max(b.abs()).max(1.0);
                    (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= 1e-9 * scale
                };
                let sign = match m.objective_sense {
                    ObjectiveSense::Minimize => 1.0,
                    ObjectiveSense::Maximize => -1.0,
                };
                let f = sign * local.nlp.eval_f(&x, true).unwrap();
                assert!(same(f, m.evaluate_objective(&x)), "{name} objective");
                let mut g = vec![0.0; m.constraints.len()];
                assert!(local.nlp.eval_g(&x, true, &mut g));
                for (i, &v) in g.iter().enumerate() {
                    assert!(
                        same(v, m.evaluate_expr(m.constraints[i].body, &x)),
                        "{name} row {i}"
                    );
                }
                compared += 1 + g.len();
            }
        }
        assert!(models >= 20 && compared >= 1000, "{models} {compared}");
    }

    /// The corpus does not use every function, so each is compared here on its own.
    #[test]
    fn every_function_keeps_its_value() {
        let nl = "g3 1 1 0\n 1 0 1 0 0\n 0 1\n 0 0\n 0 1 0\n 0 0 0 1\n 0 0 0 0 0\n 0 1\n 0 0\n \
                  0 0 0 0 0\nO0 0\no2\nn3\nv0\nb\n0 0 10\nk0\nG0 1\n0 0\n";
        for func in [
            MathFunc::Exp,
            MathFunc::Expm1,
            MathFunc::Log,
            MathFunc::Log2,
            MathFunc::Log10,
            MathFunc::Sqrt,
            MathFunc::Sin,
            MathFunc::Cos,
            MathFunc::Tanh,
            MathFunc::Abs,
            MathFunc::Entropy,
        ] {
            let mut m = parse_nl(nl).unwrap();
            let args = vec![m.objective];
            m.objective = m.arena.add(ExprNode::FunctionCall { func, args });
            let mut local = PounceLocal::new(&m).unwrap();
            for x in [0.1, 0.9, 2.3] {
                let (f, want) = (
                    local.nlp.eval_f(&[x], true).unwrap(),
                    m.evaluate_objective(&[x]),
                );
                assert!(
                    want.is_finite() && (f - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "{func:?} {f} {want}"
                );
            }
        }
    }

    #[test]
    fn a_local_solve_ends_at_a_point_the_model_accepts() {
        // min (x-3)^2 + y with x*y >= 4 on [0, 10]^2: a curved row POUNCE has to
        // follow, and a second solve with x fixed must respect that.
        let nl = "g3 1 1 0\n 2 1 1 0 0\n 1 1\n 0 0\n 2 1 1\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n \
                  0 0 0 0 0\nC0\no2\nv0\nv1\nO0 0\no5\no0\nn-3\nv0\nn2\nr\n2 4\nb\n0 0 10\n\
                  0 0 10\nk1\n1\nJ0 2\n0 0\n1 0\nG0 2\n0 0\n1 1\n";
        let m = parse_nl(nl).unwrap();
        let mut local = PounceLocal::new(&m).unwrap();
        let mut check = PointCheck::new(&m).unwrap();
        let second = Duration::from_secs(5);
        let p = local
            .solve(&[1.0, 1.0], &[0.0; 2], &[10.0; 2], second)
            .unwrap();
        let at = check.check(&p).unwrap();
        // Stationary: 2(x-3) = 4/x^2, at x = 3.2017...
        assert!(
            (2.0 * (p[0] - 3.0) - 4.0 / (p[0] * p[0])).abs() < 1e-5,
            "{p:?}"
        );
        assert!((p[0] * p[1] - 4.0).abs() < 1e-6);
        let q = local
            .solve(&[2.0, 1.0], &[2.0, 0.0], &[2.0, 10.0], second)
            .unwrap();
        assert_eq!(q[0], 2.0);
        assert!((q[1] - 2.0).abs() < 1e-6 && check.check(&q).unwrap().objective > at.objective);
    }
}
