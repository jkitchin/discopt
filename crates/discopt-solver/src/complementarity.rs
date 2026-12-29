//! Complementarity over expressions, as pairs of columns of which one is 0.
//!
//! The search reads `min(x, y) = 0` of two variables that cannot be negative as "`x = 0` or
//! `y = 0`" and splits on that ([`discopt_core::bnb::complement`]). This writes the other
//! forms so, with a column for each side that is not such a variable:
//!
//! ```text
//! min(f, g) = 0                    a = f,  b = g,                        min(a, b) = 0
//! max(f, g) = 0                    a = -f, b = -g,                       min(a, b) = 0
//! min(p, max(q, f)) = 0            a = p,  b = -q,  f = v - w,           min(a, v) = 0, min(b, w) = 0
//!   where p - q is a number >= 0
//! ```
//!
//! with every new column at 0 or more. The third is `f` against `x` in `[l, u]`, with
//! `p = x - l` and `q = x - u`, as a `.nl` file or
//! [`Model::add_complementarity`](crate::Model::add_complementarity) states it: `f >= 0` at
//! `x = l`, `f <= 0` at `x = u` and `f = 0` between. At `p = 0 < -q` both forms say `f >= 0`; at
//! `p > 0` and `q < 0` both say `f = 0`; at `p > 0 = q` both say `f <= 0`; and at `p = q = 0` neither
//! says anything of `f`.
//!
//! No side needs a bound for that. A switch would, for the big-M that turns the side off.

use crate::model::{add_column, sum_of, VarData};
use crate::poly::Poly;
use discopt_core::bnb::complement;
use discopt_core::expr::{
    ConstraintRepr, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, UnOp, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// The sides of a row.
enum Sides {
    /// One of the two is 0 and the other is not negative.
    Two(ExprId, ExprId),
    /// One of the two is 0 and the other is not positive.
    Below(ExprId, ExprId),
    /// `p`, `q` and `f` of the module's text.
    Box(ExprId, ExprId, ExprId),
}

/// `model` with its complementarity rows over columns, and what each column after its own
/// stands for, a node of the new arena, whose first nodes are those of `model`. `None` where
/// nothing changes.
pub(crate) fn as_pairs(model: &ModelRepr) -> Option<(ModelRepr, Vec<ExprId>)> {
    if !complement::enabled() || model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let found: Vec<(usize, Sides)> = (0..model.constraints.len())
        .filter_map(|k| Some((k, sides(model, k)?)))
        .collect();
    if found.is_empty() {
        return None;
    }
    let mut w = Pairs {
        out: model.clone(),
        columns: Vec::new(),
        changed: false,
    };
    for (k, sides) in found {
        match sides {
            Sides::Two(f, g) => {
                let (a, b) = (w.side(f), w.side(g));
                w.pair(Some(k), a, b);
            }
            Sides::Below(f, g) => {
                let (f, g) = (w.negative(f), w.negative(g));
                let (a, b) = (w.side(f), w.side(g));
                w.pair(Some(k), a, b);
            }
            Sides::Box(p, q, f) => {
                let zero = w.out.arena.add(ExprNode::Constant(0.0));
                let less = w.negative(f);
                let [above, below] = [f, less].map(|e| {
                    let (func, args) = (MathFunc::Max, vec![e, zero]);
                    w.out.arena.add(ExprNode::FunctionCall { func, args })
                });
                let (v, u) = (w.column(above), w.column(below));
                // f - v + u = 0
                let (minus, a) = (w.negative(v), w.side(p));
                w.equal(vec![f, minus, u]);
                w.pair(Some(k), a, v);
                let less = w.negative(q);
                let b = w.side(less);
                w.pair(None, b, u);
            }
        }
    }
    w.changed.then_some((w.out, w.columns))
}

/// The sides of row `k`, if it is one of the forms.
fn sides(model: &ModelRepr, k: usize) -> Option<Sides> {
    let c = &model.constraints[k];
    if c.rhs != 0.0 || c.sense != ConstraintSense::Eq {
        return None;
    }
    let two = |id: ExprId, wanted: MathFunc| match model.arena.get(id) {
        ExprNode::FunctionCall { func, args } if *func == wanted => match args[..] {
            [a, b] => Some((a, b)),
            _ => None,
        },
        _ => None,
    };
    if let Some((f, g)) = two(c.body, MathFunc::Min) {
        for (p, other) in [(f, g), (g, f)] {
            let Some((a, b)) = two(other, MathFunc::Max) else {
                continue;
            };
            for (q, f) in [(a, b), (b, a)] {
                if apart(model, p, q) {
                    return Some(Sides::Box(p, q, f));
                }
            }
        }
        return Some(Sides::Two(f, g));
    }
    two(c.body, MathFunc::Max).map(|(f, g)| Sides::Below(f, g))
}

/// Whether `p - q` is a number that is not negative.
fn apart(model: &ModelRepr, p: ExprId, q: ExprId) -> bool {
    let plain = |j| Poly::line(j, BigRational::one(), BigRational::zero());
    let of = |id| Poly::of(model, id, &plain);
    let (Some(p), Some(q)) = (of(p), of(q)) else {
        return false;
    };
    let gap = p.plus(q, &-BigRational::one()).as_constant();
    gap.is_some_and(|v| !v.is_negative())
}

struct Pairs {
    out: ModelRepr,
    columns: Vec<ExprId>,
    changed: bool,
}

impl Pairs {
    /// A variable that has the value of `e` and is not negative: `e` itself, where it is one,
    /// with its bound at 0.
    fn side(&mut self, e: ExprId) -> ExprId {
        if let ExprNode::Variable { index, .. } = self.out.arena.get(e) {
            let v = &mut self.out.variables[*index];
            if v.ub[0] >= 0.0 {
                if v.lb[0] < 0.0 {
                    v.lb[0] = 0.0;
                    self.changed = true;
                }
                return e;
            }
        }
        let a = self.column(e);
        let minus = self.negative(a);
        self.equal(vec![e, minus]);
        a
    }

    /// A new column at 0 or more that stands for `e`.
    fn column(&mut self, e: ExprId) -> ExprId {
        let out = &mut self.out;
        let v = VarData {
            kind: VarType::Continuous,
            lower: 0.0,
            upper: f64::INFINITY,
        };
        let name = format!("side_{}", out.variables.len());
        out.n_vars += 1;
        self.columns.push(e);
        self.changed = true;
        add_column(&mut out.arena, &mut out.variables, name, v)
    }

    fn negative(&mut self, operand: ExprId) -> ExprId {
        let op = UnOp::Neg;
        self.out.arena.add(ExprNode::UnaryOp { op, operand })
    }

    fn equal(&mut self, terms: Vec<ExprId>) {
        let body = sum_of(&mut self.out.arena, terms);
        self.row(None, body, "side");
    }

    /// `min(a, b) = 0`, in the place of row `k` or after the others.
    fn pair(&mut self, k: Option<usize>, a: ExprId, b: ExprId) {
        let (func, args) = (MathFunc::Min, vec![a, b]);
        let body = (self.out.arena).add(ExprNode::FunctionCall { func, args });
        self.row(k, body, "complementarity");
    }

    fn row(&mut self, k: Option<usize>, body: ExprId, name: &str) {
        let rows = &mut self.out.constraints;
        match k {
            Some(k) => rows[k].body = body,
            None => rows.push(ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: Some(name.into()),
            }),
        }
    }
}
