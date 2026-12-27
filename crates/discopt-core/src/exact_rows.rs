//! Rows of a model at a point in twice the precision of a double.
//!
//! `discopt.validation.feasibility` must know whether a row holds where floating point cannot
//! tell its residual from 0: `3 x >= 1e6` at `x = fl(1e6 / 3)` is 0 as computed, and
//! `-6e-11` (#2927). `discopt.validation.exact` answers that in rational arithmetic, one row
//! at a time, which takes minutes on a model of thousands of tight rows. This answers it for
//! all of them in one pass, with a bound on its own error, so that only the rows it leaves
//! open need the other.

use crate::bnb::point_check::is_decimal;
use crate::expand::{
    expand_some_rows, FuncSet, ScalarProgram, OP_ABS, OP_ADD, OP_CONST, OP_DIV, OP_MUL, OP_NEG,
    OP_POW, OP_SUB, OP_SUMOVER, OP_VAR,
};
use crate::expr::{ConstraintSense, ModelRepr};
use crate::lp::roundoff::{two_prod, two_sum};

/// A row to evaluate: `element` of the `of` that constraint `constraint` has.
#[derive(Clone, Copy, Debug)]
pub struct RowAt {
    /// Index in [`ModelRepr::constraints`].
    pub constraint: usize,
    /// Row of its body.
    pub element: usize,
    /// Rows its body must have.
    pub of: usize,
}

/// What is known of a row at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactRow {
    /// Body minus right-hand side, or the reverse where the body is to be the larger: what may
    /// not be above 0,
    pub residual: f64,
    /// off by at most this.
    pub error: f64,
    /// How far the row moves, to first order, when each decimal number in it is off by all it
    /// is: the sizes of the terms, a number that stands twice counted with both. This is
    /// `_decimal_share` of `discopt.validation.exact`.
    pub decimals: f64,
}

/// `hi + lo`, off by at most `err`.
#[derive(Clone, Copy, Debug)]
struct Near {
    hi: f64,
    lo: f64,
    err: f64,
}

/// More than any operation below rounds off, in units of the numbers it leaves out: `2^-53`
/// for each of at most four roundings.
const SLACK: f64 = 1.0 / (1u64 << 49) as f64;
/// Below this a product may lose what [`two_prod`] says of it.
const TINY: f64 = 1e-280;
/// Largest exponent that is multiplied out.
const MOST_POWER: f64 = 64.0;

impl Near {
    const UNKNOWN: Near = Near {
        hi: f64::NAN,
        lo: 0.0,
        err: f64::INFINITY,
    };

    fn new(v: f64) -> Near {
        let (hi, lo, err) = (v, 0.0, 0.0);
        Near { hi, lo, err }
    }

    /// `hi + rest`, off by at most `err`.
    fn of(hi: f64, rest: f64, err: f64) -> Near {
        let (hi, lo) = two_sum(hi, rest);
        if hi.is_finite() && lo.is_finite() && err.is_finite() {
            Near { hi, lo, err }
        } else {
            Near::UNKNOWN
        }
    }

    /// At least the size of the number.
    fn size(self) -> f64 {
        self.hi.abs() + self.lo.abs() + self.err
    }

    fn neg(self) -> Near {
        let (hi, lo) = (-self.hi, -self.lo);
        Near { hi, lo, ..self }
    }

    fn abs(self) -> Near {
        if self.hi < 0.0 {
            self.neg()
        } else {
            self
        }
    }

    fn add(self, other: Near) -> Near {
        let (sum, off) = two_sum(self.hi, other.hi);
        let left_out = SLACK * (off.abs() + self.lo.abs() + other.lo.abs());
        Near::of(
            sum,
            off + (self.lo + other.lo),
            self.err + other.err + left_out,
        )
    }

    fn mul(self, other: Near) -> Near {
        let (a, b) = (self, other);
        let (product, off) = two_prod(a.hi, b.hi);
        let (left, right) = (a.hi * b.lo, a.lo * b.hi);
        let mut err = a.size() * b.err + b.size() * a.err + (a.lo * b.lo).abs();
        err += SLACK * (off.abs() + left.abs() + right.abs());
        if product.abs() < TINY && a.hi != 0.0 && b.hi != 0.0 {
            err += TINY;
        }
        Near::of(product, off + (left + right), err)
    }

    fn div(self, other: Near) -> Near {
        let (a, b) = (self, other);
        let least = b.hi.abs() - b.lo.abs() - b.err;
        // Twice: `least` is rounded too, and a number this near to 0 is of no use.
        if least.is_nan() || least <= 0.5 * b.hi.abs() || b.hi.abs() < TINY {
            return Near::UNKNOWN;
        }
        let q = a.hi / b.hi;
        if q.abs() < TINY && a.hi != 0.0 {
            return Near::UNKNOWN;
        }
        // `a - q b`: the first is exact.
        let (left, right) = (q.mul_add(-b.hi, a.hi), a.lo - q * b.lo);
        let rest = (left + right) / b.hi;
        let left_out = left.abs() + a.lo.abs() + (q * b.lo).abs();
        let mut err = (a.err + (q.abs() + rest.abs()) * b.err) / least;
        err += 2.0 * SLACK * left_out / least;
        Near::of(q, rest, err)
    }

    fn pow(self, exponent: Near) -> Near {
        let n = exponent.hi;
        let whole = exponent.lo == 0.0 && exponent.err == 0.0 && n.fract() == 0.0;
        if !whole || n.abs() > MOST_POWER || self.err.is_infinite() {
            return Near::UNKNOWN;
        }
        let mut p = Near::new(1.0);
        for _ in 0..n.abs() as usize {
            p = p.mul(self);
        }
        if n < 0.0 {
            Near::new(1.0).div(p)
        } else {
            p
        }
    }
}

/// The program's instructions, each after its operands.
struct Pass<'a> {
    program: &'a ScalarProgram,
    x: &'a [f64],
    /// Columns whose value is data, by [`ExactRow::decimals`].
    data: &'a [bool],
    value: Vec<Near>,
}

impl Pass<'_> {
    fn operands(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let p = self.program;
        let many = &p.args_flat[p.args_ptr[i] as usize..p.args_ptr[i + 1] as usize];
        let two = [p.a[i], p.b[i]].into_iter().filter(|&k| k >= 0);
        two.chain(many.iter().copied()).map(|k| k as usize)
    }

    fn evaluate(&mut self, i: usize) {
        let p = self.program;
        let a = || self.value[p.a[i] as usize];
        let b = || self.value[p.b[i] as usize];
        self.value[i] = match p.op[i] {
            OP_CONST => Near::of(p.k[i], 0.0, 0.0),
            OP_VAR => Near::of(self.x[p.k[i] as usize], 0.0, 0.0),
            OP_ADD => a().add(b()),
            OP_SUB => a().add(b().neg()),
            OP_MUL => a().mul(b()),
            OP_DIV => a().div(b()),
            OP_POW => a().pow(b()),
            OP_NEG => a().neg(),
            OP_ABS => a().abs(),
            OP_SUMOVER => {
                let terms = self.operands(i).map(|k| self.value[k]);
                terms.fold(Near::new(0.0), Near::add)
            }
            _ => Near::UNKNOWN, // a function is not known to more than a double
        };
    }

    /// [`ExactRow::decimals`] of the row with this root and right-hand side. `slope` is 0
    /// everywhere, before and after.
    fn decimals(&self, root: usize, rhs: f64, slope: &mut [f64], seen: &mut [bool]) -> f64 {
        let p = self.program;
        let mut numbers: Vec<(f64, f64)> = Vec::new();
        let mut number = |v: f64, slope: f64| {
            if is_decimal(v) {
                numbers.push((v.abs(), slope * v));
            }
        };
        number(rhs, -1.0);
        let mut nodes = vec![root];
        seen[root] = true;
        let mut next = 0;
        while let Some(&i) = nodes.get(next) {
            for k in self.operands(i) {
                if !std::mem::replace(&mut seen[k], true) {
                    nodes.push(k);
                }
            }
            next += 1;
        }
        nodes.sort_unstable_by(|a, b| b.cmp(a));
        slope[root] = 1.0;
        for &i in &nodes {
            seen[i] = false;
            let w = std::mem::take(&mut slope[i]);
            let of = |k: i64| self.value[k as usize].hi;
            let (left, right) = (p.a[i], p.b[i]);
            let (da, db) = match p.op[i] {
                OP_CONST => {
                    number(p.k[i], w);
                    continue;
                }
                OP_VAR => {
                    let j = p.k[i] as usize;
                    if self.data[j] {
                        number(self.x[j], w);
                    }
                    continue;
                }
                OP_SUMOVER => {
                    for k in self.operands(i) {
                        slope[k] += w;
                    }
                    continue;
                }
                OP_ADD => (1.0, 1.0),
                OP_SUB => (1.0, -1.0),
                OP_MUL => (of(right), of(left)),
                OP_DIV => (1.0 / of(right), -of(left) / of(right).powi(2)),
                OP_POW => (of(right) * of(left).powf(of(right) - 1.0), 0.0),
                OP_NEG => (-1.0, 0.0),
                _ => (of(left).signum(), 0.0),
            };
            slope[left as usize] += w * da;
            if right >= 0 {
                slope[right as usize] += w * db;
            }
        }
        numbers.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let alike = numbers.chunk_by(|a, b| a.0 == b.0);
        alike
            .map(|all| all.iter().map(|n| n.1).sum::<f64>().abs())
            .sum()
    }
}

/// `rows` of `model` at `x`, one value per scalar variable; `data` says which of these are data
/// of the model and not free. `None` where a row has a node that is not known to more than a
/// double, as a function is, or is not one that its constraint has.
pub fn exact_rows(
    model: &ModelRepr,
    x: &[f64],
    data: &[bool],
    rows: &[RowAt],
) -> Vec<Option<ExactRow>> {
    if x.len() != model.n_vars || data.len() != x.len() {
        return vec![None; rows.len()];
    }
    let constraints: Vec<usize> = rows.iter().map(|r| r.constraint).collect();
    let expanded = expand_some_rows(model, FuncSet::Export, &constraints);
    let program = &expanded.program;
    let root = |r: &RowAt| {
        let roots = expanded.rows.get(r.constraint)?.as_ref().ok()?;
        let own = (roots.len() == r.of).then(|| roots.get(r.element).copied())??;
        Some(own as usize)
    };
    let roots: Vec<Option<usize>> = rows.iter().map(root).collect();
    let mut wanted = vec![false; program.op.len()];
    let mut pass = Pass {
        program,
        x,
        data,
        value: vec![Near::UNKNOWN; program.op.len()],
    };
    for &r in roots.iter().flatten() {
        wanted[r] = true;
    }
    for i in (0..wanted.len()).rev() {
        if wanted[i] {
            pass.operands(i).for_each(|k| wanted[k] = true);
        }
    }
    for i in (0..wanted.len()).filter(|&i| wanted[i]) {
        pass.evaluate(i);
    }
    let (mut slope, mut seen) = (vec![0.0; wanted.len()], vec![false; wanted.len()]);
    (rows.iter().zip(roots))
        .map(|(row, root)| {
            let (root, con) = (root?, &model.constraints[row.constraint]);
            let at = pass.value[root].add(Near::new(con.rhs).neg());
            let over = at.hi + at.lo;
            let residual = match con.sense {
                ConstraintSense::Ge => -over,
                ConstraintSense::Le | ConstraintSense::Eq => over,
            };
            // The last two: this sum, and those of the errors themselves.
            let error = 1.001 * (at.err + SLACK * residual.abs());
            let known = residual.is_finite() && error.is_finite();
            known.then(|| ExactRow {
                residual,
                error,
                decimals: pass.decimals(root, con.rhs, &mut slope, &mut seen),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{
        BinOp, ConstraintRepr, ExprArena, ExprId, ExprNode, MathFunc, ObjectiveSense, VarInfo,
        VarType,
    };

    /// A model of two columns with this row.
    fn model(body: impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId) -> ModelRepr {
        let mut arena = ExprArena::new();
        let var = |arena: &mut ExprArena, index: usize| {
            arena.add(ExprNode::Variable {
                name: format!("x{index}"),
                index,
                size: 1,
                shape: vec![],
            })
        };
        let (x, y) = (var(&mut arena, 0), var(&mut arena, 1));
        let body = body(&mut arena, x, y);
        let info = |offset: usize| VarInfo {
            name: format!("x{offset}"),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![-1e9],
            ub: vec![1e9],
        };
        ModelRepr {
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![info(0), info(1)],
            n_vars: 2,
            arena,
        }
    }

    fn node(arena: &mut ExprArena, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
        arena.add(ExprNode::BinaryOp { op, left, right })
    }

    const ROW: RowAt = RowAt {
        constraint: 0,
        element: 0,
        of: 1,
    };

    fn at(m: &ModelRepr, x: [f64; 2], rhs: f64) -> Option<ExactRow> {
        let mut m = m.clone();
        m.constraints[0].rhs = rhs;
        exact_rows(&m, &x, &[false; 2], &[ROW])[0]
    }

    /// Each is 0 in floating point, but for the last.
    #[test]
    fn residuals_that_a_double_loses() {
        let third = model(|a, x, _| {
            let three = a.add(ExprNode::Constant(3.0));
            node(a, BinOp::Mul, three, x)
        });
        let x = 1e6 / 3.0;
        assert_eq!(3.0 * x, 1e6);
        let r = at(&third, [x, 0.0], 1e6).unwrap();
        // `x` is 5726623061333333 / 2^34, and three times that is one short.
        assert_eq!(r.residual, -1.0 / 2f64.powi(34));
        assert!(r.error < 1e-20);
        let mut most = third.clone();
        most.constraints[0].sense = ConstraintSense::Ge;
        assert_eq!(at(&most, [x, 0.0], 1e6).unwrap().residual, -r.residual);
        let big = model(|a, x, y| {
            let c = a.add(ExprNode::Constant(2f64.powi(53)));
            let (p, q) = (node(a, BinOp::Mul, c, x), node(a, BinOp::Mul, c, x));
            let sum = node(a, BinOp::Add, p, y);
            node(a, BinOp::Sub, sum, q)
        });
        let r = at(&big, [1.0, 1.0], 0.0).unwrap();
        assert_eq!((r.residual, r.decimals), (1.0, 0.0));
        let power = model(|a, x, y| {
            let two = a.add(ExprNode::Constant(2.0));
            let square = node(a, BinOp::Pow, x, two);
            node(a, BinOp::Sub, square, y)
        });
        let x = 2f64.powi(27) + 1.0;
        let r = at(&power, [x, x * x], 0.0).unwrap();
        assert_eq!((x * x - x * x, r.residual), (0.0, 1.0));
        let ratio = model(|a, x, y| node(a, BinOp::Div, x, y));
        let r = at(&ratio, [1.0, 3.0], 1.0 / 3.0).unwrap();
        // 1/3 - 6004799503160661 / 2^54 = 1 / (3 * 2^54)
        let missed = 1.0 / (3.0 * 2f64.powi(54));
        assert!((r.residual - missed).abs() <= r.error && r.error < 1e-3 * missed);
    }

    /// A number that stands twice is off by the same both times.
    #[test]
    fn decimals_count_once() {
        let c = 1e14 + 0.1;
        let row = |op: BinOp| {
            model(move |a, x, y| {
                let k = a.add(ExprNode::Constant(c));
                let (p, q) = (node(a, BinOp::Mul, k, x), node(a, BinOp::Mul, k, y));
                node(a, op, p, q)
            })
        };
        let share = |op, rhs| at(&row(op), [1.0, 1.0], rhs).unwrap().decimals;
        assert_eq!(share(BinOp::Sub, 0.0), 0.0);
        assert_eq!(share(BinOp::Add, 0.0), 2.0 * c);
        assert_eq!(share(BinOp::Sub, 0.1), 0.1);
        assert_eq!(share(BinOp::Sub, 5.0), 0.0);
        // The value of a column counts where it is data.
        let m = row(BinOp::Sub);
        let r = exact_rows(&m, &[0.1, 0.1], &[true, false], &[ROW])[0].unwrap();
        assert!((r.decimals - 0.1 * c).abs() < 1.0, "{r:?}");
    }

    #[test]
    fn what_is_not_known_is_not_guessed() {
        let exp = model(|a, x, _| {
            let (func, args) = (MathFunc::Exp, vec![x]);
            a.add(ExprNode::FunctionCall { func, args })
        });
        assert_eq!(at(&exp, [0.0, 0.0], 1.0), None);
        let ratio = model(|a, x, y| node(a, BinOp::Div, x, y));
        assert_eq!(at(&ratio, [1.0, 0.0], 1.0), None);
        let root = model(|a, x, _| {
            let half = a.add(ExprNode::Constant(0.5));
            node(a, BinOp::Pow, x, half)
        });
        assert_eq!(at(&root, [4.0, 0.0], 2.0), None);
        let sum = model(|a, x, y| node(a, BinOp::Add, x, y));
        assert_eq!(at(&sum, [f64::MAX, f64::MAX], 2.0), None);
        // A row the constraint does not have.
        let row = |constraint, element, of| RowAt {
            constraint,
            element,
            of,
        };
        let rows = [row(1, 0, 1), row(0, 1, 1), row(0, 0, 2), row(0, 0, 1)];
        let found = exact_rows(&sum, &[1.0, 2.0], &[false; 2], &rows);
        assert!(found[..3].iter().all(Option::is_none));
        assert_eq!(found[3].unwrap().residual, 3.0);
        assert_eq!(exact_rows(&sum, &[1.0], &[false], &rows[3..]), [None]);
    }
}
