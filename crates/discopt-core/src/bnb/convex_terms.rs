//! Sums of univariate convex terms, separated inside the plain MILP search (#2895).
//!
//! discopt's own code. A mixed-integer program may carry, next to its rows, constraints
//!
//! ```text
//! sum_k w_k f_k(a_k . x + c_k) + l . x <= rhs        (w_k > 0, f_k convex)
//! ```
//!
//! given to the search as [`ConvexTerms`]. Each term either has a column `t_k` of its own
//! (`t_k >= f_k(a_k . x + c_k)`, the constraint itself then being a linear row of the
//! model over the `t_k`) or is *folded*: the only term of its constraint, linearized
//! together with it. The model holds some tangents of the terms as rows; the search adds
//! the rest where it needs them ([`crate::bnb::milp_driver::MilpOptions::convex_terms`]).
//!
//! **Soundness.** A tangent of a convex function is valid everywhere, so every row made
//! here holds at every point that satisfies the constraints, and the search always bounds
//! a relaxation of the true problem. A vertex that violates a constraint no tangent can
//! cut it off from ends its node all the same: its value is one of the relaxation, so the
//! bound stays valid. A solve that ends on such a point is not reported as optimal
//! (`MilpDecert::ConvexTermsUnmet`), and the caller re-validates every point.
//!
//! **Only violated constraints are separated.** At a point where a constraint holds with
//! the true `f_k(u_k)` in place of `t_k`, raising its `t_k` to them gives a feasible point
//! of the same objective, so its terms need no tangent there. On `p_ball_20b_5p_3d_m` the
//! 20 balls of each point are switched by binaries and 15 of the 300 terms matter at an
//! integral point; tangents for all of them multiplied the rows and the solve time.

use crate::lp::gomory::GomoryCut;
use crate::lp::simplex::sparse::SparseCols;

/// Violation (relative to `max(1, |side|)`) up to which a constraint counts as satisfied.
/// Half of what the caller's own test of a master point allows
/// (`SeparableEpigraph.understates`), so a point accepted here passes there.
pub const FEAS_TOL: f64 = 5e-7;
/// Relative excess `f_k(u_k) - t_k` below which a term gets no tangent.
const TANGENT_TOL: f64 = 1e-8;
/// A steeper tangent would swamp the row's scaling (`separable_epigraph._MAX_SLOPE`).
const MAX_SLOPE: f64 = 1e8;
/// `ROW_ROUNDOFF_OPS * FLOAT_EPS` of `_relax/_numeric.py`: the round-off allowance of a
/// row computation, per unit of operand magnitude. Twice that here, for the presolve map.
const ROUNDOFF: f64 = 32.0 * f64::EPSILON;

/// The convex function of a term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermKind {
    /// `sign * u^power`
    Power,
    /// `exp(u)`
    Exp,
    /// `-log(u)` (`sign = -1`)
    Log,
}

/// `x_original = scale * x[col] + off`; `col == NONE` is a constant.
#[derive(Clone, Copy, Debug)]
pub struct ColMap {
    /// Column of the reduced model, or [`NONE`].
    pub col: usize,
    /// Factor of the column.
    pub scale: f64,
    /// Constant part.
    pub off: f64,
}

/// No column ([`ColMap::col`]).
pub const NONE: usize = usize::MAX;

/// One term `sign * f(cons + sum a_j x_j)`.
#[derive(Clone, Debug)]
pub struct Term {
    /// `f`.
    pub kind: TermKind,
    /// The exponent of a [`TermKind::Power`].
    pub power: f64,
    /// `1` or `-1`, whichever makes the term convex.
    pub sign: f64,
    /// Constant of the argument.
    pub cons: f64,
    /// Linear part of the argument.
    pub arg: Vec<(usize, f64)>,
    /// The argument's least value over the original box.
    pub lo: f64,
    /// Its greatest value there.
    pub hi: f64,
    /// Magnitude `sum |a_j| |x_j| + |cons|` of its evaluation there. All three are
    /// invariant under [`ColMap`]s.
    pub mag: f64,
    /// The term's column, `t = scale * x[col] + off`; `None` for a folded term.
    pub t: Option<ColMap>,
}

/// `sum w_k f_k + lin . x <= rhs`, or the objective's sum (`rhs = None`), which may exceed
/// the same sum over the `t_k` by the tolerance only.
#[derive(Clone, Debug)]
pub struct Sum {
    /// `(k, w_k)`.
    pub terms: Vec<(usize, f64)>,
    /// Linear part.
    pub lin: Vec<(usize, f64)>,
    /// Right-hand side; `None` for the objective's sum.
    pub rhs: Option<f64>,
}

/// The terms of a model over its first `n` columns.
#[derive(Clone, Debug, Default)]
pub struct ConvexTerms {
    /// Columns the terms are over.
    pub n: usize,
    /// The terms.
    pub terms: Vec<Term>,
    /// The constraints (and the objective's sum) they enter.
    pub sums: Vec<Sum>,
}

/// A model with its convex terms written as rows, for symmetry detection only
/// ([`ConvexTerms::detection_model`]). Its first columns are the model's.
pub struct DetectionModel {
    /// Matrix.
    pub csc: SparseCols,
    /// Rows.
    pub m: usize,
    /// Columns.
    pub n: usize,
    /// Costs, lower bounds, upper bounds, right-hand sides.
    pub vecs: [Vec<f64>; 4],
}

impl Term {
    fn argument(&self, x: &[f64]) -> f64 {
        self.arg.iter().map(|&(j, a)| a * x[j]).sum::<f64>() + self.cons
    }

    /// `(f(u), f'(u))`; not finite outside the domain.
    fn value_slope(&self, u: f64) -> (f64, f64) {
        let (f, g) = match self.kind {
            TermKind::Power => {
                // `powi` where it applies: exact for squares, and defined for `u < 0`.
                let p = |e: f64| {
                    if e == e.trunc() && e.abs() <= 64.0 {
                        u.powi(e as i32)
                    } else {
                        u.powf(e)
                    }
                };
                (p(self.power), self.power * p(self.power - 1.0))
            }
            TermKind::Exp => (u.exp(), u.exp()),
            TermKind::Log => {
                if u > 0.0 {
                    (u.ln(), 1.0 / u)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
        };
        (self.sign * f, self.sign * g)
    }

    /// `u` moved into the box and off the open end of a `log` or a power below 1.
    fn in_domain(&self, u: f64) -> f64 {
        let u = u.max(self.lo).min(self.hi);
        let open = self.kind == TermKind::Log || (self.kind == TermKind::Power && self.power < 1.0);
        if open && u <= 0.0 {
            self.lo.max(1e-4 * self.hi.min(1.0).max(1.0))
        } else {
            u
        }
    }
}

impl ConvexTerms {
    /// Whether column `j` takes part in a term or a sum: a reduction that relies on the
    /// rows alone to say what may happen to it is not valid.
    pub fn columns(&self) -> Vec<bool> {
        let mut used = vec![false; self.n];
        let mut mark = |j: usize| {
            if j != NONE {
                used[j] = true;
            }
        };
        for t in &self.terms {
            t.arg.iter().for_each(|&(j, _)| mark(j));
            if let Some(m) = t.t {
                mark(m.col);
            }
        }
        for s in &self.sums {
            s.lin.iter().for_each(|&(j, _)| mark(j));
        }
        used
    }

    /// What is wrong with the data (indices, weights, folded terms), if anything.
    pub fn check(&self) -> Result<(), String> {
        let col = |j: usize| {
            (j < self.n)
                .then_some(())
                .ok_or_else(|| format!("column {j} of {}", self.n))
        };
        for t in &self.terms {
            for &(j, a) in &t.arg {
                col(j)?;
                if !a.is_finite() {
                    return Err(format!("argument coefficient {a}"));
                }
            }
            if let Some(m) = t.t.filter(|m| m.col != NONE) {
                col(m.col)?;
            }
            if !(t.cons.is_finite() && t.mag.is_finite() && t.lo <= t.hi) {
                return Err(format!("term {t:?}"));
            }
        }
        let mut uses = vec![0usize; self.terms.len()];
        for s in &self.sums {
            for &(j, _) in &s.lin {
                col(j)?;
            }
            if s.rhs.is_some_and(|r| !r.is_finite()) {
                return Err(format!("right-hand side {:?}", s.rhs));
            }
            for &(k, w) in &s.terms {
                if !(w > 0.0 && w.is_finite()) {
                    return Err(format!("weight {w}"));
                }
                let folded = self.terms.get(k).ok_or(format!("term {k}"))?.t.is_none();
                if folded && !(s.terms.len() == 1 && s.rhs.is_some()) {
                    return Err("a folded term must be the only one of a constraint".into());
                }
                uses[k] += 1;
            }
        }
        if (self.terms.iter().zip(&uses)).any(|(t, &u)| t.t.is_none() && u != 1) {
            return Err("a folded term must be in one constraint".into());
        }
        Ok(())
    }

    /// The same terms over the columns of a reduced model, `map[j]` giving column `j`.
    pub fn mapped(&self, map: &[ColMap], n: usize) -> ConvexTerms {
        assert_eq!(map.len(), self.n, "column map of another model");
        let lin = |v: &[(usize, f64)]| {
            let (mut out, mut cons) = (Vec::with_capacity(v.len()), 0.0);
            for &(j, a) in v {
                let m = map[j];
                cons += a * m.off;
                if m.col != NONE {
                    out.push((m.col, a * m.scale));
                }
            }
            (out, cons)
        };
        let terms = self
            .terms
            .iter()
            .map(|t| {
                let (arg, c) = lin(&t.arg);
                let tc = t.t.map(|m| {
                    if m.col == NONE {
                        return m;
                    }
                    let o = map[m.col];
                    ColMap {
                        col: o.col,
                        scale: if o.col == NONE {
                            0.0
                        } else {
                            m.scale * o.scale
                        },
                        off: m.scale * o.off + m.off,
                    }
                });
                Term {
                    arg,
                    cons: t.cons + c,
                    t: tc,
                    ..t.clone()
                }
            })
            .collect();
        let sums = self
            .sums
            .iter()
            .map(|s| {
                let (l, c) = lin(&s.lin);
                Sum {
                    terms: s.terms.clone(),
                    lin: l,
                    rhs: s.rhs.map(|r| r - c),
                }
            })
            .collect();
        ConvexTerms { n, terms, sums }
    }

    /// The model `(csc, m, n, [c, l, u, b])` with extra rows and columns that no
    /// permutation keeps unless it maps the terms onto each other (#2895). An
    /// automorphism of the rows alone need not: `x0^2 + (x1 - 1)^2` over rows that are
    /// symmetric in `x0, x1`.
    ///
    /// Term `k` gets a column `d_k` coloured by `f_k` and its constant, a row holding its
    /// argument and `d_k`, and a row holding its own column and `d_k` (a folded term: the
    /// rest of its constraint, the weight on `d_k` in the first row). A column per kind of
    /// row keeps the kinds apart. The detection checks a permutation exactly on these
    /// rows, so one it accepts maps feasible points of the model with the terms to
    /// feasible points of equal cost.
    pub fn detection_model(
        &self,
        csc: &SparseCols,
        m: usize,
        n: usize,
        vecs: [&[f64]; 4],
    ) -> DetectionModel {
        const ARGUMENT: usize = 0;
        const COLUMN: usize = 1;
        const REST: usize = 2;
        let mut vecs = vecs.map(<[f64]>::to_vec);
        let mut cols: Vec<Vec<(usize, f64)>> = (0..n)
            .map(|j| {
                let (i, v) = csc.col(j);
                i.iter().copied().zip(v.iter().copied()).collect()
            })
            .collect();
        let mut add_col = |c: f64, l: f64, u: f64, b: Option<f64>| {
            for (v, x) in vecs.iter_mut().zip([Some(c), Some(l), Some(u), b]) {
                v.extend(x);
            }
        };
        for kind in [ARGUMENT, COLUMN, REST] {
            add_col(-1.0 - kind as f64, 0.0, 1e6, None);
            cols.push(Vec::new());
        }
        for t in &self.terms {
            let f = t.kind as usize as f64 + if t.sign < 0.0 { 4.0 } else { 0.0 };
            add_col(t.power, t.cons, f, None);
            cols.push(Vec::new());
        }
        let mut rows = m;
        let mut add_row = |kind: usize, k: usize, w: f64, row: &[(usize, f64)], b: f64| {
            let own = [(n + kind, 1.0), (n + 3 + k, w)];
            for &(j, a) in row.iter().chain(&own) {
                match cols[j].last_mut() {
                    Some(e) if e.0 == rows => e.1 += a,
                    _ => cols[j].push((rows, a)),
                }
            }
            vecs[3].push(b);
            rows += 1;
        };
        let mut rest = vec![None; self.terms.len()];
        for s in &self.sums {
            if let &[(k, w)] = s.terms.as_slice() {
                rest[k] = Some((s, w));
            }
        }
        for (k, t) in self.terms.iter().enumerate() {
            match t.t {
                Some(c) => {
                    add_row(ARGUMENT, k, 1.0, &t.arg, 0.0);
                    let own = [(c.col, c.scale)];
                    let own = if c.col == NONE { &[] } else { &own[..] };
                    add_row(COLUMN, k, 1.0, own, c.off);
                }
                None => {
                    let (s, w) = rest[k].expect("a folded term is the only one of its sum");
                    add_row(ARGUMENT, k, w, &t.arg, 0.0);
                    let rhs = s.rhs.expect("a folded term's sum is a constraint");
                    add_row(REST, k, 1.0, &s.lin, rhs);
                }
            }
        }
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for col in &cols {
            idx.extend(col.iter().map(|e| e.0));
            val.extend(col.iter().map(|e| e.1));
            ptr.push(idx.len());
        }
        DetectionModel {
            csc: SparseCols::from_csc(ptr, idx, val),
            m: rows,
            n: cols.len(),
            vecs,
        }
    }

    fn column_value(&self, t: &Term, x: &[f64]) -> f64 {
        match t.t {
            Some(m) if m.col == NONE => m.off,
            Some(m) => m.scale * x[m.col] + m.off,
            None => f64::NAN,
        }
    }

    /// The largest relative violation of a sum at `x`, and the sums that violate more than
    /// `tol`. A term outside its domain violates every sum it is in.
    fn violated(&self, x: &[f64], tol: f64) -> (f64, Vec<usize>) {
        let f: Vec<f64> = self
            .terms
            .iter()
            .map(|t| {
                let v = t.value_slope(t.argument(x)).0;
                if v.is_finite() {
                    v
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let (mut worst, mut out) = (0.0f64, Vec::new());
        for (i, s) in self.sums.iter().enumerate() {
            let lin: f64 = s.lin.iter().map(|&(j, a)| a * x[j]).sum();
            let value: f64 = lin + s.terms.iter().map(|&(k, w)| w * f[k]).sum::<f64>();
            let (side, scale) = match s.rhs {
                Some(r) => (r, 1.0),
                None => {
                    let top: f64 = s
                        .terms
                        .iter()
                        .map(|&(k, w)| w * self.column_value(&self.terms[k], x))
                        .sum::<f64>()
                        + lin;
                    (top, top.abs().max(1.0))
                }
            };
            let v = (value - side) / scale;
            worst = worst.max(v);
            if v > tol {
                out.push(i);
            }
        }
        (worst, out)
    }

    /// Whether every sum holds at `x` (columns `0..n`).
    pub fn holds(&self, x: &[f64]) -> bool {
        self.violated(x, FEAS_TOL).1.is_empty()
    }

    /// [`Self::holds`] at twice the tolerance, what the caller's own test allows.
    pub fn holds_within_caller_tol(&self, x: &[f64]) -> bool {
        self.violated(x, 2.0 * FEAS_TOL).1.is_empty()
    }

    /// The tangents at `x` of the terms that lie above their columns in a sum `x`
    /// violates; empty when every sum holds. Rows `coeffs . x >= rhs` over `width`
    /// columns (`>= n`).
    pub fn separate(&self, x: &[f64], width: usize) -> Vec<GomoryCut> {
        let (_, bad) = self.violated(x, FEAS_TOL);
        let mut done = vec![false; self.terms.len()];
        let mut out = Vec::new();
        for i in bad {
            let s = &self.sums[i];
            for &(k, w) in &s.terms {
                if std::mem::replace(&mut done[k], true) {
                    continue;
                }
                let t = &self.terms[k];
                let u = t.in_domain(t.argument(x));
                let (f, g) = t.value_slope(u);
                if !(f.is_finite() && g.is_finite() && g.abs() <= MAX_SLOPE) {
                    continue;
                }
                // `f + g (a.x + c - u) <= t`, the operands rounded.
                let slack = ROUNDOFF * (f.abs() + g.abs() * (t.mag + u.abs()));
                let side = g * (u - t.cons) - f + slack;
                let mut coeffs = vec![0.0; width];
                let rhs = match t.t {
                    Some(m) => {
                        let tv = self.column_value(t, x);
                        if f - tv <= TANGENT_TOL * f.abs().max(1.0) {
                            continue;
                        }
                        for &(j, a) in &t.arg {
                            coeffs[j] -= g * a;
                        }
                        if m.col != NONE {
                            coeffs[m.col] += m.scale;
                        }
                        -(side + m.off) - ROUNDOFF * m.off.abs()
                    }
                    None => {
                        for &(j, a) in &t.arg {
                            coeffs[j] -= w * g * a;
                        }
                        for &(j, a) in &s.lin {
                            coeffs[j] -= a;
                        }
                        let r = s.rhs.expect("a folded term's sum is a constraint");
                        -(w * side + r) - ROUNDOFF * r.abs()
                    }
                };
                if coeffs.iter().any(|&a| a != 0.0) {
                    out.push(GomoryCut { coeffs, rhs });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball() -> ConvexTerms {
        // (x0 - 1)^2 + (x1 + 2)^2 <= 4 through t2, t3; x0 + exp(x1) <= 3 folded.
        let sq = |j: usize, c: f64, t: usize| Term {
            kind: TermKind::Power,
            power: 2.0,
            sign: 1.0,
            cons: c,
            arg: vec![(j, 1.0)],
            lo: -10.0 + c,
            hi: 10.0 + c,
            mag: 10.0 + c.abs(),
            t: Some(ColMap {
                col: t,
                scale: 1.0,
                off: 0.0,
            }),
        };
        ConvexTerms {
            n: 4,
            terms: vec![
                sq(0, -1.0, 2),
                sq(1, 2.0, 3),
                Term {
                    kind: TermKind::Exp,
                    power: 0.0,
                    sign: 1.0,
                    cons: 0.0,
                    arg: vec![(1, 1.0)],
                    lo: -10.0,
                    hi: 10.0,
                    mag: 10.0,
                    t: None,
                },
            ],
            sums: vec![
                Sum {
                    terms: vec![(0, 1.0), (1, 1.0)],
                    lin: vec![],
                    rhs: Some(4.0),
                },
                Sum {
                    terms: vec![(2, 1.0)],
                    lin: vec![(0, 1.0)],
                    rhs: Some(3.0),
                },
            ],
        }
    }

    fn act(c: &GomoryCut, x: &[f64]) -> f64 {
        c.coeffs.iter().zip(x).map(|(a, v)| a * v).sum::<f64>() - c.rhs
    }

    #[test]
    fn tangents_cut_the_point_and_no_feasible_one() {
        let b = ball();
        b.check().unwrap();
        let mut seed = 9u64;
        let mut rnd = |lo: f64, hi: f64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((seed >> 11) as f64 / (1u64 << 53) as f64)
        };
        let (mut cut, mut checked) = (0, 0);
        for _ in 0..200 {
            let x = [rnd(-9.0, 9.0), rnd(-9.0, 9.0), 0.0, 0.0];
            let rows = b.separate(&x, 4);
            assert_eq!(rows.is_empty(), b.holds(&x));
            for r in &rows {
                assert!(act(r, &x) < 0.0, "{x:?} is not cut");
                cut += 1;
                for _ in 0..50 {
                    let (p, q) = (rnd(-9.0, 9.0), rnd(-9.0, 9.0));
                    let y = [p, q, (p - 1.0).powi(2), (q + 2.0).powi(2)];
                    if b.holds(&y) || p + q.exp() <= 3.0 {
                        // The epigraph points satisfy every tangent of a term with a
                        // column; a folded row needs its own constraint to hold.
                        assert!(act(r, &y) >= -1e-9, "a tangent cuts {y:?}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(cut > 100 && checked > 500, "cut {cut} checked {checked}");
    }

    /// `x0 + x1 = 1`, `x0 x1` binary, `(x0 - p)^2 <= t2`, `(x1 - q)^2 <= t3`, costs on the
    /// `t`: swapping the two halves is a symmetry of the rows for any `p, q`, and of the
    /// model only for `p = q`. The same with the squares folded into `(x - p)^2 <= y`.
    #[test]
    fn detection_reads_the_terms() {
        use crate::bnb::milp_symmetry::{detect, Form};
        let build = |p: f64, q: f64, folded: bool| {
            let sq = |j: usize, c: f64| Term {
                kind: TermKind::Power,
                power: 2.0,
                sign: 1.0,
                cons: -c,
                arg: vec![(j, 1.0)],
                lo: -1.0,
                hi: 1.0,
                mag: 2.0,
                t: (!folded).then_some(ColMap {
                    col: 2 + j,
                    scale: 1.0,
                    off: 0.0,
                }),
            };
            let sum = |k: usize| Sum {
                terms: vec![(k, 1.0)],
                lin: vec![(2 + k, -1.0)],
                rhs: Some(0.0),
            };
            let t = ConvexTerms {
                n: 4,
                terms: vec![sq(0, p), sq(1, q)],
                sums: if folded { vec![sum(0), sum(1)] } else { vec![] },
            };
            t.check().unwrap();
            t
        };
        // One row over x0, x1, two epigraph columns, one fixed slack.
        let csc = SparseCols::from_csc(vec![0, 1, 2, 2, 2, 3], vec![0, 0, 0], vec![1.0; 3]);
        let (c, l) = ([0.0, 0.0, 1.0, 1.0, 0.0], [0.0; 5]);
        let (u, b) = ([1.0, 1.0, 1e20, 1e20, 0.0], [1.0]);
        let generators = |terms: Option<&ConvexTerms>| {
            let own;
            let (csc, m, n, [c, l, u, b]) = match terms {
                Some(t) => {
                    own = t.detection_model(&csc, 1, 5, [&c, &l, &u, &b]);
                    let v = own.vecs.each_ref().map(Vec::as_slice);
                    (&own.csc, own.m, own.n, v)
                }
                None => (&csc, 1, 5, [&c[..], &l[..], &u[..], &b[..]]),
            };
            let is_int: Vec<bool> = (0..n).map(|j| j < 2).collect();
            let f = Form {
                csc,
                m,
                n,
                ns: 4,
                c,
                l,
                u,
                b,
                is_int: &is_int,
            };
            detect(&f, 100, None).generators
        };
        assert_eq!(generators(None).len(), 1, "the rows are symmetric");
        for folded in [false, true] {
            let same = generators(Some(&build(0.3, 0.3, folded)));
            assert_eq!(same.len(), 1, "folded {folded}");
            assert_eq!(same[0][..4], [1, 0, 3, 2], "folded {folded}");
            let differ = generators(Some(&build(0.3, 0.4, folded)));
            assert!(differ.is_empty(), "folded {folded}: {differ:?}");
        }
    }

    #[test]
    fn a_satisfied_sum_gets_no_tangent() {
        // t = 0 understates both squares, but the constraint holds at x itself.
        let b = ball();
        let x = [1.5, -1.5, 0.0, 0.0];
        assert!(b.holds(&x) && b.separate(&x, 4).is_empty());
    }

    #[test]
    fn mapping_through_a_presolve_keeps_the_constraints() {
        let b = ball();
        // x0 = 2 y1 + 1, x1 fixed at -1.5, t2 = 0.5 y0, t3 = y2.
        let c = |col, scale, off| ColMap { col, scale, off };
        let map = [
            c(1, 2.0, 1.0),
            c(NONE, 0.0, -1.5),
            c(0, 0.5, 0.0),
            c(2, 1.0, 0.0),
        ];
        let m = b.mapped(&map, 3);
        m.check().unwrap();
        let mut n = 0;
        for k in 0..60 {
            let y1 = -3.0 + 0.1 * k as f64;
            let y = [0.0, y1, 0.0];
            let x = [2.0 * y1 + 1.0, -1.5, 0.0, 0.0];
            assert_eq!(m.holds(&y), b.holds(&x), "y1 = {y1}");
            let (r, s) = (m.separate(&y, 3), b.separate(&x, 4));
            assert_eq!(r.len(), s.len());
            for (p, q) in r.iter().zip(&s) {
                assert!((act(p, &y) - act(q, &x)).abs() < 1e-9);
                n += 1;
            }
        }
        assert!(n > 20, "{n}");
    }
}
