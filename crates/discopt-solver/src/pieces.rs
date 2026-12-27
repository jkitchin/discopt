//! A global solve by MILPs over pieces of the nonlinear terms (#2610).
//!
//! The model is written with a column per product and per function of a sum, as the spatial
//! search has it, and each of these terms gets the rows that hold for it over the whole box.
//! With the integers that is a MILP and a relaxation. Then, in turn: solve it, look for a point
//! of the model with its integers, and tighten the terms that its solution breaks. A term
//! that breaks on its convex side gets a tangent. Another one gets its argument cut in two
//! where the solution is, with a 0/1 variable per piece `[p, q]`:
//!
//! ```text
//! t = sum t_k,  p z_k <= t_k <= q z_k,  sum z_k = 1       the argument
//! w = sum w_k,  a t_k + b w_k <= c z_k                   for each row a t + b w <= c of [p, q]
//! ```
//!
//! and for a product `t s` also `s = sum s_k` with `l z_k <= s_k <= u z_k`. That is the convex
//! hull of the pieces (Balas 1985), and it is exact where a piece is one point, as an argument
//! that is whole has them. The pieces cover the box, so every round has a valid bound, and the
//! best one is kept. The search in pieces of Nagarajan and others (2019) is the same for
//! products.
//!
//! After `solvers/piecewise_milp.py`, which is a step inside the tree there, and
//! `modeling/_pwl_transform.py`. Different here: each piece has the rows of the spatial search,
//! so a function that is convex on one piece and concave on another has rows on both, and whole
//! arguments are cut between two values.

use crate::benders::{sign, Run};
use crate::logic::{implied_bounds, Writer};
use crate::{ModelError, Outcome};
use discopt_core::bnb::mccormick_patch::{
    affine_form_interval, bilinear_aux_bounds, bilinear_rows, univariate_form_rows,
    univariate_t_aux_bounds, Curv, Univariate,
};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{build_spatial_spec, BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_kernel::{assemble_node_lp, EnvTerm, SpatialKernelSpec};
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::clock::Instant;
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use std::collections::HashMap;

/// A term with an argument that reaches further than this is not cut.
const FAR: f64 = 1e9;
/// Terms that are broken by less are left, as are those below this share of the worst one.
const BROKEN: f64 = 1e-8;
const SHARE: f64 = 1e-3;
/// A piece narrower than this, relative to where it is, is not cut.
const NARROW: f64 = 1e-7;
/// A new end stays this share of the piece away from the old ones.
const INSIDE: f64 = 0.1;
/// Closer to an end than this share, a point is at the end.
const AT_END: f64 = 1e-3;

/// How [`Model::solve_by_pieces`](crate::Model::solve_by_pieces) searches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceOptions {
    /// Most MILPs.
    pub rounds: usize,
    /// Most arguments that are cut after one of them. Each cut is one more 0/1 variable.
    pub cuts: usize,
}

impl Default for PieceOptions {
    fn default() -> Self {
        PieceOptions {
            rounds: 60,
            cuts: 20,
        }
    }
}

impl crate::Model {
    /// Solve the model by MILPs over ever finer pieces of its nonlinear terms. The answer means
    /// what that of [`solve`](Self::solve) means; one that ends after its rounds has the best
    /// point and bound, and the status [`SolveStatus::NodeLimit`].
    ///
    /// Try `solve` first: on small models from MINLPLib it proves more and is faster on most.
    /// This is for models that are nearly linear: many integers, and few nonlinear terms over
    /// short ranges. A term whose argument has no end is not cut, and
    /// the solve is then [`SolveStatus::Unresolved`] where it takes that.
    ///
    /// ```
    /// use discopt_solver::{Expr, Model, ObjectiveSense, PieceOptions, VarType};
    ///
    /// // Seven units on three lines, where each line gets cheaper by the unit.
    /// let mut m = Model::new();
    /// let n: Vec<_> = (0..3).map(|_| m.add_var(VarType::Integer, 0.0, 4.0).unwrap()).collect();
    /// m.add_constraint(7.0, n.iter().copied().sum::<Expr>(), 7.0)?;
    /// let cost = n.iter().map(|&n| (n + 1.0).log()).sum::<Expr>();
    /// m.set_objective(ObjectiveSense::Minimize, cost)?;
    /// let s = m.solve_by_pieces(&PieceOptions::default())?;
    /// assert!((s.objective.unwrap() - 20f64.ln()).abs() < 1e-6); // 4, 3 and 0
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_by_pieces(&self, how: &PieceOptions) -> Result<Outcome, ModelError> {
        self.solve_by(|model, opts| run(model, opts, *how))
    }
}

/// `constant + sum of a * column`
#[derive(Clone, Debug, PartialEq)]
struct Form {
    terms: Vec<(usize, f64)>,
    constant: f64,
}

impl Form {
    fn new(columns: &[usize], factors: &[f64], constant: f64) -> Self {
        let mut terms: Vec<(usize, f64)> = Vec::with_capacity(columns.len());
        for (&j, &a) in columns.iter().zip(factors) {
            match terms.iter_mut().find(|t| t.0 == j) {
                Some(t) => t.1 += a,
                None => terms.push((j, a)),
            }
        }
        terms.retain(|t| t.1 != 0.0);
        Form { terms, constant }
    }

    fn at(&self, x: &[f64]) -> f64 {
        self.constant + self.terms.iter().map(|&(j, a)| a * x[j]).sum::<f64>()
    }
}

/// An argument that can be cut.
struct Argument {
    form: Form,
    /// The least and the largest value.
    range: (f64, f64),
    whole: bool,
    /// How many terms have it.
    uses: usize,
    /// Neighbours without a common point, but for one end where it is not whole.
    pieces: Vec<(f64, f64)>,
}

impl Argument {
    fn bounded(&self) -> bool {
        self.range.0 > -FAR && self.range.1 < FAR
    }

    /// Cut at `at`; whether that made new pieces.
    fn cut(&mut self, at: f64) -> bool {
        let at = at.clamp(self.range.0, self.range.1);
        // The piece with the point, or the nearest one. Of two that share an end the wider one:
        // its rows are the weaker ones.
        let near = NARROW * at.abs().max(1.0);
        let away = |p: &(f64, f64)| (p.0 - at).max(at - p.1).max(near);
        let all = self.pieces.iter().enumerate();
        let rank = |a: &(f64, f64), b: &(f64, f64)| {
            let wider = (b.1 - b.0).total_cmp(&(a.1 - a.0));
            away(a).total_cmp(&away(b)).then(wider)
        };
        let Some((k, &(p, q))) = all.min_by(|a, b| rank(a.1, b.1)) else {
            return false;
        };
        let new = if self.whole {
            if p == q {
                return false;
            }
            let at = at.clamp(p, q);
            let (low, high) = (at.floor(), at.ceil());
            if low == high {
                vec![(p, low - 1.0), (low, low), (low + 1.0, q)]
            } else {
                vec![(p, low), (high, q)]
            }
        } else {
            let room = q - p;
            if room <= NARROW * at.abs().max(1.0) {
                return false;
            }
            // At an end the rows of the piece are met exactly, or it has none there: halve it.
            let end = (at - p).min(q - at) < AT_END * room;
            let at = match end {
                true => p + room / 2.0,
                false => at.clamp(p + INSIDE * room, q - INSIDE * room),
            };
            vec![(p, at), (at, q)]
        };
        let new = new.into_iter().filter(|(p, q)| p <= q);
        self.pieces.splice(k..=k, new);
        true
    }
}

enum Term {
    /// `w = a * b`, by their arguments.
    Product { w: usize, of: [usize; 2] },
    /// `w = atom(t)`, and where it has tangents.
    Function {
        w: usize,
        t: usize,
        atom: Univariate,
        touched: Vec<f64>,
    },
}

struct Relaxation {
    spec: SpatialKernelSpec,
    arguments: Vec<Argument>,
    terms: Vec<Term>,
}

impl Relaxation {
    fn new(spec: SpatialKernelSpec) -> Self {
        let mut own = Relaxation {
            spec,
            arguments: Vec::new(),
            terms: Vec::new(),
        };
        let mut found: Vec<(usize, Form, Result<Form, Univariate>)> = Vec::new();
        let column = |j: usize| Form::new(&[j], &[1.0], 0.0);
        let line = |j: usize, a: f64, c: f64| Form::new(&[j], &[a], c);
        for term in &own.spec.terms {
            found.push(match *term {
                EnvTerm::Bilinear { i, j, w } => (w, column(i), Ok(column(j))),
                EnvTerm::Monomial { i, s, p, .. } => {
                    (s, column(i), Err(Univariate::Pow(f64::from(p))))
                }
                EnvTerm::AffineSquare { j, w, coeff, cst } => {
                    (w, line(j, coeff, cst), Err(Univariate::Pow(2.0)))
                }
                EnvTerm::Sqrt { x, w, coeff, cst } => {
                    (w, line(x, coeff, cst), Err(Univariate::Sqrt))
                }
                EnvTerm::AffinePow {
                    x,
                    w,
                    coeff,
                    cst,
                    p,
                } => (w, line(x, coeff, cst), Err(Univariate::Pow(p))),
                EnvTerm::AffineAbs { x, w, coeff, cst } => {
                    (w, line(x, coeff, cst), Err(Univariate::Abs))
                }
            });
        }
        for t in &own.spec.blf_terms {
            let a = Form::new(&t.a_cols, &t.a_coeffs, t.a_const);
            let b = Form::new(&t.b_cols, &t.b_coeffs, t.b_const);
            let square = t.square || a == b;
            found.push((
                t.w,
                a,
                if square {
                    Err(Univariate::Pow(2.0))
                } else {
                    Ok(b)
                },
            ));
        }
        for t in &own.spec.uni_terms {
            found.push((t.w, Form::new(&t.cols, &t.coeffs, t.cst), Err(t.atom)));
        }
        // A norm keeps the rows it has over the box.
        for (w, a, other) in found {
            let a = own.argument(a);
            let term = match other {
                Ok(b) => {
                    let of = [a, own.argument(b)];
                    Term::Product { w, of }
                }
                Err(atom) => Term::Function {
                    w,
                    t: a,
                    atom,
                    touched: Vec::new(),
                },
            };
            own.terms.push(term);
        }
        own
    }

    fn argument(&mut self, form: Form) -> usize {
        if let Some(k) = self.arguments.iter().position(|a| a.form == form) {
            self.arguments[k].uses += 1;
            return k;
        }
        let (columns, factors): (Vec<usize>, Vec<f64>) = form.terms.iter().copied().unzip();
        let (lo, hi) = (&self.spec.global_lo, &self.spec.global_hi);
        let open = |v: f64| {
            if v.abs() >= 1e20 {
                v.signum() * f64::INFINITY
            } else {
                v
            }
        };
        let [lo, hi] = [lo, hi].map(|b| b.iter().map(|&v| open(v)).collect::<Vec<f64>>());
        let mut range = affine_form_interval(&columns, &factors, form.constant, &lo, &hi);
        let is_whole = |v: f64| v.fract() == 0.0 && v.abs() < FAR;
        let whole = is_whole(form.constant)
            && (form.terms.iter()).all(|&(j, a)| is_whole(a) && self.spec.integrality[j]);
        if whole {
            // The ends are rounded outwards by a little.
            let inner = ((range.0 - 1e-6).ceil(), (range.1 + 1e-6).floor());
            range = if inner.0 <= inner.1 { inner } else { range };
        }
        self.arguments.push(Argument {
            form,
            range,
            whole,
            uses: 1,
            pieces: vec![range],
        });
        self.arguments.len() - 1
    }

    /// The MILP of this round, to be minimised; its first columns are those of the
    /// specification.
    fn written(&self) -> ModelRepr {
        let spec = &self.spec;
        let lp = assemble_node_lp(spec, &spec.global_lo, &spec.global_hi);
        let mut w = Writer::new(ModelRepr {
            arena: Default::default(),
            objective: discopt_core::expr::ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![],
            n_vars: 0,
        });
        let open = |v: f64| {
            if v.abs() >= 1e20 {
                v.signum() * f64::INFINITY
            } else {
                v
            }
        };
        let below = f64::NEG_INFINITY;
        for j in 0..spec.n_cols {
            let kind = match spec.integrality[j] {
                true => VarType::Integer,
                false => VarType::Continuous,
            };
            // Rows of the box can cross by a rounding where it is a point.
            let (l, u) = (open(lp.l[j]), open(lp.u[j]));
            w.column(&format!("x{j}"), kind, l.min(u), u.max(l));
        }
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp.m];
        for j in 0..spec.n_cols {
            let (at, values) = lp.sp.col(j);
            for (&i, &a) in at.iter().zip(values) {
                rows[i].push((j, a));
            }
        }
        for (row, &rhs) in rows.iter().zip(&lp.b) {
            if !row.is_empty() || rhs < 0.0 {
                w.row(row, below, rhs, "a row of the box");
            }
        }
        // The pieces of the arguments: their binaries, and the argument by piece.
        let mut cut: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (a, argument) in self.arguments.iter().enumerate() {
            if argument.pieces.len() < 2 {
                continue;
            }
            let own: Vec<(usize, usize)> = (argument.pieces.iter())
                .map(|&(p, q)| {
                    let z = w.binary(format!("argument {a}, a piece"), 0.0);
                    (z, part(&mut w, z, (p, q)))
                })
                .collect();
            let one: Vec<_> = own.iter().map(|&(z, _)| (z, 1.0)).collect();
            w.row(&one, 1.0, 1.0, "one piece");
            adds_up(&mut w, &argument.form, own.iter().map(|o| o.1));
            cut.insert(a, own);
        }
        for term in &self.terms {
            match term {
                Term::Function {
                    w: out,
                    t,
                    atom,
                    touched,
                } => {
                    let argument = &self.arguments[*t];
                    for &at in touched {
                        self.tangent(&mut w, argument, *out, *atom, at);
                    }
                    let Some(own) = cut.get(t) else { continue };
                    let range = |&(p, q): &(f64, f64)| univariate_t_aux_bounds(p, q, *atom);
                    let ranges: Vec<_> = argument.pieces.iter().map(range).collect();
                    let Some(parts) = self.parts(&mut w, *out, own, &ranges) else {
                        continue;
                    };
                    for ((&(z, at), &(p, q)), part) in own.iter().zip(&argument.pieces).zip(parts) {
                        let mut rows = Vec::new();
                        univariate_form_rows(&[at], &[1.0], 0.0, part, p, q, *atom, &mut rows);
                        for (columns, factors, rhs) in rows {
                            let row = columns.into_iter().zip(factors).collect();
                            switched(&mut w, row, rhs, z);
                        }
                    }
                }
                Term::Product { w: out, of } => {
                    let Some(k) = of.iter().position(|a| cut.contains_key(a)) else {
                        continue;
                    };
                    let (argument, own) = (&self.arguments[of[k]], &cut[&of[k]]);
                    let other = &self.arguments[of[1 - k]];
                    if !other.bounded() {
                        continue;
                    }
                    let (l, u) = other.range;
                    let range = |&(p, q): &(f64, f64)| bilinear_aux_bounds(p, q, l, u);
                    let ranges: Vec<_> = argument.pieces.iter().map(range).collect();
                    let Some(parts) = self.parts(&mut w, *out, own, &ranges) else {
                        continue;
                    };
                    let factor: Vec<usize> =
                        own.iter().map(|&(z, _)| part(&mut w, z, (l, u))).collect();
                    adds_up(&mut w, &other.form, factor.iter().copied());
                    for (n, &(p, q)) in argument.pieces.iter().enumerate() {
                        let (z, at) = own[n];
                        for r in bilinear_rows(at, factor[n], parts[n], p, q, l, u) {
                            let row = r.cols.into_iter().zip(r.coeffs).take(r.nnz).collect();
                            switched(&mut w, row, r.rhs, z);
                        }
                    }
                }
            }
        }
        let cost: Vec<_> = spec.c.iter().copied().enumerate().collect();
        let cost: Vec<_> = cost.into_iter().filter(|c| c.1 != 0.0).collect();
        w.model.objective = w.sum(&cost, 0.0);
        w.model
    }

    /// The output of a term by piece, within `ranges` and the bounds of its column. `None`
    /// where it has no end in one: it could then be anything in a piece that is not chosen.
    fn parts(
        &self,
        w: &mut Writer,
        out: usize,
        own: &[(usize, usize)],
        ranges: &[(f64, f64)],
    ) -> Option<Vec<usize>> {
        let (lo, hi) = (self.spec.global_lo[out], self.spec.global_hi[out]);
        let mut ends = Vec::with_capacity(ranges.len());
        for &(l, u) in ranges {
            // Where the two do not meet the piece is empty, which its rows say.
            let both = (l.max(lo), u.min(hi));
            let (l, u) = if both.0 <= both.1 { both } else { (l, u) };
            if !(l.abs() < 1e15 && u.abs() < 1e15) {
                return None;
            }
            ends.push((l, u));
        }
        let parts = own.iter().zip(ends).map(|(&(z, _), e)| part(w, z, e));
        let parts: Vec<usize> = parts.collect();
        let whole = Form::new(&[out], &[1.0], 0.0);
        adds_up(w, &whole, parts.iter().copied());
        Some(parts)
    }

    /// The tangent of `atom` at `at`, on the side where it holds over the whole range.
    fn tangent(&self, w: &mut Writer, a: &Argument, out: usize, atom: Univariate, at: f64) {
        let (value, slope) = (atom.f(at), atom.fp(at));
        let far = a.range.0.abs().max(a.range.1.abs());
        let size = value.abs() + slope.abs() * far;
        if !(size < 1e15 && slope.abs() < 1e7) {
            return;
        }
        // `s (value + slope (t - at)) <= s w`
        let s = match atom.curvature(a.range.0, a.range.1) {
            Some(Curv::Convex) => 1.0,
            Some(Curv::Concave) => -1.0,
            _ => return,
        };
        let mut row: Vec<(usize, f64)> = Vec::new();
        row.extend(a.form.terms.iter().map(|&(j, c)| (j, s * slope * c)));
        match row.iter_mut().find(|t| t.0 == out) {
            Some(t) => t.1 -= s,
            None => row.push((out, -s)),
        }
        let side = s * (slope * (at - a.form.constant) - value);
        w.row(
            &row,
            f64::NEG_INFINITY,
            side + 1e-13 * size.max(1.0),
            "a tangent",
        );
    }

    /// Tighten the terms that `x` breaks the most; whether there was anything to do.
    fn refine(&mut self, x: &[f64], cuts: usize) -> bool {
        let mut broken: Vec<(f64, usize, f64)> = Vec::new();
        for (k, term) in self.terms.iter().enumerate() {
            let (w, value) = match term {
                Term::Product { w, of } => (
                    *w,
                    of.iter().map(|&a| self.arguments[a].form.at(x)).product(),
                ),
                Term::Function { w, t, atom, .. } => {
                    let a = &self.arguments[*t];
                    (*w, atom.f(a.form.at(x).clamp(a.range.0, a.range.1)))
                }
            };
            let by: f64 = x[w] - value;
            if by.is_finite() && by.abs() > BROKEN * value.abs().max(1.0) {
                broken.push((by.abs(), k, by));
            }
        }
        broken.sort_by(|a, b| b.0.total_cmp(&a.0));
        let worst = broken.first().map_or(0.0, |b| b.0);
        let (mut left, mut some) = (cuts, false);
        for (size, k, by) in broken {
            if left == 0 || size < SHARE * worst {
                break;
            }
            let argument = match &mut self.terms[k] {
                Term::Function {
                    t, atom, touched, ..
                } => {
                    let a = &self.arguments[*t];
                    if !a.bounded() {
                        continue;
                    }
                    let outside = match atom.curvature(a.range.0, a.range.1) {
                        Some(Curv::Convex) => by < 0.0,
                        Some(Curv::Concave) => by > 0.0,
                        _ => false,
                    };
                    // Off the ends, where a slope can be infinite.
                    let room = 1e-6 * (a.range.1 - a.range.0);
                    let at = a.form.at(x).clamp(a.range.0 + room, a.range.1 - room);
                    let new = |s: &f64| (s - at).abs() > 1e-9 * at.abs().max(1.0);
                    if outside && touched.iter().all(new) {
                        touched.push(at);
                        some = true;
                        continue;
                    }
                    *t
                }
                Term::Product { of, .. } => {
                    let args = &self.arguments;
                    if !of.iter().all(|&a| args[a].bounded()) {
                        continue;
                    }
                    // One that is cut already, or that most terms have.
                    let rank = |a: &usize| (args[*a].pieces.len() > 1, args[*a].uses);
                    let [a, b] = *of;
                    let first = if rank(&b) > rank(&a) { b } else { a };
                    let second = a + b - first;
                    let at = self.arguments[first].form.at(x);
                    if self.arguments[first].cut(at) {
                        (left, some) = (left - 1, true);
                        continue;
                    }
                    second
                }
            };
            let at = self.arguments[argument].form.at(x);
            if self.arguments[argument].cut(at) {
                (left, some) = (left - 1, true);
            }
        }
        some
    }
}

/// A column that is in `[l, u]` where `z` is 1, and 0 where it is 0.
fn part(w: &mut Writer, z: usize, (l, u): (f64, f64)) -> usize {
    let name = "a part of a piece";
    let v = w.column(name, VarType::Continuous, l.min(0.0), u.max(0.0));
    w.row(&[(v, 1.0), (z, -l)], 0.0, f64::INFINITY, name);
    w.row(&[(v, 1.0), (z, -u)], f64::NEG_INFINITY, 0.0, name);
    v
}

/// `form = sum of parts`
fn adds_up(w: &mut Writer, form: &Form, parts: impl Iterator<Item = usize>) {
    let mut row = form.terms.clone();
    row.extend(parts.map(|v| (v, -1.0)));
    w.row(&row, -form.constant, -form.constant, "the parts add up");
}

/// `row <= rhs * z`
fn switched(w: &mut Writer, mut row: Vec<(usize, f64)>, rhs: f64, z: usize) {
    if row.is_empty() || !rhs.is_finite() || row.iter().any(|t| !t.1.is_finite()) {
        return;
    }
    row.push((z, -rhs));
    w.row(&row, f64::NEG_INFINITY, 0.0, "a row of a piece");
}

fn run(
    model: &ModelRepr,
    opts: &SolveOptions,
    how: PieceOptions,
) -> Result<Solution, BuildRefusal> {
    if crate::linear::is_linear(model) {
        return crate::solve(model, opts);
    }
    let mut run = Run::new(opts);
    let refuse = |detail| BuildRefusal {
        kind: RefusalKind::Function,
        detail,
    };
    let mut check = (PointCheck::new(model).map_err(refuse)?).switched(opts.switched);
    let sense = sign(model);
    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut offer = |x: &[f64], best: &mut Option<(f64, Vec<f64>)>| {
        let Ok(p) = check.check(x) else { return false };
        let value = sense * p.objective;
        if best.as_ref().is_none_or(|b| value < b.0) {
            *best = Some((value, p.x));
        }
        true
    };
    if let Some(start) = opts
        .start
        .as_ref()
        .filter(|s| s.iter().all(|v| !v.is_nan()))
    {
        offer(start, &mut best);
    }
    let (lo, hi): (Vec<f64>, Vec<f64>) = implied_bounds(model, run.deadline).into_iter().unzip();
    let build = build_spatial_spec(model, &lo, &hi, run.deadline)?;
    let (offset, mut relaxed) = (build.offset, Relaxation::new(build.spec));
    let mut bound = f64::NEG_INFINITY;
    let mut status = SolveStatus::NodeLimit;
    let mut tried: Vec<Vec<f64>> = Vec::new();
    for _ in 0..how.rounds {
        if let Some(why) = run.over() {
            status = why;
            break;
        }
        let s = run.solve(&relaxed.written())?;
        if s.status == SolveStatus::Infeasible {
            // The spatial search says the same where a point holds within its tolerances.
            (status, bound) = match best.is_some() {
                true => (SolveStatus::Unresolved, bound),
                false => (SolveStatus::Infeasible, bound),
            };
            break;
        }
        if let Some(b) = s.bound.filter(|b| b.is_finite()) {
            // Off by the rounding of the data and of the shift.
            bound = bound.max(b + offset - 1e-9 * (b.abs() + offset.abs()).max(1.0));
        }
        let Some(x) = s.x else {
            status = run.over().unwrap_or(match s.status {
                SolveStatus::TimeLimit | SolveStatus::Interrupted => s.status,
                _ => SolveStatus::Unresolved,
            });
            break;
        };
        let mut own = x[..model.n_vars].to_vec();
        let whole = |v: &discopt_core::expr::VarInfo| v.var_type != VarType::Continuous;
        for (v, x) in model.variables.iter().zip(&mut own) {
            if whole(v) {
                *x = x.round();
            }
        }
        if !offer(&own, &mut best) || !closed(&best, bound, opts) {
            let all = model.variables.iter().zip(&own).filter(|v| whole(v.0));
            let integers: Vec<f64> = all.map(|v| *v.1).collect();
            // With no integers each point is another start.
            if integers.is_empty() || !tried.contains(&integers) {
                let mut fixed = model.clone();
                for (v, &x) in fixed.variables.iter_mut().zip(&own) {
                    if whole(v) {
                        (v.lb[0], v.ub[0]) = (x, x);
                    }
                }
                let from = SolveOptions {
                    time_limit: (run.deadline).map(|d| d.saturating_duration_since(Instant::now())),
                    start: Some(own),
                    log: None,
                    ..opts.clone()
                };
                if let Some(x) = crate::tasks::local(&fixed, &from)?.x {
                    offer(&x, &mut best);
                }
                tried.push(integers);
            }
        }
        if closed(&best, bound, opts) {
            break;
        }
        if !relaxed.refine(&x, how.cuts) {
            status = run.over().unwrap_or(SolveStatus::Unresolved);
            break;
        }
    }
    let s = run.finish(model, status, bound, best);
    Ok(Solution {
        method: SolveMethod::Pieces,
        ..s
    })
}

fn closed(best: &Option<(f64, Vec<f64>)>, bound: f64, opts: &SolveOptions) -> bool {
    best.as_ref()
        .is_some_and(|b| crate::benders::near(b.0, b.0.min(bound), opts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model};

    /// The graph of every kind of term is inside the pieces, wherever they are cut.
    #[test]
    fn no_point_of_a_term_is_cut_off() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -2.0, 3.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.5, 2.5).unwrap();
        let n = m.add_var(VarType::Integer, -3.0, 4.0).unwrap();
        let body: Expr = x * y + (x + 2.0 * y).sin() + y.log() + n * x + n.pow(2.0) + x.pow(3.0);
        m.set_objective(ObjectiveSense::Minimize, body).unwrap();
        let (base, _) = crate::kept::Kept::of(&m, None).split();
        let (lo, hi) = ([-2.0, 0.5, -3.0], [3.0, 2.5, 4.0]);
        let spec = build_spatial_spec(&base, &lo, &hi, None).unwrap().spec;
        let mut r = Relaxation::new(spec);
        assert!(r.terms.len() >= 6, "{}", r.terms.len());
        // A point of the terms: the columns of a build come after what they are made of.
        let lifted = |r: &Relaxation, own: [f64; 3]| {
            let mut x = vec![f64::NAN; r.spec.n_cols];
            x[..3].copy_from_slice(&own);
            for _ in 0..r.terms.len() {
                for term in &r.terms {
                    let at = |a: usize| r.arguments[a].form.at(&x);
                    let (w, v) = match term {
                        Term::Product { w, of } => (*w, at(of[0]) * at(of[1])),
                        Term::Function { w, t, atom, .. } => (*w, atom.f(at(*t))),
                    };
                    x[w] = v;
                }
            }
            x
        };
        let (mut kept, mut cuts) = (0, 0);
        for k in 0..12 {
            let part = |a: usize| ((k * a + 3) % 12) as f64 / 11.0;
            let own = [
                -2.0 + 5.0 * part(5),
                0.5 + 2.0 * part(7),
                (k % 8) as f64 - 3.0,
            ];
            let point = lifted(&r, own);
            // Those that no term defines are defined by rows.
            let mut fixed = r.written();
            for (v, &x) in fixed.variables.iter_mut().zip(&point) {
                if !x.is_nan() {
                    (v.lb[0], v.ub[0]) = (x - 1e-9, x + 1e-9);
                }
            }
            let s = crate::solve(&fixed, &SolveOptions::default()).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{own:?}");
            kept += 1;
            for a in 0..r.arguments.len() {
                let at = r.arguments[a].form.at(&point);
                cuts += usize::from(!at.is_nan() && r.arguments[a].cut(at));
            }
        }
        assert!(kept == 12 && cuts > 40, "{cuts}");
        for a in &r.arguments {
            let ends = (a.pieces[0].0, a.pieces[a.pieces.len() - 1].1);
            assert_eq!(ends, a.range);
            let next = if a.whole { 1.0 } else { 0.0 };
            assert!(a.pieces.windows(2).all(|p| p[1].0 - p[0].1 == next));
        }
    }
}
