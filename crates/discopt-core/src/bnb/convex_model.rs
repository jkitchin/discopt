//! Is a model convex, and how is it cut if it is (#2610)?
//!
//! [`ConvexModel::prove`] walks the canonical expression DAG of
//! [`crate::bnb::spatial_build`] with the composition rules of disciplined convex
//! programming (Grant, Boyd & Ye 2006), helped by the interval of every node over the
//! box. A verdict is a proof on that box; where no rule applies the model is "not
//! proven convex" and another method takes it.
//!
//! A proven model is stored as linear rows plus **atoms**: every nonlinear term gets
//! a column `t` with `t >= f(x)`, `f` convex. One column per term, rather than one per
//! row, is what lets a few tangents describe a sum of many terms (Tawarmalani &
//! Sahinidis 2005; Hijazi, Bonami & Ouorou 2014).
//!
//! [`ConvexModel::tangent`] linearises an atom at a point. The value and the slopes are
//! intervals that hold the exact ones, and the constant is lowered by what their
//! widths can be worth anywhere in the box, so rounding never makes a cut invalid.
//!
//! A term of one integer variable is cut by the line through its values at two
//! neighbouring integers instead: at every integer that lies below the function, and
//! between the two no tangent is as high. For a binary it is the term itself.

use crate::bnb::mccormick_patch::Curv as Shape;
use crate::bnb::spatial_build::{
    check_deadline, int_exp, iv_add, iv_call, iv_log, iv_mul, iv_power, widen_exact0, BuildRefusal,
    Canon, Func, Iv, Node, NodeId,
};
use crate::expr::{ConstraintSense, ModelRepr, ObjectiveSense, VarType};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Cut coefficients this much smaller than the largest are folded into the constant.
const TINY_COEFF: f64 = 1e-9;
/// This close to an integer a point counts as one.
const AT_INTEGER: f64 = 1e-6;
/// A tangent steeper than this is left to a better placed point.
const MAX_SLOPE: f64 = 1e7;
/// Largest quadratic part tested for positive semidefiniteness.
const MAX_QUADRATIC: usize = 500;
/// Most coefficient products expanded for that test.
const MAX_PRODUCTS: usize = 1 << 20;
/// Largest error of a tangent of a singular quadratic part that is accepted.
const MAX_SLACK: f64 = 1e-7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Curv {
    Affine,
    Convex,
    Concave,
    Unknown,
}
use Curv::{Affine, Concave, Convex, Unknown};

impl Curv {
    /// Convex or affine.
    fn vex(self) -> bool {
        matches!(self, Affine | Convex)
    }
    /// Concave or affine.
    fn cave(self) -> bool {
        matches!(self, Affine | Concave)
    }
    fn scaled(self, c: f64) -> Self {
        match self {
            Convex if c < 0.0 => Concave,
            Concave if c < 0.0 => Convex,
            k => k,
        }
    }
    fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Affine, k) | (k, Affine) => k,
            (a, b) if a == b => a,
            _ => Unknown,
        }
    }
    fn when(self, holds: bool) -> Self {
        if holds {
            self
        } else {
            Unknown
        }
    }
}

/// The composition rules over one DAG and box.
struct Rules<'a> {
    nodes: &'a [Node],
    /// Enclosure of each node over the box.
    range: Vec<Iv>,
    affine: Vec<bool>,
    /// Widths of the box.
    width: Vec<f64>,
    memo: HashMap<(NodeId, Option<NodeId>), Curv>,
}

impl<'a> Rules<'a> {
    fn new(nodes: &'a [Node], lo: &[f64], hi: &[f64]) -> Self {
        // Children are interned before their parents.
        let mut range: Vec<Iv> = Vec::with_capacity(nodes.len());
        let mut affine = Vec::with_capacity(nodes.len());
        for node in nodes {
            range.push(enclose(node, &range, |j| (lo[j], hi[j])));
            affine.push(match node {
                Node::Var(_) | Node::Const(_) => true,
                Node::Sum(terms, _) => terms.iter().all(|&(_, ch)| affine[ch]),
                _ => false,
            });
        }
        Rules {
            nodes,
            range,
            affine,
            width: lo.iter().zip(hi).map(|(l, u)| u - l).collect(),
            memo: HashMap::new(),
        }
    }

    /// Curvature of a node. With `s`, a positive affine node, the node is read as a
    /// function of `u = x / s`: `L(x) / s` is then affine and a bare `x` is not
    /// covered. If it is convex in `u`, its **perspective** `s f(x / s)` is convex in
    /// `x`, which is how a hull reformulation writes its rows.
    fn curv(&mut self, id: NodeId, s: Option<NodeId>) -> Curv {
        if let Some(&k) = self.memo.get(&(id, s)) {
            return k;
        }
        let nodes = self.nodes;
        let k = match &nodes[id] {
            Node::Const(_) => Affine,
            Node::Var(_) => Affine.when(s.is_none()),
            Node::Sum(terms, _) => terms.iter().fold(Affine, |k, &(c, ch)| {
                if k == Unknown {
                    k
                } else {
                    k.plus(self.curv(ch, s).scaled(c))
                }
            }),
            Node::Pow(b, p) => self.pow(*b, *p, s),
            Node::Prod(factors) => self.prod(factors, s),
            Node::Call(f, b) => self.call(*f, *b, s),
        };
        self.memo.insert((id, s), k);
        k
    }

    fn pow(&mut self, b: NodeId, p: f64, s: Option<NodeId>) -> Curv {
        if p == 1.0 {
            return self.curv(b, s);
        }
        if p == -1.0 && s == Some(b) {
            return Affine;
        }
        let k = self.curv(b, s);
        power(k, self.range[b], p)
    }

    fn call(&mut self, f: Func, b: NodeId, s: Option<NodeId>) -> Curv {
        let k = self.curv(b, s);
        let (lo, hi) = self.range[b];
        match f {
            Func::Exp | Func::Expm1 => Convex.when(k.vex()),
            Func::Log | Func::Log2 | Func::Log10 => {
                let split = self.log_product(b, s);
                if k.cave() {
                    Concave
                } else if split != Unknown {
                    split
                } else {
                    Convex.when(self.sum_of(b, |r, ch| {
                        let nodes = r.nodes;
                        matches!(nodes[ch], Node::Call(Func::Exp, a) if r.curv(a, s).vex())
                    }))
                }
            }
            Func::Sqrt => {
                if k.cave() || self.root_of_product(b, s) == Concave {
                    Concave
                } else {
                    Convex.when(self.sum_of(b, |r, ch| {
                        let nodes = r.nodes;
                        matches!(nodes[ch], Node::Pow(a, 2.0) if r.curv(a, s) == Affine)
                    }))
                }
            }
            Func::Abs => Convex.when(k == Affine || (k == Convex && lo >= 0.0)),
            Func::Tanh | Func::Erf if lo >= 0.0 => Concave.when(k.cave()),
            Func::Tanh | Func::Erf if hi <= 0.0 => Convex.when(k.vex()),
            Func::Entropy => Convex.when(k == Affine),
            Func::Elementary(e) => {
                // `(outer curvature, does the inner one match)`
                let inner = |same: bool| match (e.rises(), same) {
                    (Some(up), same) if up == same => k.vex(),
                    (Some(_), _) => k.cave(),
                    (None, _) => k == Affine,
                };
                match e.curvature(lo, hi) {
                    Some(Shape::Convex) => Convex.when(inner(true)),
                    Some(Shape::Concave) => Concave.when(inner(false)),
                    None => Unknown,
                }
            }
            Func::Tanh | Func::Erf | Func::Sin | Func::Cos | Func::Custom(_) => Unknown,
        }
    }

    /// `sqrt prod b_i ^ a_i = prod b_i ^ (a_i / 2)` over nonnegative `b_i`.
    fn root_of_product(&mut self, id: NodeId, s: Option<NodeId>) -> Curv {
        let nodes = self.nodes;
        let Node::Prod(factors) = &nodes[id] else {
            return Unknown;
        };
        let halved: Vec<_> = factors.iter().map(|&(b, a)| (b, 0.5 * a)).collect();
        self.power_product(&halved, s)
    }

    /// `log prod b_i ^ a_i = sum a_i log b_i` over nonnegative `b_i`.
    fn log_product(&mut self, id: NodeId, s: Option<NodeId>) -> Curv {
        let nodes = self.nodes;
        let Node::Prod(factors) = &nodes[id] else {
            return Unknown;
        };
        if let Some((_, e)) = self.ratio(factors, s) {
            return Concave.scaled(e);
        }
        factors.iter().fold(Affine, |k, &(b, a)| {
            let cave = self.range[b].0 >= 0.0 && self.curv(b, s).cave();
            k.plus(Concave.when(cave).scaled(a))
        })
    }

    /// `factors` as `(L / s) ^ e` with an affine `L`.
    fn ratio(&self, factors: &[(NodeId, f64)], s: Option<NodeId>) -> Option<(NodeId, f64)> {
        let (s, [(a, p), (b, q)]) = (s?, factors) else {
            return None;
        };
        [(*a, *p, *b, *q), (*b, *q, *a, *p)]
            .into_iter()
            .find(|&(num, e, den, d)| e == -d && den == s && self.affine[num])
            .map(|(num, e, ..)| (num, e))
    }

    /// Is `id` a sum with a nonnegative constant and positive coefficients whose
    /// children all pass `test`? `log` of exponentials and `sqrt` of squares are
    /// convex this way although the outer function is concave.
    fn sum_of(&mut self, id: NodeId, test: impl Fn(&mut Self, NodeId) -> bool) -> bool {
        let nodes = self.nodes;
        match &nodes[id] {
            Node::Sum(terms, c) => {
                *c >= 0.0 && terms.iter().all(|&(a, ch)| a > 0.0 && test(self, ch))
            }
            _ => false,
        }
    }

    fn prod(&mut self, factors: &[(NodeId, f64)], s: Option<NodeId>) -> Curv {
        if let Some((num, e)) = self.ratio(factors, s) {
            return if e == 1.0 {
                Affine
            } else {
                power(Affine, self.range[num], e)
            };
        }
        if let ([(a, 1.0), (b, 1.0)], None) = (factors, s) {
            // `L log L`
            for (arg, log) in [(*a, *b), (*b, *a)] {
                let of_arg = matches!(self.nodes[log],
                    Node::Call(Func::Log | Func::Log2 | Func::Log10, l) if l == arg);
                if of_arg && self.affine[arg] {
                    return Convex;
                }
            }
        }
        let k = self.power_product(factors, s);
        if k != Unknown || s.is_some() {
            return k;
        }
        for (i, &(b, e)) in factors.iter().enumerate() {
            if e != 1.0 || !self.affine[b] || self.range[b].0 <= 0.0 {
                continue;
            }
            let mut rest = factors.to_vec();
            rest.remove(i);
            let k = match rest[..] {
                [(r, p)] => self.pow(r, p, Some(b)),
                _ => self.prod(&rest, Some(b)),
            };
            if k != Unknown {
                return k;
            }
        }
        Unknown
    }

    /// `prod b_i ^ a_i` over nonnegative `b_i`.
    fn power_product(&mut self, factors: &[(NodeId, f64)], s: Option<NodeId>) -> Curv {
        // `sqrt(b)` is the power 1/2 of `b`.
        let nodes = self.nodes;
        let half = |&(b, a): &(NodeId, f64)| match nodes[b] {
            Node::Call(Func::Sqrt, c) => (c, 0.5 * a),
            _ => (b, a),
        };
        let factors: Vec<(NodeId, f64)> = factors.iter().map(half).collect();
        let nonneg = |r: &Self, b: NodeId| r.range[b].0 >= 0.0;
        let total: f64 = factors.iter().map(|f| f.1).sum();
        let mut up = factors.iter().filter(|f| f.1 > 0.0);
        let (first, second) = (up.next(), up.next());
        let mut shrinking = true;
        for &(b, a) in &factors {
            if a < 0.0 || total <= 1.0 {
                shrinking &= nonneg(self, b) && self.curv(b, s).cave();
            }
        }
        match (first, second) {
            (None, _) => Convex.when(shrinking),
            (Some(&(b, a)), None) if total >= 1.0 => {
                let rest = factors
                    .iter()
                    .filter(|f| f.1 < 0.0)
                    .all(|&(c, _)| nonneg(self, c) && self.curv(c, s).cave());
                let k = self.curv(b, s);
                let even = int_exp(a).is_some_and(|n| n % 2 == 0);
                Convex.when(rest && (k.vex() && nonneg(self, b) || even && k == Affine))
            }
            _ => Concave.when(shrinking && total <= 1.0 && factors.iter().all(|f| f.1 > 0.0)),
        }
    }

    /// The affine node `id` over the variables, without its constant.
    fn linear(&self, id: NodeId) -> Option<Vec<(usize, f64)>> {
        match &self.nodes[id] {
            Node::Var(j) => Some(vec![(*j, 1.0)]),
            Node::Sum(terms, _) => columns(self.nodes, terms, 1.0),
            _ => None,
        }
    }

    /// The two affine factors of a square or product.
    fn quadratic(&self, id: NodeId) -> Option<[Vec<(usize, f64)>; 2]> {
        let (a, b) = match &self.nodes[id] {
            Node::Pow(b, 2.0) => (*b, *b),
            Node::Prod(f) => match f[..] {
                [(a, 1.0), (b, 1.0)] => (a, b),
                _ => return None,
            },
            _ => return None,
        };
        Some([self.linear(a)?, self.linear(b)?])
    }
}

/// Curvature of `b ^ p` for a base of curvature `k` and range `lo..hi`.
fn power(k: Curv, (lo, hi): Iv, p: f64) -> Curv {
    // The base may only be nonnegative: by its range, or because the power is not
    // defined below 0.
    let (pos, neg) = (lo >= 0.0, hi <= 0.0);
    let Some(n) = int_exp(p) else {
        return if p > 1.0 {
            Convex.when(k == Affine || (k == Convex && pos))
        } else if p > 0.0 {
            Concave.when(k.cave())
        } else {
            Convex.when(k.cave())
        };
    };
    let even = n % 2 == 0;
    if n > 0 && even {
        return Convex.when(k == Affine || (k == Convex && pos) || (k == Concave && neg));
    }
    if n > 0 {
        return if pos {
            Convex.when(k.vex())
        } else {
            Concave.when(neg && k.cave())
        };
    }
    if pos {
        Convex.when(k.cave())
    } else if even {
        Convex.when(neg && k.vex())
    } else {
        Concave.when(neg && k.vex())
    }
}

/// Enclosure of `node` from those of its children.
fn enclose(node: &Node, range: &[Iv], var: impl Fn(usize) -> Iv) -> Iv {
    match node {
        Node::Var(j) => var(*j),
        Node::Const(v) => (*v, *v),
        Node::Sum(terms, c) => terms
            .iter()
            .fold((*c, *c), |s, &(a, ch)| iv_add(s, iv_mul((a, a), range[ch]))),
        Node::Pow(b, p) => iv_power(range[*b], *p),
        Node::Prod(factors) => factors
            .iter()
            .fold((1.0, 1.0), |r, &(b, e)| iv_mul(r, iv_power(range[b], e))),
        Node::Call(f, b) => iv_call(*f, range[*b]),
    }
}

/// The second-order part of a sum of products of affine forms.
#[derive(Default)]
struct Quadratic {
    /// Entries `(i <= j)` of the symmetric matrix, the off-diagonal ones doubled.
    entries: BTreeMap<(usize, usize), f64>,
    /// Sum of the magnitudes added up, and their number.
    mass: f64,
    count: usize,
}

impl Quadratic {
    fn add(&mut self, scale: f64, [a, b]: &[Vec<(usize, f64)>; 2]) {
        for &(i, p) in a {
            for &(j, q) in b {
                let v = scale * p * q;
                *self.entries.entry((i.min(j), i.max(j))).or_default() += v;
                self.mass += v.abs();
                self.count += 1;
            }
        }
    }

    /// `Some(s)` proves that adding `s |x|^2` makes the form convex: 0 for a definite
    /// matrix, the size of the rounding for a singular one.
    ///
    /// A Cholesky factorisation of `A + e I` that runs through proves `A + 2 e I`
    /// positive semidefinite, and of `A - e I` proves it of `A`, once `e` covers the
    /// rounding of the entries and of the factorisation (Rump 2006).
    fn shift(&self) -> Option<f64> {
        let mut index: BTreeMap<usize, usize> =
            (self.entries.keys().flat_map(|&(i, j)| [(i, 0), (j, 0)])).collect();
        let n = index.len();
        if n > MAX_QUADRATIC {
            return None;
        }
        for (k, v) in index.values_mut().enumerate() {
            *v = k;
        }
        let mut a = vec![0.0f64; n * n];
        for (&(i, j), &v) in &self.entries {
            let (i, j) = (index[&i], index[&j]);
            let v = if i == j { v } else { 0.5 * v };
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
        let e = 8.0 * (n + self.count + 3) as f64 * f64::EPSILON * self.mass;
        if cholesky(a.clone(), n, -e) {
            return Some(0.0);
        }
        cholesky(a, n, e).then_some(2.0 * e)
    }
}

/// Does the Cholesky factorisation of the `n` by `n` matrix `a + shift I` run through?
fn cholesky(mut a: Vec<f64>, n: usize, shift: f64) -> bool {
    for j in 0..n {
        let dot = |a: &[f64], i: usize| (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum::<f64>();
        let d = a[j * n + j] + shift - dot(&a, j);
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            a[i * n + j] = (a[i * n + j] - dot(&a, i)) / d;
        }
    }
    true
}

/// `t >= sum coeff * node`, a convex function.
struct Atom {
    /// How far a tangent may exceed the function: 0, or the rounding of a singular
    /// quadratic form.
    slack: f64,
    terms: Vec<(f64, NodeId)>,
    /// The nodes it reads, children first.
    order: Vec<NodeId>,
    /// The only variable it reads, if there is just one and it is not fixed; and that one
    /// if it is an integer.
    only: Option<usize>,
    whole: Option<usize>,
}

/// `sum coeffs * x[cols]  <=  rhs`, or `=` when `eq`.
#[derive(Clone, Debug)]
pub(super) struct LinearRow {
    pub(super) terms: Vec<(usize, f64)>,
    pub(super) rhs: f64,
    pub(super) eq: bool,
}

/// `t >= slopes * x + constant` at every point of the box with whole integers.
#[derive(Clone, Debug)]
pub(super) struct Tangent {
    pub(super) slopes: Vec<(usize, f64)>,
    pub(super) constant: f64,
}

/// A model proven convex on a box: minimise `cost * (x, t) + offset`.
pub(super) struct ConvexModel {
    /// Columns: the model's variables, then one per atom.
    pub(super) n_vars: usize,
    pub(super) lo: Vec<f64>,
    pub(super) hi: Vec<f64>,
    pub(super) integer: Vec<usize>,
    pub(super) rows: Vec<LinearRow>,
    pub(super) cost: Vec<(usize, f64)>,
    pub(super) offset: f64,
    /// `minimised = sign * objective`.
    pub(super) sign: f64,
    atoms: Vec<Atom>,
    nodes: Vec<Node>,
}

/// Work space of [`ConvexModel::tangent`].
#[derive(Default)]
pub(super) struct Scratch {
    val: Vec<Iv>,
    adj: Vec<Iv>,
    /// A point of which one entry is set.
    at: Vec<f64>,
}

/// Collects atoms, one per distinct term and direction.
#[derive(Default)]
struct Atoms {
    list: Vec<Atom>,
    at: HashMap<(NodeId, bool), usize>,
}

impl Atoms {
    fn single(&mut self, node: NodeId, positive: bool) -> usize {
        *self.at.entry((node, positive)).or_insert_with(|| {
            let c = if positive { 1.0 } else { -1.0 };
            self.list.push(Atom {
                slack: 0.0,
                terms: vec![(c, node)],
                order: Vec::new(),
                only: None,
                whole: None,
            });
            self.list.len() - 1
        })
    }
}

impl ConvexModel {
    /// The model over the box `lo..hi`, if it is proven convex there and is not
    /// linear. `Err` only for what the canonical form itself refuses.
    pub(super) fn prove(
        model: &ModelRepr,
        lo: &[f64],
        hi: &[f64],
        deadline: Option<Instant>,
    ) -> Result<Option<Self>, BuildRefusal> {
        let n = model.n_vars;
        let mut canon = Canon::new(model, deadline);
        let objective = canon.canon(model.objective, 0)?;
        let bodies = (model.constraints.iter())
            .map(|c| canon.canon(c.body, 0))
            .collect::<Result<Vec<_>, _>>()?;
        let nodes = std::mem::take(&mut canon.nodes);
        let mut rules = Rules::new(&nodes, lo, hi);
        if canon.power_bases.iter().any(|&b| rules.range[b].0 < 0.0) {
            return Ok(None);
        }
        let mut atoms = Atoms::default();

        let sign = match model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let Some((cost, offset)) = lift(&mut rules, &mut atoms, objective, sign, n) else {
            return Ok(None);
        };
        let mut rows = Vec::with_capacity(bodies.len());
        for (con, &body) in model.constraints.iter().zip(&bodies) {
            check_deadline(deadline)?;
            let side = if con.sense == ConstraintSense::Ge {
                -1.0
            } else {
                1.0
            };
            let eq = con.sense == ConstraintSense::Eq;
            if eq && !rules.affine[body] {
                return Ok(None);
            }
            let Some((terms, cst)) = lift(&mut rules, &mut atoms, body, side, n) else {
                return Ok(None);
            };
            let rhs = side * con.rhs - cst;
            rows.push(LinearRow { terms, rhs, eq });
        }
        if atoms.list.is_empty() || !rows.iter().all(|r| r.rhs.is_finite()) {
            return Ok(None);
        }

        // An affine argument a function needs nonnegative is a linear row of its own.
        // A bare variable gets none: its column may stay below 0, which only weakens the
        // relaxation, and the check of every point is what decides there.
        for node in rules.nodes {
            let base = match *node {
                Node::Call(
                    Func::Log | Func::Log2 | Func::Log10 | Func::Sqrt | Func::Entropy,
                    b,
                ) => b,
                Node::Pow(b, p) if int_exp(p).is_none() => b,
                _ => continue,
            };
            if let (Node::Sum(terms, c), true) = (&rules.nodes[base], rules.range[base].0 < 0.0) {
                if rules.affine[base] {
                    if let Some(terms) = columns(rules.nodes, terms, -1.0) {
                        let eq = false;
                        rows.push(LinearRow { terms, rhs: *c, eq });
                    }
                }
            }
        }

        let mut whole = vec![false; n];
        for v in (model.variables.iter()).filter(|v| v.var_type != VarType::Continuous) {
            whole[v.offset..v.offset + v.size].fill(true);
        }
        let (mut lo, mut hi) = (lo.to_vec(), hi.to_vec());
        for atom in &mut atoms.list {
            let r = atom.terms.iter().fold((0.0, 0.0), |s, &(c, ch)| {
                iv_add(s, iv_mul((c, c), rules.range[ch]))
            });
            lo.push(r.0);
            hi.push(r.1);
            atom.order = reads(&nodes, &atom.terms);
            let mut read = atom.order.iter().filter_map(|&id| match nodes[id] {
                Node::Var(j) => Some(j),
                _ => None,
            });
            atom.only = match (read.next(), read.next()) {
                (Some(j), None) if lo[j] < hi[j] => Some(j),
                _ => None,
            };
            atom.whole = atom.only.filter(|&j| whole[j]);
        }
        Ok(Some(ConvexModel {
            n_vars: n,
            lo,
            hi,
            integer: (0..n).filter(|&j| whole[j]).collect(),
            rows,
            cost,
            offset,
            sign,
            atoms: atoms.list,
            nodes,
        }))
    }

    pub(super) fn n_atoms(&self) -> usize {
        self.atoms.len()
    }

    /// Enclosures of atom `k` and all it reads at `x`; `None` where it is undefined.
    fn forward(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<Iv> {
        w.val.resize(self.nodes.len(), (0.0, 0.0));
        w.adj.resize(self.nodes.len(), (0.0, 0.0));
        for &id in &self.atoms[k].order {
            let mut v = enclose(&self.nodes[id], &w.val, |j| (x[j], x[j]));
            if !(v.0.is_finite() && v.1.is_finite()) {
                return None;
            }
            // At its kink `|v|` is cut with the slope 1, the line `v` itself.
            if let Node::Call(Func::Abs, b) = self.nodes[id] {
                let b = w.val[b];
                if b.0 < 0.0 && b.1 > 0.0 {
                    v = (b.0, v.1);
                }
            }
            w.val[id] = v;
        }
        Some(self.atoms[k].terms.iter().fold((0.0, 0.0), |s, &(c, ch)| {
            iv_add(s, iv_mul((c, c), w.val[ch]))
        }))
    }

    /// Whether atom `k` reads one integer variable and nothing else.
    pub(super) fn is_whole(&self, k: usize) -> bool {
        self.atoms[k].whole.is_some()
    }

    /// The value of atom `k` at `x`, `None` where it is undefined.
    pub(super) fn value(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<f64> {
        self.forward(k, x, w).map(|v| 0.5 * v.0 + 0.5 * v.1)
    }

    /// The cuts of atom `k` that touch it at `x`: a tangent, or for a term of one integer
    /// variable the lines through its values at the integers next to `x`.
    pub(super) fn cuts(&self, k: usize, x: &[f64], w: &mut Scratch) -> Vec<Tangent> {
        let Some(j) = self.atoms[k].whole else {
            return self.tangent(k, x, w).into_iter().collect();
        };
        let near = x[j].round();
        // At an integer, one on either side.
        let left = if (x[j] - near).abs() <= AT_INTEGER {
            [Some(near - 1.0), Some(near)]
        } else {
            [Some(x[j].floor()), None]
        };
        let lines = left.into_iter().flatten();
        let lines: Vec<_> = lines.filter_map(|v| self.secant(k, j, v, w)).collect();
        if lines.is_empty() {
            return self.tangent(k, x, w).into_iter().collect();
        }
        lines
    }

    /// The shape of atom `k`, if it reads one variable over a finite range: its cuts at
    /// `points` places spread over it.
    pub(super) fn outline(&self, k: usize, points: usize, w: &mut Scratch) -> Vec<Tangent> {
        let Some(j) = self.atoms[k]
            .only
            .filter(|&j| self.hi[j] - self.lo[j] < 1e6)
        else {
            return Vec::new();
        };
        let (lo, hi) = (self.lo[j], self.hi[j]);
        let mut x = vec![0.0; self.n_vars];
        let mut out = Vec::new();
        for i in 0..points {
            x[j] = lo + (hi - lo) * (i as f64 + 0.5) / points as f64;
            out.extend(self.cuts(k, &x, w));
        }
        // Several places between the same two integers have one line.
        out.dedup_by(|a, b| a.constant == b.constant && a.slopes == b.slopes);
        out
    }

    /// The line through the values of atom `k`, which reads the integer `j` alone, at `v`
    /// and `v + 1`. A convex function lies on or above it at every integer.
    fn secant(&self, k: usize, j: usize, v: f64, w: &mut Scratch) -> Option<Tangent> {
        if v < self.lo[j] || v + 1.0 > self.hi[j] {
            return None;
        }
        let mut at = std::mem::take(&mut w.at);
        at.resize(self.n_vars, 0.0);
        at[j] = v + 1.0;
        let next = self.forward(k, &at, w);
        at[j] = v;
        let here = self.forward(k, &at, w);
        w.at = at;
        let (next, here) = (next?, here?);
        let slope = iv_add(next, (-here.1, -here.0));
        let here = iv_add(here, (-self.atoms[k].slack, 0.0));
        self.rounded(here, vec![(j, slope)], |_| v)
    }

    /// The tangent of atom `k` at `x`, valid on the whole box. `None` where the
    /// function has no finite slope or the cut could not be proven valid.
    fn tangent(&self, k: usize, x: &[f64], w: &mut Scratch) -> Option<Tangent> {
        let atom = &self.atoms[k];
        let value = iv_add(self.forward(k, x, w)?, (-atom.slack, 0.0));
        for &id in &atom.order {
            w.adj[id] = (0.0, 0.0);
        }
        for &(c, ch) in &atom.terms {
            w.adj[ch] = iv_add(w.adj[ch], (c, c));
        }
        let mut slopes: Vec<(usize, Iv)> = Vec::new();
        for &id in atom.order.iter().rev() {
            let a = w.adj[id];
            if a == (0.0, 0.0) {
                continue;
            }
            let (val, adj) = (&w.val, &mut w.adj);
            let mut pass = |ch: NodeId, d: Iv| adj[ch] = iv_add(adj[ch], iv_mul(a, d));
            match &self.nodes[id] {
                Node::Var(j) => slopes.push((*j, a)),
                Node::Const(_) => {}
                Node::Sum(terms, _) => terms.iter().for_each(|&(c, ch)| pass(ch, (c, c))),
                Node::Pow(b, p) => pass(*b, power_slope(val[*b], *p)),
                Node::Prod(factors) => {
                    for (i, &(b, e)) in factors.iter().enumerate() {
                        let mut d = power_slope(val[b], e);
                        for (_, &(o, q)) in factors.iter().enumerate().filter(|f| f.0 != i) {
                            d = iv_mul(d, iv_power(val[o], q));
                        }
                        pass(b, d);
                    }
                }
                Node::Call(f, b) => pass(*b, call_slope(*f, val[*b], val[id])?),
            }
        }
        self.rounded(value, slopes, |j| x[j])
    }

    /// The cut `t >= value + slopes (x - at)` in doubles, lowered by what the widths of
    /// `value` and `slopes` can be worth anywhere in the box.
    fn rounded(
        &self,
        value: Iv,
        slopes: Vec<(usize, Iv)>,
        at: impl Fn(usize) -> f64,
    ) -> Option<Tangent> {
        let mut constant = value;
        let steepest = slopes
            .iter()
            .fold(0.0, |m: f64, s| m.max(s.1 .0.abs().max(s.1 .1.abs())));
        if steepest.is_nan() || steepest > MAX_SLOPE {
            return None;
        }
        // t >= V + sum G_j (x_j - xbar_j) for the exact V and G. With the coefficient
        // g_j in the cut, the rest (G_j - g_j) x_j is bounded below over the box.
        let mut out = Vec::with_capacity(slopes.len());
        for (j, g) in slopes {
            constant = iv_add(constant, iv_mul(g, (-at(j), -at(j))));
            let bounds = (self.lo[j], self.hi[j]);
            let rest = |c: f64| iv_mul(iv_add(g, (-c, -c)), bounds).0;
            let c = match (bounds.0.is_finite(), bounds.1.is_finite()) {
                (true, true) => 0.5 * g.0 + 0.5 * g.1,
                (true, false) => g.0,
                (false, true) => g.1,
                (false, false) if g.0 == g.1 => g.0,
                (false, false) => return None,
            };
            let tiny = c.abs() <= TINY_COEFF * steepest && rest(0.0).is_finite();
            let c = if tiny { 0.0 } else { c };
            constant = iv_add(constant, (rest(c), 0.0));
            if c != 0.0 {
                out.push((j, c));
            }
        }
        constant.0.is_finite().then_some(Tangent {
            slopes: out,
            constant: constant.0,
        })
    }
}

/// The linear part of `sign * body` with its nonlinear terms as atoms: terms over the
/// columns and a constant. `None` if a term is not proven convex.
fn lift(
    rules: &mut Rules,
    atoms: &mut Atoms,
    body: NodeId,
    sign: f64,
    n: usize,
) -> Option<(Vec<(usize, f64)>, f64)> {
    let nodes = rules.nodes;
    let single = [(1.0, body)];
    let (terms, cst) = match &nodes[body] {
        Node::Const(v) => return Some((Vec::new(), sign * v)),
        Node::Sum(terms, c) => (&terms[..], *c),
        _ => (&single[..], 0.0),
    };
    let mut out = Vec::with_capacity(terms.len());
    let mut nonlinear = Vec::new();
    let mut proven = true;
    for &(c, ch) in terms {
        let c = sign * c;
        if let Node::Var(j) = nodes[ch] {
            out.push((j, c));
        } else {
            let vex = rules.curv(ch, None).scaled(c).vex();
            if !vex && rules.quadratic(ch).is_none() {
                return None;
            }
            proven &= vex;
            nonlinear.push((c, ch));
        }
    }
    if !proven {
        // The products of affine forms are one atom, if they are convex together.
        let mut q = Quadratic::default();
        let mut quad = Vec::new();
        let mut rest = Vec::new();
        for (c, ch) in nonlinear {
            match rules.quadratic(ch) {
                Some(factors) => {
                    if q.count + factors[0].len() * factors[1].len() > MAX_PRODUCTS {
                        return None;
                    }
                    q.add(c, &factors);
                    quad.push((c, ch));
                }
                None => rest.push((c, ch)),
            }
        }
        // A tangent at `y` misses at most `shift |x - y|^2`.
        let shift = q.shift()?;
        let slack = if shift == 0.0 {
            0.0
        } else {
            let read: std::collections::BTreeSet<usize> =
                q.entries.keys().flat_map(|&(i, j)| [i, j]).collect();
            let square = |i: usize| rules.width[i].powi(2);
            1.01 * shift * read.into_iter().map(square).sum::<f64>()
        };
        if slack.is_nan() || slack > MAX_SLACK {
            return None;
        }
        out.push((n + atoms.list.len(), 1.0));
        atoms.list.push(Atom {
            slack,
            terms: quad,
            order: Vec::new(),
            only: None,
            whole: None,
        });
        nonlinear = rest;
    }
    for (c, ch) in nonlinear {
        out.push((n + atoms.single(ch, c > 0.0), c.abs()));
    }
    Some((out, sign * cst))
}

/// `scale * terms` when every child is a variable.
fn columns(nodes: &[Node], terms: &[(f64, NodeId)], scale: f64) -> Option<Vec<(usize, f64)>> {
    let one = |&(c, ch): &(f64, NodeId)| match nodes[ch] {
        Node::Var(j) => Some((j, scale * c)),
        _ => None,
    };
    terms.iter().map(one).collect()
}

/// Every node `terms` read, children first.
fn reads(nodes: &[Node], terms: &[(f64, NodeId)]) -> Vec<NodeId> {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack: Vec<NodeId> = terms.iter().map(|t| t.1).collect();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match &nodes[id] {
            Node::Var(_) | Node::Const(_) => {}
            Node::Pow(b, _) | Node::Call(_, b) => stack.push(*b),
            Node::Sum(terms, _) => stack.extend(terms.iter().map(|t| t.1)),
            Node::Prod(factors) => stack.extend(factors.iter().map(|f| f.0)),
        }
    }
    seen.into_iter().collect()
}

/// Slope of `b ^ p`.
fn power_slope(b: Iv, p: f64) -> Iv {
    if p == 1.0 {
        return (1.0, 1.0);
    }
    let lower = match int_exp(p) {
        Some(_) => iv_power(b, p - 1.0),
        // `p - 1` may round, `b^p / b` does not.
        None => iv_mul(iv_power(b, p), iv_power(b, -1.0)),
    };
    iv_mul((p, p), lower)
}

/// Slope of `f` at `b`, where it takes the value `v`.
fn call_slope(f: Func, b: Iv, v: Iv) -> Option<Iv> {
    let one = (1.0, 1.0);
    let over = |c: f64| iv_mul(iv_power(b, -1.0), widen_exact0((1.0 / c, 1.0 / c)));
    Some(match f {
        Func::Exp => v,
        Func::Expm1 => iv_call(Func::Exp, b),
        Func::Log => iv_power(b, -1.0),
        Func::Log2 => over(std::f64::consts::LN_2),
        Func::Log10 => over(std::f64::consts::LN_10),
        Func::Sqrt => iv_mul((0.5, 0.5), iv_power(b, -0.5)),
        Func::Tanh => iv_add(one, iv_mul((-1.0, -1.0), iv_power(v, 2.0))),
        Func::Erf => {
            // `2 / sqrt(pi) * e^(-b^2)`
            let c = std::f64::consts::FRAC_2_SQRT_PI;
            let bell = iv_call(Func::Exp, iv_mul((-1.0, -1.0), iv_power(b, 2.0)));
            iv_mul(widen_exact0((c, c)), bell)
        }
        Func::Abs if b.1 <= 0.0 => (-1.0, -1.0),
        Func::Abs => one,
        Func::Entropy => iv_add(iv_log(b), one),
        Func::Elementary(e) => return e.slope(b.0, b.1),
        Func::Sin | Func::Cos | Func::Custom(_) => return None, // never proven convex
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::MathFunc::{self, Exp, Log, Sin, Sqrt};
    use crate::expr::{BinOp, ConstraintRepr, ExprArena, ExprId, ExprNode, UnOp, VarInfo};
    use crate::nl_parser::parse_nl_file;

    /// Expressions over three variables, written as Rust arithmetic.
    #[derive(Clone)]
    enum F {
        X(usize),
        C(f64),
        Bin(BinOp, Box<F>, Box<F>),
        Call(MathFunc, Box<F>),
        Abs(Box<F>),
    }
    use F::{C, X};

    macro_rules! operator {
        ($op:ident, $f:ident) => {
            impl std::ops::$op for F {
                type Output = F;
                fn $f(self, o: F) -> F {
                    F::Bin(BinOp::$op, Box::new(self), Box::new(o))
                }
            }
        };
    }
    operator!(Add, add);
    operator!(Sub, sub);
    operator!(Mul, mul);
    operator!(Div, div);

    impl F {
        fn pow(self, p: f64) -> F {
            F::Bin(BinOp::Pow, Box::new(self), Box::new(C(p)))
        }
        fn node(&self, a: &mut ExprArena) -> ExprId {
            let node = match self {
                X(j) => return ExprId(*j),
                C(v) => ExprNode::Constant(*v),
                F::Bin(op, l, r) => ExprNode::BinaryOp {
                    op: *op,
                    left: l.node(a),
                    right: r.node(a),
                },
                F::Call(func, x) => ExprNode::FunctionCall {
                    func: *func,
                    args: vec![x.node(a)],
                },
                F::Abs(x) => ExprNode::UnaryOp {
                    op: UnOp::Abs,
                    operand: x.node(a),
                },
            };
            a.add(node)
        }
        /// `min z  s.t.  self <sense> 0`.
        fn model(&self, sense: ConstraintSense) -> ModelRepr {
            let mut arena = ExprArena::new();
            for index in 0..3 {
                arena.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                });
            }
            let body = self.node(&mut arena);
            ModelRepr {
                arena,
                objective: ExprId(2),
                objective_sense: ObjectiveSense::Minimize,
                constraints: vec![ConstraintRepr {
                    body,
                    sense,
                    rhs: 0.0,
                    name: None,
                }],
                variables: (0..3)
                    .map(|i| VarInfo {
                        name: format!("x{i}"),
                        var_type: VarType::Continuous,
                        offset: i,
                        size: 1,
                        shape: vec![],
                        lb: vec![LO[i]],
                        ub: vec![HI[i]],
                    })
                    .collect(),
                n_vars: 3,
            }
        }
    }

    /// The first variable changes sign, the others are positive.
    const LO: [f64; 3] = [-2.0, 0.5, 0.25];
    const HI: [f64; 3] = [3.0, 4.0, 2.0];

    fn call(f: MathFunc, x: F) -> F {
        F::Call(f, Box::new(x))
    }

    /// Uniform points of a box; an open side counts as 100 wide.
    struct Sampler(u64);
    impl Sampler {
        fn point(&mut self, lo: &[f64], hi: &[f64]) -> Vec<f64> {
            (lo.iter().zip(hi))
                .map(|(&l, &u)| {
                    self.0 = self
                        .0
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let t = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
                    let l = l.max(if u.is_finite() { u - 100.0 } else { -50.0 });
                    let u = u.min(l + 100.0);
                    (l + t * (u - l)).clamp(l, u)
                })
                .collect()
        }
    }

    /// Every atom lies below its chords and above its tangents. Returns the number of
    /// comparisons.
    fn check_atoms(name: &str, m: &ConvexModel, points: usize) -> usize {
        let (mut w, mut rng, mut checks) = (Scratch::default(), Sampler(7), 0);
        let (lo, hi) = (&m.lo[..m.n_vars], &m.hi[..m.n_vars]);
        for _ in 0..points {
            let (x, y) = (rng.point(lo, hi), rng.point(lo, hi));
            // A cut must hold where the integers are whole.
            let mut whole = y.clone();
            m.integer.iter().for_each(|&j| whole[j] = y[j].round());
            let mid: Vec<f64> = x.iter().zip(&y).map(|(a, b)| 0.5 * a + 0.5 * b).collect();
            for k in 0..m.n_atoms() {
                let (fx, fy) = (m.value(k, &x, &mut w), m.value(k, &y, &mut w));
                if let (Some(fx), Some(fy), Some(fm)) = (fx, fy, m.value(k, &mid, &mut w)) {
                    let tol = 1e-9 * (1.0 + fx.abs() + fy.abs());
                    assert!(
                        fm <= 0.5 * fx + 0.5 * fy + tol,
                        "{name}: atom {k} is not convex"
                    );
                    checks += 1;
                }
                let tangent = m.tangent(k, &x, &mut w).into_iter().map(|t| (&y, t));
                let cuts = [&x, &whole].map(|x| m.cuts(k, x, &mut w));
                let cuts = cuts.into_iter().flatten().map(|t| (&whole, t));
                for (y, t) in tangent.chain(cuts).collect::<Vec<_>>() {
                    let Some(top) = m.forward(k, y, &mut w).map(|v| v.1) else {
                        continue;
                    };
                    // Exact up to the rounding of this sum.
                    let terms = || t.slopes.iter().map(|&(j, c)| c * y[j]);
                    let at = terms().sum::<f64>() + t.constant;
                    let size = terms().fold(t.constant.abs() + top.abs(), |s, v| s + v.abs());
                    assert!(
                        at <= top + 1e-14 * size,
                        "{name}: atom {k} cut {at} > {top}"
                    );
                    checks += 1;
                }
            }
        }
        checks
    }

    #[test]
    fn verdicts_and_their_tangents_hold() {
        use ConstraintSense::{Ge, Le};
        let (x, y, z) = (|| X(0), || X(1), || X(2));
        let hull = |f: fn(F) -> F| (y() + C(0.1)) * f(x() / (y() + C(0.1)));
        let proven: Vec<(&str, F, ConstraintSense)> = vec![
            ("square", x() * x() - y(), Le),
            ("odd power", y().pow(3.0) - x(), Le),
            ("real power", (y() + z()).pow(1.5), Le),
            ("root", y().pow(0.5) + z().pow(0.3), Ge),
            ("reciprocal", C(1.0) / (y() + z()) - x(), Le),
            ("reciprocal of a root", C(1.0) / call(Sqrt, y()), Le),
            ("exp of a convex", call(Exp, x() * x() - y()), Le),
            ("log of a concave", call(Log, y() + call(Sqrt, z())), Ge),
            (
                "log sum exp",
                call(Log, call(Exp, x()) + call(Exp, y() - z()) + C(1.0)),
                Le,
            ),
            (
                "norm",
                call(Sqrt, x() * x() + (y() - z()).pow(2.0) + C(1.0)),
                Le,
            ),
            ("abs", F::Abs(Box::new(x() - y())), Le),
            ("quadratic over linear", (x() - z()).pow(2.0) / y(), Le),
            ("cube over square", y().pow(3.0) / z().pow(2.0), Le),
            ("geometric mean", y().pow(0.4) * z().pow(0.6), Ge),
            ("product of roots", call(Sqrt, y()) * call(Sqrt, z()), Ge),
            ("root of a product", call(Sqrt, y() * z()), Ge),
            (
                "posynomial of negative powers",
                y().pow(-1.0) * z().pow(-0.5),
                Le,
            ),
            ("definite quadratic", x() * x() + x() * y() + y() * y(), Le),
            (
                "singular quadratic",
                x() * x() - C(2.0) * x() * y() + y() * y(),
                Le,
            ),
            (
                "factored quadratic",
                x() * (C(2.0) * x() + y()) + y() * (x() + C(3.0) * y()),
                Le,
            ),
            ("entropy", y() * call(Log, y()) - x(), Le),
            ("relative entropy", y() * call(Log, y() / z()), Le),
            ("hull of a square", hull(|u| u.pow(2.0) - C(1.0)), Le),
            ("hull of an exp", hull(|u| call(Exp, u) - C(2.0)), Le),
            ("hull of a log", hull(|u| call(Log, C(5.0) + u)), Ge),
        ];
        let open: Vec<(&str, F, ConstraintSense)> = vec![
            ("square from below", x() * x(), Ge),
            ("odd power across 0", x().pow(3.0), Le),
            ("product", y() * z(), Le),
            (
                "indefinite quadratic",
                x() * x() + C(3.0) * x() * y() + y() * y(),
                Le,
            ),
            ("sine", call(Sin, x()), Le),
            ("log from above", call(Log, y()), Le),
            (
                "root of one square and a line",
                call(Sqrt, y() * y() + z()),
                Le,
            ),
            ("powers above 1", y().pow(0.7) * z().pow(0.7), Ge),
            ("root of a product of signs", call(Sqrt, x() * y()), Ge),
            ("root of a long product", call(Sqrt, y() * z() * z()), Ge),
            ("linear over a square", y() / z().pow(2.0), Le),
            ("signed cube over a square", x().pow(3.0) / z().pow(2.0), Le),
            ("exp of a concave", call(Exp, C(0.0) - x() * x()), Le),
            ("hull with the wrong scale", y() * (x() / z()).pow(2.0), Le),
            ("curved equality", x() * x(), ConstraintSense::Eq),
        ];
        let prove = |f: &F, s| ConvexModel::prove(&f.model(s), &LO, &HI, None).unwrap();
        for (name, f, sense) in &proven {
            let m = prove(f, *sense).unwrap_or_else(|| panic!("{name} is convex"));
            assert!(check_atoms(name, &m, 200) >= 300, "{name}: too few checks");
        }
        for (name, f, sense) in &open {
            assert!(prove(f, *sense).is_none(), "{name} must not be proven");
        }
    }

    /// The same on real models. The box of each is its declared one.
    #[test]
    fn corpus_models_are_convex_and_cut_safely() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        for name in [
            "syn05hfsg",
            "m3",
            "fac2",
            "flay02m",
            "chance",
            "st_miqp1",
            "cvxnonsep_nsig30",
            "clay0303hfsg",
        ] {
            let m = parse_nl_file(&format!("{dir}/{name}.nl")).unwrap();
            let ends = |f: fn(&VarInfo) -> &Vec<f64>| -> Vec<f64> {
                m.variables.iter().flat_map(|v| f(v).clone()).collect()
            };
            let (lo, hi) = (ends(|v| &v.lb), ends(|v| &v.ub));
            let c = ConvexModel::prove(&m, &lo, &hi, None).unwrap();
            let c = c.unwrap_or_else(|| panic!("{name} is convex"));
            assert!(check_atoms(name, &c, 50) > 0, "{name}");
        }
        for name in ["nvs13", "st_e13", "tspn05", "ex4_1_5"] {
            let m = parse_nl_file(&format!("{dir}/{name}.nl")).unwrap();
            let (lo, hi) = (vec![0.0; m.n_vars], vec![5.0; m.n_vars]);
            assert!(
                ConvexModel::prove(&m, &lo, &hi, None).unwrap().is_none(),
                "{name}"
            );
        }
    }

    #[test]
    fn a_term_of_one_integer_is_cut_by_the_line_between_neighbours() {
        let m = parse_nl_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl/st_miqp2.nl"
        ))
        .unwrap();
        let (lo, hi) = (vec![0.0; m.n_vars], vec![3.0; m.n_vars]);
        let c = ConvexModel::prove(&m, &lo, &hi, None).unwrap().unwrap();
        let mut w = Scratch::default();
        let mut checked = 0;
        for k in 0..c.n_atoms() {
            let Some(j) = c.atoms[k].whole else { continue };
            let mut value = |v: f64| {
                let mut x = vec![0.0; c.n_vars];
                x[j] = v;
                (c.value(k, &x, &mut w).unwrap(), c.cuts(k, &x, &mut w))
            };
            let (one, two) = (value(1.0).0, value(2.0));
            let line = |t: &Tangent, v: f64| t.constant + t.slopes[0].1 * v;
            // Between 1 and 2 the line, which no tangent reaches; at 2 one on each side.
            let between = value(1.5).1;
            assert_eq!((between.len(), two.1.len()), (1, 2));
            for (v, f) in [(1.0, one), (2.0, two.0)] {
                assert!((line(&between[0], v) - f).abs() < 1e-9);
            }
            assert!(two.1.iter().all(|t| (line(t, 2.0) - two.0).abs() < 1e-9));
            checked += 1;
        }
        assert!(checked > 0);
    }
}
