//! What a search leaves for the next one of a model that was only made smaller (#2610).
//!
//! Three things are kept: the leaves of a spatial tree ([`KeptTree`]), the answer of a
//! solve ([`KeptAnswer`]) and the basis of a linear root ([`RootBasis`]). The first two
//! are proofs, and they are used only where they still are: [`Shape::within`] compares
//! the old model with the new one as they were solved, row by row, and lets a proof pass
//! only if the objective is the same and the new model has every row and bound of the old
//! one, or a tighter one. It looks at the models and not at the edits, so it holds
//! whatever lies between the caller's model and the one that is searched (a rewriting,
//! columns left out, half of a symmetric box). The basis is only a start and needs no
//! such test.
//!
//! # Why a kept leaf is valid
//!
//! A leaf is a path: the splits from the root to it. The boxes of the search itself are
//! smaller, but they were cut with the incumbent, and that may be gone. A path leaves
//! nothing out, so every point of the old model lies on the path of a leaf, or where the
//! search proved without an incumbent that there is no point. The bound of a leaf is
//! capped at the incumbent's value: what the search discarded with it was no better. So
//! each bound holds for all of its path in the old model, and the points of the new model
//! are among them, with the same objective.

use crate::bnb::mccormick_patch::Univariate;
use crate::bnb::point_check::Zero;
use crate::bnb::spatial_kernel::{EnvTerm, SpatialKernelSpec};
use crate::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, UnOp, VarType,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Nodes and entries past which a model is not remembered: one of this size takes about
/// 40 MB and a tenth of a second.
const SHAPE_MAX: usize = 300_000;
/// Splits written down during a search (32 bytes each). Below the last ones the leaves
/// belong to the split above them.
const SPLITS_MAX: usize = 1 << 20;
/// Leaves kept after a search, and the memory their boxes may take in the next one.
const LEAVES_MAX: usize = 1000;
const BOXES_MAX: usize = 64 << 20;
/// Trees kept at a time: a solve may search two forms of one model.
const TREES_MAX: usize = 3;

// ---------------------------------------------------------------------------
// Comparing two models
// ---------------------------------------------------------------------------

/// A node, over the numbers of the nodes before it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Key {
    Const(u64),
    Var(u32),
    Bin(BinOp, u32, u32),
    Un(UnOp, u32),
    Call(MathFunc, Box<[u32]>),
    Sum(Box<[u32]>),
}

impl Key {
    /// This node with its variables and operands renamed; `None` where one has no new name.
    fn renamed(
        &self,
        var: impl Fn(u32) -> Option<u32>,
        node: impl Fn(u32) -> Option<u32>,
    ) -> Option<Key> {
        let all = |ids: &[u32]| ids.iter().map(|&k| node(k)).collect::<Option<Box<[u32]>>>();
        Some(match self {
            Key::Const(v) => Key::Const(*v),
            Key::Var(j) => Key::Var(var(*j)?),
            Key::Bin(op, a, b) => Key::Bin(*op, node(*a)?, node(*b)?),
            Key::Un(op, a) => Key::Un(*op, node(*a)?),
            Key::Call(f, args) => Key::Call(*f, all(args)?),
            Key::Sum(terms) => Key::Sum(all(terms)?),
        })
    }
}

#[derive(Clone, Debug)]
struct Column {
    name: String,
    whole: bool,
    lo: f64,
    hi: f64,
}

/// What a model says, without what its arena holds besides.
#[derive(Clone, Debug)]
pub struct Shape {
    nodes: Vec<Key>,
    columns: Vec<Column>,
    objective: u32,
    sense: ObjectiveSense,
    rows: Vec<(u32, ConstraintSense, f64)>,
    /// By [`Shape::with_zeros`].
    zeros: Vec<Zero>,
}

impl Shape {
    /// `None` for a model with arrays or the caller's own functions, or one too large to
    /// remember.
    pub fn of(model: &ModelRepr) -> Option<Shape> {
        if model.arena.len() > SHAPE_MAX || model.n_vars != model.variables.len() {
            return None;
        }
        let columns = (model.variables.iter())
            .map(|v| {
                let (mut lo, mut hi) = (*v.lb.first()?, *v.ub.first()?);
                if v.var_type == VarType::Binary {
                    (lo, hi) = (lo.max(0.0), hi.min(1.0));
                }
                Some(Column {
                    name: v.name.clone(),
                    whole: v.var_type != VarType::Continuous,
                    lo,
                    hi,
                })
            })
            .collect::<Option<Vec<_>>>()?;

        // Only what the model reads. Operands come before their operators.
        let mut read = vec![false; model.arena.len()];
        let mut open: Vec<ExprId> = model.constraints.iter().map(|c| c.body).collect();
        open.push(model.objective);
        while let Some(id) = open.pop() {
            if std::mem::replace(&mut read[id.0], true) {
                continue;
            }
            match model.arena.get(id) {
                ExprNode::Constant(_) => {}
                ExprNode::Variable { size: 1, .. } => {}
                ExprNode::BinaryOp { left, right, .. } => open.extend([*left, *right]),
                ExprNode::UnaryOp { operand, .. } => open.push(*operand),
                ExprNode::FunctionCall {
                    func: MathFunc::Custom(_),
                    ..
                } => return None,
                ExprNode::FunctionCall { args: ids, .. } | ExprNode::SumOver { terms: ids } => {
                    open.extend(ids)
                }
                _ => return None,
            }
        }
        let (mut nodes, mut at) = (Vec::new(), HashMap::new());
        let mut name = vec![u32::MAX; model.arena.len()];
        let mut entries = 0;
        for k in (0..read.len()).filter(|&k| read[k]) {
            let of = |id: &ExprId| name[id.0];
            let key = match model.arena.get(ExprId(k)) {
                ExprNode::Constant(v) => Key::Const(v.to_bits()),
                ExprNode::Variable { index, .. } => Key::Var(*index as u32),
                ExprNode::BinaryOp { op, left, right } => Key::Bin(*op, of(left), of(right)),
                ExprNode::UnaryOp { op, operand } => Key::Un(*op, of(operand)),
                ExprNode::FunctionCall { func, args } => {
                    Key::Call(*func, args.iter().map(of).collect())
                }
                ExprNode::SumOver { terms } => Key::Sum(terms.iter().map(of).collect()),
                _ => unreachable!("left above"),
            };
            if let Key::Call(_, ids) | Key::Sum(ids) = &key {
                entries += ids.len();
                // An operand after its operator has no number yet.
                if ids.contains(&u32::MAX) {
                    return None;
                }
            }
            if matches!(key, Key::Bin(_, a, b) if a == u32::MAX || b == u32::MAX)
                || matches!(key, Key::Un(_, u32::MAX))
                || entries > SHAPE_MAX
            {
                return None;
            }
            name[k] = *at.entry(key.clone()).or_insert_with(|| {
                nodes.push(key);
                nodes.len() as u32 - 1
            });
        }
        Some(Shape {
            nodes,
            columns,
            objective: name[model.objective.0],
            sense: model.objective_sense,
            rows: (model.constraints.iter())
                .map(|c| (name[c.body.0], c.sense, c.rhs))
                .collect(),
            zeros: Vec::new(),
        })
    }

    /// With what a search of the model knows besides its rows
    /// ([`crate::bnb::point_check::Completion::with_zeros`]).
    pub fn with_zeros(self, zeros: &[Zero]) -> Shape {
        Shape {
            zeros: zeros.to_vec(),
            ..self
        }
    }

    /// If every point of `new` is one of this model with the same objective: the column of
    /// `new` for each of this one's. `None` if that is not so or cannot be seen.
    pub fn within(&self, new: &Shape) -> Option<Vec<usize>> {
        if self.sense != new.sense || self.columns.len() > new.columns.len() {
            return None;
        }
        // The names only say where to look: what they lead to is compared.
        let mut named = HashMap::with_capacity(new.columns.len());
        for (j, c) in new.columns.iter().enumerate() {
            named.insert(c.name.as_str(), j);
        }
        let mut column: Vec<usize> = (self.columns.iter())
            .filter_map(|c| named.get(c.name.as_str()).copied())
            .collect();
        let once: HashSet<usize> = column.iter().copied().collect();
        if once.len() != self.columns.len() {
            column = (0..self.columns.len()).collect();
        }
        let tighter = |(old, &j): (&Column, &usize)| {
            let new = &new.columns[j];
            old.lo <= new.lo && new.hi <= old.hi && (new.whole || !old.whole)
        };
        if !self.columns.iter().zip(&column).all(tighter) {
            return None;
        }

        let node = self.renamed(new, &column);
        if node[self.objective as usize] != Some(new.objective) {
            return None;
        }
        // The tightest sides of each body.
        let mut sides: HashMap<u32, (f64, f64)> = HashMap::new();
        for &(body, sense, rhs) in &new.rows {
            let (lo, hi) = (sides.entry(body)).or_insert((f64::NEG_INFINITY, f64::INFINITY));
            if sense != ConstraintSense::Le {
                *lo = lo.max(rhs);
            }
            if sense != ConstraintSense::Ge {
                *hi = hi.min(rhs);
            }
        }
        let kept = |&(body, sense, rhs): &(u32, ConstraintSense, f64)| {
            let Some(&(lo, hi)) = node[body as usize].and_then(|b| sides.get(&b)) else {
                return false;
            };
            (sense == ConstraintSense::Le || lo >= rhs)
                && (sense == ConstraintSense::Ge || hi <= rhs)
        };
        let zero = |&(x, c, r): &Zero| new.zeros.contains(&(column[x], c, column[r]));
        (self.rows.iter().all(kept) && self.zeros.iter().all(zero)).then_some(column)
    }

    /// The node of `new` that is the same as each of this model's, if there is one.
    fn renamed(&self, new: &Shape, column: &[usize]) -> Vec<Option<u32>> {
        let at: HashMap<&Key, u32> = (new.nodes.iter().zip(0..)).collect();
        let mut node: Vec<Option<u32>> = Vec::with_capacity(self.nodes.len());
        for key in &self.nodes {
            let theirs = key.renamed(|j| Some(column[j as usize] as u32), |k| node[k as usize]);
            node.push(theirs.and_then(|k| at.get(&k).copied()));
        }
        node
    }

    /// The point `x` of this model in the columns of `new`, which is the shape of `model`,
    /// if it keeps every bound and row that is not one of this model's, and not just
    /// within the tolerance of a point. That grows with the numbers: a variable near 1e6
    /// that is fixed half a unit further on would still have its old value.
    fn carried(
        &self,
        x: &[f64],
        new: &Shape,
        column: &[usize],
        model: &ModelRepr,
    ) -> Option<Vec<f64>> {
        let mut out = vec![f64::NAN; new.columns.len()];
        for (&j, &v) in column.iter().zip(x) {
            out[j] = v;
        }
        if out.iter().any(|v| v.is_nan()) {
            return None;
        }
        for (old, &j) in self.columns.iter().zip(column) {
            let own = &new.columns[j];
            let kept = (own.lo == old.lo || out[j] >= own.lo)
                && (own.hi == old.hi || out[j] <= own.hi)
                && (own.whole == old.whole || out[j] == out[j].round());
            if !kept {
                return None;
            }
        }
        let node = self.renamed(new, column);
        let old: HashSet<(u32, u8, u64)> = (self.rows.iter())
            .filter_map(|&(b, sense, rhs)| Some((node[b as usize]?, sense as u8, rhs.to_bits())))
            .collect();
        for (row, c) in new.rows.iter().zip(&model.constraints) {
            if old.contains(&(row.0, row.1 as u8, row.2.to_bits())) {
                continue;
            }
            let over = model.evaluate_expr(c.body, &out) - c.rhs;
            let over = match c.sense {
                ConstraintSense::Le => over,
                ConstraintSense::Ge => -over,
                ConstraintSense::Eq => over.abs(),
            };
            if over.is_nan() || over > 1e-9 + 1e-15 * c.rhs.abs() {
                return None;
            }
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// The leaves of a tree
// ---------------------------------------------------------------------------

/// One side of a split: `x[col] <= at` if `upper`, else `x[col] >= at`.
#[derive(Clone, Copy, Debug)]
struct Side {
    parent: u32,
    col: u32,
    upper: bool,
    at: f64,
    /// The least bound of a leaf that ends here, infinite if none does.
    leaf: f64,
}

const ROOT: Side = Side {
    parent: 0,
    col: u32::MAX,
    upper: false,
    at: 0.0,
    leaf: f64::INFINITY,
};

/// Writes down the splits and leaves of a search, in its own columns and units.
#[derive(Debug)]
pub(crate) struct Record {
    sides: Vec<Side>,
    /// Leaves of the tree before, until the root has been solved again.
    waiting: Vec<(u32, f64)>,
    most: usize,
}

impl Record {
    pub(crate) fn new() -> Self {
        Self::with(vec![ROOT], Vec::new())
    }

    fn with(sides: Vec<Side>, waiting: Vec<(u32, f64)>) -> Self {
        Record {
            most: SPLITS_MAX.max(2 * sides.len()),
            sides,
            waiting,
        }
    }

    /// A bound for the whole model from the leaves of the tree before.
    pub(crate) fn known(&self) -> f64 {
        let least = self.waiting.iter().map(|w| w.1).reduce(f64::min);
        least.unwrap_or(f64::NEG_INFINITY)
    }

    /// A region ends with `bound`; nothing is written about one proven empty without an
    /// incumbent.
    pub(crate) fn leaf(&mut self, side: u32, bound: f64, incumbent: Option<f64>) {
        let bound = incumbent.map_or(bound, |v| v.min(bound));
        if side == 0 && !self.waiting.is_empty() {
            // It holds for each of them.
            for (s, b) in std::mem::take(&mut self.waiting) {
                let at = &mut self.sides[s as usize].leaf;
                *at = at.min(b.max(bound));
            }
            return;
        }
        let at = &mut self.sides[side as usize].leaf;
        *at = at.min(bound);
    }

    /// The two sides of a split of `side` at `down` and `up`.
    pub(crate) fn split(&mut self, side: u32, col: usize, down: f64, up: f64) -> (u32, u32) {
        self.sides_of(side, [(col, true, down), (col, false, up)])
    }

    /// The two sides `x_i <= 0` and `x_j <= 0` of a complementarity row: together they have
    /// every point of the model, if not every point of the box.
    pub(crate) fn split_pair(&mut self, side: u32, i: usize, j: usize) -> (u32, u32) {
        self.sides_of(side, [(i, true, 0.0), (j, true, 0.0)])
    }

    fn sides_of(&mut self, side: u32, two: [(usize, bool, f64); 2]) -> (u32, u32) {
        let k = self.sides.len() as u32;
        if self.sides.len() + 2 > self.most {
            return (side, side);
        }
        for (col, upper, at) in two {
            self.sides.push(Side {
                parent: side,
                col: col as u32,
                upper,
                at,
                leaf: f64::INFINITY,
            });
        }
        (k, k + 1)
    }

    /// The leaves of the tree before, if there was one and they were not taken yet.
    pub(crate) fn take_waiting(&mut self) -> Vec<(u32, f64)> {
        std::mem::take(&mut self.waiting)
    }

    /// `lo..hi` cut to the path of `side`; `false` if nothing is left.
    pub(crate) fn cut(&self, mut side: u32, lo: &mut [f64], hi: &mut [f64]) -> bool {
        while side != 0 {
            let s = &self.sides[side as usize];
            let c = s.col as usize;
            if s.upper {
                hi[c] = hi[c].min(s.at);
            } else {
                lo[c] = lo[c].max(s.at);
            }
            if lo[c] > hi[c] {
                return false;
            }
            side = s.parent;
        }
        true
    }
}

/// The sides on the way to at most `most` leaves, those with the lowest bounds, in the same
/// order. Regions left out are joined to the split above them, with the least bound of
/// it. So are the two sides of a split on a column that `rename` does not know.
fn condensed(sides: &[Side], most: usize, rename: impl Fn(u32) -> Option<u32>) -> Vec<Side> {
    let n = sides.len();
    let mut least: Vec<f64> = sides.iter().map(|s| s.leaf).collect();
    let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
    for k in (1..n).rev() {
        let p = sides[k].parent as usize;
        if least[k] < f64::INFINITY {
            least[p] = least[p].min(least[k]);
            children[p].push(k as u32);
        }
    }
    /// Orders `f64`s, none of them NaN.
    struct Bound(f64);
    impl PartialEq for Bound {
        fn eq(&self, o: &Self) -> bool {
            self.cmp(o).is_eq()
        }
    }
    impl Eq for Bound {}
    impl PartialOrd for Bound {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Bound {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&o.0)
        }
    }
    let mut ends = vec![f64::INFINITY; n];
    let mut open = BinaryHeap::new();
    let mut count = usize::from(least[0] < f64::INFINITY);
    if count == 1 {
        open.push(Reverse((Bound(least[0]), 0u32)));
    }
    while let Some(Reverse((Bound(bound), k))) = open.pop() {
        let below = &children[k as usize];
        let known = |&c: &u32| rename(sides[c as usize].col).is_some();
        if below.is_empty()
            || sides[k as usize].leaf < f64::INFINITY
            || count + below.len() - 1 > most
            || !below.iter().all(known)
        {
            ends[k as usize] = bound;
            continue;
        }
        count += below.len() - 1;
        for &c in below {
            open.push(Reverse((Bound(least[c as usize]), c)));
        }
    }
    let mut used: Vec<bool> = ends.iter().map(|&b| b < f64::INFINITY).collect();
    used[0] = true;
    for k in (1..n).rev() {
        if used[k] {
            used[sides[k].parent as usize] = true;
        }
    }
    let mut place = vec![0u32; n];
    let mut out = Vec::new();
    for k in (0..n).filter(|&k| used[k]) {
        place[k] = out.len() as u32;
        let s = sides[k];
        out.push(Side {
            parent: place[s.parent as usize],
            col: if k == 0 {
                s.col
            } else {
                rename(s.col).expect("only such sides are open")
            },
            leaf: ends[k],
            ..s
        });
    }
    out
}

/// What a column that the relaxation added stands for, over the columns before it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Meaning(Vec<u64>, Vec<u32>);

/// The meaning of each column of `spec` that a term defines.
fn meanings(spec: &SpatialKernelSpec) -> HashMap<u32, Meaning> {
    let mut out = HashMap::new();
    let mut add = |w: usize, words: Vec<u64>, cols: Vec<u32>| {
        out.entry(w as u32).or_insert(Meaning(words, cols));
    };
    let bits = |v: f64| v.to_bits();
    let one = |j: usize| vec![j as u32];
    for t in &spec.terms {
        match *t {
            EnvTerm::Bilinear { i, j, w } => add(w, vec![0], vec![i as u32, j as u32]),
            EnvTerm::Monomial { i, s, p, .. } => add(s, vec![1, p as u64], one(i)),
            EnvTerm::AffineSquare { j, w, coeff, cst } => {
                add(w, vec![2, bits(coeff), bits(cst)], one(j))
            }
            EnvTerm::Sqrt { x, w, coeff, cst } => add(w, vec![3, bits(coeff), bits(cst)], one(x)),
            EnvTerm::AffinePow {
                x,
                w,
                coeff,
                cst,
                p,
            } => add(w, vec![4, bits(coeff), bits(cst), bits(p)], one(x)),
            EnvTerm::AffineAbs { x, w, coeff, cst } => {
                add(w, vec![5, bits(coeff), bits(cst)], one(x))
            }
        }
    }
    let ids = |cols: &[usize]| cols.iter().map(|&c| c as u32).collect::<Vec<u32>>();
    for t in &spec.blf_terms {
        let mut words = vec![6, t.a_cols.len() as u64, bits(t.a_const), bits(t.b_const)];
        words.extend(t.a_coeffs.iter().chain(&t.b_coeffs).map(|&v| bits(v)));
        let mut cols = ids(&t.a_cols);
        cols.extend(ids(&t.b_cols));
        add(t.w, words, cols);
    }
    for t in &spec.uni_terms {
        // This one is a second way to write a column, over one that no term defines.
        if matches!(t.atom, Univariate::ScaledExp(_)) {
            continue;
        }
        let mut words = vec![7, bits(t.cst)];
        words.extend(t.coeffs.iter().map(|&v| bits(v)));
        // Two atoms print the same only if they are.
        words.extend(format!("{:?}", t.atom).bytes().map(u64::from));
        add(t.w, words, ids(&t.cols));
    }
    out
}

/// The columns of `new` with the meaning of the old ones; `column` says it for the
/// model's own.
fn matched(
    old: &HashMap<u32, Meaning>,
    new: &SpatialKernelSpec,
    column: &[usize],
) -> HashMap<u32, u32> {
    let mut to: HashMap<u32, u32> = (0..).zip(column.iter().map(|&j| j as u32)).collect();
    // Two columns can have one meaning. Either would do, and the first is the same in each run.
    let mut at: HashMap<Meaning, u32> = HashMap::new();
    for (w, m) in meanings(new) {
        let first = at.entry(m).or_insert(w);
        *first = w.min(*first);
    }
    // Terms read terms, a few levels deep.
    let mut left: Vec<(&u32, &Meaning)> = old.iter().collect();
    loop {
        let before = left.len();
        left.retain(|(w, Meaning(words, cols))| {
            let cols: Option<Vec<u32>> = cols.iter().map(|c| to.get(c).copied()).collect();
            let Some(cols) = cols else { return true };
            if let Some(&j) = at.get(&Meaning(words.clone(), cols)) {
                to.insert(**w, j);
            }
            false
        });
        if left.len() == before {
            return to;
        }
    }
}

/// The leaves of a spatial search and the model they are about.
#[derive(Clone, Debug)]
pub struct KeptTree {
    shape: Shape,
    /// Bounds are of the model's objective, as it is minimised.
    sides: Vec<Side>,
    meanings: HashMap<u32, Meaning>,
    point: Option<Vec<f64>>,
}

/// A bound moved from one unit to another, rounded down.
fn moved(bound: f64, by: f64) -> f64 {
    let v = bound + by;
    if v.is_finite() {
        v - 4.0 * f64::EPSILON * (bound.abs() + by.abs())
    } else {
        v
    }
}

impl KeptTree {
    /// What `record` of a search of `spec` leaves. `incumbent` and the bounds are in the
    /// search's units, `offset` below the model's.
    pub(crate) fn of(
        shape: Shape,
        spec: &SpatialKernelSpec,
        record: &Record,
        incumbent: Option<f64>,
        offset: f64,
        point: Option<Vec<f64>>,
    ) -> Self {
        let most = LEAVES_MAX.min(BOXES_MAX / (16 * spec.n_cols).max(1)).max(1);
        let mut sides = record.sides.clone();
        for s in &mut sides {
            if s.leaf < f64::INFINITY {
                s.leaf = moved(incumbent.map_or(s.leaf, |v| v.min(s.leaf)), offset);
            }
        }
        KeptTree {
            shape,
            sides: condensed(&sides, most, Some),
            meanings: meanings(spec),
            point,
        }
    }

    /// The best point of that search for `model` of the shape `new`, whose columns are
    /// `column`; see [`Shape::carried`].
    pub(crate) fn point(
        &self,
        new: &Shape,
        column: &[usize],
        model: &ModelRepr,
    ) -> Option<Vec<f64>> {
        self.shape.carried(self.point.as_ref()?, new, column, model)
    }

    /// The start of a search of `spec`, whose units are `offset` below the model's, for a
    /// model whose columns are `column`. `None` where no leaf is left.
    pub(crate) fn record(
        &self,
        spec: &SpatialKernelSpec,
        column: &[usize],
        offset: f64,
    ) -> Option<Record> {
        let to = matched(&self.meanings, spec, column);
        let mut sides = condensed(&self.sides, usize::MAX, |c| to.get(&c).copied());
        let mut waiting = Vec::new();
        for (k, s) in sides.iter_mut().enumerate() {
            let bound = std::mem::replace(&mut s.leaf, f64::INFINITY);
            if bound < f64::INFINITY {
                waiting.push((k as u32, moved(bound, -offset)));
            }
        }
        (!waiting.is_empty()).then(|| Record::with(sides, waiting))
    }
}

// ---------------------------------------------------------------------------
// The memory
// ---------------------------------------------------------------------------

/// What a whole solve proved.
#[derive(Clone, Debug)]
pub struct KeptAnswer {
    /// The model.
    pub shape: Shape,
    /// It has no point.
    pub empty: bool,
    /// No point is better, in the model's own objective.
    pub bound: Option<f64>,
    /// The best point.
    pub x: Option<Vec<f64>>,
}

impl KeptAnswer {
    /// The best point for `model` of the shape `new`, whose columns are `column`, if it
    /// keeps what is new there and not just within the tolerances.
    pub fn point(&self, new: &Shape, column: &[usize], model: &ModelRepr) -> Option<Vec<f64>> {
        self.shape.carried(self.x.as_ref()?, new, column, model)
    }
}

/// Where each named variable and row stood in the last linear root relaxation: the codes
/// of [`Basis`](crate::lp::basis::Basis).
#[derive(Clone, Debug, Default)]
pub struct RootBasis {
    /// By the name of the variable.
    pub columns: HashMap<String, i8>,
    /// The slacks, by the name of the row and its sense.
    pub rows: HashMap<(String, u8), i8>,
}

#[derive(Debug, Default)]
struct Inner {
    /// By [`SearchMemory::of_trees`].
    trees_only: bool,
    basis: Option<RootBasis>,
    last: Vec<KeptTree>,
    next: Vec<KeptTree>,
    answer: Option<KeptAnswer>,
    trees_used: usize,
    bases_used: usize,
}

/// What one solve left and what this one leaves. A clone is the same memory, so one
/// belongs to one solve at a time.
#[derive(Clone, Debug, Default)]
pub struct SearchMemory(Arc<Mutex<Inner>>);

impl SearchMemory {
    /// A memory for the searches of one solve. It has nothing for a linear model, whose solve
    /// is then as without one.
    pub fn of_trees() -> Self {
        let memory = SearchMemory::default();
        memory.inner().trees_only = true;
        memory
    }

    /// Whether the basis of a linear root is kept too.
    pub fn keeps_bases(&self) -> bool {
        !self.inner().trees_only
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Begin a solve: what the one before left is now what this one may use.
    /// Whether that one left a tree.
    pub fn turn(&self) -> bool {
        let mut m = self.inner();
        let left = !m.next.is_empty();
        if left {
            m.last = std::mem::take(&mut m.next);
        }
        left
    }

    /// The tree of a model that contains `shape`'s, and the columns of its variables.
    pub(crate) fn tree(&self, shape: &Shape) -> Option<(KeptTree, Vec<usize>)> {
        let m = self.inner();
        let found = |t: &KeptTree| Some((t.clone(), t.shape.within(shape)?));
        m.last.iter().rev().find_map(found)
    }

    pub(crate) fn tree_used(&self) {
        self.inner().trees_used += 1;
    }

    /// Keep `tree`, in place of one about the same model.
    pub(crate) fn keep(&self, tree: KeptTree) {
        let mut m = self.inner();
        let same = |t: &KeptTree| {
            t.shape.within(&tree.shape).is_some() && tree.shape.within(&t.shape).is_some()
        };
        m.next.retain(|t| !same(t));
        m.next.push(tree);
        if m.next.len() > TREES_MAX {
            m.next.remove(0);
        }
    }

    /// The basis of the last linear root.
    pub fn basis(&self) -> Option<RootBasis> {
        self.inner().basis.clone()
    }

    /// Keep `basis`.
    pub fn keep_basis(&self, basis: RootBasis) {
        self.inner().basis = Some(basis);
    }

    /// Count a root that started from a kept basis.
    pub fn basis_used(&self) {
        self.inner().bases_used += 1;
    }

    /// Take the last answer.
    pub fn take_answer(&self) -> Option<KeptAnswer> {
        self.inner().answer.take()
    }

    /// Keep `answer`.
    pub fn keep_answer(&self, answer: KeptAnswer) {
        self.inner().answer = Some(answer);
    }

    /// How often a search went on from a kept tree, and a linear root began at a kept basis.
    pub fn used(&self) -> (usize, usize) {
        let m = self.inner();
        (m.trees_used, m.bases_used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintRepr, ExprArena, VarInfo};

    fn dice(state: &mut u64, n: u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state % n
    }

    /// The least bound of the leaves that hold `x`; infinite if none does.
    fn known(sides: &[Side], x: &[f64]) -> f64 {
        let r = Record::with(sides.to_vec(), Vec::new());
        let mut least = f64::INFINITY;
        for (k, s) in sides.iter().enumerate() {
            let (mut lo, mut hi) = (x.to_vec(), x.to_vec());
            if s.leaf < f64::INFINITY && r.cut(k as u32, &mut lo, &mut hi) {
                least = least.min(s.leaf);
            }
        }
        least
    }

    /// Whatever is merged, every point keeps a leaf, whose bound is no higher than before.
    #[test]
    fn no_point_is_lost_and_no_bound_grows() {
        let state = &mut 77u64;
        let (mut checked, mut merged) = (0, 0);
        for case in 0..60 {
            let mut r = Record::new();
            r.most = [40, 1 << 20][case % 2];
            let mut open = vec![0u32];
            for _ in 0..60 {
                let k = dice(state, open.len() as u64) as usize;
                let side = open.swap_remove(k);
                match dice(state, 5) {
                    0 => r.leaf(side, dice(state, 50) as f64, None),
                    1 => r.leaf(side, 60.0, Some(40.0)),
                    2 if side != 0 => r.leaf(side, f64::INFINITY, None),
                    _ => {
                        let at = dice(state, 9) as f64;
                        let (a, b) = r.split(side, dice(state, 4) as usize, at, at);
                        open.extend([a, b]);
                    }
                }
                if open.is_empty() {
                    break;
                }
            }
            for side in open {
                r.leaf(side, dice(state, 50) as f64, None);
            }
            let limits = [1, 3, 10, usize::MAX];
            let known_col = |c: u32| (c != 3).then_some(c);
            let forms = limits.map(|most| condensed(&r.sides, most, Some));
            for (form, most) in forms.iter().zip(limits) {
                let leaves = form.iter().filter(|s| s.leaf < f64::INFINITY).count();
                assert!(leaves <= most);
                assert!(form.iter().zip(0..).skip(1).all(|(s, k)| s.parent < k));
                merged += usize::from(form.len() < r.sides.len());
            }
            let partly = condensed(&r.sides, usize::MAX, known_col);
            assert!(partly.iter().all(|s| s.col != 3));
            for _ in 0..200 {
                let x: Vec<f64> = (0..4).map(|_| dice(state, 19) as f64 / 2.0).collect();
                let before = known(&r.sides, &x);
                for form in forms.iter().chain([&partly]) {
                    assert!(known(form, &x) <= before, "case {case}");
                    checked += 1;
                }
                if r.sides.len() < 40 {
                    assert_eq!(known(&forms[3], &x), before);
                }
            }
        }
        assert!(checked == 60_000 && merged > 60, "{checked} {merged}");
    }

    /// `min x*y + z` with `x + y <= rhs` and `lo <= x`.
    fn model(names: [&str; 3], lo: f64, rhs: f64, whole: bool) -> ModelRepr {
        let mut arena = ExprArena::new();
        let mut variables = Vec::new();
        let ids: Vec<ExprId> = (names.iter().enumerate())
            .map(|(j, name)| {
                let (l, u) = if *name == "x" { (lo, 4.0) } else { (0.0, 1.0) };
                variables.push(VarInfo {
                    name: name.to_string(),
                    var_type: match (*name, whole) {
                        ("z", true) => VarType::Binary,
                        _ => VarType::Continuous,
                    },
                    lb: vec![l],
                    ub: vec![u],
                    size: 1,
                    offset: j,
                    shape: vec![],
                });
                arena.add(ExprNode::Variable {
                    name: name.to_string(),
                    index: j,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let of = |name: &str| ids[names.iter().position(|n| *n == name).unwrap()];
        let two = |op, left, right| ExprNode::BinaryOp { op, left, right };
        let xy = arena.add(two(BinOp::Mul, of("x"), of("y")));
        let objective = arena.add(two(BinOp::Add, xy, of("z")));
        let body = arena.add(two(BinOp::Add, of("x"), of("y")));
        ModelRepr {
            arena,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs,
                name: None,
            }],
            variables,
            n_vars: 3,
        }
    }

    #[test]
    fn only_a_smaller_model_is_within() {
        let shape = |m: &ModelRepr| Shape::of(m).unwrap();
        let base = model(["x", "y", "z"], 0.0, 3.0, false);
        let old = shape(&base);
        assert_eq!(old.within(&old), Some(vec![0, 1, 2]));
        // Another order of the columns, a tighter side, bound and type.
        let new = shape(&model(["z", "x", "y"], 1.0, 2.0, true));
        assert_eq!(old.within(&new), Some(vec![1, 2, 0]));
        assert_eq!(new.within(&old), None);
        for (lo, rhs, whole) in [(-1.0, 3.0, false), (0.0, 3.5, false)] {
            assert_eq!(
                old.within(&shape(&model(["x", "y", "z"], lo, rhs, whole))),
                None
            );
        }

        let mut other = base.clone();
        other.objective_sense = ObjectiveSense::Maximize;
        assert_eq!(old.within(&shape(&other)), None);
        let mut other = base.clone();
        other.objective = other.constraints[0].body;
        assert_eq!(old.within(&shape(&other)), None);
        // A row less, one of another sense, and the same as an equality.
        let mut other = base.clone();
        let row = other.constraints.pop().unwrap();
        assert_eq!(old.within(&shape(&other)), None);
        assert!(shape(&other).within(&old).is_some());
        for (sense, stays) in [(ConstraintSense::Ge, false), (ConstraintSense::Eq, true)] {
            let row = ConstraintRepr {
                sense,
                ..row.clone()
            };
            other.constraints = vec![row];
            assert_eq!(old.within(&shape(&other)).is_some(), stays);
        }
    }

    /// A proof that knew more than the rows holds only where that is known too.
    #[test]
    fn what_was_known_besides_the_rows_has_to_hold() {
        let shape = |names, zeros: &[Zero]| {
            let m = model(names, 0.0, 3.0, false);
            Shape::of(&m).unwrap().with_zeros(zeros)
        };
        let (plain, old) = (
            shape(["x", "y", "z"], &[]),
            shape(["x", "y", "z"], &[(0, 0.0, 1)]),
        );
        assert_eq!(old.within(&plain), None);
        assert_eq!(old.within(&old), Some(vec![0, 1, 2]));
        assert!(plain.within(&old).is_some());
        // By the names, in another order.
        let moved = |zeros| old.within(&shape(["z", "x", "y"], zeros));
        assert_eq!(moved(&[(1, 0.0, 2)]), Some(vec![1, 2, 0]));
        assert_eq!(moved(&[(0, 0.0, 1)]), None);
        assert_eq!(moved(&[(1, 1.0, 2)]), None);
    }

    /// The two sides of a complementarity row leave out points of the box, and none of the
    /// model: with splits of both kinds each point that has a zero keeps a leaf.
    #[test]
    fn a_pair_split_keeps_every_point_with_a_zero() {
        let state = &mut 5u64;
        let (mut kept, mut left_out) = (0, 0);
        for _ in 0..40 {
            let mut r = Record::new();
            let mut open = vec![0u32];
            for step in 0..12 {
                let side = open.swap_remove(dice(state, open.len() as u64) as usize);
                let at = dice(state, 9) as f64;
                let (a, b) = match step % 3 {
                    0 => r.split_pair(side, 0, 2),
                    _ => r.split(side, dice(state, 3) as usize, at, at),
                };
                open.extend([a, b]);
            }
            for side in open {
                r.leaf(side, dice(state, 50) as f64, None);
            }
            let short = condensed(&r.sides, 4, Some);
            for _ in 0..50 {
                let mut x: Vec<f64> = (0..3).map(|_| dice(state, 19) as f64 / 2.0).collect();
                left_out += usize::from(known(&r.sides, &x) == f64::INFINITY);
                x[[0, 2][dice(state, 2) as usize]] = 0.0;
                let bound = known(&r.sides, &x);
                assert!(bound < f64::INFINITY && known(&short, &x) <= bound);
                kept += 1;
            }
        }
        assert!(kept == 2000 && left_out > 0, "{kept} {left_out}");
    }

    /// Two columns with one meaning: a split on either goes to the same one in each run. The
    /// order of a `HashMap` is another one each time it is made.
    #[test]
    fn a_meaning_twice_goes_to_one_column() {
        let model = model(["x", "y", "z"], 0.0, 1.0, false);
        let (lo, hi) = ([0.0; 3], [1.0; 3]);
        let mut spec = crate::bnb::spatial_build::build_spatial_spec(&model, &lo, &hi, None)
            .unwrap()
            .spec;
        let product = |w| EnvTerm::Bilinear { i: 0, j: 1, w };
        spec.terms = (3..11).map(product).collect();
        for _ in 0..50 {
            let to = matched(&meanings(&spec), &spec, &[0, 1, 2]);
            assert!((3..11).all(|w| to[&w] == 3), "{to:?}");
        }
    }

    #[test]
    fn a_leaf_for_the_root_goes_to_all_that_wait() {
        let mut r = Record::new();
        let (a, b) = r.split(0, 0, 1.0, 1.0);
        let mut r = Record::with(r.sides, vec![(a, 2.0), (b, 5.0)]);
        assert_eq!(r.known(), 2.0);
        r.leaf(0, 3.0, None);
        assert_eq!((r.sides[1].leaf, r.sides[2].leaf), (3.0, 5.0));
        assert_eq!(r.sides[0].leaf, f64::INFINITY);
    }
}
