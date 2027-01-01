//! A model in blocks that only some variables or some rows connect, and the parts as
//! models of their own (#2610). Every part is minimised.

use discopt_core::bnb::point_check::operands;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, ObjectiveSense,
    UnOp, VarInfo, VarType,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// A term of a sum: a factor, and what it multiplies.
pub(crate) type Term = (f64, ExprId);

/// A term and the block it reads, if any.
pub(crate) type Placed = (Term, Option<usize>);

/// Variables that meet in a row or a term, and all of those.
pub(crate) struct Block {
    /// Its own columns, and the shared ones it reads.
    pub(crate) own: Vec<usize>,
    pub(crate) shared: Vec<usize>,
    pub(crate) rows: Vec<usize>,
    pub(crate) goal: Vec<Term>,
}

/// What [`split`] gives.
pub(crate) struct Split {
    pub(crate) blocks: Vec<Block>,
    /// Rows and terms of the objective that read shared columns only.
    pub(crate) rows: Vec<usize>,
    pub(crate) goal: Vec<Term>,
    /// The terms of each coupling row, with the block of each, if it reads any own column.
    pub(crate) coupling: Vec<(usize, Vec<Placed>)>,
}

/// The terms `root` adds up, without rounding.
pub(crate) fn terms(arena: &ExprArena, root: ExprId) -> Vec<Term> {
    let (mut out, mut stack) = (Vec::new(), vec![(1.0f64, root)]);
    let number = |id: ExprId| match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        _ => None,
    };
    while let Some((s, id)) = stack.pop() {
        match arena.get(id) {
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((-s, *operand)),
            ExprNode::SumOver { terms } => stack.extend(terms.iter().rev().map(|&t| (s, t))),
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add => stack.extend([(s, *right), (s, *left)]),
                BinOp::Sub => stack.extend([(-s, *right), (s, *left)]),
                // A product of two numbers may round.
                BinOp::Mul if s.abs() == 1.0 && number(*left).is_some() => {
                    stack.push((s * number(*left).expect("checked"), *right));
                }
                BinOp::Mul if s.abs() == 1.0 && number(*right).is_some() => {
                    stack.push((s * number(*right).expect("checked"), *left));
                }
                _ => out.push((s, id)),
            },
            _ => out.push((s, id)),
        }
    }
    out
}

/// The columns `root` reads; `None` where a node is not scalar.
pub(crate) fn columns(arena: &ExprArena, root: ExprId) -> Option<BTreeSet<usize>> {
    let (mut out, mut seen, mut stack) = (BTreeSet::new(), BTreeSet::new(), vec![root]);
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        match arena.get(id) {
            ExprNode::Variable { index, size: 1, .. } => {
                out.insert(*index);
            }
            node => stack.extend(operands(node).ok()?),
        }
    }
    Some(out)
}

fn root_of(parent: &mut [usize], mut j: usize) -> usize {
    while parent[j] != j {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

/// The blocks `model` falls into without the `shared` columns and the `coupling` rows.
/// `None` when it has array-valued parts.
pub(crate) fn split(
    model: &ModelRepr,
    shared: &BTreeSet<usize>,
    coupling: &BTreeSet<usize>,
) -> Option<Split> {
    if model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let mut parent: Vec<usize> = (0..model.n_vars).collect();
    let mut join = |on: &BTreeSet<usize>| {
        let mut own = on.iter().filter(|j| !shared.contains(j));
        if let Some(&first) = own.next() {
            for &j in own {
                let (a, b) = (root_of(&mut parent, first), root_of(&mut parent, j));
                parent[a.max(b)] = a.min(b);
            }
        }
    };
    let read = |id: ExprId, join: &mut dyn FnMut(&BTreeSet<usize>)| {
        let mut out = Vec::new();
        for (s, t) in terms(&model.arena, id) {
            let on = columns(&model.arena, t)?;
            join(&on);
            out.push(((s, t), on));
        }
        Some(out)
    };
    let goal = read(model.objective, &mut join)?;
    let mut rows = Vec::new();
    let mut linking = Vec::new();
    for (i, c) in model.constraints.iter().enumerate() {
        if coupling.contains(&i) {
            linking.push((i, read(c.body, &mut join)?));
        } else {
            let on = columns(&model.arena, c.body)?;
            join(&on);
            rows.push((i, on));
        }
    }
    let mut busy: BTreeSet<usize> = rows.iter().flat_map(|r| &r.1).copied().collect();
    let read_by = goal.iter().chain(linking.iter().flat_map(|r| &r.1));
    for ((_, t), on) in read_by {
        if !model.arena.is_linear(*t) {
            busy.extend(on);
        }
    }
    let free = |j: usize| !shared.contains(&j) && !busy.contains(&j);
    // Columns that no row reads and no term joins to another make one block, if they are linear.
    let mut roots: Vec<usize> = (0..model.n_vars).map(|j| root_of(&mut parent, j)).collect();
    let mut used: BTreeSet<usize> = busy.iter().map(|&j| roots[j]).collect();
    let mut met = BTreeSet::new();
    used.extend((0..model.n_vars).filter_map(|j| (!met.insert(roots[j])).then_some(roots[j])));
    if let Some(first) = (0..model.n_vars).find(|&j| free(j) && !used.contains(&roots[j])) {
        let first = roots[first];
        for j in (0..model.n_vars).filter(|&j| !shared.contains(&j)) {
            if !used.contains(&roots[j]) {
                roots[j] = first;
            }
        }
    }
    let mut number: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out = Split {
        blocks: Vec::new(),
        rows: Vec::new(),
        goal: Vec::new(),
        coupling: Vec::new(),
    };
    for j in (0..model.n_vars).filter(|j| !shared.contains(j)) {
        let k = *number.entry(roots[j]).or_insert_with(|| {
            out.blocks.push(Block {
                own: Vec::new(),
                shared: Vec::new(),
                rows: Vec::new(),
                goal: Vec::new(),
            });
            out.blocks.len() - 1
        });
        out.blocks[k].own.push(j);
    }
    let block = |on: &BTreeSet<usize>| {
        let own = on.iter().find(|j| !shared.contains(j));
        own.map(|&j| number[&roots[j]])
    };
    let mut reads: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); out.blocks.len()];
    let also = |on: &BTreeSet<usize>| on.iter().filter(|j| shared.contains(j)).copied().collect();
    for ((s, t), on) in goal {
        match block(&on) {
            Some(k) => {
                out.blocks[k].goal.push((sign * s, t));
                reads[k].extend::<Vec<usize>>(also(&on));
            }
            None => out.goal.push((sign * s, t)),
        }
    }
    for (i, on) in rows {
        match block(&on) {
            Some(k) => {
                out.blocks[k].rows.push(i);
                reads[k].extend::<Vec<usize>>(also(&on));
            }
            None => out.rows.push(i),
        }
    }
    for (b, reads) in out.blocks.iter_mut().zip(reads) {
        b.shared = reads.into_iter().collect();
    }
    let place = |(t, on): (Term, BTreeSet<usize>)| (t, block(&on));
    out.coupling = (linking.into_iter())
        .map(|(i, terms)| (i, terms.into_iter().map(place).collect()))
        .collect();
    Some(out)
}

/// Writes a model from parts of another.
pub(crate) struct Writer<'a> {
    from: &'a ModelRepr,
    pub(crate) out: ModelRepr,
    /// The column here of each column there.
    pub(crate) at: BTreeMap<usize, usize>,
    nodes: Vec<ExprId>,
    copied: HashMap<usize, ExprId>,
    goal: Vec<ExprId>,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(from: &'a ModelRepr, columns: impl IntoIterator<Item = usize>) -> Self {
        let mut w = Writer {
            from,
            out: ModelRepr {
                arena: ExprArena::new(),
                objective: ExprId(0),
                objective_sense: ObjectiveSense::Minimize,
                constraints: Vec::new(),
                variables: Vec::new(),
                n_vars: 0,
            },
            at: BTreeMap::new(),
            nodes: Vec::new(),
            copied: HashMap::new(),
            goal: Vec::new(),
        };
        for j in columns {
            let v = &from.variables[j];
            let here = w.variable(v.var_type, v.lb[0], v.ub[0]);
            w.at.insert(j, here);
        }
        w
    }

    /// A new variable, its column here.
    pub(crate) fn variable(&mut self, var_type: VarType, lo: f64, hi: f64) -> usize {
        let index = self.out.n_vars;
        self.nodes.push(self.out.arena.add(ExprNode::Variable {
            name: format!("x{index}"),
            index,
            size: 1,
            shape: vec![],
        }));
        self.out.variables.push(VarInfo {
            name: format!("x{index}"),
            var_type,
            offset: index,
            size: 1,
            shape: vec![],
            lb: vec![lo],
            ub: vec![hi],
        });
        self.out.n_vars += 1;
        index
    }

    /// `factor * x`, for a column here.
    pub(crate) fn times(&mut self, factor: f64, column: usize) -> ExprId {
        crate::model::scaled(&mut self.out.arena, factor, self.nodes[column])
    }

    fn copy(&mut self, root: ExprId) -> ExprId {
        let from = &self.from.arena;
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if self.copied.contains_key(&id.0) {
                continue;
            }
            let node = from.get(id);
            if let ExprNode::Variable { index, .. } = node {
                self.copied.insert(id.0, self.nodes[self.at[index]]);
                continue;
            }
            if !ready {
                stack.push((id, true));
                let below = operands(node).expect("scalar, as `columns` read it");
                stack.extend(below.into_iter().map(|c| (c, false)));
                continue;
            }
            let to = |id: &ExprId| self.copied[&id.0];
            let node = match node {
                ExprNode::BinaryOp { op, left, right } => ExprNode::BinaryOp {
                    op: *op,
                    left: to(left),
                    right: to(right),
                },
                ExprNode::UnaryOp { op, operand } => ExprNode::UnaryOp {
                    op: *op,
                    operand: to(operand),
                },
                ExprNode::SumOver { terms } => ExprNode::SumOver {
                    terms: terms.iter().map(to).collect(),
                },
                ExprNode::FunctionCall { func, args } => ExprNode::FunctionCall {
                    func: *func,
                    args: args.iter().map(to).collect(),
                },
                other => other.clone(),
            };
            let new = self.out.arena.add(node);
            self.copied.insert(id.0, new);
        }
        self.copied[&root.0]
    }

    /// A term of the other model.
    pub(crate) fn term(&mut self, (factor, id): Term) -> ExprId {
        let id = self.copy(id);
        crate::model::scaled(&mut self.out.arena, factor, id)
    }

    /// Add to the objective.
    pub(crate) fn aim(&mut self, term: ExprId) {
        self.goal.push(term);
    }

    pub(crate) fn row(&mut self, terms: Vec<ExprId>, sense: ConstraintSense, rhs: f64) {
        let body = crate::model::sum_of(&mut self.out.arena, terms);
        self.out.constraints.push(ConstraintRepr {
            body,
            sense,
            rhs,
            name: None,
        });
    }

    /// Row `i` of the other model, with `more` added to its body.
    pub(crate) fn copy_row(&mut self, i: usize, more: Vec<ExprId>) {
        let c = &self.from.constraints[i];
        let mut terms = vec![self.copy(c.body)];
        terms.extend(more);
        self.row(terms, c.sense, c.rhs);
    }

    pub(crate) fn finish(mut self) -> ModelRepr {
        if self.goal.is_empty() {
            self.goal.push(self.out.arena.add(ExprNode::Constant(0.0)));
        }
        self.out.objective = crate::model::sum_of(&mut self.out.arena, self.goal);
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, Var};

    /// `sum_k f(x, y_k)` with rows per `k`: a block each, and values as in the whole.
    #[test]
    fn blocks_add_up_to_the_model() {
        let mut m = Model::new();
        let v: Vec<Var> = (0..7)
            .map(|_| m.add_var(VarType::Continuous, -5.0, 5.0).unwrap())
            .collect();
        let (x, y) = (v[0], &v[1..]);
        let mut goal: Expr = 3.0 * x;
        for k in 0..3 {
            let (a, b) = (y[2 * k], y[2 * k + 1]);
            goal += (x - a).pow(2.0) - 2.0 * (a.exp() - 4.0 * b);
            m.add_constraint(0.0, a + b * x, 1.0 + k as f64).unwrap();
        }
        m.set_objective(ObjectiveSense::Maximize, goal).unwrap();
        m.add_constraint(-1.0, x, 1.0).unwrap();
        let all: Expr = y.iter().map(|&y| 1.0 * y).sum();
        m.add_constraint(f64::NEG_INFINITY, all, 4.0).unwrap();
        let base = crate::kept::Kept::of(&m, None).split().0;
        let last = base.constraints.len() - 1;
        let s = split(&base, &BTreeSet::from([0]), &BTreeSet::from([last])).unwrap();
        assert_eq!((s.blocks.len(), s.rows.len(), s.goal.len()), (3, 2, 1));
        assert!(s
            .blocks
            .iter()
            .all(|b| b.shared == [0] && b.rows.len() == 2));
        let of: Vec<Option<usize>> = s.coupling[0].1.iter().map(|t| t.1).collect();
        assert_eq!(of, [0, 0, 1, 1, 2, 2].map(Some));

        let point = [0.5, 0.1, -0.4, 1.3, 2.0, -1.0, 0.7];
        let mut sum = s
            .goal
            .iter()
            .fold(0.0, |t, (c, id)| t + c * base.arena.evaluate(*id, &point));
        for b in &s.blocks {
            let mut w = Writer::new(&base, b.shared.iter().chain(&b.own).copied());
            for &t in &b.goal {
                let t = w.term(t);
                w.aim(t);
            }
            b.rows.iter().for_each(|&i| w.copy_row(i, vec![]));
            let at = w.at.clone();
            let part = w.finish();
            let mut here = vec![0.0; part.n_vars];
            at.iter().for_each(|(&j, &k)| here[k] = point[j]);
            sum += part.arena.evaluate(part.objective, &here);
            for (c, &i) in part.constraints.iter().zip(&b.rows) {
                let whole = base.arena.evaluate(base.constraints[i].body, &point);
                assert_eq!(part.arena.evaluate(c.body, &here), whole);
            }
        }
        let whole = base.arena.evaluate(base.objective, &point);
        assert!((sum + whole).abs() < 1e-12, "{sum} {whole}");
    }
}
