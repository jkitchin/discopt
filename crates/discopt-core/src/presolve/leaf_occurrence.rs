//! Leaf-occurrence index shared by the singleton-elimination passes
//! ([`super::eliminate`] and [`super::factorable_elim`]).
//!
//! Both passes look for the *first* scalar continuous leaf (in arena order) that
//! appears in exactly one live constraint body and passes a pass-specific test,
//! act on it, drop that constraint, and start over. Done literally, every restart
//! re-walked every constraint body for every candidate: O(fixings · leaves ·
//! constraints · body). Measured on `squfl020-150persp` (6,020 variables, 6,150
//! constraints, #2387): `eliminate` 6.7 s and `factorable_elim` 4.3 s per call,
//! both finding nothing -- a quarter of a 60 s solve, and the orchestrator re-runs
//! them each sweep.
//!
//! This index walks each body once and keeps a live occurrence count per leaf.
//! [`CandidateQueue`] then reproduces the literal scan's choice exactly. A leaf the
//! scan rejects stays rejected until the only thing that can change its verdict
//! happens -- its live count falling to 1 when a constraint holding it is dropped
//! -- so the queue drops a rejected leaf and re-inserts it only then, and always
//! yields the lowest-positioned leaf still undecided. That is the leaf the literal
//! restart-from-the-top scan would pick, so the eliminations, their order and the
//! resulting model are identical; only the repeated walks are gone.
//!
//! The precondition each caller must meet for that equivalence: apart from the
//! live count, a leaf's verdict may depend only on state the pass never changes
//! while scanning (the body of its one constraint, the objective, the bounds of
//! variables other than the ones it pins). Both passes satisfy it; see their
//! call sites.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::expr::{ExprArena, ExprId, ExprNode};

/// Which live constraints hold each candidate leaf.
pub(super) struct LeafOccurrences {
    /// For each leaf position, the constraints (original indices, ascending)
    /// whose body contains that leaf's arena node.
    occ: Vec<Vec<usize>>,
    /// For each constraint (original index), the leaf positions in its body.
    by_constraint: Vec<Vec<usize>>,
    /// Live occurrence count per leaf position.
    live: Vec<usize>,
    /// Whether each constraint (original index) has been dropped.
    removed: Vec<bool>,
}

impl LeafOccurrences {
    /// Index `leaves` (each a `(var_block, leaf_node)` pair) against `bodies`.
    ///
    /// "Contains" means the same thing as the literal scan's DFS: the leaf's
    /// arena node is reachable from the body root.
    pub(super) fn build(arena: &ExprArena, bodies: &[ExprId], leaves: &[(usize, ExprId)]) -> Self {
        let pos: HashMap<usize, usize> = leaves
            .iter()
            .enumerate()
            .map(|(p, (_, leaf))| (leaf.0, p))
            .collect();
        let mut occ: Vec<Vec<usize>> = vec![Vec::new(); leaves.len()];
        let mut by_constraint: Vec<Vec<usize>> = Vec::with_capacity(bodies.len());
        let mut visited: HashSet<usize> = HashSet::new();
        let mut stack: Vec<ExprId> = Vec::new();
        for (ci, &root) in bodies.iter().enumerate() {
            visited.clear();
            stack.clear();
            stack.push(root);
            let mut here: Vec<usize> = Vec::new();
            while let Some(id) = stack.pop() {
                if !visited.insert(id.0) {
                    continue;
                }
                if let Some(&p) = pos.get(&id.0) {
                    here.push(p);
                }
                push_children(arena, id, &mut stack);
            }
            here.sort_unstable();
            for &p in &here {
                occ[p].push(ci);
            }
            by_constraint.push(here);
        }
        let live = occ.iter().map(Vec::len).collect();
        Self {
            occ,
            by_constraint,
            live,
            removed: vec![false; bodies.len()],
        }
    }

    /// Whether the leaf at `p` occurs in body `ci` (original index), dropped or not.
    pub(super) fn occurs_in(&self, p: usize, ci: usize) -> bool {
        self.occ[p].binary_search(&ci).is_ok()
    }

    /// Live occurrence count of the leaf at `p`.
    pub(super) fn live_count(&self, p: usize) -> usize {
        self.live[p]
    }

    /// The one live constraint holding leaf `p`; call only when its count is 1.
    pub(super) fn sole_constraint(&self, p: usize) -> usize {
        debug_assert_eq!(self.live[p], 1);
        *self.occ[p]
            .iter()
            .find(|&&ci| !self.removed[ci])
            .expect("a leaf with live count 1 has a live constraint")
    }

    /// Whether constraint `ci` (original index) has been dropped.
    pub(super) fn is_removed(&self, ci: usize) -> bool {
        self.removed[ci]
    }

    /// Drop constraint `ci` and re-queue every leaf whose live count falls to 1.
    pub(super) fn remove(&mut self, ci: usize, queue: &mut CandidateQueue) {
        debug_assert!(!self.removed[ci]);
        self.removed[ci] = true;
        for &p in &self.by_constraint[ci] {
            self.live[p] -= 1;
            if self.live[p] == 1 {
                queue.reconsider(p);
            }
        }
    }
}

/// The undecided leaf positions, lowest first.
pub(super) struct CandidateQueue(BTreeSet<usize>);

impl CandidateQueue {
    /// Every leaf position starts undecided.
    pub(super) fn new(n_leaves: usize) -> Self {
        Self((0..n_leaves).collect())
    }

    /// Take the lowest undecided position. A caller that rejects it simply
    /// does not put it back; [`LeafOccurrences::remove`] does when its verdict
    /// can have changed.
    pub(super) fn pop_first(&mut self) -> Option<usize> {
        self.0.pop_first()
    }

    fn reconsider(&mut self, p: usize) {
        self.0.insert(p);
    }
}

fn push_children(arena: &ExprArena, id: ExprId, stack: &mut Vec<ExprId>) {
    match arena.get(id) {
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(_, _)
        | ExprNode::Parameter { .. }
        | ExprNode::Variable { .. } => {}
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            stack.push(*left);
            stack.push(*right);
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => {
            stack.push(*operand);
        }
        ExprNode::FunctionCall { args, .. } => {
            stack.extend(args.iter().copied());
        }
        ExprNode::Index { base, .. } => stack.push(*base),
        ExprNode::SumOver { terms } => stack.extend(terms.iter().copied()),
    }
}

/// Random small models for the differential tests in `eliminate` and
/// `factorable_elim`, which compare each pass against the literal
/// restart-from-the-top scan it replaced.
#[cfg(test)]
pub(super) mod testgen {
    use crate::expr::{
        BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr,
        ObjectiveSense, VarInfo, VarType,
    };

    pub(in crate::presolve) struct Lcg(u64);

    impl Lcg {
        pub(in crate::presolve) fn new(seed: u64) -> Self {
            Self(
                seed.wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407),
            )
        }
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> usize {
            (self.next() % n) as usize
        }
        fn coin(&mut self, pct: u64) -> bool {
            self.next() % 100 < pct
        }
    }

    fn add(a: &mut ExprArena, l: ExprId, r: ExprId) -> ExprId {
        a.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: l,
            right: r,
        })
    }

    /// A model with `n` scalar variables and `m` rows mixing the shapes both passes
    /// care about: one-variable equalities (chains of singletons), sparse linear
    /// rows, bilinear and squared terms, cancelling `y - y` terms (a leaf the body
    /// holds but the polynomial does not), shared subexpressions, pinned, integer
    /// and unbounded variables, and an objective over a random subset.
    pub(in crate::presolve) fn random_model(rng: &mut Lcg, n: usize, m: usize) -> ModelRepr {
        let mut a = ExprArena::new();
        let vars: Vec<ExprId> = (0..n)
            .map(|i| {
                a.add(ExprNode::Variable {
                    name: format!("x{i}"),
                    index: i,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let mut variables = Vec::with_capacity(n);
        for i in 0..n {
            let (lb, ub) = match rng.below(10) {
                0 => (0.0, 0.0),
                1 => (f64::NEG_INFINITY, f64::INFINITY),
                2..=6 => (-1e3, 1e3),
                _ => (-(rng.below(5) as f64), 1.0 + rng.below(9) as f64),
            };
            let var_type = if rng.coin(10) {
                VarType::Integer
            } else {
                VarType::Continuous
            };
            variables.push(VarInfo {
                name: format!("x{i}"),
                var_type,
                offset: i,
                size: 1,
                shape: vec![],
                lb: vec![lb],
                ub: vec![ub],
            });
        }
        let mut shared: Vec<ExprId> = Vec::new();
        let mut constraints = Vec::with_capacity(m);
        for _ in 0..m {
            let k = if rng.coin(45) { 1 } else { 1 + rng.below(3) };
            let mut body: Option<ExprId> = None;
            for _ in 0..k {
                let v = vars[rng.below(n as u64)];
                let c = a.add(ExprNode::Constant(
                    [1.0, -2.0, 0.5, 3.0, 1e-12][rng.below(5)],
                ));
                let term = match rng.below(16) {
                    0 => {
                        let w = vars[rng.below(n as u64)];
                        a.add(ExprNode::BinaryOp {
                            op: BinOp::Mul,
                            left: v,
                            right: w,
                        })
                    }
                    1 => a.add(ExprNode::BinaryOp {
                        op: BinOp::Mul,
                        left: v,
                        right: v,
                    }),
                    2 if !shared.is_empty() => shared[rng.below(shared.len() as u64)],
                    _ => a.add(ExprNode::BinaryOp {
                        op: BinOp::Mul,
                        left: c,
                        right: v,
                    }),
                };
                if rng.coin(20) {
                    shared.push(term);
                }
                body = Some(match body {
                    None => term,
                    Some(b) => add(&mut a, b, term),
                });
            }
            let mut body = body.expect("k >= 1");
            if rng.coin(15) {
                let y = vars[rng.below(n as u64)];
                let ny = a.add(ExprNode::BinaryOp {
                    op: BinOp::Sub,
                    left: y,
                    right: y,
                });
                body = add(&mut a, body, ny);
            }
            if rng.coin(30) {
                let k0 = a.add(ExprNode::Constant(rng.below(5) as f64 - 2.0));
                body = add(&mut a, body, k0);
            }
            let sense = match rng.below(8) {
                0 => ConstraintSense::Le,
                1 => ConstraintSense::Ge,
                _ => ConstraintSense::Eq,
            };
            constraints.push(ConstraintRepr {
                body,
                sense,
                rhs: rng.below(7) as f64 - 3.0,
                name: None,
            });
        }
        let mut obj = a.add(ExprNode::Constant(0.0));
        for &v in &vars {
            if rng.coin(10) {
                obj = add(&mut a, obj, v);
            }
        }
        ModelRepr {
            arena: a,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints,
            variables,
            n_vars: n,
        }
    }

    /// Everything a pass can change, in comparable form.
    pub(in crate::presolve) fn fingerprint(m: &ModelRepr) -> String {
        let cons: Vec<String> = m
            .constraints
            .iter()
            .map(|c| format!("{}:{:?}:{}", c.body.0, c.sense, c.rhs.to_bits()))
            .collect();
        let vars: Vec<String> = m
            .variables
            .iter()
            .map(|v| {
                format!(
                    "{:?}:{:?}",
                    v.lb.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    v.ub.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                )
            })
            .collect();
        format!("{cons:?}|{vars:?}|{}", m.arena.len())
    }
}
