//! Steps `x + t d` along which a model changes only by a number times `t`, read exactly.
//!
//! A polynomial `p` does so along `d` iff `sum d_j dp/dx_j`, a polynomial whose coefficients are
//! linear in `d`, has no variable left in it: `(x - y)^2 + x` has `2 (d_x - d_y) (x - y) + d_x`,
//! so that `d_x = d_y`, and then it grows by `d_x`. Of a function it is enough that its argument
//! stays. So the directions are the solutions of linear equations, and what the objective and each
//! row gain along one is linear in it too.
//!
//! [`crate::falls`] asks for a direction that the objective goes down by, and [`crate::level`]
//! for those it stays the same along. A column with two bounds stays where it is.

use crate::linear::INF;
use crate::poly::{self, exact, Poly};
use discopt_core::bnb::point_check::operands;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr, ObjectiveSense,
    UnOp, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, HashSet};

type Q = BigRational;
/// `sum coefficient * d_j`, by column.
pub(crate) type Line = BTreeMap<usize, Q>;
/// Whether a column may go down, and up.
pub(crate) type Ways = (bool, bool);

/// It stays where it is.
pub(crate) const SHUT: Ways = (false, false);
/// How often [`Moves::confine`] goes over the equations. What it leaves only takes more time.
const PASSES: usize = 50;
/// Most entries of a linear program of directions. One of 600,000 took the engine 3 s to begin
/// with, and such a look has a second at most.
const MAX_ENTRIES: usize = 200_000;
/// How many lines are read or written between two looks at the clock ([`poly::until`]).
const LINES: usize = 1000;

/// What keeps a direction, and what it does.
pub(crate) struct Moves {
    pub(crate) ways: Vec<Ways>,
    /// Each of these is 0.
    pub(crate) still: Vec<Line>,
    /// What each row's body gains: 0 on an equation, and nothing that leads over its side.
    pub(crate) rows: Vec<(ConstraintSense, Line)>,
    /// What the minimised objective gains.
    pub(crate) goal: Line,
}

/// The sign that `line` can have: whether it can be negative, and positive.
fn signs(line: &Line, ways: &[Ways]) -> (bool, bool) {
    line.iter().fold((false, false), |(below, above), (&j, c)| {
        let (down, up) = match c.is_positive() {
            true => ways[j],
            false => (ways[j].1, ways[j].0),
        };
        (below || down, above || up)
    })
}

/// The simplest fraction from `lo` to `hi`, both positive: 1/3 for the number next to it.
fn simplest(lo: &Q, hi: &Q) -> Q {
    let whole = lo.floor();
    if whole == *lo {
        return whole;
    }
    if whole < hi.floor() {
        return whole + Q::one();
    }
    &whole + simplest(&(hi - &whole).recip(), &(lo - &whole).recip()).recip()
}

impl Moves {
    /// These with the simplest fractions in the place of their numbers, which are off by a few
    /// roundings at most: 1/3 and 7/10 for what is stored of them. `None` if all are as simple.
    pub(crate) fn in_fractions(&self) -> Option<Self> {
        let off = exact(2.0f64.powi(-50))?;
        let mut moved = false;
        let mut nearby = |line: &Line| -> Line {
            let own = line.iter().map(|(&j, v)| {
                let size = v.abs();
                let near = simplest(&(&size * (Q::one() - &off)), &(&size * (Q::one() + &off)));
                moved |= near != size;
                (j, if v.is_negative() { -near } else { near })
            });
            own.collect()
        };
        let fractions = Moves {
            ways: self.ways.clone(),
            still: self.still.iter().map(&mut nearby).collect(),
            rows: (self.rows.iter().map(|(s, line)| (*s, nearby(line)))).collect(),
            goal: nearby(&self.goal),
        };
        moved.then_some(fractions)
    }

    /// The moves of `model`, a model of scalars. `None` where no column can move, and where a
    /// body is not read to its end.
    pub(crate) fn of(model: &ModelRepr) -> Option<Self> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let ways: Vec<Ways> = (model.variables.iter())
            .map(|v| (v.lb[0] <= -INF, v.ub[0] >= INF))
            .collect();
        if ways.iter().all(|w| *w == SHUT) {
            return None;
        }
        let mut read = Read {
            model,
            moving: moving(&model.arena, &ways),
            still: Vec::new(),
            seen: HashSet::new(),
            work: 0,
        };
        let mut goal = read.gain(model.objective)?;
        if model.objective_sense == ObjectiveSense::Maximize {
            goal.values_mut().for_each(|v| *v = -std::mem::take(v));
        }
        let mut rows = Vec::with_capacity(model.constraints.len());
        for (i, row) in model.constraints.iter().enumerate() {
            if i.is_multiple_of(LINES) && poly::is_over() {
                return None;
            }
            rows.push((row.sense, read.gain(row.body)?));
        }
        let still = read.still;
        let mut moves = Moves {
            ways,
            still,
            rows,
            goal,
        };
        moves.confine();
        let any = moves.ways.iter().any(|w| *w != SHUT);
        any.then_some(moves)
    }

    /// Shut the columns that one equation or row after the other keeps where they are, by the
    /// signs in it alone, and take them out of all of these. Most models are done with that.
    pub(crate) fn confine(&mut self) {
        let Moves {
            ways,
            still,
            rows,
            goal,
        } = self;
        for _ in 0..PASSES {
            let mut shut = false;
            let mut keep = |line: &mut Line, sense: ConstraintSense, ways: &mut [Ways]| {
                line.retain(|&j, _| ways[j] != SHUT);
                let (below, above) = signs(line, ways);
                let stays = match sense {
                    ConstraintSense::Eq => !below || !above || line.len() == 1,
                    ConstraintSense::Le => !below,
                    ConstraintSense::Ge => !above,
                };
                // One column of a row goes the one way that is left.
                let only = line.iter().next().filter(|_| line.len() == 1);
                if stays {
                    shut |= !line.is_empty();
                    line.keys().for_each(|&j| ways[j] = SHUT);
                    line.clear();
                } else if let Some((&j, c)) = only {
                    let up = (sense == ConstraintSense::Ge) == c.is_positive();
                    let left = (ways[j].0 && !up, ways[j].1 && up);
                    shut |= left != ways[j];
                    ways[j] = left;
                }
            };
            still
                .iter_mut()
                .for_each(|line| keep(line, ConstraintSense::Eq, ways));
            rows.iter_mut()
                .for_each(|(sense, line)| keep(line, *sense, ways));
            if !shut {
                break;
            }
        }
        goal.retain(|&j, _| ways[j] != SHUT);
        let gone = |line: &mut Line| {
            line.retain(|&j, _| ways[j] != SHUT);
            !line.is_empty()
        };
        still.retain_mut(gone);
        // A row keeps its place.
        rows.iter_mut().for_each(|(_, line)| {
            gone(line);
        });
    }

    /// The linear program of the directions that the objective goes down by: unbounded if there
    /// is one. `None` where the signs show that there is none.
    pub(crate) fn down(&self) -> Option<ModelRepr> {
        if !signs(&self.goal, &self.ways).0 {
            return None;
        }
        let mut lp = Lines::new(&self.ways);
        let still = self.still.iter().map(|line| (ConstraintSense::Eq, line));
        let rows = self.rows.iter().map(|(sense, line)| (*sense, line));
        for (sense, line) in still.chain(rows).filter(|(_, line)| !line.is_empty()) {
            lp.row(line, sense)?;
        }
        lp.minimize(&self.goal)
    }
}

/// A linear model made of lines, whose numbers stand as sums of floating-point ones: what adds
/// them up has to do it exactly.
pub(crate) struct Lines {
    arena: ExprArena,
    /// The node of each column that occurs.
    columns: BTreeMap<usize, ExprId>,
    entries: usize,
    rows: Vec<ConstraintRepr>,
    sides: Vec<(f64, f64)>,
}

impl Lines {
    pub(crate) fn new(ways: &[Ways]) -> Self {
        let side = |&(down, up): &Ways| {
            let lb = if down { f64::NEG_INFINITY } else { 0.0 };
            (lb, if up { f64::INFINITY } else { 0.0 })
        };
        Lines {
            arena: ExprArena::new(),
            columns: BTreeMap::new(),
            entries: 0,
            rows: Vec::new(),
            sides: ways.iter().map(side).collect(),
        }
    }

    /// One more column.
    pub(crate) fn column(&mut self, lb: f64, ub: f64) -> usize {
        self.sides.push((lb, ub));
        self.sides.len() - 1
    }

    /// A positive multiple of `line`, which has the same sign. `None` for numbers too large, for
    /// too many of them, and once the time is over.
    fn sum(&mut self, line: &Line) -> Option<ExprId> {
        self.entries += line.len();
        if self.entries > MAX_ENTRIES || (self.rows.len().is_multiple_of(LINES) && poly::is_over())
        {
            return None;
        }
        let mut all = Q::one();
        for v in line.values().filter(|v| !v.is_integer()) {
            all *= Q::from_integer((&all * v).denom().clone());
        }
        let largest = line.values().map(|v| (v * &all).numer().bits()).max();
        let down = exact(2.0f64.powi(-i32::try_from(largest.unwrap_or(0).min(1000)).ok()?))?;
        let by = all * down;
        let mut terms = Vec::with_capacity(line.len());
        for (&j, v) in line {
            let mut left = v * &by;
            while !left.is_zero() {
                let part = left.to_f64().filter(|p| *p != 0.0 && p.is_finite())?;
                left -= exact(part)?;
                let by = self.arena.add(ExprNode::Constant(part));
                let arena = &mut self.arena;
                let column = *self.columns.entry(j).or_insert_with(|| {
                    arena.add(ExprNode::Variable {
                        name: format!("d{j}"),
                        index: j,
                        size: 1,
                        shape: Vec::new(),
                    })
                });
                terms.push(self.arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left: by,
                    right: column,
                }));
            }
        }
        Some(self.arena.add(ExprNode::SumOver { terms }))
    }

    /// `line sense 0`
    pub(crate) fn row(&mut self, line: &Line, sense: ConstraintSense) -> Option<()> {
        let body = self.sum(line)?;
        self.rows.push(ConstraintRepr {
            body,
            sense,
            rhs: 0.0,
            name: None,
        });
        Some(())
    }

    /// The model with the least value of `line`, or of a positive multiple.
    pub(crate) fn minimize(mut self, line: &Line) -> Option<ModelRepr> {
        let objective = self.sum(line)?;
        let variables = (self.sides.iter().enumerate())
            .map(|(j, &(lb, ub))| discopt_core::expr::VarInfo {
                name: format!("d{j}"),
                // A direction of rational numbers has a multiple of whole ones.
                var_type: VarType::Continuous,
                offset: j,
                size: 1,
                shape: Vec::new(),
                lb: vec![lb],
                ub: vec![ub],
            })
            .collect();
        Some(ModelRepr {
            arena: self.arena,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: self.rows,
            n_vars: self.sides.len(),
            variables,
        })
    }
}

/// Reads the bodies of a model.
struct Read<'a> {
    model: &'a ModelRepr,
    /// Whether a column that can move occurs in each node. What has none is the same along all
    /// directions, and is not read: often that is all but a few of the rows.
    moving: Vec<bool>,
    still: Vec<Line>,
    /// The arguments that were read.
    seen: HashSet<usize>,
    work: usize,
}

impl Read<'_> {
    /// What the body `root` gains along a direction, with what keeps that from depending on the
    /// point put in [`Self::still`].
    fn gain(&mut self, root: ExprId) -> Option<Line> {
        let arena = &self.model.arena;
        let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
        let (mut line, mut curved) = (Line::new(), Poly::default());
        if !self.moving[root.0] {
            return Some(line);
        }
        for (id, by) in summands(arena, root)? {
            match arena.get(id) {
                _ if !self.moving[id.0] => {}
                ExprNode::Constant(_) | ExprNode::Parameter { .. } => {}
                ExprNode::Variable { index, .. } => {
                    *line.entry(*index).or_insert_with(Q::zero) += by;
                }
                node => match Poly::within(self.model, id, &plain, &mut self.work) {
                    Some(p) => curved = curved.plus(p, &by),
                    None if poly::spent(self.work) => return None,
                    None => {
                        for argument in operands(node).ok()? {
                            self.stays(argument)?;
                        }
                    }
                },
            }
        }
        let mut change: BTreeMap<_, Line> = BTreeMap::new();
        for (m, c) in &curved.0 {
            for (k, &(j, e)) in m.iter().enumerate() {
                let mut rest = m.clone();
                match e {
                    1 => {
                        rest.remove(k);
                    }
                    _ => rest[k].1 -= 1,
                }
                let times = c * Q::from_integer(e.into());
                let of = match rest.is_empty() {
                    true => &mut line,
                    false => change.entry(rest).or_default(),
                };
                *of.entry(j).or_insert_with(Q::zero) += times;
            }
        }
        for mut own in change.into_values() {
            own.retain(|_, v| !v.is_zero());
            self.still.extend((!own.is_empty()).then_some(own));
        }
        line.retain(|_, v| !v.is_zero());
        Some(line)
    }

    /// The direction keeps `root` the same.
    fn stays(&mut self, root: ExprId) -> Option<()> {
        if self.seen.insert(root.0) {
            let line = self.gain(root)?;
            self.still.extend((!line.is_empty()).then_some(line));
        }
        Some(())
    }
}

/// Whether a column that is `open` may occur other than linearly in `model`, one of scalars. If
/// none does, [`Moves::still`] is empty. This sees it without reading a row.
pub(crate) fn bends(model: &ModelRepr, open: impl Fn(usize) -> bool) -> bool {
    let ways: Vec<Ways> = (0..model.variables.len())
        .map(|j| if open(j) { (true, true) } else { SHUT })
        .collect();
    let arena = &model.arena;
    let moving = moving(arena, &ways);
    let number = |id: ExprId| arena.try_constant_value_pub(id).is_some();
    (0..arena.len()).any(|id| {
        let linear = || match arena.get(ExprId(id)) {
            ExprNode::Variable { .. } | ExprNode::SumOver { .. } => true,
            ExprNode::UnaryOp { op, .. } => *op == UnOp::Neg,
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add | BinOp::Sub => true,
                BinOp::Mul => number(*left) || number(*right),
                BinOp::Div => number(*right),
                BinOp::Pow => false,
            },
            _ => false,
        };
        moving[id] && !linear()
    })
}

/// [`Read::moving`]. True of a node that is not known.
fn moving(arena: &ExprArena, ways: &[Ways]) -> Vec<bool> {
    let mut all: Vec<bool> = Vec::with_capacity(arena.len());
    // A node stands after its operands.
    for id in 0..arena.len() {
        let own = match arena.get(ExprId(id)) {
            ExprNode::Variable { index, .. } => ways[*index] != SHUT,
            ExprNode::BinaryOp { left, right, .. } => all[left.0] || all[right.0],
            ExprNode::SumOver { terms } => terms.iter().any(|of| all[of.0]),
            node => operands(node).map_or(true, |of| of.iter().any(|of| all[of.0])),
        };
        all.push(own);
    }
    all
}

/// What `root` is a sum of, each with the number it is multiplied by: columns, numbers, and
/// whatever is no sum. `None` where a number is not finite, or divided by 0.
pub(crate) fn summands(arena: &ExprArena, root: ExprId) -> Option<Vec<(ExprId, Q)>> {
    let number = |id: ExprId| match arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::Parameter { value, .. } if value.len() == 1 => Some(value[0]),
        _ => None,
    };
    let mut left = vec![(root, Q::one())];
    let mut found = Vec::new();
    while let Some((id, by)) = left.pop() {
        match arena.get(id) {
            ExprNode::BinaryOp {
                op: op @ (BinOp::Add | BinOp::Sub),
                left: a,
                right: b,
            } => {
                let second = match op {
                    BinOp::Sub => -by.clone(),
                    _ => by.clone(),
                };
                left.extend([(*b, second), (*a, by)]);
            }
            ExprNode::BinaryOp {
                op: op @ (BinOp::Mul | BinOp::Div),
                left: a,
                right: b,
            } => match (number(*a), number(*b)) {
                (_, Some(v)) if *op == BinOp::Mul => left.push((*a, by * exact(v)?)),
                (_, Some(v)) if v != 0.0 => left.push((*a, by / exact(v)?)),
                (_, Some(_)) => return None,
                (Some(v), _) if *op == BinOp::Mul => left.push((*b, by * exact(v)?)),
                _ => found.push((id, by)),
            },
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => left.push((*operand, -by)),
            ExprNode::SumOver { terms } => {
                left.extend(terms.iter().rev().map(|&t| (t, by.clone())));
            }
            _ => found.push((id, by)),
        }
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole as repr;
    use crate::{solve, Expr, Model, SolveOptions, SolveStatus, Var};

    const OPEN: f64 = f64::INFINITY;

    /// The equations of a direction that `f(x, y, z)` changes along by a number times the step
    /// only, and that number.
    fn read(f: impl Fn([Var; 3]) -> Expr) -> Option<(usize, Line)> {
        let mut m = Model::new();
        let v = [(); 3].map(|()| m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap());
        m.set_objective(ObjectiveSense::Minimize, f(v)).unwrap();
        let moves = Moves::of(&repr(&m))?;
        Some((moves.still.len(), moves.goal))
    }

    fn line(all: &[(usize, i64)]) -> Line {
        let number = |v: i64| Q::from_integer(v.into());
        all.iter().map(|&(j, v)| (j, number(v))).collect()
    }

    #[test]
    fn what_a_polynomial_and_a_function_keep() {
        // `d_x = d_y`, once as the factor of `x` and once of `y`, and then it gains
        // `d_x + 2 d_z`.
        let own = read(|[x, y, z]| (x - y).pow(2.0) + x + 2.0 * z).unwrap();
        assert_eq!(own, (2, line(&[(0, 1), (2, 2)])));
        // Written out it is the same polynomial.
        let own = read(|[x, y, z]| x * x - 2.0 * x * y + y * y + x + 2.0 * z).unwrap();
        assert_eq!(own, (2, line(&[(0, 1), (2, 2)])));
        // The squares cancel.
        let own = read(|[x, y, z]| (x + y).pow(2.0) - x * x - y * y - 2.0 * x * y + z).unwrap();
        assert_eq!(own, (0, line(&[(2, 1)])));
        let own = read(|[x, y, z]| (x - y).sin() + (x - y).exp() * z).unwrap();
        assert_eq!(own.0, 2, "{own:?}"); // `d_x = d_y` and `d_z = 0`, which shuts `z`
                                         // Nothing moves.
        assert!(read(|[x, y, z]| x.pow(2.0) + y.exp() + z.sin()).is_none());
    }

    /// Columns with two bounds keep what they occur in as it is, and that is not read. MINLPLib
    /// faclay70 has 109,481 rows and one column that can move, and each look took a second.
    #[test]
    fn what_cannot_move_is_not_read() {
        let mut m = Model::new();
        let t = m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Continuous, 0.0, 1.0).unwrap());
        let held = || (x - y).pow(3.0) * x + (x * y).sin();
        m.add_constraint(0.0, 2.0 * t - held(), OPEN).unwrap();
        m.add_constraint(0.0, held(), OPEN).unwrap();
        m.add_constraint(0.0, held() + t * x, OPEN).unwrap();
        m.set_objective(ObjectiveSense::Minimize, t).unwrap();
        let model = repr(&m);
        let mut read = Read {
            model: &model,
            moving: moving(&model.arena, &[(true, true), SHUT, SHUT]),
            still: Vec::new(),
            seen: HashSet::new(),
            work: 0,
        };
        let gains = [0, 1].map(|i| read.gain(model.constraints[i].body).unwrap());
        assert_eq!(gains, [line(&[(0, 2)]), Line::new()]);
        assert_eq!((read.work, read.seen.len(), read.still.len()), (0, 0, 0));
        // `t x` changes with the point unless `t` stays.
        read.gain(model.constraints[2].body).unwrap();
        assert!(read.still.iter().any(|own| own.contains_key(&0)));
        assert!(bends(&model, |j| j == 0) && bends(&model, |j| j == 1));
        // `x` alone is curved, and then not the column that moves.
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap());
        m.add_constraint(0.0, 1.0 - (2.0 * y - x.exp()) / 3.0, OPEN)
            .unwrap();
        let model = repr(&m);
        assert!(bends(&model, |j| j == 0) && !bends(&model, |j| j == 1));
    }

    /// The linear program of the improving directions is unbounded if there is one.
    #[test]
    fn the_way_down() {
        let down = |rows: fn([Var; 2]) -> Expr| {
            let mut m = Model::new();
            let v = [(); 2].map(|()| m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap());
            let [x, y] = v;
            m.add_constraint(-OPEN, rows(v), 3.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, (x - y).pow(2.0) + x)
                .unwrap();
            let lp = Moves::of(&repr(&m))?.down()?;
            Some(solve(&lp, &SolveOptions::default()).unwrap().status)
        };
        assert_eq!(down(|[x, y]| x + y), Some(SolveStatus::Unbounded));
        assert_ne!(down(|[x, y]| -x - y), Some(SolveStatus::Unbounded));
        assert_ne!(down(|[x, y]| x * y), Some(SolveStatus::Unbounded));
    }

    /// A large model took 11 s where each look had 0.75 s: nothing asked for the time.
    #[test]
    fn reading_and_writing_end_in_time() {
        let mut m = Model::new();
        let [x, y] = [(); 2].map(|()| m.add_var(VarType::Continuous, -OPEN, OPEN).unwrap());
        m.add_constraint(-OPEN, x + y, 3.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, (x - y).pow(2.0) + x)
            .unwrap();
        let m = repr(&m);
        let moves = Moves::of(&m).unwrap();
        assert!(moves.down().is_some());
        {
            let _reading = poly::until(Some(discopt_core::clock::Instant::now()));
            assert!(Moves::of(&m).is_none() && moves.down().is_none());
        }
        assert!(moves.down().is_some());
        // Nor is a program written that no engine begins with in the time.
        let mut lp = Lines::new(&[(true, true); 2]);
        let row = line(&[(0, 1), (1, -3)]);
        let rows = (0..MAX_ENTRIES).take_while(|_| lp.row(&row, ConstraintSense::Le).is_some());
        assert_eq!(rows.count(), MAX_ENTRIES / 2);
    }
}
