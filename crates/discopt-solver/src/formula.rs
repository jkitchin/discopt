//! Logic over 0/1 variables, as linear rows and by propagation (#2610).
//!
//! What is left of a formula after its negations are pushed inwards is made of counts:
//! "all of" is a count of all, "one of" a count of at least 1. A count over variables is one
//! row. A part of a formula that is not a variable gets a 0/1 column, tied to it only in the
//! directions that the row above it reads (Plaisted and Greenbaum 1986), so the rows have a
//! solution over the caller's variables exactly where the formula is true.
//!
//! After `_logical_to_linear` in `_relax/gdp_reformulate.py`, which goes through clauses, and
//! `gdp/propagate.py`, which only evaluates: [`settle`] also derives the values that are left.

use crate::logic::Writer;
use crate::{Constr, Model, ModelError, Var};
use std::ops::{BitAnd, BitOr, BitXor, Not};

/// A formula over variables `V`.
#[derive(Clone, Debug)]
pub(crate) enum Node<V> {
    Is(V),
    Not(Box<Node<V>>),
    /// At least `least` and at most `most` of these.
    Count {
        least: usize,
        most: usize,
        of: Vec<Node<V>>,
    },
    /// Both or neither.
    Same(Box<Node<V>>, Box<Node<V>>),
}

/// No upper end of a count.
pub(crate) const ANY: usize = usize::MAX;

/// A statement that is true or false, over 0/1 variables; 1 is true.
///
/// It is built from [`Var`]s with `!`, `&`, `|`, `^` and the functions here, and put in a
/// model by [`Model::add_logic`].
///
/// ```
/// use discopt_solver::{Formula, Model, ObjectiveSense, VarType};
///
/// let mut m = Model::new();
/// let [a, b, c] = [0; 3].map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
/// m.add_logic(Formula::from(a).implies(b & !c))?;
/// m.add_logic(Formula::at_least(2, [a, b, c]))?;
/// m.set_objective(ObjectiveSense::Maximize, 3.0 * a + b + 2.5 * c)?;
/// assert_eq!(m.solve()?.objective, Some(4.0)); // a and b
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Formula(pub(crate) Node<Var>);

impl From<Var> for Formula {
    fn from(v: Var) -> Self {
        Formula(Node::Is(v))
    }
}

impl Formula {
    fn count<F: Into<Formula>>(
        least: usize,
        most: usize,
        of: impl IntoIterator<Item = F>,
    ) -> Formula {
        let of = of.into_iter().map(|f| f.into().0).collect();
        Formula(Node::Count { least, most, of })
    }

    /// At least `k` of them are true.
    pub fn at_least<F: Into<Formula>>(k: usize, of: impl IntoIterator<Item = F>) -> Formula {
        Formula::count(k, ANY, of)
    }

    /// At most `k` of them are true.
    pub fn at_most<F: Into<Formula>>(k: usize, of: impl IntoIterator<Item = F>) -> Formula {
        Formula::count(0, k, of)
    }

    /// Exactly `k` of them are true.
    pub fn exactly<F: Into<Formula>>(k: usize, of: impl IntoIterator<Item = F>) -> Formula {
        Formula::count(k, k, of)
    }

    /// All of them are true; so it is where there are none.
    pub fn all<F: Into<Formula>>(of: impl IntoIterator<Item = F>) -> Formula {
        let of: Vec<F> = of.into_iter().collect();
        Formula::count(of.len(), ANY, of)
    }

    /// One of them is true, or more.
    pub fn any<F: Into<Formula>>(of: impl IntoIterator<Item = F>) -> Formula {
        Formula::count(1, ANY, of)
    }

    /// `other` is true where this is.
    pub fn implies(self, other: impl Into<Formula>) -> Formula {
        !self | other
    }

    /// Both are true or both are false.
    pub fn equivalent(self, other: impl Into<Formula>) -> Formula {
        Formula(Node::Same(Box::new(self.0), Box::new(other.into().0)))
    }
}

impl Not for Formula {
    type Output = Formula;
    fn not(self) -> Formula {
        Formula(match self.0 {
            Node::Not(inner) => *inner,
            other => Node::Not(Box::new(other)),
        })
    }
}

impl Not for Var {
    type Output = Formula;
    fn not(self) -> Formula {
        !Formula::from(self)
    }
}

/// `a & b & c` is one list and not a nest; the same for `|`.
fn joined(left: Formula, right: Formula, all: bool) -> Formula {
    let mut list = match left.0 {
        Node::Count { least, most, of }
            if most == ANY && of.len() > 1 && least == if all { of.len() } else { 1 } =>
        {
            of
        }
        other => vec![other],
    };
    list.push(right.0);
    Formula(Node::Count {
        least: if all { list.len() } else { 1 },
        most: ANY,
        of: list,
    })
}

macro_rules! connectives {
    ($($trait:ident $method:ident $by:expr;)*) => {$(
        impl<R: Into<Formula>> $trait<R> for Formula {
            type Output = Formula;
            fn $method(self, right: R) -> Formula {
                $by(self, right.into())
            }
        }
        impl<R: Into<Formula>> $trait<R> for Var {
            type Output = Formula;
            fn $method(self, right: R) -> Formula {
                $by(self.into(), right.into())
            }
        }
    )*};
}

connectives! {
    BitAnd bitand |a, b| joined(a, b, true);
    BitOr bitor |a, b| joined(a, b, false);
    BitXor bitxor |a: Formula, b: Formula| !a.equivalent(b);
}

impl Model {
    /// Add "`formula` is true", over 0/1 variables. It is solved as linear rows, with a 0/1
    /// column for a part inside another one where it takes that, and the methods for
    /// disjunctions derive from it which cases go together, by way of their
    /// [names](crate::Case::named).
    pub fn add_logic(&mut self, formula: impl Into<Formula>) -> Result<Constr, ModelError> {
        self.push_formula(formula.into())
    }
}

impl<V> Node<V> {
    /// The same formula over other names of its variables.
    pub(crate) fn map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<Node<W>, E> {
        Ok(match self {
            Node::Is(v) => Node::Is(f(v)?),
            Node::Not(a) => Node::Not(Box::new(a.map(f)?)),
            Node::Same(a, b) => Node::Same(Box::new(a.map(f)?), Box::new(b.map(f)?)),
            Node::Count { least, most, of } => Node::Count {
                least: *least,
                most: *most,
                of: of.iter().map(|a| a.map(f)).collect::<Result<_, _>>()?,
            },
        })
    }

    /// Whether some variable is one that `is` picks.
    pub(crate) fn reads(&self, is: &impl Fn(&V) -> bool) -> bool {
        match self {
            Node::Is(v) => is(v),
            Node::Not(a) => a.reads(is),
            Node::Same(a, b) => a.reads(is) || b.reads(is),
            Node::Count { of, .. } => of.iter().any(|a| a.reads(is)),
        }
    }
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

/// The true ones and the open ones of a count.
fn counted(of: &[Node<usize>], known: &[Option<bool>]) -> (usize, usize) {
    of.iter().fold((0, 0), |(t, u), a| match truth(a, known) {
        Some(true) => (t + 1, u),
        Some(false) => (t, u),
        None => (t, u + 1),
    })
}

/// What the values that are known say about a formula (Kleene 1952): `None` is "either".
pub(crate) fn truth(node: &Node<usize>, known: &[Option<bool>]) -> Option<bool> {
    match node {
        Node::Is(j) => known[*j],
        Node::Not(a) => truth(a, known).map(|v| !v),
        Node::Same(a, b) => Some(truth(a, known)? == truth(b, known)?),
        Node::Count { least, most, of } => {
            let (t, u) = counted(of, known);
            if t > *most || t + u < *least {
                Some(false)
            } else {
                (t >= *least && t + u <= *most).then_some(true)
            }
        }
    }
}

/// Write to `known` what follows from `node` being `value`; false if it cannot be.
fn force(node: &Node<usize>, value: bool, known: &mut [Option<bool>]) -> bool {
    match node {
        Node::Is(j) => *known[*j].get_or_insert(value) == value,
        Node::Not(a) => force(a, !value, known),
        Node::Same(a, b) => {
            if let Some(v) = truth(a, known) {
                return force(b, v == value, known);
            }
            truth(b, known).is_none_or(|v| force(a, v == value, known))
        }
        Node::Count { least, most, of } => {
            let (t, u) = counted(of, known);
            // The least and the largest count that is allowed, given what can be reached.
            let (lo, hi) = match value {
                true => (*least, *most),
                false if t + u <= *most => match least.checked_sub(1) {
                    Some(below) => (0, below),
                    None => return false,
                },
                false if t >= *least => (*most + 1, ANY),
                false => return true,
            };
            if t > hi || t + u < lo {
                return false;
            }
            let all = if t == hi {
                false
            } else if t + u == lo {
                true
            } else {
                return true;
            };
            let open: Vec<_> = of.iter().filter(|a| truth(a, known).is_none()).collect();
            open.into_iter().all(|a| force(a, all, known))
        }
    }
}

/// Write to `known` what follows from all of `formulas`; false if they cannot all be true.
pub(crate) fn settle(formulas: &[&Node<usize>], known: &mut [Option<bool>]) -> bool {
    loop {
        let before = known.iter().flatten().count();
        if !formulas.iter().all(|f| force(f, true, known)) {
            return false;
        }
        if known.iter().flatten().count() == before {
            // A variable may occur twice: `force` looks at one occurrence at a time.
            return formulas.iter().all(|f| truth(f, known) != Some(false));
        }
    }
}

// ---------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------

/// `constant + by * column`, which is 0 or 1.
#[derive(Clone, Copy)]
struct Literal {
    constant: f64,
    on: Option<(usize, f64)>,
}

impl Literal {
    fn fixed(value: bool) -> Self {
        Literal {
            constant: f64::from(u8::from(value)),
            on: None,
        }
    }

    fn of(column: usize) -> Self {
        Literal {
            constant: 0.0,
            on: Some((column, 1.0)),
        }
    }

    fn not(self) -> Self {
        Literal {
            constant: 1.0 - self.constant,
            on: self.on.map(|(j, a)| (j, -a)),
        }
    }
}

/// What a literal says of the formula it stands for.
#[derive(Clone, Copy, PartialEq)]
enum Tie {
    /// The formula is true where the literal is 1.
    Under,
    /// The literal is 1 where the formula is true.
    Over,
    Both,
}

impl Tie {
    fn flipped(self) -> Self {
        match self {
            Tie::Under => Tie::Over,
            Tie::Over => Tie::Under,
            Tie::Both => Tie::Both,
        }
    }
}

/// `lower <= sum of a * literal <= upper`
fn row(w: &mut Writer, of: &[(f64, Literal)], lower: f64, upper: f64, name: &str) {
    let constant: f64 = of.iter().map(|(a, l)| a * l.constant).sum();
    let mut terms: Vec<(usize, f64)> = Vec::new();
    for (a, l) in of {
        if let Some((j, b)) = l.on {
            match terms.iter_mut().find(|t| t.0 == j) {
                Some(t) => t.1 += a * b,
                None => terms.push((j, a * b)),
            }
        }
    }
    terms.retain(|t| t.1 != 0.0);
    w.row(&terms, lower - constant, upper - constant, name);
}

/// A literal for "at least `k` of `of`", whose own literals have the same tie.
fn at_least(w: &mut Writer, k: usize, mut of: Vec<Literal>, tie: Tie, name: &str) -> Literal {
    let known = of.iter().filter(|l| l.on.is_none() && l.constant == 1.0);
    let k = k.saturating_sub(known.count());
    of.retain(|l| l.on.is_some());
    let n = of.len();
    if k == 0 || k > n {
        return Literal::fixed(k == 0);
    }
    if n == 1 {
        return of[0];
    }
    let all = Literal::of(w.binary(format!("{name}, a part"), 0.0));
    let sum: Vec<(f64, Literal)> = of.iter().map(|&l| (1.0, l)).collect();
    let below = f64::NEG_INFINITY;
    if tie != Tie::Over {
        if k == n {
            for &l in &of {
                row(w, &[(1.0, all), (-1.0, l)], below, 0.0, name);
            }
        } else {
            let with = [&sum[..], &[(-(k as f64), all)]].concat();
            row(w, &with, 0.0, f64::INFINITY, name);
        }
    }
    if tie != Tie::Under {
        if k == 1 {
            for &l in &of {
                row(w, &[(1.0, l), (-1.0, all)], below, 0.0, name);
            }
        } else {
            let with = [&sum[..], &[(-((n - k + 1) as f64), all)]].concat();
            row(w, &with, below, k as f64 - 1.0, name);
        }
    }
    all
}

/// A literal for `node`, with the rows that tie it.
fn literal(w: &mut Writer, node: &Node<usize>, tie: Tie, name: &str) -> Literal {
    match node {
        Node::Is(j) => Literal::of(*j),
        Node::Not(a) => literal(w, a, tie.flipped(), name).not(),
        Node::Same(a, b) => {
            let [a, b] = [a, b].map(|n| literal(w, n, Tie::Both, name));
            match (a.on, b.on) {
                (None, _) => return if a.constant == 1.0 { b } else { b.not() },
                (_, None) => return if b.constant == 1.0 { a } else { a.not() },
                _ => {}
            }
            let same = Literal::of(w.binary(format!("{name}, a part"), 0.0));
            let below = f64::NEG_INFINITY;
            if tie != Tie::Over {
                for s in [1.0, -1.0] {
                    row(w, &[(s, a), (-s, b), (1.0, same)], below, 1.0, name);
                }
            }
            if tie != Tie::Under {
                row(
                    w,
                    &[(1.0, a), (1.0, b), (1.0, same)],
                    1.0,
                    f64::INFINITY,
                    name,
                );
                row(w, &[(1.0, a), (1.0, b), (-1.0, same)], below, 1.0, name);
            }
            same
        }
        Node::Count { least, most, of } => {
            let mut ends = Vec::new();
            if *least > 0 {
                let own = of.iter().map(|n| literal(w, n, tie, name)).collect();
                ends.push(at_least(w, *least, own, tie, name));
            }
            if *most < of.len() {
                let tie = tie.flipped();
                let own = of.iter().map(|n| literal(w, n, tie, name)).collect();
                ends.push(at_least(w, most + 1, own, tie, name).not());
            }
            at_least(w, ends.len(), ends, tie, name)
        }
    }
}

/// Rows for "`node` is `value`".
pub(crate) fn write(w: &mut Writer, node: &Node<usize>, value: bool, name: &str) {
    match node {
        Node::Is(j) => {
            let v = f64::from(u8::from(value));
            w.row(&[(*j, 1.0)], v, v, name);
        }
        Node::Not(a) => write(w, a, !value, name),
        Node::Same(a, b) => {
            let [a, b] = [a, b].map(|n| literal(w, n, Tie::Both, name));
            match value {
                true => row(w, &[(1.0, a), (-1.0, b)], 0.0, 0.0, name),
                false => row(w, &[(1.0, a), (1.0, b)], 1.0, 1.0, name),
            }
        }
        Node::Count { least, most, of } => {
            let (lower, upper) = (*least > 0, *most < of.len());
            match (value, lower, upper) {
                (true, true, false) if *least == of.len() => {
                    of.iter().for_each(|a| write(w, a, true, name));
                }
                (true, false, true) if *most == 0 => {
                    of.iter().for_each(|a| write(w, a, false, name));
                }
                (true, false, false) => {}
                (true, ..) => {
                    let tie = match (lower, upper) {
                        (true, false) => Tie::Under,
                        (false, _) => Tie::Over,
                        _ => Tie::Both,
                    };
                    let sum: Vec<_> = (of.iter())
                        .map(|n| (1.0, literal(w, n, tie, name)))
                        .collect();
                    let least = if lower {
                        *least as f64
                    } else {
                        f64::NEG_INFINITY
                    };
                    let most = if upper { *most as f64 } else { f64::INFINITY };
                    row(w, &sum, least, most, name);
                }
                // The other counts: below, above, or either.
                (false, ..) => {
                    let mut sum = Vec::new();
                    let ends = [
                        (lower, 0, least.saturating_sub(1)),
                        (upper, most.saturating_add(1), ANY),
                    ];
                    let count = ends.iter().filter(|e| e.0).count();
                    for (_, least, most) in ends.into_iter().filter(|e| e.0) {
                        let of = of.clone();
                        let end = Node::Count { least, most, of };
                        if count == 1 {
                            return write(w, &end, true, name);
                        }
                        sum.push((1.0, literal(w, &end, Tie::Under, name)));
                    }
                    row(w, &sum, 1.0, f64::INFINITY, name);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use discopt_core::expr::{ConstraintSense, ExprId, ExprNode, ModelRepr, ObjectiveSense};

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }

        fn node(&mut self, depth: usize) -> Node<usize> {
            match self.below(if depth == 0 { 1 } else { 6 }) {
                0 => Node::Is(self.below(4)),
                1 => Node::Not(Box::new(self.node(depth - 1))),
                2 => Node::Same(
                    Box::new(self.node(depth - 1)),
                    Box::new(self.node(depth - 1)),
                ),
                _ => {
                    let n = self.below(4);
                    let (a, b) = (self.below(n + 2), self.below(n + 2));
                    let most = if self.below(2) == 0 { ANY } else { a.max(b) };
                    Node::Count {
                        least: a.min(b),
                        most,
                        of: (0..n).map(|_| self.node(depth - 1)).collect(),
                    }
                }
            }
        }
    }

    fn empty() -> Writer {
        let mut w = Writer::new(ModelRepr {
            arena: Default::default(),
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![],
            n_vars: 0,
        });
        w.model.objective = w.model.arena.add(ExprNode::Constant(0.0));
        for j in 0..4 {
            w.binary(format!("z{j}"), 0.0);
        }
        w
    }

    /// Whether some values of the columns past the first four keep all rows.
    fn completes(model: &ModelRepr, point: usize) -> bool {
        let n = model.n_vars;
        (0..1usize << (n - 4)).any(|rest| {
            let all = point | rest << 4;
            let x: Vec<f64> = (0..n).map(|j| ((all >> j) & 1) as f64).collect();
            model.constraints.iter().all(|c| {
                let v = model.arena.evaluate(c.body, &x);
                match c.sense {
                    ConstraintSense::Le => v <= c.rhs,
                    ConstraintSense::Ge => v >= c.rhs,
                    ConstraintSense::Eq => v == c.rhs,
                }
            })
        })
    }

    /// Rows and propagation of random formulas against all values of their variables.
    #[test]
    fn rows_and_propagation_agree_with_a_table() {
        let mut r = Random(7);
        let (mut compared, mut derived, mut refuted, mut nested) = (0, 0, 0, 0);
        for _ in 0..600 {
            let node = r.node(3);
            let mut w = empty();
            write(&mut w, &node, true, "f");
            if w.model.n_vars > 16 {
                continue;
            }
            nested += usize::from(w.model.n_vars > 4);
            let table: Vec<bool> = (0..16)
                .map(|p| {
                    let known: Vec<_> = (0..4).map(|j| Some((p >> j) & 1 == 1)).collect();
                    truth(&node, &known).expect("all are known")
                })
                .collect();
            for (p, &t) in table.iter().enumerate() {
                assert_eq!(completes(&w.model, p), t, "{node:?} at {p}");
                compared += 1;
            }
            // From some values, only what every completion has.
            let given: Vec<Option<bool>> = (0..4)
                .map(|_| [None, Some(false), Some(true)][r.below(3)])
                .collect();
            let fits = |p: &usize, known: &[Option<bool>]| {
                (0..4).all(|j| known[j].is_none_or(|v| v == ((p >> j) & 1 == 1)))
            };
            let left: Vec<usize> = (0..16).filter(|p| table[*p] && fits(p, &given)).collect();
            if let Some(v) = truth(&node, &given) {
                assert!((0..16).filter(|p| fits(p, &given)).all(|p| table[p] == v));
            }
            let mut known = given.clone();
            if settle(&[&node], &mut known) {
                assert!(left.iter().all(|p| fits(p, &known)), "{node:?} {given:?}");
                derived += known.iter().flatten().count() - given.iter().flatten().count();
            } else {
                assert!(left.is_empty(), "{node:?} {given:?}");
                refuted += 1;
            }
        }
        assert!(compared > 8000 && nested > 100, "{compared} {nested}");
        assert!(derived > 50 && refuted > 50, "{derived} {refuted}");
    }
}
