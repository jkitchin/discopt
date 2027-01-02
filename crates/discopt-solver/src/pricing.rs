//! What branch and price can be told: [`DantzigWolfeOptions`], and the caller's own method
//! for the blocks, [`PricingOracle`] (#2610).
//!
//! After `discopt/decomposition/dantzig_wolfe/pricing.py` and `solver.py`. Other than there
//! an oracle reads a block once and keeps what it learned, and a claim it makes is also held
//! against the points known from elsewhere.

use crate::cases::Way;
use crate::{columns, Constr, Model, ModelError, Outcome, Var};
use discopt_core::clock::Instant;

/// How the multipliers of the next round are chosen. Every one of them gives a proven
/// bound; they differ in how many rounds it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Stabilization {
    /// Between those of the master and the best so far, as near to the best as the last
    /// slope says (Wentges 1997, Pessoa et al. 2018).
    #[default]
    Smoothing,
    /// Those of the master (Kelley 1960, Dantzig and Wolfe 1960).
    None,
    /// Half way from an inner point, which follows, to those of the master (Ben-Ameur and
    /// Neto 2007).
    InOut,
    /// Those of the master in a box around the best (Marsten, Hogan and Blankenship 1975).
    BoxStep,
    /// Nearest to the best among those that promise half of what the master does: a level
    /// bundle method (Lemaréchal, Nemirovskii and Nesterov 1995), with the largest distance,
    /// so that an LP finds them.
    Level,
    /// Steps along the slope (Polyak 1969), and those of the master when they get short.
    Subgradient,
}

/// Options of [`Model::solve_dantzig_wolfe_with`]. The default is
/// [`Model::solve_dantzig_wolfe`].
#[derive(Clone, Default)]
pub struct DantzigWolfeOptions<'a> {
    /// Methods for blocks, asked in this order before those of the crate.
    pub oracles: Vec<&'a dyn PricingOracle>,
    /// How the multipliers are chosen.
    pub stabilization: Stabilization,
    /// Solve every block an oracle answers for by the crate as well, and refuse the solve if
    /// the oracle claims more. For testing an oracle: it saves nothing then.
    pub audit: bool,
    /// Mixed-integer rounding, cover and clique cuts from the coupling rows at the root.
    pub cuts: bool,
    /// Try both values of each 0/1 variable of a block that is priced without a search, and
    /// fix those one value of which is no better than the best point.
    pub probing: bool,
    /// Look for a point at the root by taking one column after the other for good.
    pub diving: bool,
    /// Split nodes on how many blocks that are the same lie within a set of bounds
    /// (Vanderbeck 2011) before telling these blocks apart.
    pub bound_sets: bool,
    /// Where an oracle can list all points that may still matter, and there are at most this
    /// many of them, end a node by a choice among them (Baldacci, Christofides and Mingozzi
    /// 2008). 0 is never.
    pub enumerate: usize,
    /// After the root, solve what is left as a whole model, up to this many nodes, before
    /// splitting further. 0 is never.
    pub hand_over: usize,
}

impl std::fmt::Debug for DantzigWolfeOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DantzigWolfeOptions")
            .field("oracles", &self.oracles.len())
            .field("stabilization", &self.stabilization)
            .field("audit", &self.audit)
            .field("cuts", &self.cuts)
            .field("probing", &self.probing)
            .field("diving", &self.diving)
            .field("bound_sets", &self.bound_sets)
            .field("enumerate", &self.enumerate)
            .field("hand_over", &self.hand_over)
            .finish()
    }
}

/// A linear row `(lower, terms, upper)`; a term is the place of a variable in
/// [`PricingBlock::vars`] and its factor.
pub type BlockRow = (f64, Vec<(usize, f64)>, f64);

/// A block of the model, as it is before any branching.
#[derive(Debug)]
#[non_exhaustive]
pub struct PricingBlock {
    /// Its variables. Everything else about it names them by their place here.
    pub vars: Vec<Var>,
    /// Their bounds.
    pub lower: Vec<f64>,
    /// Their bounds.
    pub upper: Vec<f64>,
    /// Whether they are integer.
    pub integer: Vec<bool>,
    /// Whether the objective or a coupling constraint reads them.
    pub priced: Vec<bool>,
    /// Its linear constraints.
    pub rows: Vec<BlockRow>,
    /// How many constraints of it are not linear and not in `rows`.
    pub nonlinear: usize,
}

/// What branching and cuts add to a pricing problem. Lists hold places of 0/1 or integer
/// variables that are not negative.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Restriction {
    /// The two sums together are at most 1.
    Apart(Vec<usize>, Vec<usize>),
    /// The two sums are equal.
    Together(Vec<usize>, Vec<usize>),
    /// The number is added to the cost, and is not negative, if the three sums are 2 or
    /// more together. Each of them is at most 1 in any point that is of use.
    TwoOfThree([Vec<usize>; 3], f64),
    /// The number is added to the cost if every variable named is at least (`true`) or at
    /// most (`false`) the value with it.
    Within(Vec<(usize, bool, f64)>, f64),
}

/// Find the cheapest point of a block.
#[derive(Debug)]
#[non_exhaustive]
pub struct PricingProblem<'a> {
    /// The bounds of the variables here; they may be narrower than the block's.
    pub lower: &'a [f64],
    /// The bounds of the variables here.
    pub upper: &'a [f64],
    /// The factor of each variable in the cost.
    pub cost: &'a [f64],
    /// What else holds here.
    pub restrictions: &'a [Restriction],
    /// When the whole solve ends.
    pub deadline: Option<Instant>,
}

/// What a [`BlockPricer`] found.
#[derive(Clone, Debug, Default)]
pub struct PricingAnswer {
    /// Points of the block, the cheapest one among them if it is known. The solver checks
    /// each. Of one that is no point the integer values are kept and the rest is solved for;
    /// if that fails too the point is left out.
    pub points: Vec<Vec<f64>>,
    /// **No** point of the block that keeps the bounds and restrictions costs less than
    /// this; infinite if there is no point. `None` if nothing is proven, and then this
    /// round proves nothing.
    ///
    /// The bound of the solve rests on it. A claim above the cost of any point the solver
    /// knows of, from this oracle or from elsewhere, ends the solve with
    /// [`RefusalKind::Operator`](crate::RefusalKind::Operator), but a wrong claim about
    /// points nobody finds goes unseen; [`DantzigWolfeOptions::audit`] finds these too.
    /// Rounding in the sum of `cost` is the pricer's to allow for.
    pub bound: Option<f64>,
}

/// A caller's method for the blocks of a decomposition, such as a dynamic program.
///
/// ```
/// use discopt_solver::{
///     BlockPricer, DantzigWolfeOptions, Expr, Model, ObjectiveSense, PricingAnswer,
///     PricingBlock, PricingOracle, PricingProblem, VarType,
/// };
///
/// /// Blocks where one of a few 0/1 variables is chosen.
/// struct Choice;
/// struct Of(usize);
///
/// impl PricingOracle for Choice {
///     fn read(&self, b: &PricingBlock) -> Option<Box<dyn BlockPricer>> {
///         let all = |r: &(f64, Vec<(usize, f64)>, f64)| {
///             (r.0, r.2) == (1.0, 1.0) && r.1.iter().all(|t| t.1 == 1.0)
///                 && r.1.len() == b.vars.len()
///         };
///         let ends = b.lower.iter().all(|l| *l == 0.0) && b.integer.iter().all(|i| *i);
///         let one = b.nonlinear == 0 && b.rows.len() == 1 && all(&b.rows[0]) && ends;
///         one.then(|| Box::new(Of(b.vars.len())) as Box<dyn BlockPricer>)
///     }
/// }
///
/// impl BlockPricer for Of {
///     fn price(&mut self, p: &PricingProblem) -> Option<PricingAnswer> {
///         if !p.restrictions.is_empty() || p.lower.iter().any(|l| *l > 0.0) {
///             return None; // the crate solves it
///         }
///         let open = (0..self.0).filter(|&j| p.upper[j] >= 1.0);
///         let best = open.min_by(|&a, &b| p.cost[a].total_cmp(&p.cost[b]));
///         Some(match best {
///             None => PricingAnswer { points: vec![], bound: Some(f64::INFINITY) },
///             Some(best) => PricingAnswer {
///                 points: vec![(0..self.0).map(|j| f64::from(u8::from(j == best))).collect()],
///                 bound: Some(p.cost[best]),
///             },
///         })
///     }
/// }
///
/// let mut m = Model::new();
/// let (mut cost, mut load) = (Expr::from(0.0), Expr::from(0.0));
/// for k in 0..4 {
///     let x = [0, 1, 2].map(|_| m.add_var(VarType::Binary, 0.0, 1.0).unwrap());
///     m.add_constraint(1.0, x[0] + x[1] + x[2], 1.0)?;
///     cost += 3.0 * x[0] + (5.0 + k as f64) * x[1] + 9.0 * x[2];
///     load += 7.0 * x[0] + 4.0 * x[1] + 1.0 * x[2];
/// }
/// let load = m.add_constraint(f64::NEG_INFINITY, load, 16.0)?;
/// m.set_objective(ObjectiveSense::Minimize, cost)?;
/// let how = DantzigWolfeOptions { oracles: vec![&Choice], ..Default::default() };
/// let s = m.solve_dantzig_wolfe_with(&[load], &how)?;
/// assert!((s.objective.unwrap() - m.solve()?.objective.unwrap()).abs() < 1e-6);
/// # Ok::<(), discopt_solver::ModelError>(())
/// ```
pub trait PricingOracle: Sync {
    /// The method for this block, or `None` if it is not one of this oracle's. Asked once
    /// per solve and block; blocks that are the same count as one.
    ///
    /// The block is a set of points: all that keep its rows, bounds and integers. If the
    /// method would search fewer of them, say because it knows data that the rows do not
    /// hold, its bound is false for the model as it stands.
    fn read(&self, block: &PricingBlock) -> Option<Box<dyn BlockPricer>>;
}

/// What [`PricingOracle::read`] gives for one block.
pub trait BlockPricer {
    /// The cheapest point under these costs, or `None` to leave it to the crate, as for a
    /// [`Restriction`] the method does not know.
    fn price(&mut self, problem: &PricingProblem) -> Option<PricingAnswer>;

    /// All points that cost at most `limit`; of those with the same values in every
    /// variable that is `priced`, one is enough. `None` if they are more than `most` or
    /// cannot be listed. The bound of the solve rests on the list being whole, and nothing
    /// checks that; see [`DantzigWolfeOptions::enumerate`].
    fn list(&mut self, problem: &PricingProblem, limit: f64, most: usize) -> Option<Vec<Vec<f64>>> {
        let _ = (problem, limit, most);
        None
    }
}

/// How a solve is done, and the handle of each column, if it is the caller's.
pub(crate) struct How<'a> {
    pub(crate) options: &'a DantzigWolfeOptions<'a>,
    pub(crate) vars: Vec<Option<Var>>,
    /// Without it the root is all there is.
    pub(crate) branch: bool,
    /// For a look at the multipliers of a point.
    pub(crate) at: Option<At>,
}

/// The multipliers of the coupling rows at a good point, to be tried and no others: neither
/// column generation nor a search for points follows.
pub(crate) struct At {
    pub(crate) u: Vec<f64>,
    /// The absolute gap for each block.
    pub(crate) gap: f64,
}

impl<'a> How<'a> {
    /// For a look at the blocks of a model with `n` columns.
    pub(crate) fn plain(options: &'a DantzigWolfeOptions<'a>, n: usize) -> Self {
        How {
            options,
            vars: vec![None; n],
            branch: true,
            at: None,
        }
    }
}

impl Model {
    /// [`solve_dantzig_wolfe`](Self::solve_dantzig_wolfe) with options: a method of the
    /// caller for the blocks, other multipliers, cuts, probing, diving and other ways to
    /// split or end a node. None of them changes what the answer means.
    pub fn solve_dantzig_wolfe_with(
        &self,
        coupling: &[Constr],
        options: &DantzigWolfeOptions,
    ) -> Result<Outcome, ModelError> {
        self.priced(coupling, options, true)
    }

    /// [`solve_lagrangian`](Self::solve_lagrangian) with options, of which the
    /// stabilization, the oracles, the cuts and the diving concern the root.
    pub fn solve_lagrangian_with(
        &self,
        coupling: &[Constr],
        options: &DantzigWolfeOptions,
    ) -> Result<Outcome, ModelError> {
        self.priced(coupling, options, false)
    }

    pub(crate) fn priced(
        &self,
        coupling: &[Constr],
        options: &DantzigWolfeOptions,
        branch: bool,
    ) -> Result<Outcome, ModelError> {
        let slots = (coupling.iter())
            .map(|&c| self.row(c))
            .collect::<Result<Vec<usize>, _>>()?;
        self.solve_placed(Way::Bound, |model, opts, places| {
            let mut rows = std::collections::BTreeSet::new();
            let mut at = 0;
            for &slot in &places.order {
                let count = places.rows[slot].map_or(0, |r| r.1);
                if slots.contains(&slot) {
                    rows.extend(at..at + count);
                }
                at += count;
            }
            let var = |j: usize| {
                let slot = *places.columns.get(j)?;
                self.vars[slot]?;
                Some(Var {
                    model: self.id,
                    slot,
                })
            };
            let how = How {
                options,
                vars: (0..model.n_vars).map(var).collect(),
                branch,
                ..How::plain(options, 0)
            };
            columns::solve(model, opts, &rows, &how)
        })
    }
}
