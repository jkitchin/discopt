//! A linear program solved to a vertex, with what the simplex method knows of it (#3020): the
//! basis, the multipliers, the rays, and from the basis the [`Tableau`] and the [`Ranging`].

use crate::cases::Way;
use crate::linear::{solve_lp_from, Ending};
use crate::program::Program;
use crate::ranging::Ranging;
use crate::tableau::Tableau;
use crate::tasks::Multipliers;
use crate::{Constr, Model, ModelError, Outcome, SolveOptions, SolveStatus, Var, VarType};
use discopt_core::bnb::search_memory::RootBasis;
use discopt_core::clock::Instant;
use discopt_core::expr::ConstraintSense;
use discopt_core::lp::basis::{AT_LOWER, AT_UPPER, BASIC};
use std::collections::HashMap;
use std::sync::{Arc, PoisonError};
use std::time::Duration;

/// An entry of a ray that is smaller than this share of the largest is rounding.
const RAY_NOISE: f64 = 1e-9;

/// Where a variable or a constraint stands in a basis of a linear program.
///
/// A constraint stands where the value of its body does. In a basis as many variables and
/// constraints together are [`Basic`](Self::Basic) as there are constraints, and with the
/// others where they stand, the constraints as equations give the values of those.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BasisStatus {
    /// Its value follows from the others.
    Basic,
    /// At its lower bound or side. So is one whose two ends are the same.
    AtLower,
    /// At its upper bound or side.
    AtUpper,
    /// A variable without bounds that is not basic: it stands at 0.
    Free,
}

/// A basis of the linear program of a [`Model`].
#[derive(Clone, Debug, PartialEq)]
pub struct Basis {
    model: u64,
    by_variable: Vec<Option<BasisStatus>>,
    by_constraint: Vec<Option<BasisStatus>>,
}

impl Basis {
    /// Where `v` stands.
    pub fn variable(&self, v: Var) -> Result<BasisStatus, ModelError> {
        if v.model != self.model {
            return Err(ModelError::ForeignHandle);
        }
        let status = self.by_variable.get(v.slot);
        (*status.ok_or(ModelError::ForeignHandle)?).ok_or(ModelError::DeletedHandle)
    }

    /// Where `c` stands.
    pub fn constraint(&self, c: Constr) -> Result<BasisStatus, ModelError> {
        if c.model != self.model {
            return Err(ModelError::ForeignHandle);
        }
        let status = self.by_constraint.get(c.slot);
        (*status.ok_or(ModelError::ForeignHandle)?).ok_or(ModelError::DeletedHandle)
    }
}

/// A direction in which an unbounded linear program goes on for ever: from any feasible point,
/// every step along it is feasible, and the objective improves with the step. Where the costs tie
/// with the rows but for rounding, it does so in exact arithmetic, by less than `f64` may show.
#[derive(Clone, Debug)]
pub struct PrimalRay(Multipliers);

impl PrimalRay {
    /// How far `v` moves per step.
    pub fn value(&self, v: Var) -> Result<f64, ModelError> {
        self.0.reduced_cost(v)
    }
}

/// Multipliers of the constraints which prove that a linear program has no solution.
///
/// Multiply each constraint by its own, a positive one with the lower side and a negative one
/// with the upper side, and add them up. The sum is an inequality that no point within the
/// bounds of the variables keeps.
#[derive(Clone, Debug)]
pub struct DualRay(Multipliers);

impl DualRay {
    /// The multiplier of `c`.
    pub fn value(&self, c: Constr) -> Result<f64, ModelError> {
        self.0.dual(c)
    }
}

/// The answer of [`Model::solve_lp`].
#[derive(Clone, Debug)]
pub struct LpAnswer {
    /// The answer as [`Model::solve`] gives it.
    pub outcome: Outcome,
    /// Simplex pivots.
    pub pivots: usize,
    program: Arc<Program>,
    basis: Option<Basis>,
    multipliers: Option<Multipliers>,
    primal_ray: Option<PrimalRay>,
    dual_ray: Option<DualRay>,
}

impl LpAnswer {
    /// The optimal basis. [`Model::set_basis`] starts a solve from one.
    pub fn basis(&self) -> Option<&Basis> {
        self.basis.as_ref()
    }

    /// The multipliers of the optimal basis, as [`Model::multipliers`] says.
    pub fn multipliers(&self) -> Option<&Multipliers> {
        self.multipliers.as_ref()
    }

    /// For an unbounded model, a direction without an end.
    pub fn primal_ray(&self) -> Option<&PrimalRay> {
        self.primal_ray.as_ref()
    }

    /// For an infeasible model, the multipliers that prove it.
    pub fn dual_ray(&self) -> Option<&DualRay> {
        self.dual_ray.as_ref()
    }

    /// The optimal basis factorized, for solves with its matrix and for the simplex tableau.
    /// [`ModelError::NoBasis`] without an optimal basis.
    pub fn tableau(&self) -> Result<Tableau, ModelError> {
        let basis = self.known()?;
        Tableau::new(self.program.clone(), &self.statuses(basis))
    }

    /// How far each number of the model can move before the optimal basis is another one.
    /// [`ModelError::NoBasis`] without an optimal basis.
    pub fn ranging(&self) -> Result<Ranging, ModelError> {
        let basis = self.known()?;
        let values = self.outcome.values.as_ref().ok_or(ModelError::NoPoint)?;
        let value = |slot: &usize| values[*slot].expect("the variable was there");
        let x = self.program.vars.iter().map(value).collect();
        Ranging::new(self.tableau()?, self.statuses(basis), x)
    }

    fn known(&self) -> Result<&Basis, ModelError> {
        let none = || ModelError::NoBasis("the solve did not end on an optimal one".into());
        self.basis.as_ref().ok_or_else(none)
    }

    /// By column, then by row.
    fn statuses(&self, basis: &Basis) -> Vec<BasisStatus> {
        let variables = self.program.vars.iter().map(|&s| basis.by_variable[s]);
        let rows = self.program.rows.iter().map(|&s| basis.by_constraint[s]);
        let all = variables.chain(rows);
        all.map(|s| s.expect("it was there")).collect()
    }
}

/// What a solve of the lowered model ended on, by slot.
#[derive(Default)]
struct Found {
    pivots: usize,
    columns: HashMap<usize, i8>,
    /// Each row of a constraint, with its sense.
    rows: HashMap<usize, Vec<(ConstraintSense, i8)>>,
    duals: Option<Multipliers>,
    ray: Option<HashMap<usize, f64>>,
    farkas: Option<HashMap<usize, f64>>,
    kept: Option<RootBasis>,
}

impl Model {
    /// Begin the next solve of a linear model at a basis, in place of the last one that the
    /// model keeps: [`solve_lp`](Self::solve_lp), or the first linear program of
    /// [`solve`](Self::solve) if the model has integers.
    ///
    /// What is not named stands as in the slack basis, a variable at a bound and a constraint
    /// in the basis. So statuses kept from another model do, or from this one before an edit:
    /// where they are not those of a basis, the solver makes one of them. A start changes the
    /// way to the answer and nothing else. [`forget`](Self::forget) drops it.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
    /// let y = m.add_var(VarType::Continuous, 0.0, f64::INFINITY)?;
    /// let c = m.add_constraint(f64::NEG_INFINITY, x + 2.0 * y, 10.0)?;
    /// m.set_objective(ObjectiveSense::Maximize, x + y)?;
    /// let found = m.solve_lp()?;
    /// let basis = found.basis().expect("an optimum");
    /// let columns = [x, y].map(|v| (v, basis.variable(v).unwrap()));
    /// let rows = [(c, basis.constraint(c)?)];
    ///
    /// m.forget();
    /// m.set_basis(&columns, &rows)?;
    /// assert_eq!(m.solve_lp()?.pivots, 0);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn set_basis(
        &mut self,
        variables: &[(Var, BasisStatus)],
        constraints: &[(Constr, BasisStatus)],
    ) -> Result<(), ModelError> {
        let mut basis = RootBasis::default();
        for &(v, status) in variables {
            let name = self.column_name(self.var(v)?);
            let status = match status {
                BasisStatus::Basic => BASIC,
                BasisStatus::AtUpper => AT_UPPER,
                BasisStatus::AtLower | BasisStatus::Free => AT_LOWER,
            };
            basis.columns.insert(name, status);
        }
        for &(c, status) in constraints {
            let name = self.row_name(self.row(c)?);
            // One row per side: the constraint is at the one whose slack is at 0.
            let [lower, upper] = match status {
                BasisStatus::Basic | BasisStatus::Free => [BASIC, BASIC],
                BasisStatus::AtLower => [AT_LOWER, BASIC],
                BasisStatus::AtUpper => [BASIC, AT_LOWER],
            };
            let both = lower.min(upper);
            for (sense, status) in [
                (ConstraintSense::Ge, lower),
                (ConstraintSense::Le, upper),
                (ConstraintSense::Eq, both),
            ] {
                basis.rows.insert((name.clone(), sense as u8), status);
            }
        }
        self.keep_basis(basis);
        Ok(())
    }

    /// Solve a linear program by the simplex method, for more than its solution: the optimal
    /// basis, the rays, the tableau and the ranges are in the [`LpAnswer`].
    ///
    /// It starts from the basis that [`set_basis`](Self::set_basis) gave or the last solve
    /// left. A model with integers or anything that is not linear is refused
    /// ([`ModelError::NotLinear`]). Every answer is checked as those of [`solve`](Self::solve)
    /// are. Where one of the simplex method does not pass, as on a model with very large and
    /// very small numbers, the outcome is that of `solve` and there is nothing beside it.
    ///
    /// ```
    /// use discopt_solver::{BasisStatus, Model, ObjectiveSense, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
    /// let y = m.add_var(VarType::Continuous, 0.0, f64::INFINITY)?;
    /// let c = m.add_constraint(f64::NEG_INFINITY, x + 2.0 * y, 10.0)?;
    /// m.set_objective(ObjectiveSense::Maximize, x + y)?;
    /// let found = m.solve_lp()?;
    /// assert_eq!(found.outcome.value(y)?, 3.0);
    /// let basis = found.basis().expect("an optimum");
    /// assert_eq!(basis.variable(x)?, BasisStatus::AtUpper);
    /// assert_eq!(basis.variable(y)?, BasisStatus::Basic);
    /// assert_eq!(basis.constraint(c)?, BasisStatus::AtUpper);
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn solve_lp(&self) -> Result<LpAnswer, ModelError> {
        let program = Program::of(self)?;
        if let Some(j) = program.kind.iter().position(|k| *k != VarType::Continuous) {
            let what = format!("variable {} is an integer", program.vars[j]);
            return Err(ModelError::NotLinear(what));
        }
        let start = self.last_basis();
        let mut found = Found::default();
        let outcome = self.solve_placed(Way::Rows, |model, opts, places| {
            let begun = Instant::now();
            // The simplex method takes like terms together, which `solve` can do without.
            let solved = match crate::is_rounded(model) {
                true => None,
                false => solve_lp_from(model, opts, start.as_ref())?,
            };
            let Some((vertex, ending)) = solved else {
                let left = |t: Duration| t.saturating_sub(begun.elapsed());
                let time_limit = opts.time_limit.map(left);
                // `solve` would make its program and its checks before it looks at the clock.
                if time_limit == Some(Duration::ZERO) {
                    return Ok(crate::unstarted(model, opts));
                }
                let opts = SolveOptions {
                    time_limit,
                    ..opts.clone()
                };
                return crate::solve(model, &opts);
            };
            found.pivots = vertex.pivots;
            let Ending {
                columns,
                rows,
                ray,
                farkas,
                by_name,
            } = ending;
            let by_slot = |v: Vec<f64>| places.columns.iter().copied().zip(v).collect();
            found.kept = by_name;
            found.columns = places.columns.iter().copied().zip(columns).collect();
            found.ray = ray.map(by_slot);
            let senses = model.constraints.iter().map(|c| c.sense);
            let of_rows = |slot: usize| places.rows[slot].map_or(0, |r| r.1);
            let owner = places.order.iter();
            let owner = owner.flat_map(|&s| std::iter::repeat_n(s, of_rows(s)));
            for ((slot, sense), status) in owner.clone().zip(senses).zip(rows) {
                found.rows.entry(slot).or_default().push((sense, status));
            }
            found.farkas = farkas.map(|y| {
                let mut sums = HashMap::new();
                for (slot, y) in owner.zip(y) {
                    *sums.entry(slot).or_insert(0.0) += y;
                }
                sums
            });
            if vertex.solution.status == SolveStatus::Optimal {
                let own = |v: f64| if v == 0.0 { 0.0 } else { program.sign * v };
                let own = |v: Vec<f64>| v.into_iter().map(own).collect::<Vec<f64>>();
                let duals = self.by_slot(places, own(vertex.rows), own(vertex.reduced));
                found.duals = Some(duals);
            }
            Ok(vertex.solution)
        })?;
        if let Some(basis) = found.kept.take().filter(|_| self.keep_search) {
            self.keep_basis(basis);
        }
        let status = outcome.status;
        let n_vars = self.vars.len();
        let n_rows = self.constraints.len();
        let beside = |by_variable, by_constraint| Multipliers {
            model: self.id,
            by_constraint,
            by_variable,
        };
        let basis = (status == SolveStatus::Optimal && !found.columns.is_empty())
            .then(|| self.basis_of(&program, &found));
        let primal_ray = found.ray.filter(|_| status == SolveStatus::Unbounded);
        let primal_ray = primal_ray.map(|ray| {
            let mut by = vec![None; n_vars];
            program.vars.iter().for_each(|&s| by[s] = Some(ray[&s]));
            PrimalRay(beside(by, Vec::new()))
        });
        let farkas = match (status, found.farkas) {
            (SolveStatus::Infeasible, Some(y)) => {
                let y = |slot: &usize| y.get(slot).copied().unwrap_or(0.0);
                oriented(&program, program.rows.iter().map(y).collect())
            }
            (SolveStatus::Infeasible, None) => without_variables(&program),
            _ => None,
        };
        let dual_ray = farkas.map(|y| {
            let mut by = vec![None; n_rows];
            for (&slot, y) in program.rows.iter().zip(y) {
                by[slot] = Some(y);
            }
            DualRay(beside(Vec::new(), by))
        });
        Ok(LpAnswer {
            multipliers: found.duals.filter(|_| status == SolveStatus::Optimal),
            pivots: found.pivots,
            program: Arc::new(program),
            basis,
            primal_ray,
            dual_ray,
            outcome,
        })
    }

    fn basis_of(&self, program: &Program, found: &Found) -> Basis {
        let mut by_variable = vec![None; self.vars.len()];
        for (j, &slot) in program.vars.iter().enumerate() {
            let open = program.l[j].is_infinite() && program.u[j].is_infinite();
            by_variable[slot] = Some(match found.columns[&slot] {
                BASIC => BasisStatus::Basic,
                _ if open => BasisStatus::Free,
                AT_UPPER => BasisStatus::AtUpper,
                _ => BasisStatus::AtLower,
            });
        }
        let mut by_constraint = vec![None; self.constraints.len()];
        for &slot in &program.rows {
            // Of two rows with the same body one slack at least is basic.
            let rows = found.rows.get(&slot).map_or(&[][..], |r| r);
            let out = rows.iter().find(|r| r.1 != BASIC);
            by_constraint[slot] = Some(match out {
                None => BasisStatus::Basic,
                Some((ConstraintSense::Le, _)) => BasisStatus::AtUpper,
                Some(_) => BasisStatus::AtLower,
            });
        }
        Basis {
            model: self.id,
            by_variable,
            by_constraint,
        }
    }

    /// The basis for the next solve.
    fn last_basis(&self) -> Option<RootBasis> {
        let mut held = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
        let basis = held.as_ref()?.basis();
        // Without `keep_search` it is there because it was given, for one solve.
        if !self.keep_search {
            *held = None;
        }
        basis
    }

    fn keep_basis(&self, basis: RootBasis) {
        let mut memory = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
        memory.get_or_insert_default().keep_basis(basis);
    }
}

/// `y` with the sign with which it proves that `p` has no solution, and without rounding.
fn oriented(p: &Program, y: Vec<f64>) -> Option<Vec<f64>> {
    let most = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let clean = |v: &f64, sign: f64| match v.abs() <= RAY_NOISE * most {
        true => 0.0,
        false => sign * v,
    };
    let [one, other] = [1.0, -1.0].map(|s| y.iter().map(|v| clean(v, s)).collect::<Vec<_>>());
    let (a, b) = (missing(p, &one), missing(p, &other));
    match a.max(b) > 0.0 {
        true if a >= b => Some(one),
        true => Some(other),
        false => None,
    }
}

/// How much the sum of the constraints of `p`, each times its entry of `y`, asks for beyond
/// what the bounds of the variables allow.
fn missing(p: &Program, y: &[f64]) -> f64 {
    let end = |v: f64, lower: f64, upper: f64| match v {
        0.0 => 0.0,
        v if v > 0.0 => v * lower,
        v => v * upper,
    };
    let asked = (y.iter().enumerate()).map(|(i, &v)| end(v, p.lower[i], p.upper[i]));
    let most = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let allowed = (0..p.vars.len()).map(|j| {
        let v = p.priced(j, y);
        match v.abs() <= RAY_NOISE * most {
            // Only an open end tells this from 0.
            true if end(-v, p.l[j], p.u[j]).is_infinite() => 0.0,
            _ => end(-v, p.l[j], p.u[j]),
        }
    });
    let sum = asked.chain(allowed).sum::<f64>();
    if sum.is_nan() {
        f64::NEG_INFINITY
    } else {
        sum
    }
}

/// The proof by a constraint that reads no variable and that 0 does not keep.
fn without_variables(p: &Program) -> Option<Vec<f64>> {
    let mut read = vec![false; p.rows.len()];
    for j in 0..p.vars.len() {
        p.a.col(j).0.iter().for_each(|&i| read[i] = true);
    }
    let broken = |i: &usize| !read[*i] && (p.lower[*i] > 0.0 || p.upper[*i] < 0.0);
    let i = (0..p.rows.len()).find(broken)?;
    let mut y = vec![0.0; p.rows.len()];
    y[i] = if p.lower[i] > 0.0 { 1.0 } else { -1.0 };
    Some(y)
}
