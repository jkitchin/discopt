//! The calls for a caller who thinks in matrices (#3020), against the definitions: a basis by its
//! values, a tableau by its equations, a range by solving again at and beyond its ends, a ray by
//! walking along it, a presolved model by its optimum, and several objectives by enumeration.

use discopt_solver::{
    Basis, BasisStatus, Compressed, Constr, Expr, LpAnswer, Member, Model, ModelArrays, ModelError,
    Objective, ObjectiveSense, Range, SolveStatus, Var, VarType,
};

const INF: f64 = f64::INFINITY;

fn near(a: f64, b: f64, tol: f64) -> bool {
    a == b || (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

/// Numbers by an xorshift.
struct Dice(u64);

impl Dice {
    fn up_to(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
    fn within(&mut self, lo: i32, hi: i32) -> f64 {
        f64::from(lo) + self.up_to((hi - lo + 1) as usize) as f64
    }
    /// A number that is seldom the sum of others.
    fn odd(&mut self, lo: i32, hi: i32) -> f64 {
        self.within(lo, hi) + self.up_to(1000) as f64 / 1024.0
    }
}

/// A constraint: its terms, the constant of its body, and its sides.
type Row = (Constr, Vec<(Var, f64)>, f64, f64, f64);
type Statuses = (Vec<(Var, BasisStatus)>, Vec<(Constr, BasisStatus)>);

/// A linear program in the numbers it was made of.
struct Lp {
    m: Model,
    vars: Vec<(Var, f64, f64)>,
    rows: Vec<Row>,
    costs: Vec<f64>,
    constant: f64,
    sense: ObjectiveSense,
}

impl Lp {
    /// `odd` numbers make a vertex that no other bound passes through.
    fn random(dice: &mut Dice, odd: bool) -> Lp {
        let mut m = Model::new();
        let number = |dice: &mut Dice, lo, hi| match odd {
            true => dice.odd(lo, hi),
            false => dice.within(lo, hi),
        };
        let gone = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
        let vars: Vec<(Var, f64, f64)> = (0..2 + dice.up_to(7))
            .map(|_| {
                let lo = number(dice, -4, 2);
                let (lo, hi) = match dice.up_to(8) {
                    0 => (-INF, INF),
                    1 => (-INF, lo),
                    2 | 3 => (lo, INF),
                    4 => (lo, lo),
                    _ => (lo, lo + number(dice, 1, 7)),
                };
                (m.add_var(VarType::Continuous, lo, hi).unwrap(), lo, hi)
            })
            .collect();
        m.delete_var(gone).unwrap();
        // Most programs are made around a point, so that they have a solution.
        let around: Option<Vec<f64>> = (dice.up_to(4) > 0).then(|| {
            let inside = |&(_, lo, hi): &(Var, f64, f64)| dice.within(-4, 4).max(lo).min(hi);
            vars.iter().map(inside).collect()
        });
        let mut rows = Vec::new();
        for _ in 0..1 + dice.up_to(6) {
            let mut terms = Vec::new();
            for &(v, ..) in &vars {
                if dice.up_to(5) < 3 {
                    terms.push((v, number(dice, -4, 4)));
                }
            }
            let side = match &around {
                None => number(dice, -8, 12),
                Some(x) => {
                    let at = |v: Var| x[vars.iter().position(|w| w.0 == v).unwrap()];
                    let own = terms.iter().map(|&(v, a)| a * at(v)).sum::<f64>();
                    own + [0.0, -number(dice, 0, 4)][dice.up_to(2)]
                }
            };
            let (lo, hi) = match dice.up_to(7) {
                0 => (side, side),
                1 | 2 => (side, INF),
                3 | 4 if around.is_some() => (-INF, side + 5.0),
                3 | 4 => (-INF, side),
                5 if dice.up_to(4) == 0 => (-INF, INF),
                _ => (side, side + number(dice, 1, 9)),
            };
            let constant = if dice.up_to(3) == 0 { 2.5 } else { 0.0 };
            let (lo, hi) = (lo + constant, hi + constant);
            let body: Expr = terms.iter().map(|&(v, a)| a * v).sum::<Expr>() + constant;
            let c = m.add_constraint(lo, body, hi).unwrap();
            rows.push((c, terms, constant, lo, hi));
        }
        let sense = match dice.up_to(2) {
            0 => ObjectiveSense::Minimize,
            _ => ObjectiveSense::Maximize,
        };
        let costs = vars.iter().map(|_| number(dice, -5, 5)).collect();
        let mut lp = Lp {
            m,
            vars,
            rows,
            costs,
            constant: 7.0,
            sense,
        };
        lp.set_costs();
        lp
    }

    fn set_costs(&mut self) {
        let terms = self.vars.iter().zip(&self.costs).map(|(v, c)| *c * v.0);
        let body = terms.sum::<Expr>() + self.constant;
        self.m.set_objective(self.sense, body).unwrap();
    }

    fn body(&self, row: usize, at: impl Fn(Var) -> f64) -> f64 {
        let (_, terms, constant, ..) = &self.rows[row];
        constant + terms.iter().map(|&(v, a)| a * at(v)).sum::<f64>()
    }

    /// The statuses of `basis`, as `set_basis` takes them.
    fn given(&self, basis: &Basis) -> Statuses {
        let vars = self
            .vars
            .iter()
            .map(|v| (v.0, basis.variable(v.0).unwrap()));
        let rows = self
            .rows
            .iter()
            .map(|r| (r.0, basis.constraint(r.0).unwrap()));
        (vars.collect(), rows.collect())
    }

    /// Solve from `basis`, and whether that was the optimal one at once.
    fn again(&mut self, basis: &Basis) -> (LpAnswer, bool) {
        let (vars, rows) = self.given(basis);
        self.m.forget();
        self.m.set_basis(&vars, &rows).unwrap();
        let found = self.m.solve_lp().unwrap();
        let same = found.basis().is_some_and(|b| self.given(b) == (vars, rows));
        (found, same)
    }
}

/// Every optimal basis has a member per constraint, everything else at the end it says, the
/// solution of its equations is the point, and a solve from it takes no pivot.
#[test]
fn a_basis_gives_back_its_vertex() {
    let mut dice = Dice(0x3020);
    let (mut optimal, mut free, mut pivots, mut cold) = (0, 0, 0, 0);
    for _ in 0..1500 {
        let mut lp = Lp::random(&mut dice, false);
        let found = lp.m.solve_lp().unwrap();
        let Some(basis) = found.basis().cloned() else {
            assert_ne!(found.outcome.status, SolveStatus::Optimal);
            continue;
        };
        optimal += 1;
        cold += found.pivots;
        let x = |v: Var| found.outcome.value(v).unwrap();
        let mut basic = 0;
        let mut check = |status, value: f64, lo: f64, hi: f64| match status {
            BasisStatus::Basic => basic += 1,
            BasisStatus::AtLower => assert!(near(value, lo, 1e-7), "{value} {lo}"),
            BasisStatus::AtUpper => assert!(near(value, hi, 1e-7), "{value} {hi}"),
            BasisStatus::Free => {
                assert_eq!((lo, hi, value), (-INF, INF, 0.0));
                free += 1;
            }
        };
        for &(v, lo, hi) in &lp.vars {
            check(basis.variable(v).unwrap(), x(v), lo, hi);
        }
        for (k, row) in lp.rows.iter().enumerate() {
            check(
                basis.constraint(row.0).unwrap(),
                lp.body(k, x),
                row.3,
                row.4,
            );
        }
        assert_eq!(basic, lp.rows.len());

        let t = found.tableau().unwrap();
        assert_eq!(t.basic().len(), basic);
        // Everything that is not basic, on the right-hand side.
        let mut rhs: Vec<f64> = vec![0.0; lp.rows.len()];
        for (k, row) in lp.rows.iter().enumerate() {
            rhs[k] = -row.1.iter().map(|&(v, a)| a * x(v)).sum::<f64>();
            for &(v, a) in &row.1 {
                if basis.variable(v).unwrap() == BasisStatus::Basic {
                    rhs[k] += a * x(v);
                }
            }
            if basis.constraint(row.0).unwrap() != BasisStatus::Basic {
                rhs[k] += lp.body(k, x) - row.2;
            }
        }
        let rhs: Vec<_> = lp.rows.iter().zip(rhs).map(|(r, v)| (r.0, v)).collect();
        for (member, v) in t.basic().iter().zip(t.solve(&rhs).unwrap()) {
            let own = match *member {
                Member::Variable(v) => x(v),
                Member::Constraint(c) => {
                    let k = lp.rows.iter().position(|r| r.0 == c).unwrap();
                    lp.rows[k].2 - lp.body(k, x)
                }
            };
            assert!(near(v, own, 1e-6), "{member:?}: {v} {own}");
        }

        let (again, _) = lp.again(&basis);
        assert_eq!(again.outcome.status, SolveStatus::Optimal);
        assert!(near(
            again.outcome.objective.unwrap(),
            found.outcome.objective.unwrap(),
            1e-7
        ));
        pivots += again.pivots;
    }
    println!("{optimal} optimal, {free} free, {cold} pivots and {pivots} from the basis");
    assert!(optimal > 700 && free > 5);
    assert!(100 * pivots <= cold, "{pivots} of {cold}");
}

/// The rows and columns of the tableau are those of the inverse times the matrix, and the
/// multipliers are the costs of the basis times the inverse.
#[test]
fn a_tableau_is_the_inverse_times_the_matrix() {
    let mut dice = Dice(0x7ab);
    let mut entries = 0;
    for _ in 0..600 {
        let lp = Lp::random(&mut dice, true);
        let found = lp.m.solve_lp().unwrap();
        let Ok(t) = found.tableau() else { continue };
        let row_of = |c: Constr| lp.rows.iter().position(|r| r.0 == c).unwrap();
        let coefficient = |i: usize, v: Var| {
            let terms = lp.rows[i].1.iter().filter(|t| t.0 == v);
            terms.map(|t| t.1).sum::<f64>()
        };
        let m = lp.rows.len();
        // The column of a member, by constraint.
        let column = |member: Member| -> Vec<f64> {
            (0..m)
                .map(|i| match member {
                    Member::Variable(v) => coefficient(i, v),
                    Member::Constraint(c) => f64::from(u8::from(row_of(c) == i)),
                })
                .collect()
        };
        let dense = |entries: Vec<(Constr, f64)>| {
            let mut out = vec![0.0; m];
            entries.iter().for_each(|&(c, v)| out[row_of(c)] = v);
            out
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let inverse: Vec<Vec<f64>> = (0..m).map(|k| dense(t.inverse_row(k).unwrap())).collect();
        for (k, row) in inverse.iter().enumerate() {
            for (l, &member) in t.basic().iter().enumerate() {
                let unit = f64::from(u8::from(k == l));
                assert!(near(dot(row, &column(member)), unit, 1e-7));
            }
            let by_variable = t.row(k).unwrap();
            for &(v, ..) in &lp.vars {
                let own = dot(row, &column(Member::Variable(v)));
                let entry = by_variable.iter().find(|e| e.0 == v).map_or(0.0, |e| e.1);
                assert!(near(entry, own, 1e-6), "{entry} {own}");
                assert!(near(t.column(v).unwrap()[k], own, 1e-6));
                entries += 1;
            }
        }
        for (i, r) in lp.rows.iter().enumerate() {
            for (k, v) in t.inverse_column(r.0).unwrap().into_iter().enumerate() {
                assert!(near(v, inverse[k][i], 1e-7));
            }
        }
        let costs: Vec<f64> = (t.basic().iter())
            .map(|member| match member {
                Member::Variable(v) => lp.costs[lp.vars.iter().position(|w| w.0 == *v).unwrap()],
                Member::Constraint(_) => 0.0,
            })
            .collect();
        let duals = dense(t.solve_transposed(&costs).unwrap());
        for (r, y) in lp.rows.iter().zip(duals) {
            let own = found.multipliers().unwrap().dual(r.0).unwrap();
            assert!(near(y, own, 1e-6), "{y} {own}");
        }
    }
    println!("{entries} entries");
    assert!(entries > 3000);
}

/// Solve with a number of the program at places inside `range`, at its ends and beyond them:
/// inside, the basis is optimal and the objective on the line, and beyond an end it is not.
fn probe(
    lp: &mut Lp,
    basis: &Basis,
    now: f64,
    objective: f64,
    range: Range,
    mut set: impl FnMut(&mut Lp, f64),
    counts: &mut [usize; 2],
) {
    let (lower, upper) = (range.lower, range.upper);
    let slack = 1e-7 * now.abs().clamp(1.0, 1e9);
    assert!(now == INF || lower.value <= now + slack, "{range:?} {now}");
    assert!(now == -INF || upper.value >= now - slack, "{range:?} {now}");
    for (end, out) in [(lower, -1.0), (upper, 1.0)] {
        if end.value.is_infinite() {
            // Far out it is still the basis.
            if now.is_finite() {
                set(lp, now + out * 1000.0);
                assert!(lp.again(basis).1, "{range:?} {now}");
                counts[0] += 1;
            }
            continue;
        }
        // At the end itself rounding decides.
        let step = 1e-6 * end.value.abs().max(1.0);
        if upper.value - lower.value > 2.0 * step {
            set(lp, end.value - out * step);
            let (found, same) = lp.again(basis);
            assert!(same, "{range:?} {now}");
            // The objective changes along a line through the ends; a number that is infinite
            // does not hold anything, and changing it changes nothing.
            let far = [lower, upper]
                .into_iter()
                .find(|e| now.is_finite() && e.value.is_finite() && (e.value - now).abs() > 1e-3);
            let slope = match far {
                Some(e) => (e.objective - objective) / (e.value - now),
                None if lower.objective == upper.objective => 0.0,
                None => continue,
            };
            let line = end.objective - out * step * slope;
            let there = found.outcome.objective.unwrap();
            assert!(near(there, line, 1e-6), "{there} {end:?}");
        }
        if now.is_finite() && (end.value - now).abs() > 1e-3 {
            set(lp, 0.5 * (now + end.value));
            let (found, same) = lp.again(basis);
            assert!(same, "{range:?} {now}");
            let middle = found.outcome.objective.unwrap();
            assert!(near(middle, 0.5 * (objective + end.objective), 1e-6));
            counts[0] += 1;
        }
        set(lp, end.value + out * 1e-3 * end.value.abs().max(1.0));
        let (_, same) = lp.again(basis);
        assert!(!same, "{range:?} {now}");
        counts[1] += 1;
    }
    set(lp, now);
}

#[test]
fn a_basis_is_optimal_up_to_the_ends_of_its_ranges_and_not_beyond() {
    let mut dice = Dice(0x5a9);
    let mut costs = [0; 2];
    let mut ends = [0; 2];
    for _ in 0..300 {
        let mut lp = Lp::random(&mut dice, true);
        let found = lp.m.solve_lp().unwrap();
        let Ok(ranging) = found.ranging() else {
            continue;
        };
        let basis = found.basis().unwrap();
        let best = found.outcome.objective.unwrap();
        for k in 0..lp.vars.len() {
            let (v, lo, hi) = lp.vars[k];
            let range = ranging.cost(v).unwrap();
            let set = |lp: &mut Lp, c: f64| {
                lp.costs[k] = c;
                lp.set_costs();
            };
            let now = lp.costs[k];
            probe(&mut lp, basis, now, best, range, set, &mut costs);

            let range = ranging.lower_bound(v).unwrap();
            if lo == hi {
                assert_eq!(range, ranging.upper_bound(v).unwrap());
                let set = |lp: &mut Lp, b: f64| lp.m.set_bounds(v, b, b).unwrap();
                probe(&mut lp, basis, lo, best, range, set, &mut ends);
                continue;
            }
            // Beyond the other bound there is no box.
            if range.upper.value < hi - 0.01 {
                let set = |lp: &mut Lp, b: f64| lp.m.set_bounds(v, b, hi).unwrap();
                probe(&mut lp, basis, lo, best, range, set, &mut ends);
            }
            let range = ranging.upper_bound(v).unwrap();
            if range.lower.value > lo + 0.01 {
                let set = |lp: &mut Lp, b: f64| lp.m.set_bounds(v, lo, b).unwrap();
                probe(&mut lp, basis, hi, best, range, set, &mut ends);
            }
        }
        for k in 0..lp.rows.len() {
            let (c, _, _, lo, hi) = lp.rows[k];
            let range = ranging.lower_side(c).unwrap();
            if lo == hi {
                assert_eq!(range, ranging.upper_side(c).unwrap());
                let set = |lp: &mut Lp, b: f64| lp.m.set_sides(c, b, b).unwrap();
                probe(&mut lp, basis, lo, best, range, set, &mut ends);
                continue;
            }
            if range.upper.value < hi - 0.01 {
                let set = |lp: &mut Lp, b: f64| lp.m.set_sides(c, b, hi).unwrap();
                probe(&mut lp, basis, lo, best, range, set, &mut ends);
            }
            let range = ranging.upper_side(c).unwrap();
            if range.lower.value > lo + 0.01 {
                let set = |lp: &mut Lp, b: f64| lp.m.set_sides(c, lo, b).unwrap();
                probe(&mut lp, basis, hi, best, range, set, &mut ends);
            }
        }
    }
    println!("costs {costs:?}, bounds and sides {ends:?} (inside, beyond)");
    assert!(costs.iter().chain(&ends).all(|&n| n > 200));
}

/// An optimal vertex where a cost ties with the rows on a column without an end has a basis. The
/// multipliers of a simplex are off by a rounding there, and 1e-16 times infinity is no bound:
/// each of these was `Unresolved`, without a basis.
#[test]
fn a_tie_on_an_open_column_keeps_the_basis() {
    let solved = |sense, costs: &[f64], rows: &[(f64, &[f64], f64)], want: f64| {
        let mut m = Model::new();
        let vars: Vec<Var> = (costs.iter())
            .map(|_| m.add_var(VarType::Continuous, 0.0, INF).unwrap())
            .collect();
        let of = |a: &[f64]| (a.iter().zip(&vars)).fold(0.0 * vars[0], |sum, (a, v)| sum + *a * *v);
        for (lo, a, hi) in rows {
            m.add_constraint(*lo, of(a), *hi).unwrap();
        }
        m.set_objective(sense, of(costs)).unwrap();
        let found = m.solve_lp().unwrap();
        assert_eq!(found.outcome.status, SolveStatus::Optimal);
        assert!((found.outcome.objective.unwrap() - want).abs() < 1e-9);
        assert!((found.outcome.bound.unwrap() - want).abs() < 1e-9);
        assert!(found.basis().is_some());
    };
    solved(
        ObjectiveSense::Maximize,
        &[4.0, -4.0],
        &[
            (4.0, &[-3.0, 3.0], 9.0),
            (-INF, &[-1.0, -3.0], -4.0),
            (-INF, &[-3.0, -4.0], -7.0),
        ],
        -16.0 / 3.0,
    );
    solved(
        ObjectiveSense::Minimize,
        &[-1.0, 0.0, 1.0],
        &[
            (6.0, &[-2.0, 2.0, 3.0], INF),
            (-8.0, &[-4.0, -2.0, 3.0], INF),
        ],
        -1.0 / 3.0,
    );
}

/// A step along a primal ray keeps every constraint and improves the objective; the sum of the
/// constraints that a dual ray makes has no point in the box.
#[test]
fn rays_prove_what_they_are_given_for() {
    let mut dice = Dice(0x4a7);
    let (mut unbounded, mut infeasible) = (0, 0);
    for _ in 0..3000 {
        let odd = dice.up_to(2) == 0;
        let lp = Lp::random(&mut dice, odd);
        let found = lp.m.solve_lp().unwrap();
        assert_eq!(
            found.primal_ray().is_some(),
            found.outcome.status == SolveStatus::Unbounded
        );
        assert_eq!(
            found.dual_ray().is_some(),
            found.outcome.status == SolveStatus::Infeasible
        );
        if let Some(ray) = found.primal_ray() {
            unbounded += 1;
            let d = |v: Var| ray.value(v).unwrap();
            let most = lp.vars.iter().fold(0.0f64, |m, v| m.max(d(v.0).abs()));
            let small = 1e-9 * most;
            let keeps =
                |d: f64, lo: f64, hi: f64| (d >= -small || lo == -INF) && (d <= small || hi == INF);
            assert!(lp.vars.iter().all(|&(v, lo, hi)| keeps(d(v), lo, hi)));
            for (k, row) in lp.rows.iter().enumerate() {
                assert!(keeps(lp.body(k, d) - row.2, row.3, row.4));
            }
            let gain: f64 = lp.vars.iter().zip(&lp.costs).map(|(v, c)| c * d(v.0)).sum();
            match lp.sense {
                ObjectiveSense::Minimize => assert!(gain < -small, "{gain}"),
                ObjectiveSense::Maximize => assert!(gain > small, "{gain}"),
            }
        }
        if let Some(ray) = found.dual_ray() {
            infeasible += 1;
            let y = |c: Constr| ray.value(c).unwrap();
            let most = lp.rows.iter().fold(0.0f64, |m, r| m.max(y(r.0).abs()));
            assert!(most > 0.0);
            let times = |v: f64, lo: f64, hi: f64| match v {
                0.0 => 0.0,
                v if v > 0.0 => v * lo,
                v => v * hi,
            };
            let asked: f64 = (lp.rows.iter())
                .map(|r| times(y(r.0), r.3 - r.2, r.4 - r.2))
                .sum();
            let allowed: f64 = (lp.vars.iter())
                .map(|&(v, lo, hi)| {
                    let terms = lp.rows.iter().flat_map(|r| r.1.iter().map(|t| (r.0, *t)));
                    let terms = terms.filter(|t| t.1 .0 == v);
                    let sum: f64 = terms.map(|(c, (_, a))| y(c) * a).sum();
                    let sum = if sum.abs() < 1e-9 * most { 0.0 } else { sum };
                    -times(-sum, lo, hi)
                })
                .sum();
            assert!(asked > allowed, "{asked} {allowed}");
        }
    }
    println!("{unbounded} unbounded, {infeasible} infeasible");
    assert!(unbounded > 300 && infeasible > 300);
}

/// A basis that was given is used by `solve` too, with integers and without `keep_search`, and
/// only once then.
#[test]
fn solve_begins_at_a_given_basis() {
    let mut dice = Dice(0xba5e);
    let mut tried = 0;
    for case in 0..200 {
        let mut lp = Lp::random(&mut dice, false);
        let found = lp.m.solve_lp().unwrap();
        let Some(basis) = found.basis() else { continue };
        let (vars, rows) = lp.given(basis);
        lp.m.set_option("keep_search", case % 2).unwrap();
        lp.m.set_basis(&vars, &rows).unwrap();
        let first = lp.m.solve().unwrap();
        let second = lp.m.solve().unwrap();
        for s in [first, second] {
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!(near(
                s.objective.unwrap(),
                found.outcome.objective.unwrap(),
                1e-6
            ));
        }
        if case % 2 == 0 {
            lp.m.set_basis(&vars, &rows).unwrap();
            assert_eq!(lp.m.solve_lp().unwrap().pivots, 0);
            assert_eq!(lp.m.solve_lp().unwrap().pivots, found.pivots);
        }
        tried += 1;
    }
    assert!(tried > 50);
}

/// Statuses that are no basis at all still lead to the optimum.
#[test]
fn any_statuses_will_do_for_a_start() {
    let mut dice = Dice(0xbad);
    let mut solved = 0;
    for _ in 0..600 {
        let mut lp = Lp::random(&mut dice, false);
        let cold = lp.m.solve_lp().unwrap().outcome;
        let all = [
            BasisStatus::Basic,
            BasisStatus::AtLower,
            BasisStatus::AtUpper,
            BasisStatus::Free,
        ];
        let some = |dice: &mut Dice| all[dice.up_to(4)];
        let vars: Vec<_> = lp.vars.iter().map(|v| (v.0, some(&mut dice))).collect();
        let rows: Vec<_> = lp.rows.iter().map(|r| (r.0, some(&mut dice))).collect();
        lp.m.forget();
        lp.m.set_basis(&vars, &rows).unwrap();
        let warm = lp.m.solve_lp().unwrap().outcome;
        assert_eq!(warm.status, cold.status);
        if cold.status == SolveStatus::Optimal {
            assert!(near(warm.objective.unwrap(), cold.objective.unwrap(), 1e-6));
            solved += 1;
        }
    }
    assert!(solved > 150);
}

#[test]
fn what_is_no_linear_program_is_refused_by_name() {
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
    let k = m.add_var(VarType::Integer, 0.0, 4.0).unwrap();
    m.set_objective(ObjectiveSense::Minimize, x + k).unwrap();
    assert!(matches!(m.solve_lp(), Err(ModelError::NotLinear(_))));
    m.set_type(k, VarType::Continuous).unwrap();
    assert_eq!(m.solve_lp().unwrap().outcome.status, SolveStatus::Optimal);
    let c = m.add_constraint(1.0, x * k, INF).unwrap();
    let e = m.solve_lp().unwrap_err();
    assert_eq!(e.code(), "not_linear");
    m.delete_constraint(c).unwrap();

    // Without a constraint the basis is empty.
    let found = m.solve_lp().unwrap();
    let t = found.tableau().unwrap();
    assert!(t.basic().is_empty() && t.solve(&[]).unwrap().is_empty());
    assert_eq!(t.row(0).unwrap_err().code(), "no_basis");
    let cost = found.ranging().unwrap().cost(x).unwrap();
    assert_eq!((cost.lower.value, cost.upper.value), (0.0, INF));

    // One that reads no variable proves by itself that there is no solution.
    let c = m.add_constraint(1.0, 0.0 * x, INF).unwrap();
    let found = m.solve_lp().unwrap();
    assert_eq!(found.outcome.status, SolveStatus::Infeasible);
    assert_eq!(found.dual_ray().unwrap().value(c).unwrap(), 1.0);
    assert_eq!(found.tableau().unwrap_err().code(), "no_basis");

    let mut other = Model::new();
    let y = other.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
    let basis = other.solve_lp().unwrap();
    assert_eq!(
        basis.basis().unwrap().variable(x),
        Err(ModelError::ForeignHandle)
    );
    let set = m.set_basis(&[(y, BasisStatus::Basic)], &[]);
    assert_eq!(set, Err(ModelError::ForeignHandle));
}

/// `min c'x` over `row >= -1.98, x <= -1, y >= -0.84` where `c` is the row times a number, up to
/// rounding: it goes down for ever, at 1e-17 per step. There is no integer to split at, and the
/// search solved the same LP again until its time was over.
#[test]
fn a_cost_that_nearly_cancels_does_not_run_for_ever() {
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, -INF, INF).unwrap();
    let y = m.add_var(VarType::Continuous, -0.8388671875, INF).unwrap();
    let row = 4.099609375 * x + 2.123046875 * y;
    m.add_constraint(-1.9765625, row, 5.052734375).unwrap();
    m.add_constraint(1.205078125, -1.205078125 * x, INF)
        .unwrap();
    m.set_objective(
        ObjectiveSense::Minimize,
        0.6920683719526224 * x + 0.3583984375 * y,
    )
    .unwrap();
    m.set_option("time_limit", 20.0).unwrap();
    for s in [m.solve().unwrap(), m.solve_lp().unwrap().outcome] {
        assert!(s.nodes <= 100, "{} nodes", s.nodes);
        let ended = [SolveStatus::Unbounded, SolveStatus::Unresolved];
        assert!(ended.contains(&s.status), "{:?}", s.status);
    }
}

/// Two more of that kind, which the MILP engine handed on to the search of nonlinear models, and
/// two that have an optimum, by the last digits of their numbers. Exact arithmetic tells which.
#[test]
fn a_search_after_the_lp_does_not_run_for_ever_either() {
    let open = |lo, hi| (VarType::Continuous, lo, hi);
    let three = Dense {
        vars: vec![FREE, open(-INF, -1.5), open(0.0, 1.0)],
        rows: vec![
            (3.9000000000000004, vec![-0.3, -2.0, 4.0], INF),
            (-INF, vec![-0.3, 0.1, 1.0], 0.7),
        ],
        costs: vec![0.3, -0.09999999999999998, -1.0],
    };
    let five = Dense {
        vars: vec![FREE, FREE, open(-INF, 2.0), open(2.0, INF), FREE],
        rows: vec![
            (3.45, vec![0.1, 3.0, 0.0, 1.0, 0.0], INF),
            (-INF, vec![-2.0, 0.0, 0.0, 0.5, 4.0], 11.0),
            (-1.7, vec![4.0, 0.1, 0.0, 0.1, 0.0], INF),
            (0.5, vec![0.0, 0.0, -2.0, 0.0, 3.0], INF),
        ],
        costs: vec![8.0, 0.1, -4.0, -0.9, -2.0],
    };
    let ended = Dense {
        vars: vec![FREE, FREE, open(-0.5, INF)],
        rows: vec![
            (-3.0, vec![3.0, -1.0, 1.0], INF),
            (-INF, vec![-2.0, 0.1, 0.0], 1.1),
        ],
        costs: vec![1.5, -0.32999999999999996, 0.3],
    };
    let equation = Dense {
        vars: vec![FREE, FREE, FREE, open(0.0, INF), open(0.0, 4.5)],
        rows: vec![
            (-3.55, vec![-2.0, 3.0, 0.1, 0.0, 0.0], -3.55),
            (-2.0, vec![1.0, 0.0, 0.0, 3.0, 0.0], INF),
            (-INF, vec![0.0, -2.0, -0.3, 0.0, 0.1], 5.25),
        ],
        costs: vec![-0.7, 4.1, 0.37, 2.0999999999999996, -0.1],
    };
    let models = [
        (three, None),
        (five, None),
        (ended, Some(-1.23)),
        (equation, Some(-9.135)),
    ];
    for (model, best) in models {
        let mut m = model.model();
        m.set_option("max_nodes", INF).unwrap();
        m.set_option("time_limit", 20.0).unwrap();
        for s in [m.solve().unwrap(), m.solve_lp().unwrap().outcome] {
            assert!(s.nodes <= 200, "{} nodes", s.nodes);
            let Some(best) = best else {
                assert_eq!(s.status, SolveStatus::Unbounded);
                continue;
            };
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!(near(s.objective.unwrap(), best, 1e-6), "{s:?}");
            assert!(near(s.bound.unwrap(), best, 1e-6), "{s:?}");
        }
        // A limit of the caller's is named as one. `m` keeps its proof.
        let mut m = model.model();
        m.set_option("max_nodes", 1.0).unwrap();
        assert_eq!(m.solve().unwrap().status, SolveStatus::NodeLimit);
    }
}

/// A model that never finished: 30 seconds and 510,000 nodes, all with the same objective but for
/// `1e-15`, and no bound. Presolve puts a cost on `a` that is only rounding, and `a` is integral.
#[test]
fn a_cost_of_rounding_on_an_integer_does_not_run_for_ever() {
    let mut m = Model::new();
    let a = m.add_var(VarType::Continuous, -INF, INF).unwrap();
    let b = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
    let c = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
    let d = m.add_var(VarType::Continuous, -INF, INF).unwrap();
    let e = m.add_var(VarType::Continuous, -2.0, INF).unwrap();
    m.add_constraint(10.05, 0.1 * a + 3.0 * d + 1.0 * e, 10.05)
        .unwrap();
    let cost = -0.2 * a + 1.0 * b - 4.5 * c - 6.0 * d;
    m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
    m.set_option("time_limit", 20.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!(near(s.objective.unwrap(), -28.6, 1e-6), "{s:?}");
    assert!(near(s.bound.unwrap(), -28.6, 1e-6), "{s:?}");
    assert!(s.nodes <= 100, "{} nodes", s.nodes);
}

const fn open(lo: f64, hi: f64) -> (VarType, f64, f64) {
    (VarType::Continuous, lo, hi)
}

const fn whole(lo: f64, hi: f64) -> (VarType, f64, f64) {
    (VarType::Integer, lo, hi)
}

/// Mixed models whose costs tie with their rows but for rounding, with their optima.
fn ties_with_an_optimum() -> [(Dense, f64); 2] {
    [
        (
            Dense {
                vars: vec![whole(4.0, INF), open(-INF, 7.0)],
                rows: vec![(-INF, vec![0.7, 0.1], 4.499999999999999)],
                costs: vec![-2.0999999999999996, -0.30000000000000004],
            },
            -13.5,
        ),
        (
            Dense {
                vars: vec![
                    whole(-8.0, INF),
                    open(-2.5, -2.5),
                    whole(-INF, INF),
                    open(-4.5, -1.5),
                ],
                rows: vec![
                    (-INF, vec![0.1, 0.0, 0.7, 0.0], 1.4999999999999996),
                    (-8.0, vec![0.0, 3.0, 0.0, 0.2], -8.0),
                ],
                costs: vec![
                    -0.06999999999999999,
                    2.0999999999999996,
                    -0.48999999999999994,
                    0.13999999999999999,
                ],
            },
            -6.65,
        ),
    ]
}

/// The same without an optimum: the last digit leaves a direction that goes down for ever.
fn ties_without_an_end() -> [Dense; 2] {
    [
        Dense {
            vars: vec![
                FREE,
                open(1.5, INF),
                whole(-INF, INF),
                FREE,
                open(-3.0, -2.0),
            ],
            rows: vec![
                (-0.45000000000000007, vec![0.2, 0.0, 0.1, 0.1, 0.0], INF),
                (0.09999999999999998, vec![0.0, 3.0, 1.0, 0.0, 0.2], INF),
            ],
            costs: vec![
                0.13999999999999999,
                2.0999999999999996,
                0.7699999999999999,
                0.06999999999999999,
                0.13999999999999999,
            ],
        },
        // One dive goes down for ever.
        Dense {
            vars: vec![
                open(-INF, 1.0),
                open(-1.0, INF),
                open(-3.0, INF),
                whole(-INF, INF),
            ],
            rows: vec![
                (-8.1, vec![0.2, 0.0, -0.3, 3.0], -8.1),
                (-INF, vec![0.7, 0.7, 0.0, 0.0], -0.7),
            ],
            costs: vec![-0.35, -0.48999999999999994, -0.21, 2.0999999999999996],
        },
    ]
}

/// Models whose costs are their rows times a number, but for the last digit. The rounding of the
/// decimals decides whether there is an optimum, as told here by exact arithmetic. Each ran until
/// its time was over.
#[test]
fn a_mixed_model_that_ties_but_for_rounding_has_an_answer() {
    for (model, best) in ties_with_an_optimum() {
        let mut m = model.model();
        m.set_option("max_nodes", INF).unwrap();
        m.set_option("time_limit", 20.0).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{s:?}");
        assert!(near(s.objective.unwrap(), best, 1e-4), "{s:?}");
        assert!(near(s.bound.unwrap(), best, 1e-4), "{s:?}");
        assert!(s.nodes <= 5000, "{} nodes", s.nodes);
    }
    for model in ties_without_an_end() {
        let mut m = model.model();
        m.set_option("max_nodes", INF).unwrap();
        m.set_option("time_limit", 20.0).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
        assert!(s.nodes <= 5000, "{} nodes", s.nodes);
    }
}

/// The same beside rows that miss each other by less than their tolerances. The engine stops there,
/// and the model is searched once more over wider rows, which was a search of its own that went
/// on for ever: no node had a bound, and nothing asked whether there is an end.
#[test]
fn a_tie_beside_rows_without_an_exact_point_has_an_answer() {
    let uses = [
        31.0, 29.0, 27.0, 26.0, 23.0, 21.0, 19.0, 17.0, 14.0, 11.0, 7.0, 5.0,
    ];
    // `model`, with a flow of two sources to two demands that take `over` too much, and a knapsack.
    let beside = |mut model: Dense, over: f64| {
        let (n, all) = (model.vars.len(), model.vars.len() + 4 + uses.len());
        (model.rows.iter_mut()).for_each(|(_, row, _)| row.resize(all, 0.0));
        let ends = [
            (-INF, [0, 1], 500.0),
            (-INF, [2, 3], 500.0),
            (500.0, [0, 2], 500.0),
            (500.0 + over, [1, 3], 500.0 + over),
        ];
        for (lo, flows, hi) in ends {
            let mut row = vec![0.0; all];
            flows.iter().for_each(|j| row[n + j] = 1.0);
            model.rows.push((lo, row, hi));
        }
        let mut row = vec![0.0; n + 4];
        row.extend(uses);
        model.rows.push((-INF, row, 101.5));
        model.vars.extend([open(0.0, INF); 4]);
        model.costs.extend([0.0; 4]);
        for (j, w) in uses.iter().enumerate() {
            model.vars.push((VarType::Binary, 0.0, 1.0));
            model.costs.push(-(w + 0.1 * j as f64));
        }
        model
    };
    let solved = |model: &Dense| {
        let mut m = model.model();
        m.set_option("max_nodes", INF).unwrap();
        m.set_option("time_limit", 20.0).unwrap();
        let s = m.solve().unwrap();
        assert!(s.nodes <= 10_000, "{} nodes", s.nodes);
        s
    };
    let nothing = Dense {
        vars: Vec::new(),
        rows: Vec::new(),
        costs: Vec::new(),
    };
    let alone = solved(&beside(nothing, 0.0));
    assert_eq!(alone.status, SolveStatus::Optimal);
    for over in [0.0, 2.4e-6] {
        for (model, best) in ties_with_an_optimum() {
            let s = solved(&beside(model, over));
            assert_eq!(s.status, SolveStatus::Optimal, "{over}: {s:?}");
            let best = best + alone.objective.unwrap();
            assert!(
                near(s.objective.unwrap(), best, 1e-4),
                "{over}: {best} {s:?}"
            );
            assert!(near(s.bound.unwrap(), best, 1e-4), "{over}: {best} {s:?}");
        }
        for model in ties_without_an_end() {
            let s = solved(&beside(model, over));
            assert_eq!(s.status, SolveStatus::Unbounded, "{over}: {s:?}");
        }
    }
}

/// The first search ends by itself without a proof here: a node had no bound that it could prove,
/// and its points got better for ever, by rounding, up to `x0 = 6.8e17`. That was taken for the end
/// of the search, and what came after it ran until the time was over.
#[test]
fn a_tie_that_the_first_search_leaves_open_has_an_answer() {
    let models = [
        (
            Dense {
                vars: vec![
                    FREE,
                    open(-3.0, INF),
                    FREE,
                    (VarType::Binary, 0.0, 1.0),
                    whole(-INF, 2.0),
                    open(-INF, -0.5),
                ],
                rows: vec![
                    (-0.1, vec![0.1, 0.0, 0.0, 0.1, 0.0, 0.1], -0.1),
                    (
                        0.8999999999999999,
                        vec![0.1, 0.0, 0.0, 0.0, 1.0, 0.1],
                        0.8999999999999999,
                    ),
                    (-INF, vec![0.0, 0.7, 0.0, -1.0, 0.0, 0.0], 0.7),
                ],
                costs: vec![
                    0.13999999999999999,
                    -2.0999999999999996,
                    0.0,
                    -1.4300000000000002,
                    0.7,
                    0.13999999999999999,
                ],
            },
            -1.54,
        ),
        (
            Dense {
                vars: vec![
                    FREE,
                    (VarType::Binary, 0.0, 1.0),
                    open(1.0, INF),
                    open(-5.0, INF),
                    open(-3.5, INF),
                    FREE,
                ],
                rows: vec![
                    (-INF, vec![0.0, 0.0, 0.1, 1.0, -2.0, 0.0], 2.2),
                    (-0.55, vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.7], INF),
                    (-INF, vec![0.1, 4.0, 0.7, 0.0, 0.0, 0.0], 1.15),
                ],
                costs: vec![
                    -0.1,
                    -3.0,
                    -0.7699999999999999,
                    -0.6399999999999999,
                    1.4,
                    0.21,
                ],
            },
            -2.855,
        ),
    ];
    for (model, best) in models {
        has_the_optimum(&model, best);
    }
}

/// The costs are multiples of the rows but for the last digit, by which there is no optimum. What
/// was said of such a model depended on the steps of the simplex method: some were `Optimal`, all
/// of these among them. Each has a point, which is given too, and its objective is an optimum of
/// the model with costs that tie exactly.
#[test]
fn a_tie_without_an_end_is_never_optimal() {
    let models = [
        // `0.1 x + 0.2 y + 0.3 z` over `x + 2 y + 3 z >= 5`, and 0.1 + 0.2 for 0.3.
        (
            vec![FREE, FREE, FREE],
            vec![(5.0, vec![1.0, 2.0, 3.0], INF)],
            vec![0.1, 0.2, 0.1 + 0.2],
            0.5,
        ),
        (
            vec![FREE, open(-INF, 2.5), open(0.0, INF)],
            vec![
                (0.0, vec![0.1, 0.0, -0.3], 0.0),
                (1.75, vec![4.0, 0.7, 3.0], 1.75),
            ],
            vec![8.1, 1.4, 5.7],
            3.5,
        ),
        (
            vec![FREE, open(-INF, -2.5), open(-INF, 0.0)],
            vec![(-INF, vec![0.7, 0.7, -1.0], -0.75)],
            vec![-0.48999999999999994, -0.48999999999999994, 0.7],
            0.525,
        ),
        (
            vec![
                FREE,
                open(-INF, 2.5),
                open(-5.5, INF),
                FREE,
                open(-INF, 1.0),
                open(-5.5, INF),
            ],
            vec![
                (-INF, vec![4.0, 0.0, -0.3, 0.0, 0.0, 1.0], -2.05),
                (-11.5, vec![0.0, 0.0, 4.0, 3.0, -1.0, 0.0], -11.5),
                (1.5, vec![0.0, -1.0, 0.0, -1.0, 0.0, -1.0], INF),
            ],
            vec![-2.8, -2.0, 4.21, 1.0, -1.0, -2.7],
            -7.065,
        ),
    ];
    let solved = |model: &Dense| {
        let mut m = model.model();
        m.set_option("max_nodes", INF).unwrap();
        m.set_option("time_limit", 20.0).unwrap();
        m.solve().unwrap()
    };
    for (k, (vars, rows, costs, best)) in models.into_iter().enumerate() {
        let mut model = Dense { vars, rows, costs };
        let lp = model.model().solve_lp().unwrap();
        let s = &lp.outcome;
        assert_eq!(s.status, SolveStatus::Unbounded, "{k}: {s:?}");
        assert!(near(s.objective.unwrap(), best, 1e-6), "{k}: {s:?}");
        assert!(s.bound.is_none(), "{k}: {s:?}");
        assert!(lp.primal_ray().is_some() && lp.basis().is_none(), "{k}");
        // With an integer, and with an end for every direction.
        let first = model.vars[0];
        model.vars[0].0 = VarType::Integer;
        let s = solved(&model);
        assert_eq!(s.status, SolveStatus::Unbounded, "{k}: {s:?}");
        assert!(s.objective.is_some() && s.bound.is_none(), "{k}: {s:?}");
        model.vars[0] = first;
        model.vars.iter_mut().for_each(|v| v.1 = v.1.max(-1e3));
        let s = solved(&model);
        assert_eq!(s.status, SolveStatus::Optimal, "{k}: {s:?}");
    }
    let mixed = Dense {
        vars: vec![
            open(-INF, 1.0),
            open(-INF, 2.0),
            whole(3.0, INF),
            open(-INF, 2.5),
        ],
        rows: vec![
            (4.95, vec![-1.0, 0.0, 1.0, 0.1], 4.95),
            (-1.8, vec![0.2, -1.0, 0.0, 0.0], -1.8),
        ],
        costs: vec![-1.94, -0.3, 2.0, 0.2],
    };
    let s = solved(&mixed);
    assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
    assert!(near(s.objective.unwrap(), 9.36, 1e-6), "{s:?}");
}

/// `n` times `c z - 0.1 x` over `x <= 3 z` and `z >= 1`, which ties but for rounding at a cost of
/// 0.3, and has an end at `0.1 + 0.2`.
fn many_ties(n: usize, c: f64, upper: f64, integers: usize) -> Model {
    let mut m = Model::new();
    let mut costs = Vec::new();
    for k in 0..n {
        let kind = match k < integers {
            true => VarType::Integer,
            false => VarType::Continuous,
        };
        let x = m.add_var(VarType::Continuous, 0.0, upper).unwrap();
        let z = m.add_var(kind, 0.0, upper).unwrap();
        m.add_constraint(-INF, x - 3.0 * z, 0.0).unwrap();
        m.add_constraint(1.0, z + 0.5 * x, INF).unwrap();
        costs.push(c * z - 0.1 * x);
    }
    let all: Expr = costs.into_iter().sum();
    m.set_objective(ObjectiveSense::Minimize, all).unwrap();
    m
}

/// Where costs and rows tie in too many places to be decided, an `Optimal` says that it was not.
/// It says so again when it is asked again, and nowhere else: not for a model of that size
/// without a tie, for one with bounds, and for one that is small enough.
#[test]
fn an_optimum_that_was_not_checked_has_a_warning() {
    let tie = 0.1 + 0.2;
    for (n, cost, upper, integers, warns) in [
        (1200, tie, INF, 0, true),
        (1200, tie, INF, 3, true),
        (1200, 0.35, INF, 3, false),
        (1200, tie, 1e3, 3, false),
        (40, tie, INF, 3, false),
    ] {
        let m = many_ties(n, cost, upper, integers);
        for _ in 0..2 {
            let s = m.solve().unwrap();
            let at = format!("{n} {cost} {upper} {integers}: {:?}", s.warning);
            assert_eq!(s.status, SolveStatus::Optimal, "{at}");
            assert_eq!(s.warning.is_some(), warns, "{at}");
        }
    }
}

/// Solutions that repeat for ever along the integers, `(7, 10, -10)` further in the first model,
/// with a gap below the best of them: every node has one again and the bound does not move. One
/// cut closes the gap. It needs ten times the row, or it was thrown away because an integer has no
/// lower bound.
#[test]
fn a_gap_that_no_branching_closes_is_cut() {
    let periodic = Dense {
        vars: vec![
            whole(0.0, INF),
            whole(-10.0, INF),
            open(-INF, 3.0),
            (VarType::Binary, 0.0, 1.0),
        ],
        rows: vec![
            (0.8999999999999999, vec![0.0, -0.3, -0.3, 0.1], INF),
            (-INF, vec![1.0, 0.0, 0.7, 0.7], 2.0999999999999996),
        ],
        costs: vec![-2.0, -0.6, -2.0, -5.7],
    };
    has_the_optimum(&periodic, -6.9 + 0.2 / 7.0);
    let no_lower_bound = Dense {
        vars: vec![open(-4.0, INF), whole(-INF, 6.0), whole(-INF, 6.0)],
        rows: vec![(0.8, vec![-3.0, 7.0, -3.0], INF)],
        costs: vec![-5.5, 14.0, -6.0],
    };
    has_the_optimum(&no_lower_bound, -11.0 / 30.0);
}

/// `best` is found and proven, in few nodes.
fn has_the_optimum(model: &Dense, best: f64) {
    let mut m = model.model();
    m.set_option("max_nodes", INF).unwrap();
    m.set_option("time_limit", 20.0).unwrap();
    let s = m.solve().unwrap();
    assert_eq!(s.status, SolveStatus::Optimal, "{best}: {s:?}");
    assert!(near(s.objective.unwrap(), best, 1e-6), "{best}: {s:?}");
    assert!(near(s.bound.unwrap(), best, 1e-4), "{best}: {s:?}");
    assert!(s.nodes <= 1000, "{best}: {} nodes", s.nodes);
}

/// Three equations over 30 binaries that no tree this small settles. The engine stops a node or
/// so before the limit, and that was taken for a limit of its own: a second search began, with as
/// many nodes again.
#[test]
fn a_node_limit_is_one_for_the_whole_solve() {
    let mut dice = Dice(0x51);
    let n = 30;
    let rows = (0..3).map(|_| {
        let row: Vec<f64> = (0..n).map(|_| dice.within(0, 99)).collect();
        let half = (row.iter().sum::<f64>() / 2.0).floor();
        (half, row, half)
    });
    let model = Dense {
        rows: rows.collect(),
        vars: vec![(VarType::Binary, 0.0, 1.0); n],
        costs: vec![1.0; n],
    };
    let mut m = model.model();
    m.set_option("deterministic", 1.0).unwrap();
    for limit in [50.0, 200.0] {
        m.set_option("max_nodes", limit).unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.status, SolveStatus::NodeLimit, "{s:?}");
        assert!(s.nodes as f64 <= limit, "{} of {limit}", s.nodes);
    }
}

/// Knapsacks that share a variable without an upper bound, which is what a search without a bound
/// takes. The engine stops a node before the limit, and that was taken for such a search: another
/// one began with the node that was left, and its bound was the answer.
#[test]
fn more_nodes_do_not_give_a_weaker_bound() {
    let (mut dice, mut ended) = (Dice(0x77), 0);
    for _ in 0..2 {
        let n = 40;
        let rows: Vec<Vec<f64>> = (0..5)
            .map(|_| (0..n).map(|_| dice.within(5, 99)).collect())
            .collect();
        let worth = |j: usize| rows.iter().map(|row| row[j]).sum::<f64>() / 5.0;
        let mut costs: Vec<f64> = (0..n)
            .map(|j| -(worth(j).floor() + dice.within(-8, 8)))
            .collect();
        costs.push(1.0);
        let mut vars = vec![(VarType::Binary, 0.0, 1.0); n];
        vars.push(open(0.0, INF));
        let rows = rows.into_iter().map(|mut row| {
            let half = (row.iter().sum::<f64>() / 2.0).floor();
            row.push(-1.0);
            (-INF, row, half)
        });
        let rows = rows.collect();
        let model = Dense { vars, rows, costs };
        let mut last = -INF;
        for limit in [900.0, 1100.0] {
            // A model that is solved again keeps the bound it had.
            let mut m = model.model();
            m.set_option("deterministic", 1.0).unwrap();
            m.set_option("max_nodes", limit).unwrap();
            let s = m.solve().unwrap();
            assert!(s.nodes as f64 <= limit, "{} of {limit}", s.nodes);
            let bound = s.bound.unwrap();
            assert!(bound >= last - 1e-6, "{limit}: {bound} after {last}");
            last = bound;
            ended += usize::from(s.status == SolveStatus::NodeLimit);
        }
    }
    assert!(ended >= 2, "{ended} searches ended at their limit");
}

/// A sparse matrix that owns its numbers.
#[derive(Default)]
struct Lists {
    starts: Vec<usize>,
    index: Vec<usize>,
    values: Vec<f64>,
}

impl Lists {
    fn of(lists: impl IntoIterator<Item = Vec<(usize, f64)>>) -> Lists {
        let mut out = Lists {
            starts: vec![0],
            ..Lists::default()
        };
        for list in lists {
            for (i, v) in list {
                out.index.push(i);
                out.values.push(v);
            }
            out.starts.push(out.index.len());
        }
        out
    }

    fn all(&self) -> Compressed<'_> {
        Compressed {
            starts: &self.starts,
            index: &self.index,
            values: &self.values,
        }
    }
}

impl Lp {
    /// Ask some of the variables with two bounds to be whole. Returns the types.
    fn mix(&mut self, dice: &mut Dice) -> Vec<VarType> {
        let vars = self.vars.clone();
        let kinds = vars.iter().map(|&(v, lo, hi)| {
            let kind = match hi - lo < 20.0 && dice.up_to(3) > 0 {
                true => VarType::Integer,
                false => VarType::Continuous,
            };
            self.m.set_type(v, kind).unwrap();
            kind
        });
        kinds.collect()
    }

    /// Panics unless `at` is a point of the program with this objective.
    fn check(&self, kinds: &[VarType], at: &[(Var, f64)], objective: f64) {
        let value = |v: Var| at.iter().find(|p| p.0 == v).unwrap().1;
        for (&(v, lo, hi), kind) in self.vars.iter().zip(kinds) {
            let x = value(v);
            assert!(x >= lo - 1e-6 && x <= hi + 1e-6, "{lo} {x} {hi}");
            assert!(*kind == VarType::Continuous || (x - x.round()).abs() < 1e-5);
        }
        for (i, row) in self.rows.iter().enumerate() {
            let y = self.body(i, value);
            assert!(y >= row.3 - 1e-5 && y <= row.4 + 1e-5, "{y} {row:?}");
        }
        let terms = self
            .vars
            .iter()
            .zip(&self.costs)
            .map(|(v, c)| c * value(v.0));
        let own = self.constant + terms.sum::<f64>();
        assert!(near(own, objective, 1e-6), "{own} {objective}");
    }
}

#[test]
fn arrays_make_the_model_that_expressions_make() {
    let mut dice = Dice(0xa11a);
    let mut optimal = 0;
    for _ in 0..400 {
        let mut lp = Lp::random(&mut dice, false);
        let kinds = lp.mix(&mut dice);
        let (n, m) = (lp.vars.len(), lp.rows.len());
        let place = |v: Var| lp.vars.iter().position(|w| w.0 == v).unwrap();
        let by_row = |r: usize| -> Vec<(usize, f64)> {
            let terms = lp.rows[r].1.iter();
            terms.map(|&(v, a)| (place(v), a)).collect()
        };
        // The first rows with the model, and the others after it.
        let first = dice.up_to(m + 1);
        let column = |j: usize| -> Vec<(usize, f64)> {
            let entry = |i: usize| by_row(i).into_iter().find(|e| e.0 == j).map(|e| (i, e.1));
            (0..first).rev().filter_map(entry).collect()
        };
        let (matrix, later) = (
            Lists::of((0..n).map(column)),
            Lists::of((first..m).map(by_row)),
        );
        let side = |pick: fn(&Row) -> f64| {
            let all = lp.rows.iter().map(|r| pick(r) - r.2);
            all.collect::<Vec<f64>>()
        };
        let (row_lower, row_upper) = (side(|r| r.3), side(|r| r.4));
        let (mut model, x, mut rows) = Model::from_arrays(&ModelArrays {
            sense: lp.sense,
            constant: lp.constant,
            cost: &lp.costs,
            lower: &lp.vars.iter().map(|v| v.1).collect::<Vec<_>>(),
            upper: &lp.vars.iter().map(|v| v.2).collect::<Vec<_>>(),
            kind: &kinds,
            row_lower: &row_lower[..first],
            row_upper: &row_upper[..first],
            matrix: matrix.all(),
            hessian: None,
        })
        .unwrap();
        let more = model.add_rows(&x, &row_lower[first..], later.all(), &row_upper[first..]);
        rows.extend(more.unwrap());
        assert_eq!((x.len(), rows.len()), (n, m));
        let (ours, theirs) = (model.solve().unwrap(), lp.m.solve().unwrap());
        assert_eq!(ours.status, theirs.status);
        if let (Some(a), Some(b)) = (ours.objective, theirs.objective) {
            assert!(near(a, b, 1e-6), "{a} {b}");
            let at: Vec<(Var, f64)> = (lp.vars.iter().zip(&x))
                .map(|(v, &x)| (v.0, ours.value(x).unwrap()))
                .collect();
            lp.check(&kinds, &at, a);
            optimal += 1;
        }
    }
    assert!(optimal > 150, "{optimal}");
}

#[test]
fn a_hessian_is_half_of_the_whole_matrix() {
    let line = |n| Lists::of(vec![Vec::new(); n]);
    let quadratic = |sense, cost: &[f64], lower: &[f64], upper: &[f64], hessian: Compressed| {
        Model::from_arrays(&ModelArrays {
            sense,
            constant: 1.0,
            cost,
            lower,
            upper,
            kind: &[],
            row_lower: &[],
            row_upper: &[],
            matrix: line(cost.len()).all(),
            hessian: Some(hessian),
        })
        .map(|(m, ..)| m.solve().unwrap())
    };
    // 1 - 4 x - 6 y + (2 x^2 + 2 x y + 4 y^2) / 2 is least at (10/7, 8/7).
    let convex = Lists::of([vec![(1, 1.0), (0, 2.0)], vec![(1, 4.0)]]);
    let free = ([-INF; 2], [INF; 2]);
    let minimize = ObjectiveSense::Minimize;
    let s = quadratic(minimize, &[-4.0, -6.0], &free.0, &free.1, convex.all()).unwrap();
    assert_eq!(s.status, SolveStatus::Optimal);
    assert!(near(s.objective.unwrap(), 1.0 - 44.0 / 7.0, 1e-6), "{s:?}");
    // 1 + x y over a box, which is not convex.
    let bent = Lists::of([vec![(1, 1.0)], vec![]]);
    let s = quadratic(minimize, &[0.0; 2], &[-1.0, -2.0], &[3.0, 4.0], bent.all()).unwrap();
    assert!(near(s.objective.unwrap(), -5.0, 1e-6), "{s:?}");
    let maximize = ObjectiveSense::Maximize;
    let s = quadratic(maximize, &[0.0; 2], &[-1.0, -2.0], &[3.0, 4.0], bent.all()).unwrap();
    assert!(near(s.objective.unwrap(), 13.0, 1e-6), "{s:?}");
    let above = Lists::of([vec![], vec![(0, 1.0)]]);
    let refused = quadratic(minimize, &[0.0; 2], &[0.0; 2], &[1.0; 2], above.all());
    assert!(matches!(refused, Err(ModelError::BadArrays(_))));
}

#[test]
fn arrays_that_do_not_fit_are_refused_and_change_nothing() {
    let good = ModelArrays {
        sense: ObjectiveSense::Minimize,
        constant: 0.0,
        cost: &[1.0, 1.0],
        lower: &[0.0, 0.0],
        upper: &[4.0, 4.0],
        kind: &[],
        row_lower: &[1.0],
        row_upper: &[INF],
        matrix: Compressed {
            starts: &[0, 1, 2],
            index: &[0, 0],
            values: &[1.0, 1.0],
        },
        hessian: None,
    };
    assert_eq!(
        Model::from_arrays(&good)
            .unwrap()
            .0
            .solve()
            .unwrap()
            .objective,
        Some(1.0)
    );
    let matrix = |starts, index, values| ModelArrays {
        matrix: Compressed {
            starts,
            index,
            values,
        },
        ..good
    };
    let unfit: [ModelArrays; 11] = [
        ModelArrays {
            lower: &[0.0],
            ..good
        },
        ModelArrays {
            upper: &[4.0; 3],
            ..good
        },
        ModelArrays {
            kind: &[VarType::Integer],
            ..good
        },
        ModelArrays {
            row_upper: &[],
            ..good
        },
        matrix(&[0, 2], &[0, 0], &[1.0, 1.0]),
        matrix(&[0, 1, 1], &[0, 0], &[1.0, 1.0]),
        matrix(&[1, 1, 2], &[0, 0], &[1.0, 1.0]),
        matrix(&[0, 3, 2], &[0, 0], &[1.0, 1.0]),
        matrix(&[0, 1, 2], &[0, 1], &[1.0, 1.0]),
        matrix(&[0, 2, 2], &[0, 0], &[1.0, 1.0]),
        matrix(&[0, 1, 2], &[0, 0], &[1.0]),
    ];
    for arrays in &unfit {
        let why = Model::from_arrays(arrays).map(|_| ()).unwrap_err();
        assert!(matches!(why, ModelError::BadArrays(_)), "{why} {arrays:?}");
    }
    let wrong = [
        ModelArrays {
            cost: &[f64::NAN, 1.0],
            ..good
        },
        ModelArrays {
            constant: INF,
            ..good
        },
        ModelArrays {
            lower: &[f64::NAN, 0.0],
            ..good
        },
        ModelArrays {
            row_lower: &[INF],
            ..good
        },
        matrix(&[0, 1, 2], &[0, 0], &[INF, 1.0]),
    ];
    for arrays in &wrong {
        let why = Model::from_arrays(arrays).map(|_| ()).unwrap_err();
        assert!(matches!(why, ModelError::BadNumber(_)), "{why} {arrays:?}");
    }
    let crossed = ModelArrays {
        row_upper: &[0.0],
        ..good
    };
    let why = Model::from_arrays(&crossed).map(|_| ()).unwrap_err();
    assert!(matches!(why, ModelError::Crossed { .. }));

    // The second row is wrong each time, and the first one is not added either.
    let (mut m, x, rows) = Model::from_arrays(&good).unwrap();
    let two = |index, values| Compressed {
        starts: &[0, 1, 2],
        index,
        values,
    };
    for (lower, body, upper, vars) in [
        (
            &[3.0, 3.0],
            two(&[0, 2], &[1.0, 1.0]),
            &[INF, INF],
            [x[0], x[1]],
        ),
        (
            &[3.0, 3.0],
            two(&[0, 1], &[1.0, INF]),
            &[INF, INF],
            [x[0], x[1]],
        ),
        (
            &[3.0, 3.0],
            two(&[0, 1], &[1.0, 1.0]),
            &[INF, 2.0],
            [x[0], x[1]],
        ),
        (
            &[3.0, 3.0],
            two(&[0, 1], &[1.0, 1.0]),
            &[INF, INF],
            [x[0], x[0]],
        ),
    ] {
        assert!(m.add_rows(&vars, lower, body, upper).is_err());
    }
    assert!(m
        .set_quadratic_objective(good.sense, 0.0, &x, &[1.0], good.matrix)
        .is_err());
    assert_eq!(m.solve().unwrap().objective, Some(1.0));
    assert_eq!(
        m.add_constraint(0.0, x[0] + x[1], 8.0)
            .map(|c| c != rows[0]),
        Ok(true)
    );
}

#[test]
fn a_presolved_model_has_the_same_optimum() {
    let mut dice = Dice(0x5150);
    // Optimal, without an optimum by presolve, without one by the solver; columns gone.
    let (mut seen, mut same) = ([[0; 4]; 2], 0);
    for case in 0..1200 {
        let mut lp = Lp::random(&mut dice, case % 4 < 2);
        let whole = case % 2;
        let kinds = match whole {
            0 => vec![VarType::Continuous; lp.vars.len()],
            _ => lp.mix(&mut dice),
        };
        let truth = lp.m.solve().unwrap();
        let Some(p) = lp.m.presolve().unwrap() else {
            assert_ne!(truth.status, SolveStatus::Optimal);
            seen[whole][1] += 1;
            continue;
        };
        let (small, y, rows) = Model::from_arrays(&p.arrays()).unwrap();
        assert_eq!(
            (y.len(), rows.len()),
            (p.variables().len(), p.constraints().len())
        );
        assert_eq!(
            (p.variable_names().len(), p.constraint_names().len()),
            (y.len(), rows.len())
        );
        let found = small.solve().unwrap();
        // What presolve rounds can take a proof that there is no optimum, but makes none.
        let optimal = SolveStatus::Optimal;
        assert_eq!(
            found.status == optimal,
            truth.status == optimal,
            "case {case}: {found:?}"
        );
        if truth.status != optimal {
            seen[whole][2] += 1;
            same += usize::from(found.status == truth.status);
            continue;
        }
        let best = truth.objective.unwrap();
        assert!(
            near(found.objective.unwrap(), best, 1e-6),
            "case {case}: {found:?} {best}"
        );
        let y: Vec<f64> = y.iter().map(|&y| found.value(y).unwrap()).collect();
        lp.check(&kinds, &p.solution(&y).unwrap(), best);
        assert!(p.solution(&vec![0.0; y.len() + 1]).is_err());
        seen[whole][0] += 1;
        seen[whole][3] += lp.vars.len() - y.len();
    }
    println!("{seen:?} (optimal, none by presolve, none by the solver, columns gone)");
    let none = seen[0][2] + seen[1][2];
    println!("{same} of {none} for the same reason");
    assert!(none > 100 && same * 10 > none * 9);
    assert!(
        seen.iter().all(|s| s[0] > 200 && s[1] > 10 && s[3] > 200),
        "{seen:?}"
    );
}

/// The simplex method needs more than the time for this program, and `solve` comes after it.
#[test]
fn an_lp_keeps_to_its_time_limit() {
    let mut dice = Dice(0x99);
    let (n, limit) = (6000, 1.0);
    let entries = |dice: &mut Dice| -> Vec<(usize, f64)> {
        let mut at: Vec<usize> = (0..8).map(|_| dice.up_to(n)).collect();
        at.sort_unstable();
        at.dedup();
        at.into_iter().map(|j| (j, dice.within(1, 9))).collect()
    };
    let rows = Lists::of((0..5000).map(|_| entries(&mut dice)));
    let row_upper: Vec<f64> = (0..5000).map(|_| dice.within(100, 1000)).collect();
    let cost: Vec<f64> = (0..n).map(|_| dice.within(1, 50)).collect();
    let (mut m, x, _) = Model::from_arrays(&ModelArrays {
        sense: ObjectiveSense::Maximize,
        constant: 0.0,
        cost: &cost,
        lower: &vec![0.0; n],
        upper: &vec![50.0; n],
        kind: &[],
        row_lower: &[],
        row_upper: &[],
        matrix: Lists::of(vec![Vec::new(); n]).all(),
        hessian: None,
    })
    .unwrap();
    m.add_rows(&x, &vec![-INF; 5000], rows.all(), &row_upper)
        .unwrap();
    m.set_option("time_limit", limit).unwrap();
    let begun = std::time::Instant::now();
    let status = m.solve_lp().unwrap().outcome.status;
    let time = begun.elapsed().as_secs_f64();
    println!("{status:?} after {time} s");
    assert!(time < 1.8 * limit, "{time}");
}

/// A model by its numbers: the type and the bounds of each variable, the sides and all
/// coefficients of each constraint, and the costs, which are to be least.
#[derive(Debug)]
struct Dense {
    vars: Vec<(VarType, f64, f64)>,
    rows: Vec<(f64, Vec<f64>, f64)>,
    costs: Vec<f64>,
}

impl Dense {
    /// Sparse rows around a point, open bounds, and costs that make the point an optimum,
    /// whose objective is returned too. Every number is a sum of a few powers of 2, so that
    /// this holds without rounding.
    fn random(dice: &mut Dice) -> (Dense, f64) {
        let half = |dice: &mut Dice, lo: i32, hi: i32| dice.within(2 * lo, 2 * hi) / 2.0;
        let gap = |dice: &mut Dice| match dice.up_to(3) {
            0 => INF,
            1 => 0.0,
            _ => half(dice, 0, 4),
        };
        let n = 4 + dice.up_to(5);
        let (mut vars, mut at) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let kind = [VarType::Continuous, VarType::Integer, VarType::Binary][dice.up_to(3)];
            let x = match kind {
                VarType::Binary => dice.within(0, 1),
                VarType::Integer => dice.within(-3, 3),
                _ => half(dice, -3, 3),
            };
            vars.push(match kind {
                VarType::Binary => (kind, 0.0, 1.0),
                _ => (kind, x - gap(dice), x + gap(dice)),
            });
            at.push(x);
        }
        let (mut rows, mut costs) = (Vec::new(), vec![0.0; n]);
        for _ in 0..2 + dice.up_to(4) {
            let mut row = vec![0.0; n];
            for _ in 0..3 {
                let some = [1.0, -1.0, 0.5, -2.0, 3.0, -0.25, 0.125, 4.0];
                row[dice.up_to(n)] = some[dice.up_to(8)];
            }
            let own: f64 = row.iter().zip(&at).map(|(a, x)| a * x).sum();
            let (lo, hi) = match dice.up_to(3) {
                0 => (own - half(dice, 0, 2), INF),
                1 => (-INF, own + half(dice, 0, 2)),
                _ => (own, own),
            };
            // The dual of a side that the point is not on is zero.
            let least = if hi == own { -2 } else { 0 };
            let most = if lo == own { 2 } else { 0 };
            let dual = dice.within(least, most);
            costs.iter_mut().zip(&row).for_each(|(c, a)| *c += dual * a);
            rows.push((lo, row, hi));
        }
        for ((_, lo, hi), (c, x)) in vars.iter().zip(costs.iter_mut().zip(&at)) {
            let least = if hi == x { -3 } else { 0 };
            *c += dice.within(least, if lo == x { 3 } else { 0 });
        }
        let best = costs.iter().zip(&at).map(|(c, x)| c * x).sum();
        (Dense { vars, rows, costs }, best)
    }

    fn model(&self) -> Model {
        let mut m = Model::new();
        let add = |v: &(VarType, f64, f64)| m.add_var(v.0, v.1, v.2).unwrap();
        let x: Vec<Var> = self.vars.iter().map(add).collect();
        let sum = |c: &[f64]| c.iter().zip(&x).map(|(c, x)| *c * *x).sum::<Expr>();
        for (lo, row, hi) in &self.rows {
            m.add_constraint(*lo, sum(row), *hi).unwrap();
        }
        let costs = sum(&self.costs);
        m.set_objective(ObjectiveSense::Minimize, costs).unwrap();
        m.set_option("max_nodes", 500.0).unwrap();
        m.set_option("rel_gap", 1e-7).unwrap();
        m
    }

    /// The optimum by `solve` and from the presolved model, whose solution has to be one of
    /// this model. Each is `None` without a solution, and both are if there are too many nodes.
    fn both(&self) -> Option<[Option<f64>; 2]> {
        let m = self.model();
        let own = m.solve().unwrap();
        let Some(p) = m.presolve().unwrap() else {
            return Some([own.objective, None]);
        };
        let (mut small, y, _) = Model::from_arrays(&p.arrays()).unwrap();
        small.set_option("max_nodes", 500.0).unwrap();
        small.set_option("rel_gap", 1e-7).unwrap();
        let found = small.solve().unwrap();
        if [&own, &found]
            .iter()
            .any(|s| s.status == SolveStatus::NodeLimit)
        {
            return None;
        }
        assert_eq!(found.status, own.status, "{self:?}");
        if found.status == SolveStatus::Infeasible {
            return Some([None; 2]);
        }
        let y: Vec<f64> = y.iter().map(|&y| found.value(y).unwrap()).collect();
        let x = p.solution(&y).unwrap();
        for (&(_, x), v) in x.iter().zip(&self.vars) {
            assert!(x >= v.1 - 1e-6 && x <= v.2 + 1e-6, "{x} {v:?} {self:?}");
            let whole = v.0 == VarType::Continuous || (x - x.round()).abs() < 1e-5;
            assert!(whole, "{x} {v:?} {self:?}");
        }
        for (lo, row, hi) in &self.rows {
            let body: f64 = row.iter().zip(&x).map(|(a, x)| a * x.1).sum();
            assert!(body >= lo - 1e-5 && body <= hi + 1e-5, "{body} {self:?}");
        }
        Some([own.objective, found.objective])
    }

    fn check(&self, best: Option<f64>) {
        for found in self.both().expect("few nodes") {
            let same = match (found, best) {
                (Some(a), Some(b)) => near(a, b, 1e-6),
                (a, b) => a == b,
            };
            assert!(same, "{found:?} {best:?} {self:?}");
        }
    }
}

const FREE: (VarType, f64, f64) = (VarType::Continuous, -INF, INF);
const BIT: (VarType, f64, f64) = (VarType::Binary, 0.0, 1.0);

/// Presolve finds that some continuous variables are whole at an optimum, and takes integer
/// variables out that are whole only because those are.
#[test]
fn a_presolved_model_keeps_its_integers() {
    use VarType::{Continuous, Integer};
    let left = Dense {
        vars: vec![
            FREE,
            (Integer, -INF, 7.0),
            (Continuous, -4.0, 1.0),
            BIT,
            (Continuous, -4.0, 1.5),
            BIT,
            (Continuous, -INF, 4.5),
            (Integer, -2.0, 5.5),
        ],
        rows: vec![
            (-3.0, vec![-0.2, 0.0, -4.0, 0.0, 0.3, 0.0, 0.0, 0.0], -3.0),
            (8.0, vec![-0.4, -4.0, 0.0, -4.0, 0.0, 4.0, 0.0, 0.0], 8.0),
            (-2.0, vec![-2.0, 5.0, 0.1, 0.0, 0.0, 0.1, 1.0, 0.0], -2.0),
        ],
        costs: vec![1.0, 1.0, -2.0, -2.0, 6.0, 0.0, -2.0, 5.0],
    };
    left.check(Some(-41.61));
    // Here presolve takes the continuous variable out as well.
    let gone = Dense {
        vars: vec![
            (Continuous, -0.5, INF),
            (Integer, -3.0, INF),
            (Integer, -INF, 3.5),
            BIT,
            (Integer, -INF, 4.5),
        ],
        rows: vec![
            (-4.0, vec![0.0, -2.0, -1.0, 0.0, -2.0], -4.0),
            (-INF, vec![0.0, 0.0, 0.0, -0.3, 1.0], 3.0),
            (1.0, vec![0.5, 0.5, 0.0, 4.0, 0.0], 1.0),
            (-INF, vec![0.1, 0.0, 0.0, 0.0, 0.0], 1.3),
        ],
        costs: vec![0.0, -4.0, -4.0, -6.0, -7.0],
    };
    gone.check(Some(-21.0));
}

/// The rows imply `z <= 1` only by a bound of `y` that they imply by `z <= 1`.
#[test]
fn a_presolved_model_keeps_its_bounds() {
    let model = |side: f64, costs: [f64; 4]| Dense {
        vars: vec![
            (VarType::Continuous, -1.0, INF),
            FREE,
            (VarType::Continuous, -INF, 1.0),
            BIT,
        ],
        rows: vec![
            (4.0, vec![1.0, 0.0, -1.0, 1.0], 4.0),
            (-INF, vec![0.0, 1.0, 1.0, 0.0], side),
            (8.0, vec![0.0, 1.0, 3.5, -1.0], 8.0),
        ],
        costs: costs.to_vec(),
    };
    model(-6.0, [0.0; 4]).check(None);
    // The one solution is x = 5, y = 4.5, z = 1, b = 0.
    for (costs, best) in [
        ([0.0; 4], 0.0),
        ([-1.0, 0.0, 0.0, 0.0], -5.0),
        ([0.0, 1.0, 0.0, 0.0], 4.5),
        ([0.0, 0.0, -1.0, 0.0], -1.0),
        ([1.0, 1.0, 1.0, 1.0], 10.5),
    ] {
        model(5.5, costs).check(Some(best));
    }
}

/// What cancels in a cost or in a coefficient leaves no rest that a solver would read.
#[test]
fn a_presolved_model_has_no_coefficient_of_rounding() {
    use VarType::{Continuous, Integer};
    // The costs of the first and the fourth are -2 times the second row.
    let costs = Dense {
        vars: vec![
            FREE,
            (Integer, -INF, INF),
            BIT,
            FREE,
            (Integer, -1.0, -1.0),
            BIT,
            (Integer, -2.0, -2.0),
            (Continuous, -2.0, INF),
        ],
        rows: vec![
            (-INF, vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0], 0.5),
            (10.05, vec![0.1, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0], 10.05),
        ],
        costs: vec![-0.2, 0.0, 1.0, -6.0, -1.0, -4.5, 0.0, 0.0],
    };
    costs.check(Some(-21.6));
    // 0.1 x3 >= 0.2 with x3 >= 2 is left of the first row.
    let row = Dense {
        vars: vec![
            (Integer, -1.0, 1.5),
            BIT,
            (Continuous, 2.0, 2.0),
            (Integer, 2.0, INF),
            (Integer, -2.5, -1.0),
            BIT,
            (Continuous, 0.0, 0.0),
            (Continuous, 2.0, INF),
        ],
        rows: vec![
            (-2.8, vec![3.0, -1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0], INF),
            (-2.6, vec![0.0, 0.0, 0.0, -0.3, 0.0, -1.0, -2.0, 0.0], INF),
            (-INF, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 4.0, 4.0], 9.5),
            (9.5, vec![-2.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0], INF),
        ],
        costs: vec![2.0, -2.0, 2.0, 3.2, -1.0, 1.0, -10.0, -7.0],
    };
    row.check(Some(-7.225));
    // Of the second row, strengthened, -x2 + 1.4e-16 x4 >= -2 was left, and `solve` too put
    // x4 at the wrong bound for it.
    let certified = Dense {
        vars: vec![
            BIT,
            BIT,
            (Integer, 2.0, 6.0),
            BIT,
            (Integer, -2.0, -0.5),
            (Continuous, 0.5, INF),
            (Continuous, -1.0, 1.0),
        ],
        rows: vec![
            (-INF, vec![0.5, 0.0, 4.0, 0.0, 0.0, -1.0, 0.0], 7.5),
            (-1.6875, vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.125, -0.25], INF),
            (5.5, vec![0.5, 0.0, 0.0, 0.0, -2.0, 3.0, 0.0], 5.5),
            (-4.0, vec![0.0, -2.0, -1.0, -1.0, 0.0, 0.0, 0.0], -4.0),
        ],
        costs: vec![3.0, -4.0, -2.0, 0.0, 0.0, 1.25, 2.5],
    };
    certified.check(Some(-9.875));
}

/// Presolve takes nearly all of such a model out. The first numbers come to models that lose
/// an integer and to one that loses a bound if presolve does not hold on to them.
#[test]
fn a_presolved_mixed_model_has_the_same_optimum() {
    let mut dice = Dice(14);
    let mut long = 0;
    for _ in 0..3000 {
        let (model, best) = Dense::random(&mut dice);
        let Some(found) = model.both() else {
            long += 1;
            continue;
        };
        for found in found {
            assert!(
                near(found.unwrap(), best, 1e-5),
                "{found:?} {best} {model:?}"
            );
        }
    }
    assert!(long < 5, "{long}");
}

#[test]
fn a_presolved_model_names_what_is_left() {
    // No rule of presolve takes this apart.
    let mut m = Model::new();
    let gone = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
    let x = m.add_vars(VarType::Binary, 0.0, 1.0, &[5]).unwrap();
    m.delete_var(gone).unwrap();
    m.set_var_name(x[1], "second").unwrap();
    let weights = [[3.0, 5.0, 7.0, 4.0, 6.0], [6.0, 3.0, 4.0, 7.0, 5.0]];
    for w in weights {
        let body = (0..5).map(|j| w[j] * x[j]).sum::<Expr>();
        let c = m.add_constraint(-INF, body, 13.0).unwrap();
        m.set_constraint_name(c, format!("room{}", w[0])).unwrap();
    }
    let gain = (0..5).map(|j| [5.0, 4.0, 7.0, 6.0, 5.0][j] * x[j]);
    m.set_objective(ObjectiveSense::Maximize, gain.sum::<Expr>())
        .unwrap();
    let p = m.presolve().unwrap().unwrap();
    assert_eq!(p.variables(), x.iter().copied().collect::<Vec<Var>>());
    assert_eq!(p.variable_names()[1], "second");
    assert_eq!(p.constraint_names(), ["room3", "room6"]);
    assert!(p.arrays().kind.iter().all(|k| *k == VarType::Binary));

    m.set_objective(ObjectiveSense::Maximize, x[0] * x[1])
        .unwrap();
    assert!(matches!(m.presolve(), Err(ModelError::NotLinear(_))));
}

#[test]
fn objectives_are_taken_in_the_order_of_their_priorities() {
    let mut dice = Dice(0x0b1ec7);
    let (mut levels, mut cut) = (0, 0);
    for case in 0..250 {
        let mut m = Model::new();
        let x = m.add_vars(VarType::Integer, 0.0, 4.0, &[3]).unwrap();
        let row = [0; 3].map(|_| dice.within(-3, 3));
        let least = dice.within(-4, 3);
        let body = (0..3).map(|j| row[j] * x[j]).sum::<Expr>();
        m.add_constraint(least, body, INF).unwrap();
        let own = m.solve().unwrap();
        let all: Vec<[f64; 3]> = (0..125)
            .map(|k| [k % 5, k / 5 % 5, k / 25].map(|v| v as f64))
            .filter(|p| (0..3).map(|j| row[j] * p[j]).sum::<f64>() >= least)
            .collect();
        let sense = match dice.up_to(2) {
            0 => ObjectiveSense::Minimize,
            _ => ObjectiveSense::Maximize,
        };
        let sign = if sense == ObjectiveSense::Minimize {
            1.0
        } else {
            -1.0
        };
        // Costs, weight, priority, tolerances.
        let list: Vec<([f64; 3], f64, i32, f64, f64)> = (0..1 + dice.up_to(4))
            .map(|_| {
                let absolute = [0.0, 1.0, 2.0, INF][dice.up_to(4)];
                let relative = [0.0, 0.25, 0.5][dice.up_to(3)];
                let costs = [0; 3].map(|_| dice.within(-4, 4));
                let weight = [1.0, 2.0, -1.0][dice.up_to(3)];
                (costs, weight, dice.up_to(3) as i32, absolute, relative)
            })
            .collect();
        let given: Vec<Objective> = (list.iter())
            .map(|&(c, w, p, a, r)| {
                let body = (0..3).map(|j| c[j] * x[j]).sum::<Expr>();
                Objective::new(body).weight(w).priority(p).tolerance(a, r)
            })
            .collect();
        let found = m.solve_objectives(sense, &given).unwrap();
        let mut left = all.clone();
        let mut truth = Vec::new();
        for p in (0..3).rev() {
            let level: Vec<_> = list.iter().filter(|o| o.2 == p).collect();
            if level.is_empty() {
                continue;
            }
            let value = |x: &[f64; 3]| {
                let one = |o: &&([f64; 3], f64, i32, f64, f64)| {
                    o.1 * (0..3).map(|j| o.0[j] * x[j]).sum::<f64>()
                };
                sign * level.iter().map(one).sum::<f64>()
            };
            let Some(best) = left.iter().map(value).reduce(f64::min) else {
                truth.push(None);
                break;
            };
            let give = level
                .iter()
                .map(|o| o.3.min(o.4 * best.abs()))
                .fold(INF, f64::min);
            truth.push(Some(sign * best));
            let before = left.len();
            left.retain(|x| value(x) <= best + give + 1e-9);
            cut += usize::from(left.len() < before);
            levels += 1;
        }
        let ours: Vec<Option<f64>> = found.iter().map(|o| o.objective).collect();
        assert_eq!(ours.len(), truth.len(), "case {case}: {ours:?} {truth:?}");
        for (a, b) in ours.iter().zip(&truth) {
            let same = a.is_some() == b.is_some();
            assert!(
                same && near(a.unwrap_or(0.0), b.unwrap_or(0.0), 1e-6),
                "{ours:?} {truth:?}"
            );
        }
        // The model is the one it was.
        assert_eq!(m.solve().unwrap().objective, own.objective);
    }
    println!("{levels} levels, {cut} of them left out a point");
    assert!(levels > 300 && cut > 200);
}

#[test]
fn an_objective_need_not_be_linear() {
    let mut m = Model::new();
    let x = m.add_vars(VarType::Continuous, -3.0, 3.0, &[2]).unwrap();
    // The circle of radius 2, up to a quarter, and on it the least product.
    let far = Objective::new((x[0].pow(2.0) + x[1].pow(2.0) - 4.0).abs()).priority(1);
    let product = Objective::new(x[0] * x[1]);
    let list = [product, far.tolerance(0.25, INF)];
    let found = m.solve_objectives(ObjectiveSense::Minimize, &list).unwrap();
    assert!(near(found[0].objective.unwrap(), 0.0, 1e-5), "{found:?}");
    assert!(
        near(found[1].objective.unwrap(), -4.25 / 2.0, 1e-4),
        "{found:?}"
    );
    for wrong in [
        Objective::new(x[0]).weight(INF),
        Objective::new(x[0]).tolerance(-1.0, 0.0),
        Objective::new(x[0]).tolerance(0.0, f64::NAN),
    ] {
        let refused = m.solve_objectives(ObjectiveSense::Minimize, &[wrong]);
        assert!(matches!(refused, Err(ModelError::BadNumber(_))));
    }
    // Without an end, the first solve is the last.
    let y = m.add_var(VarType::Continuous, 0.0, INF).unwrap();
    let list = [Objective::new(y).priority(3), Objective::new(x[0])];
    let found = m.solve_objectives(ObjectiveSense::Maximize, &list).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].status, SolveStatus::Unbounded);
}
