//! What `Model::solve_lp` says beside the solution (#3020), against the definitions: a basis by
//! its values, a tableau by its equations, a range by solving again at and beyond its ends, a
//! ray by walking along it.

use discopt_solver::{
    Basis, BasisStatus, Constr, Expr, LpAnswer, Member, Model, ModelError, ObjectiveSense, Range,
    SolveStatus, Var, VarType,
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

/// A linear program in the numbers it was made of.
struct Lp {
    m: Model,
    vars: Vec<(Var, f64, f64)>,
    rows: Vec<(Constr, Vec<(Var, f64)>, f64, f64, f64)>,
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
    fn given(&self, basis: &Basis) -> (Vec<(Var, BasisStatus)>, Vec<(Constr, BasisStatus)>) {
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
