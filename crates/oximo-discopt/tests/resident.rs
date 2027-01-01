//! Solves that go on with the model of the one before, and infeasible subsystems.

use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions, DiscoptPersistent};
use oximo_solver::{
    InfeasibilityDiagnosis, ModelPersistentExt, ModelSolveExt, PersistentSolver, Solver,
    SolverError, TerminationStatus as T, UniversalOptionsExt, VarBoundKind,
};

#[track_caller]
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} is not {b}");
}

/// Solve on `kept` and anew: the same answer, which is returned.
#[track_caller]
fn both(kept: &mut DiscoptPersistent, m: &Model) -> Option<f64> {
    let opts = DiscoptOptions::default();
    let a = kept.solve(m, &opts).unwrap();
    let b = Discopt::new().solve(m, &opts).unwrap();
    assert_eq!(a.termination, b.termination);
    if let (Some(a), Some(b)) = (a.objective(), b.objective()) {
        close(a, b);
    }
    a.objective()
}

#[test]
fn every_edit_is_made_on_the_model_in_memory() {
    let m = Model::untyped("resident");
    param!(m, p = 2.0);
    param!(m, unused = 7.0);
    param!(m, cap = 100.0);
    param!(m, low = 0.0);
    variable!(m, low <= x <= 5.0);
    objective!(m, Max, p * x + 3.0);
    let mut kept = Discopt::new().persistent();
    let opts = DiscoptOptions::default();
    let first = kept.solve(&m, &opts).unwrap();
    close(first.objective().unwrap(), 13.0);
    unused.set_param_value(9.0).unwrap();
    let second = kept.solve(&m, &opts).unwrap();
    assert_eq!(first.value_of(unused), Ok(Some(7.0)));
    assert_eq!(second.value_of(unused), Ok(Some(9.0)));
    let mut now = |m: &Model| both(&mut kept, m);

    // The objective, a new variable and a new row.
    variable!(m, 0.0 <= y <= 1.0);
    let row = constraint!(m, row, x + y <= 3.0);
    objective!(m, Max, p * x + 3.0 + y);
    close(now(&m).unwrap(), 9.0);
    p.set_param_value(4.0).unwrap();
    close(now(&m).unwrap(), 15.0);
    // A side, no side at all, a row that is off and on again.
    let limit = constraint!(m, limit, x * x <= cap);
    close(now(&m).unwrap(), 15.0);
    cap.set_param_value(4.0).unwrap();
    close(now(&m).unwrap(), 12.0);
    m.set_constraint_active(row, false).unwrap();
    m.set_constraint_active(limit, false).unwrap();
    close(now(&m).unwrap(), 24.0);
    m.set_constraint_active(limit, true).unwrap();
    close(now(&m).unwrap(), 12.0);
    // Bounds, and no solution in between.
    low.set_param_value(3.0).unwrap();
    assert_eq!(now(&m), None);
    low.set_param_value(1.5).unwrap();
    m.set_bounds(y, 0.0, 0.5).unwrap();
    close(now(&m).unwrap(), 11.5);
    m.set_bounds(x, f64::NEG_INFINITY, 1.0).unwrap();
    close(now(&m).unwrap(), 7.5);
    m.fix(x, -1.0).unwrap();
    close(now(&m).unwrap(), -0.5);
    m.set_bounds(x, -5.0, 5.0).unwrap();
    // Every other kind of constraint, and what its parameters change.
    param!(m, radius = 1.0);
    variable!(m, b, Bin);
    m.add_soc_constraint("cone", [x, y], m.__constant(0.0) + radius);
    let switch = indicator_constraint!(m, switch, b == 1 => x <= -0.25);
    m.add_sos_constraint("one", SosType::Sos1, [(x, 1.0), (y, 2.0)]);
    objective!(m, Max, x + 2.0 * b);
    close(now(&m).unwrap(), 1.75);
    radius.set_param_value(0.125).unwrap();
    close(now(&m).unwrap(), 0.125);
    m.set_constraint_active(switch, false).unwrap();
    close(now(&m).unwrap(), 2.125);

    assert_eq!(kept.build_count(), 1);
    assert!(kept.reuse_count() > 10);
}

#[test]
fn a_new_start_where_the_old_model_is_no_use() {
    let a = Model::untyped("a");
    variable!(a, 0.0 <= x <= 5.0, Int);
    objective!(a, Max, x);
    let b = Model::untyped("b");
    variable!(b, 0.0 <= y <= 4.0);
    objective!(b, Max, y);
    let mut kept = Discopt::new().persistent();
    close(both(&mut kept, &a).unwrap(), 5.0);
    close(both(&mut kept, &b).unwrap(), 4.0);
    close(both(&mut kept, &a).unwrap(), 5.0);
    assert_eq!((kept.build_count(), kept.reuse_count()), (3, 0));
    // An option once set stays, unlike the ones every call sets.
    let opts = DiscoptOptions::default().param("nlp.max_iter", 500);
    kept.solve(&a, &opts).unwrap();
    assert_eq!(kept.build_count(), 4);
    kept.solve(&a, &opts.clone().max_nodes(3).threads(1))
        .unwrap();
    assert_eq!((kept.build_count(), kept.reuse_count()), (4, 1));
    close(both(&mut kept, &a).unwrap(), 5.0);
    assert_eq!(kept.build_count(), 5);

    // A model that is refused leaves the last one, any other error does not.
    objective!(a, Max, x.floor());
    let plain = DiscoptOptions::default();
    let why = kept.solve(&a, &plain).unwrap_err();
    assert!(matches!(why, SolverError::IncompatibleModel(_)));
    objective!(a, Max, 2.0 * x);
    close(both(&mut kept, &a).unwrap(), 10.0);
    assert_eq!(kept.build_count(), 5);
    kept.solve(&a, &plain.clone().param("nonsense", 1.0))
        .unwrap_err();
    close(both(&mut kept, &a).unwrap(), 10.0);
    kept.reset();
    close(both(&mut kept, &a).unwrap(), 10.0);
}

/// The model typed for the solver, as oximo's users mostly write it.
#[test]
fn a_model_typed_for_the_solver() {
    let m = Model::<Discopt>::new("typed");
    variable!(m, 0.0 <= x <= 5.0);
    variable!(m, 0.0 <= y <= 5.0);
    constraint!(m, row, x.exp() + y <= 4.0);
    objective!(m, Max, x + 0.1 * y);
    let r = m.solve(&DiscoptOptions::default()).unwrap();
    assert_eq!(r.termination, T::Optimal);
    close(r.objective().unwrap(), 4.0_f64.ln());
    let mut kept = m.persistent();
    close(
        kept.solve(&DiscoptOptions::default())
            .unwrap()
            .objective()
            .unwrap(),
        4.0_f64.ln(),
    );
}

#[test]
fn an_infeasible_subsystem_has_every_kind_of_member() {
    let opts = DiscoptOptions::default();
    let m = Model::untyped("rows and bounds");
    variable!(m, 0.0 <= x <= 1.0);
    variable!(m, 0.0 <= y <= 1.0);
    variable!(m, 0.0 <= z <= 1.0);
    constraint!(m, idle, x + y + z <= 3.0);
    let row = constraint!(m, row, x + y >= 3.0);
    objective!(m, Min, x);
    let iis = Discopt::new().compute_iis(&m, &opts).unwrap();
    assert_eq!(iis.constraints, [row.row_id()]);
    let upper = |v: Option<VarId>| (v.unwrap(), VarBoundKind::Upper);
    assert_eq!(iis.var_bounds, [upper(x.var_id()), upper(y.var_id())]);
    assert!(iis.report(&m).to_string().contains("row"));

    let m = Model::untyped("cone, set and switch");
    variable!(m, -9.0 <= x <= 9.0);
    variable!(m, -9.0 <= y <= 9.0);
    variable!(m, b, Bin);
    let cone = m.add_soc_constraint("cone", [x, y], m.__constant(1.0));
    let set = m.add_sos_constraint("set", SosType::Sos1, [(x, 1.0), (y, 2.0)]);
    let on = constraint!(m, on, b >= 1.0);
    let switch = indicator_constraint!(m, switch, b == 1 => x + y >= 1.2);
    objective!(m, Feasibility);
    let iis = Discopt::new().persistent().compute_iis(&m, &opts).unwrap();
    assert_eq!(iis.soc_constraints.len(), 1);
    assert_eq!(iis.sos_constraints, [set.sos_id()]);
    assert_eq!(iis.constraints, [on.row_id()]);
    assert_eq!(iis.indicator_constraints.len(), 1);
    assert_eq!(iis.len(), 4, "{}", iis.report(&m));
    let _ = (cone, switch);

    // Integrality is not a member, and a model with a solution has none.
    let m = Model::untyped("integers");
    variable!(m, 0.2 <= n <= 0.8, Int);
    objective!(m, Min, n);
    let iis = Discopt::new().compute_iis(&m, &opts).unwrap();
    assert_eq!(iis.len(), 2);
    m.set_bounds(n, 0.0, 0.8).unwrap();
    let why = Discopt::new().compute_iis(&m, &opts).unwrap_err();
    assert!(why.to_string().contains("no IIS"), "{why}");
}

#[test]
fn initial_values_do_not_undo_what_the_last_solve_found() {
    let m = Model::untyped("initial");
    variable!(m, 0 <= x <= 3, Int);
    variable!(m, 0 <= y <= 3, Int);
    variable!(m, 0.0 <= z <= 3.0);
    constraint!(m, row, 12.0 * x + 7.0 * y + 11.0 * z <= 47.5);
    objective!(
        m,
        Max,
        24.0 * x + 13.0 * y + 23.0 * z - x * x - 0.5 * y * y - z * z
    );

    let opts = DiscoptOptions::default();
    for initial in [false, true] {
        if initial {
            m.set_initial(x, 1.0).unwrap();
        }
        let mut kept = Discopt::new().persistent();
        let work = |r: &oximo_solver::SolverResult| (r.node_count.unwrap(), r.iterations);
        let first = kept.solve(&m, &opts).unwrap();
        assert!(work(&first).1 > 0);

        let best = first.objective().unwrap();
        let again = kept.solve(&m, &opts).unwrap();
        assert_eq!(work(&again), (0, 0), "initial: {initial}");

        close(again.objective().unwrap(), best);
        m.set_initial(y, 0.5).unwrap();
        let again = kept.solve(&m, &opts).unwrap();
        assert_eq!(work(&again), (0, 0), "initial: {initial}");

        close(again.objective().unwrap(), best);
        let opts = opts.clone().param("keep_search", 0.0);
        for _ in 0..2 {
            assert!(work(&kept.solve(&m, &opts).unwrap()).1 > 0);
        }
    }
}
