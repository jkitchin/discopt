//! The `HFactor` build port against HiGHS 1.15.1, bit for bit, on the fixtures in
//! `testdata/` (see its README): two real simplex bases and five singular variants.

use super::replay::{compare, factor, parse_basis, parse_dump};

const FIXTURES: &[(&str, i32)] = &[
    ("csched008_root", 0),
    ("swath1_root", 0),
    ("csched008_dup0", 1),
    ("csched008_dup1", 1),
    ("csched008_dup2", 1),
    ("csched008_norow", 1),
    ("csched008_tiny", 1),
];

fn fixture(name: &str, ext: &str) -> String {
    let path = format!(
        "{}/src/lp/hfactor/testdata/{name}.{ext}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Every array of the factor -- `L`, `U`, their row-wise copies, the pivot order and
/// record, the permuted `basic_index`, the statistics -- equals HiGHS's bit for bit.
#[test]
fn build_is_bit_identical_to_highs() {
    let mut compared = 0usize;
    for &(name, want_deficiency) in FIXTURES {
        let a = parse_basis(&fixture(name, "txt"));
        let dump = parse_dump(&fixture(name, "highs"));
        let (f, basic, def) = factor(&a);
        assert_eq!(def, want_deficiency, "{name}: rank deficiency");
        let c = compare(&f, &basic, def, &dump);
        assert!(c.mismatches.is_empty(), "{name}: {:?}", c.mismatches);
        assert!(
            c.compared > 1000,
            "{name}: only {} values compared",
            c.compared
        );
        compared += c.compared;
    }
    assert!(compared > 50_000, "only {compared} values compared");
}

/// A factor object is reused across builds in the simplex. A second build on the same
/// object reproduces the first exactly (no state leaks between builds), and a build of
/// one basis after another basis reproduces a fresh build.
#[test]
fn rebuilding_on_one_object_matches_a_fresh_build() {
    let a = parse_basis(&fixture("csched008_root", "txt"));
    let s = parse_basis(&fixture("csched008_dup0", "txt"));
    let dump_a = parse_dump(&fixture("csched008_root", "highs"));
    let mut f = super::HFactor::setup(
        &a,
        a.num_row,
        super::DEFAULT_PIVOT_THRESHOLD,
        super::DEFAULT_PIVOT_TOLERANCE,
    );
    let mut checked = 0;
    for m in [&a, &s, &a] {
        let mut basic: Vec<i32> = (0..m.num_row).collect();
        let def = f.build(m, &mut basic);
        if std::ptr::eq(m, &a) {
            let c = compare(&f, &basic, def, &dump_a);
            assert!(c.mismatches.is_empty(), "{:?}", c.mismatches);
            checked += 1;
        }
    }
    assert_eq!(checked, 2);
}

/// `setup_reuse` (the simplex's refactor path: one `HFactor` per LP, re-set up for
/// each new basis matrix) gives HiGHS's factor bit for bit, after the previous build
/// was updated, and across matrices of different sizes of entries, including after a
/// singular build.
#[test]
fn setup_reuse_after_updates_matches_highs() {
    use super::replay::{parse_update_spec, run_update_spec};
    let a = parse_basis(&fixture("csched008_root", "txt"));
    let dump_a = parse_dump(&fixture("csched008_root", "highs"));
    let (mut f, _, def) = factor(&a);
    assert_eq!(def, 0);
    let spec = parse_update_spec(&fixture("csched008_root", "uspec"));
    run_update_spec(&mut f, &spec);
    let mut checked = 0usize;
    for (name, want) in [
        ("csched008_dup0", 1),
        ("csched008_root", 0),
        ("csched008_norow", 1),
        ("csched008_root", 0),
    ] {
        let m = if name == "csched008_root" {
            a.clone()
        } else {
            parse_basis(&fixture(name, "txt"))
        };
        let dump = if name == "csched008_root" {
            dump_a.clone()
        } else {
            parse_dump(&fixture(name, "highs"))
        };
        f.setup_reuse(
            &m,
            m.num_row,
            super::DEFAULT_PIVOT_THRESHOLD,
            super::DEFAULT_PIVOT_TOLERANCE,
        );
        let mut basic: Vec<i32> = (0..m.num_row).collect();
        let def = f.build(&m, &mut basic);
        assert_eq!(def, want, "{name}: rank deficiency");
        let c = compare(&f, &basic, def, &dump);
        assert!(c.mismatches.is_empty(), "{name}: {:?}", c.mismatches);
        assert!(c.compared > 1000, "{name}: only {} compared", c.compared);
        checked += 1;
    }
    assert_eq!(checked, 4);
}

/// FTRAN and BTRAN after a build equal HiGHS's on every case: the result count, the
/// order of the index list, every nonzero's bits and the synthetic tick. The cases
/// cover both the full-pass and the hyper-sparse solves, with and without an index list.
#[test]
fn solves_are_bit_identical_to_highs() {
    use super::replay::{parse_solve_output, parse_spec, run_spec};
    let mut cases = 0usize;
    for name in ["csched008_root", "swath1_root"] {
        let a = parse_basis(&fixture(name, "txt"));
        let (f, _, def) = factor(&a);
        assert_eq!(def, 0);
        let spec = parse_spec(&fixture(name, "spec"));
        let theirs = parse_solve_output(&fixture(name, "solves"));
        let ours = run_spec(&f, &spec);
        assert_eq!(ours.len(), theirs.len());
        for (k, (o, h)) in ours.iter().zip(&theirs).enumerate() {
            assert_eq!(o, h, "{name} case {k}");
            cases += 1;
        }
    }
    assert!(cases >= 80, "only {cases} solve cases compared");
}

/// FTRAN of each basis column gives the unit vector of the row it was pivoted on, and
/// BTRAN of a unit vector gives a row of `B⁻¹` that reproduces it against the basis
/// columns: the solves are the inverse of the built basis, independently of HiGHS.
#[test]
fn solves_invert_the_basis() {
    use super::solve::HVector;
    let a = parse_basis(&fixture("csched008_root", "txt"));
    let (f, basic, def) = factor(&a);
    assert_eq!(def, 0);
    let m = a.num_row as usize;
    let mut checked = 0usize;
    let mut v = HVector::new(a.num_row);
    for (row, &var) in basic.iter().enumerate() {
        // FTRAN of the column of the variable pivoted on `row` is e_row.
        v.clear();
        let (s, e) = (
            a.start[var as usize] as usize,
            a.start[var as usize + 1] as usize,
        );
        for (k, idx) in (s..e).enumerate() {
            v.array[a.index[idx] as usize] = a.value[idx];
            v.index[k] = a.index[idx];
        }
        v.count = (e - s) as i32;
        f.ftran_call(&mut v, 0.0);
        for i in 0..m {
            let want = if i == row { 1.0 } else { 0.0 };
            assert!(
                (v.array[i] - want).abs() < 1e-9,
                "ftran col {var}: x[{i}] = {}",
                v.array[i]
            );
            checked += 1;
        }
        v.count = -1;
    }
    // BTRAN of e_r gives y with y . B[:, basic[c]] = [c == r] for every position c.
    for r in (0..m).step_by(7) {
        v.clear();
        v.array[r] = 1.0;
        v.index[0] = r as i32;
        v.count = 1;
        f.btran_call(&mut v, 0.0);
        for (c, &var) in basic.iter().enumerate() {
            let (s, e) = (
                a.start[var as usize] as usize,
                a.start[var as usize + 1] as usize,
            );
            let dot: f64 = (s..e)
                .map(|k| v.array[a.index[k] as usize] * a.value[k])
                .sum();
            let want = if c == r { 1.0 } else { 0.0 };
            assert!(
                (dot - want).abs() < 1e-9,
                "btran e_{r} . col at {c} = {dot}"
            );
            checked += 1;
        }
        v.count = -1;
    }
    assert!(checked > 70_000, "only {checked} entries checked");
}

/// 40 Forrest-Tomlin updates equal HiGHS's: the pivot rows (each chosen from the FTRAN
/// of the entering column through the factor as updated so far) and the U / UR /
/// row-eta arrays after the last. The fixture drops HiGHS's check solves to stay small
/// (they are dense after updates); the solves after updates are checked by
/// `updated_factor_inverts_the_updated_basis` here and bit for bit by
/// `hfactor_update_replay` over the full corpus.
#[test]
fn updates_are_bit_identical_to_highs() {
    use super::replay::{
        compare_after_updates, parse_update_output, parse_update_spec, run_update_spec,
    };
    let a = parse_basis(&fixture("csched008_root", "txt"));
    let (mut f, _, def) = factor(&a);
    assert_eq!(def, 0);
    let spec = parse_update_spec(&fixture("csched008_root", "uspec"));
    let (theirs, dump) = parse_update_output(&fixture("csched008_root", "updates"));
    let ours = run_update_spec(&mut f, &spec);
    assert_eq!(ours.rows.len(), 40);
    assert_eq!(ours.rows, theirs.rows);
    assert!(
        theirs.checks.is_empty(),
        "the fixture is expected without check solves"
    );
    let c = compare_after_updates(&f, &dump);
    assert!(c.mismatches.is_empty(), "{:?}", c.mismatches);
    assert!(
        c.compared > 5_000,
        "only {} array values compared",
        c.compared
    );
}

/// After every update, FTRAN of each row's current basis column (the entering column
/// where a basis change put one) is that row's unit vector: the updated factor is the
/// inverse of the updated basis, independently of HiGHS.
#[test]
fn updated_factor_inverts_the_updated_basis() {
    use super::replay::parse_update_spec;
    use super::solve::HVector;
    let a = parse_basis(&fixture("csched008_root", "txt"));
    let (mut f, basic, def) = factor(&a);
    assert_eq!(def, 0);
    let m = a.num_row as usize;
    // Column of the basis at each row, as (row, value) entries.
    let mut cols: Vec<Vec<(i32, f64)>> = basic
        .iter()
        .map(|&j| {
            let (s, e) = (
                a.start[j as usize] as usize,
                a.start[j as usize + 1] as usize,
            );
            (s..e).map(|k| (a.index[k], a.value[k])).collect()
        })
        .collect();
    let steps = parse_update_spec(&fixture("csched008_root", "uspec"));
    let (mut aq, mut ep, mut v) = (
        HVector::new(m as i32),
        HVector::new(m as i32),
        HVector::new(m as i32),
    );
    let mut checked = 0usize;
    for (step, s) in steps.iter().enumerate() {
        aq.clear();
        for (k, &(i, x)) in s.column.iter().enumerate() {
            aq.array[i as usize] = x;
            aq.index[k] = i;
        }
        aq.count = s.column.len() as i32;
        aq.pack_flag = true;
        f.ftran_call(&mut aq, s.density);
        let (r, _) = aq
            .array
            .iter()
            .enumerate()
            .fold((0usize, 0.0f64), |b, (i, x)| {
                if x.abs() > b.1 {
                    (i, x.abs())
                } else {
                    b
                }
            });
        ep.clear();
        ep.array[r] = 1.0;
        ep.index[0] = r as i32;
        ep.count = 1;
        ep.pack_flag = true;
        f.btran_call(&mut ep, s.density);
        f.update_ft(&aq, &ep, r as i32);
        cols[r] = s.column.clone();
        if step % 5 != 4 {
            continue;
        }
        for (row, col) in cols.iter().enumerate() {
            v.count = -1;
            v.clear();
            for (k, &(i, x)) in col.iter().enumerate() {
                v.array[i as usize] = x;
                v.index[k] = i;
            }
            v.count = col.len() as i32;
            f.ftran_call(&mut v, 0.0);
            for i in 0..m {
                let want = if i == row { 1.0 } else { 0.0 };
                assert!(
                    (v.array[i] - want).abs() < 1e-8,
                    "step {step}: row {row}, x[{i}] = {}",
                    v.array[i]
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 500_000, "only {checked} entries checked");
}
