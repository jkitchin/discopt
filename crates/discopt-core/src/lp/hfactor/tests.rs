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
