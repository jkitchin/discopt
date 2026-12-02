"""#2395 / #2396: the Gate-1 flash solves cold.

Two halves, each necessary (measured on the five smoke temperatures, 60 s, GDP and
SOS1: boxes alone certify 3/10, the heuristic changes alone 6/10, both 10/10):

* the fixture bounds every Peng--Robinson root variable to an interval-certified
  enclosure of the root it can take (``root_enclosures``), so propagation is no
  longer stuck at the shared ``[1e-4, 1.5]`` box behind big-M rows;
* ``one_hot_config_subnlp`` treats ``sum(binaries) <= 1`` rows (the SOS1 lowering
  of a complementarity pair) as selection groups with "none" ranked last, and a
  candidate whose zero start sits on a domain singularity takes its one solve
  from the box midpoint.
"""

from __future__ import annotations

import discopt._relax.primal_heuristics as ph
import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.gdp_reformulate import reformulate_gdp
from discopt.benchmarks.problems.pounce_flash import (
    ROOT_LB,
    ROOT_UB,
    SMOKE_TEMPERATURES,
    _numeric_eos,
    build_pounce_flash,
    comparison_record_failures,
    root_enclosures,
    solve_flash_temperature,
    validate_oracle_equivalence,
)
from discopt.mpec import complementarity, reformulate_sos1

# ---------------------------------------------------------------------------
# Fixture: interval-certified root boxes
# ---------------------------------------------------------------------------


def _boundary_points(temperature: float, grid: np.ndarray) -> list[float]:
    """``w0`` values bracketing each discriminant sign change to ~1e-12."""
    disc = np.array([_numeric_eos(np.array([w, 1.0 - w]), temperature)[1] for w in grid])
    out = []
    for k in np.nonzero(np.diff(np.sign(disc)) != 0)[0]:
        lo, hi = float(grid[k]), float(grid[k + 1])
        d_lo = disc[k]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            d_mid = _numeric_eos(np.array([mid, 1.0 - mid]), temperature)[1]
            if np.sign(d_mid) == np.sign(d_lo):
                lo, d_lo = mid, d_mid
            else:
                hi = mid
        out.extend([lo, hi])
    return out


@pytest.mark.parametrize("temperature", SMOKE_TEMPERATURES)
def test_root_enclosure_contains_every_sampled_root(temperature):
    boxes = root_enclosures(temperature)
    assert boxes.three_root is not None and boxes.one_root is not None
    grid = np.linspace(0.0, 1.0, 4001)
    samples = np.concatenate([grid, _boundary_points(temperature, grid)])
    checked = 0
    for w0 in samples:
        _, disc, roots = _numeric_eos(np.array([w0, 1.0 - w0]), temperature)
        if disc <= 0.0 and roots.size == 3:
            for k in range(3):
                lo, hi = boxes.enclosure[f"r{k}"]
                assert lo <= roots[k] <= hi, (temperature, w0, k, roots, lo, hi)
                checked += 1
        elif disc > 0.0 and roots.size == 1:
            # (Within ~1e-20 of the boundary np.roots reports the near-double
            # complex pair as real; such a sample identifies no "one" root.)
            lo, hi = boxes.enclosure["one"]
            assert lo <= roots[0] <= hi, (temperature, w0, roots, lo, hi)
            checked += 1
    assert checked > 3 * len(grid) // 2, "the sample hit too few roots to test anything"


@pytest.mark.parametrize("temperature", SMOKE_TEMPERATURES)
def test_root_boxes_are_tight_and_inside_the_original_box(temperature):
    boxes = root_enclosures(temperature)
    widths = [hi - lo for lo, hi in boxes.three_root] + [boxes.one_root[1] - boxes.one_root[0]]
    # The point of the boxes: every root variable loses most of [1e-4, 1.5].
    assert max(widths) < 0.5 * (ROOT_UB - ROOT_LB), widths
    for lo, hi in (*boxes.three_root, boxes.one_root, boxes.liquid, boxes.vapor):
        assert ROOT_LB <= lo < hi <= ROOT_UB
    # The sorted-root boxes are ordered.
    (l0, h0), (l1, h1), (l2, h2) = boxes.three_root
    assert l0 <= l1 <= l2 and h0 <= h1 <= h2


def test_root_boxes_enclose_the_issue_scan_at_250k():
    """#2395's 20001-point scan at 250 K (unwidened) lies inside the certified boxes."""
    boxes = root_enclosures(250.0)
    scanned = [(0.03091, 0.03654), (0.09983, 0.46495), (0.47023, 0.84977)]
    for (lo, hi), (s_lo, s_hi) in zip(boxes.three_root, scanned):
        assert lo <= s_lo and s_hi <= hi
    assert boxes.one_root[0] <= 0.03655 and 0.04237 <= boxes.one_root[1]


@pytest.mark.parametrize("temperature", SMOKE_TEMPERATURES)
@pytest.mark.parametrize("encoding", ["disjunctive", "fixed"])
def test_bounded_model_still_admits_the_oracle(temperature, encoding):
    problem = build_pounce_flash(temperature, root_encoding=encoding)
    measured = validate_oracle_equivalence(problem)
    assert measured["bound"]["value"] == 0.0
    single = problem.variables["one_root_z"]
    assert np.all(single.ub < ROOT_UB), "the per-root boxes were not applied"


# ---------------------------------------------------------------------------
# Solver: packing rows are selection groups, "none" last
# ---------------------------------------------------------------------------


def _sos1_pair_model():
    m = dm.Model("sos1_pair")
    a = m.continuous("a", lb=0.0, ub=1.0)
    b = m.continuous("b", lb=0.0, ub=1.0)
    m.subject_to(a + b >= 0.5)
    m.minimize(a)
    reformulate_sos1(m, [complementarity(a, b, name="p")])
    return reformulate_gdp(m)


def test_sos1_lowered_pair_is_a_packing_selection_group():
    m = _sos1_pair_model()
    mask = ph._get_integer_mask(m)
    groups = ph._scan_selection_rows(m, mask, mask.size, packing=True)
    assert len(groups) == 1
    group, is_packing = groups[0]
    assert is_packing and len(group) == 2 and np.all(mask[group])
    # The equality-only consumers (the #280 swap move, the dive) are unchanged.
    assert ph._scan_one_hot_rows(m, mask, mask.size) == []


def test_packing_group_tries_its_members_not_none(monkeypatch):
    """ "none" is ranked last, so a two-member pair's two choices are its members."""
    m = _sos1_pair_model()
    mask = ph._get_integer_mask(m)
    group, _ = ph._scan_selection_rows(m, mask, mask.size, packing=True)[0]
    seeds: list[np.ndarray] = []

    def _record(_model, seed, **_kw):
        seeds.append(np.asarray(seed, dtype=np.float64).copy())
        return None

    monkeypatch.setattr(ph, "subnlp", _record)
    monkeypatch.setattr(ph, "one_hot_config_dive", lambda *a, **kw: [])
    x_relax = np.zeros(mask.size)
    x_relax[group] = [0.2, 0.1]  # the relaxation puts most weight on "none"
    ph.one_hot_config_subnlp(m, x_relax)
    picks = [tuple(int(round(v)) for v in s[group]) for s in seeds]
    assert picks == [(1, 0), (0, 1)], picks


def test_general_packing_rows_are_not_groups():
    """Only SOS1 selector rows are packing groups (review of #2397).

    "None last" is justified only where a selector merely *permits* its member;
    in a general ``z0 + z1 <= 1`` row "none" may be the best or only choice, so
    such a row stays in the residual search exactly as before.
    """
    m = dm.Model("general_packing")
    y = m.binary("y", 2)
    z = m.binary("z", 2)
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.subject_to(y[0] + y[1] == 1)
    m.subject_to(z[0] + z[1] <= 1)
    m.subject_to(z[0] + z[1] <= x)
    m.minimize((x - 0.5) ** 2 + y[0] + 5 * (z[0] + z[1]))
    mask = ph._get_integer_mask(m)
    groups = ph._scan_selection_rows(m, mask, mask.size, packing=True)
    assert groups == [([0, 1], False)], groups
    # ... while the SOS1 lowering marks its own selector row.
    lowered = _sos1_pair_model()
    marked = [c for c in lowered._constraints if c.origin == "sos1_selector"]
    assert len(marked) == 1 and marked[0].sense == "<="
    # A declared field survives the copy path ``subject_to`` uses to name rows.
    import dataclasses

    assert dataclasses.replace(marked[0], name="renamed").origin == "sos1_selector"


def test_packing_rows_over_general_integers_are_not_groups(monkeypatch):
    m = dm.Model("general_int_packing")
    k = m.integer("k", shape=2, lb=-3, ub=3)
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.subject_to(k[0] + k[1] <= 1)
    m.minimize(x)
    called: list[np.ndarray] = []
    monkeypatch.setattr(ph, "subnlp", lambda _m, s, **_kw: called.append(s))
    assert ph.one_hot_config_subnlp(m, np.zeros(3)) == []
    assert called == [], "a packing row over non-0/1 integers was searched as a group"


# ---------------------------------------------------------------------------
# Solver: a singular zero start is replaced by the box midpoint
# ---------------------------------------------------------------------------


def _log_floor_gdp(lb: float):
    m = dm.Model("log_floor")
    y = m.binary("y", 2)
    x = m.continuous("x", shape=2, lb=lb, ub=1.0)
    m.subject_to(y[0] + y[1] == 1, name="pick")
    m.subject_to(x[0] + x[1] == 1.0)
    m.subject_to(dm.log(x[0]) - dm.log(x[1]) == 0.5 - y[0])
    m.minimize(0.0 * x[0])
    return m


def test_singularity_gate_measures_the_start():
    m = _log_floor_gdp(1.0e-12)
    ev = ph.cached_evaluator(m)
    lb, ub = ph._get_variable_bounds(m)
    mask = ph._get_integer_mask(m)
    zero = np.clip(0.0, lb, ub)
    zero[mask] = [1.0, 0.0]
    mid = ph._interior_continuous_start(zero, mask, lb, ub)
    assert ph._start_is_singular(ev, zero, mid)
    assert not ph._start_is_singular(ev, mid, mid)


def test_singularity_gate_ignores_a_large_constant_coefficient():
    """A big-M of 1e9 has that slope everywhere; the zero start is not the problem."""
    m = dm.Model("big_m")
    y = m.binary("y", 2)
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.subject_to(y[0] + y[1] == 1)
    m.subject_to(1.0e9 * x <= 1.0e9 * y[0])
    m.minimize(x)
    ev = ph.cached_evaluator(m)
    lb, ub = ph._get_variable_bounds(m)
    mask = ph._get_integer_mask(m)
    zero = np.clip(0.0, lb, ub)
    zero[mask] = [1.0, 0.0]
    assert not ph._start_is_singular(ev, zero, ph._interior_continuous_start(zero, mask, lb, ub))


@pytest.mark.parametrize(("lb", "expect_interior"), [(1.0e-12, True), (0.1, False)])
def test_wave_solves_a_singular_candidate_from_the_midpoint(monkeypatch, lb, expect_interior):
    m = _log_floor_gdp(lb)
    mask = ph._get_integer_mask(m)
    lb_v, ub_v = ph._get_variable_bounds(m)
    seeds: list[np.ndarray] = []

    def _record(_model, seed, **_kw):
        seeds.append(np.asarray(seed, dtype=np.float64).copy())
        return None

    monkeypatch.setattr(ph, "subnlp", _record)
    monkeypatch.setattr(ph, "one_hot_config_dive", lambda *a, **kw: [])
    ph.one_hot_config_subnlp(m, np.full(mask.size, 0.5))
    assert len(seeds) == 2, "one solve per candidate configuration (#1004)"
    cont = ~mask
    expected = 0.5 * (lb_v + ub_v) if expect_interior else np.clip(0.0, lb_v, ub_v)
    for seed in seeds:
        np.testing.assert_allclose(seed[cont], expected[cont])


# ---------------------------------------------------------------------------
# End to end: the cold exact arms certify
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize("method", ["gdp", "sos1"])
def test_cold_exact_arm_certifies_the_oracle_regime(method):
    # 250 K is the temperature the issue reports as failing for both arms (and
    # for SCIP) without the boxes; it certifies in ~12 s on a 4-core container.
    solved = solve_flash_temperature(250.0, method, time_limit=60.0, warm_start=False)
    assert not solved.warm_start_accepted, "a cold solve was handed an incumbent"
    record = solved.record
    assert record["start"] is None, "v3 records a cold cell as started from no point"
    assert comparison_record_failures(record) == [], record
    assert record["oracle"]["regime_match"] and record["oracle"]["root_branches_match"]
