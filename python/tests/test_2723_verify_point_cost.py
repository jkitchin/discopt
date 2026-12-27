"""#2723: ``verify_point`` walks ``model._variables`` once, and its row test is the
per-row loop's, element for element.

``verify_point`` used to walk the variable list about a dozen times a call (each
:func:`check_variable_bounds` twice over, :func:`snap_integers`,
``flat_variable_bounds`` and ``model_integer_mask`` for the row test's box) and
judged constraint rows in a per-row Python loop. On watercontamination0202
(106,711 scalar variables, 107,209 rows) one call cost 0.66-1.05 s, enough to
carry a heuristic past its time cap inside ``Model.solve``. Now the columns are
read once into a :class:`ColumnLayout` and the row test is vectorized.

This is the feasibility verifier, so the change must not move a verdict. The
cost test counts passes over the variable list (deterministic, not a wall
clock); the equivalence tests compare the vectorized row test with a copy of the
loop it replaced, on adversarial rows and on corpus points.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.validation.feasibility as F
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.unit

DATA = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


class _CountingList(list):
    """A variable list that counts how many times it is iterated."""

    iterations = 0

    def __iter__(self):
        type(self).iterations += 1
        return super().__iter__()


def _wide_model(n: int = 400) -> dm.Model:
    """Many scalar variables (the watercontamination shape), a few integer."""
    m = dm.Model("wide")
    xs = [m.continuous(f"x{i}", lb=-1.0, ub=2.0) for i in range(n)]
    zs = [m.integer(f"z{i}", lb=0, ub=3) for i in range(5)]
    for i in range(0, n - 1, 2):
        m.subject_to(xs[i] + xs[i + 1] <= 3.0)
    m.subject_to(xs[0] * xs[1] + zs[0] >= -1.0)
    m.subject_to(sum(zs) <= 10)
    m.minimize(sum(x * x for x in xs) + sum(zs))
    return m


def _feasible_point(m: dm.Model) -> np.ndarray:
    return np.concatenate([np.zeros(int(v.size)) for v in m._variables])


# ── cost: one pass over the variables per call ───────────────────────────────


@pytest.mark.parametrize("feasible", [True, False])
def test_verify_point_walks_the_variables_once(feasible):
    m = _wide_model()
    ev = make_evaluator(m)
    x = _feasible_point(m)
    if not feasible:
        x[0] = x[1] = 1.9  # violates x0 + x1 <= 3: reaches the scale-aware row pass
    F.verify_point(m, x, evaluator=ev)  # warm any lazy state
    m._variables = _CountingList(m._variables)
    _CountingList.iterations = 0
    res = F.verify_point(m, x, with_objective=True, evaluator=ev)
    assert res.ok is feasible, res
    # Before #2723 this was 12 (measured on watercontamination0202).
    assert _CountingList.iterations == 1


def test_column_layout_matches_the_per_variable_helpers():
    from discopt._relax.model_utils import flat_variable_bounds

    m = _wide_model(50)
    lay = F.column_layout(m)
    lb, ub = flat_variable_bounds(m)
    np.testing.assert_array_equal(lay.lb, lb)
    np.testing.assert_array_equal(lay.ub, ub)
    np.testing.assert_array_equal(lay.is_int, F.model_integer_mask(m))
    assert lay.total == lb.size and lay.bounds_match


@pytest.mark.parametrize("n_short", [0, 1, 3, 7])
def test_snap_integers_with_layout_equals_the_loop(n_short):
    """Including a short point, which snaps only the variables it holds whole."""
    m = dm.Model("snap")
    m.continuous("a", shape=(3,), lb=-5, ub=5)
    m.integer("b", shape=(2,), lb=-5, ub=5)
    m.continuous("c", lb=-5, ub=5)
    m.binary("d", shape=(2,))
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, size=8 - n_short)
    want = F.snap_integers(m, x)
    got = F.snap_integers(m, x, layout=F.column_layout(m))
    np.testing.assert_array_equal(got, want)


# ── the row test equals the per-row loop it replaced ─────────────────────────


def _reference_pass1(g, row_map, undefined_is_violated):
    """The pre-#2723 per-row loop of ``_row_verdicts`` (pass 1), verbatim in logic.

    Returns ``("refuse", reason)`` or ``(viol, direction, anchor, undefined)``.
    """
    n_rows = row_map[-1][1] if row_map else 0
    viol = np.zeros(n_rows)
    direction = np.zeros(n_rows)
    anchor = np.ones(n_rows)
    undefined = np.zeros(n_rows, dtype=bool)
    for start, stop, con in row_map:
        sense = F._sense_str(con)
        if sense is None:
            return ("refuse", f"unknown constraint sense {con.sense!r}")
        rhs = float(getattr(con, "rhs", 0.0) or 0.0)
        for i in range(start, stop):
            val = float(g[i]) - rhs
            if not math.isfinite(val):
                if not undefined_is_violated:
                    return ("refuse", f"non-finite residual in row {i}")
                undefined[i] = True
                continue
            viol[i] = F._row_violation(val, sense)
            if viol[i] > 0.0:
                direction[i] = -1.0 if sense == ">=" else float(np.sign(val))
            anchor[i] = max(1.0, abs(rhs))
    return viol, direction, anchor, undefined


def want_suspect(g, row_map, undefined_is_violated):
    viol, _direction, anchor, undefined = _reference_pass1(g, row_map, undefined_is_violated)
    return ~undefined & ((viol > F.ABS_TOL * anchor) | (viol > 0.0))


def _reference_verdict(g, row_map, undefined_is_violated):
    """The whole pre-#2723 verdict for an evaluator with no Jacobian."""
    ref = _reference_pass1(g, row_map, undefined_is_violated)
    if isinstance(ref[0], str):
        return ref
    viol, _direction, anchor, undefined = ref
    allowed = F.ABS_TOL * anchor
    failed = np.zeros(viol.size, dtype=bool)
    failed[undefined] = True
    viol = viol.copy()
    viol[undefined] = np.inf
    suspect = ~undefined & ((viol > F.ABS_TOL * anchor) | (viol > 0.0))
    failed[suspect] = viol[suspect] > allowed[suspect]
    return failed, viol, allowed


class _FakeEvaluator:
    """Rows from fixed residuals and a fixed row map; no Jacobian."""

    def __init__(self, g, row_map):
        self._g = np.asarray(g, dtype=np.float64)
        self._row_map = row_map
        self.n_constraints = len(row_map)

    def evaluate_constraints(self, x):
        return self._g

    def constraint_row_map(self):
        return self._row_map


def _con(sense, rhs=0.0):
    return SimpleNamespace(sense=sense, rhs=rhs)


_ROW_CASES = {
    "plain": (
        [0.5, -0.5, 2e-7, -3.0, 0.0],
        [(0, 2, _con("<=")), (2, 4, _con(">=")), (4, 5, _con("=="))],
    ),
    "rhs": (
        [4.0, 4.000002, -7.0, 1e7 + 1.0],
        [(0, 2, _con("<=", 4.0)), (2, 3, _con("==", -7.0)), (3, 4, _con(">=", 1e7 + 2.0))],
    ),
    "neg_zero": ([-0.0, 0.0, -0.0], [(0, 3, _con("=="))]),
    "nan_mid": ([0.1, float("nan"), -2.0, float("inf")], [(0, 2, _con("<=")), (2, 4, _con("=="))]),
    "inf_first": ([float("-inf"), 1.0], [(0, 1, _con(">=")), (1, 2, _con("<="))]),
    "bad_sense": ([0.1, 0.2, 0.3], [(0, 1, _con("<=")), (1, 2, _con("<>")), (2, 3, _con("<="))]),
    "nan_before_bad_sense": ([float("nan"), 0.2], [(0, 1, _con("<=")), (1, 2, _con("~"))]),
    "nan_after_bad_sense": ([0.0, float("nan")], [(0, 1, _con("~")), (1, 2, _con("<="))]),
    "empty_bad_sense": ([0.0, 1.0], [(0, 1, _con("<=")), (1, 1, _con("?")), (1, 2, _con(">="))]),
    "gap": ([5.0, 7.0, -1.0], [(0, 1, _con("<=")), (2, 3, _con(">="))]),
    "long_g": ([1.0, -1.0, float("nan")], [(0, 2, _con("=="))]),
    "enum_sense": ([0.3], [(0, 1, SimpleNamespace(sense=SimpleNamespace(value=">="), rhs=None))]),
}


@pytest.mark.parametrize("undefined_is_violated", [False, True])
@pytest.mark.parametrize("case", sorted(_ROW_CASES))
def test_row_verdicts_equal_the_per_row_loop(case, undefined_is_violated, monkeypatch):
    g, row_map = _ROW_CASES[case]
    ev = _FakeEvaluator(g, row_map)
    seen = {}

    def no_jacobian(evaluator, x, suspect, box, jacobian):
        seen["suspect"], seen["box"] = suspect, box
        return None, None, None

    monkeypatch.setattr(F, "_row_scales_and_gradients", no_jacobian)
    model = SimpleNamespace(_variables=[])
    got = F._row_verdicts(model, np.zeros(0), ev, undefined_is_violated=undefined_is_violated)
    want = _reference_verdict(g, row_map, undefined_is_violated)
    if isinstance(want[0], str):
        assert got.error == want[1]
        return
    assert got.error is None
    failed, viol, allowed = want
    np.testing.assert_array_equal(got.failed, failed)
    np.testing.assert_array_equal(got.viol, viol)
    np.testing.assert_array_equal(got.allowed, allowed)
    if "suspect" in seen:
        # The suspects, and the direction handed with them to the scale-aware
        # pass, are the loop's.
        np.testing.assert_array_equal(
            seen["suspect"], np.flatnonzero(want_suspect(g, row_map, undefined_is_violated))
        )
        direction = _reference_pass1(g, row_map, undefined_is_violated)[1]
        np.testing.assert_array_equal(seen["box"][3], direction[seen["suspect"]])


_CORPUS = ["ex1221", "ex1224", "nvs03", "st_e13", "tanksize", "hda", "casctanks", "gbd"]


def _corpus_points(m):
    lay = F.column_layout(m)
    lb = np.where(np.isfinite(lay.lb), lay.lb, -10.0)
    ub = np.where(np.isfinite(lay.ub), lay.ub, 10.0)
    ub = np.where(ub < lb, lb, ub)
    rng = np.random.default_rng(2723)
    yield 0.5 * (lb + ub)
    yield lb.copy()
    yield ub.copy()
    for _ in range(3):
        yield rng.uniform(lb, ub)


@pytest.mark.parametrize("in_one_pass", [False, True])
@pytest.mark.parametrize("name", _CORPUS)
def test_corpus_row_verdicts_and_directions_equal_the_loop(name, in_one_pass, monkeypatch):
    path = os.path.join(DATA, f"{name}.nl")
    if not os.path.exists(path):
        pytest.skip(f"{name}.nl not in the corpus")
    m = from_nl(path)
    ev = make_evaluator(m)
    row_map = ev.constraint_row_map()
    real = F._row_scales_and_gradients
    seen: list = []

    def spy(evaluator, x, suspect, box, jacobian):
        seen.append((suspect.copy(), None if box is None else box[3].copy()))
        return real(evaluator, x, suspect, box, jacobian)

    monkeypatch.setattr(F, "_row_scales_and_gradients", spy)
    exact_judge, judged = F._rejudge_exactly, []

    def judge(model, x, evaluator, rows, *rest):
        judged.extend(rows.tolist())
        return exact_judge(model, x, evaluator, rows, *rest)

    monkeypatch.setattr(F, "_rejudge_exactly", judge)
    one_pass = F._rows_that_hold

    def first(model, x, row_map, rows, *rest):
        held, over, most = one_pass(model, x, row_map, rows, *rest)
        judged.extend(rows[held].tolist())
        return held, over, most

    monkeypatch.setattr(F, "_rows_that_hold", first)
    if in_one_pass:
        monkeypatch.setattr(F, "ENTRY_COST", 10**9)
    compared = 0
    for x in _corpus_points(m):
        g = np.asarray(ev.evaluate_constraints(x), dtype=np.float64)
        seen.clear()
        judged.clear()
        got = F._row_verdicts(m, x, ev)
        ref = _reference_pass1(g, row_map, False)
        if isinstance(ref[0], str):
            assert got.error == ref[1]
            compared += 1
            continue
        viol, direction, anchor, _undef = ref
        # A row that rounding decides has the numbers of its exact residual (#2927), quiet
        # or not; every other row has the loop's.
        by_loop = ~np.isin(np.arange(viol.size), judged)
        assert by_loop.sum() >= viol.size - 2
        np.testing.assert_array_equal(got.viol[by_loop], viol[by_loop])
        np.testing.assert_allclose(got.viol[~by_loop], viol[~by_loop], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(
            got.failed[~by_loop], got.viol[~by_loop] > got.allowed[~by_loop]
        )
        quiet = ~((viol > F.ABS_TOL * anchor) | (viol > 0.0))
        same = quiet & by_loop
        np.testing.assert_array_equal(got.allowed[same], F.ABS_TOL * anchor[same])
        assert not got.failed[quiet].any()
        if seen:
            suspect, dirn = seen[0]
            assert set(np.flatnonzero(~quiet)) <= set(suspect.tolist())
            assert set(suspect.tolist()) <= set(np.flatnonzero(~quiet)) | set(judged)
            if dirn is not None:
                loud = ~quiet[suspect]
                np.testing.assert_array_equal(dirn[loud], direction[suspect][loud])
        compared += 1
    assert compared == 6


# ── the verifier still rejects what it must ──────────────────────────────────


def test_verify_point_rejections_are_unchanged():
    m = _wide_model(20)
    ev = make_evaluator(m)
    x = _feasible_point(m)
    assert F.verify_point(m, x, evaluator=ev).ok
    n_cont = 20
    probes = {
        "just below a bound": (0, -1.0 - 2 * (F.ABS_TOL + F.BOUND_REL_TOL)),
        "just above a bound": (3, 2.0 + 2 * (F.ABS_TOL + 2 * F.BOUND_REL_TOL)),
        "integrality off": (n_cont, 1.0 + 1.01 * F.INT_TOL * 10),
        "integer past its bound": (n_cont + 1, 4.0),
    }
    reasons = {}
    for what, (i, val) in probes.items():
        y = x.copy()
        y[i] = val
        res = F.verify_point(m, y, evaluator=ev)
        assert not res.ok, what
        reasons[what] = res.reason
    assert "out of bounds" in reasons["just below a bound"]
    assert "not integral" in reasons["integrality off"]
    y = x.copy()
    y[5] = np.nan
    assert not F.verify_point(m, y, evaluator=ev).ok
    # A row violation is reported with its row, as before.
    y = x.copy()
    y[0] = y[1] = 1.9
    res = F.verify_point(m, y, evaluator=ev)
    assert not res.ok and res.reason.startswith("row 0 violated")
