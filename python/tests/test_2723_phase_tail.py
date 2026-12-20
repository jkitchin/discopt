"""#2723: the heuristics-first phase keeps a heuristic's verification inside its cap,
and the shared flat-column helpers are bit-identical to the per-variable loops.

Measured on watercontamination0202 (107,209 rows) in the phase: after the NLP of
``linear_rounding`` stopped at the cap, the heuristic's own row check and
``verify_point`` ran 0.55 s more, and the call returned 0.6-1.8 s past its cap.
``_heur_first_try`` now keeps back twice one measured ``verify_point`` (the two
checks every returned point gets).
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax import model_utils as MU
from discopt._relax import primal_heuristics as ph
from discopt.heuristics import HeuristicResult
from discopt.validation.feasibility import DeclaredVariable

pytestmark = pytest.mark.unit


# ── shared flat helpers ──────────────────────────────────────────────────────


def _reference_bounds(variables):
    lb = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in variables])
    return lb, ub


def _scalar_model():
    m = dm.Model("scalars")
    m.continuous("a", lb=-0.0, ub=np.inf)
    m.continuous("b", lb=-np.inf, ub=-0.0)
    m.continuous("c", lb=-1e20, ub=1e-300)
    m.integer("d", lb=-3, ub=7)
    m.binary("e")
    return m


def _mixed_model():
    m = _scalar_model()
    m.continuous("v", shape=(2, 3), lb=np.arange(6.0).reshape(2, 3), ub=10.0)
    m.integer("w", shape=(4,), lb=0, ub=5)
    return m


@pytest.mark.parametrize("build", [_scalar_model, _mixed_model])
def test_flat_bounds_are_bit_identical(build):
    m = build()
    for variables in (m._variables, [DeclaredVariable(v) for v in m._variables]):
        lb, ub = MU.flat_bounds_of(variables)
        rlb, rub = _reference_bounds(variables)
        assert lb.tobytes() == rlb.tobytes() and ub.tobytes() == rub.tobytes()
        assert lb.flags.writeable and ub.flags.writeable
    lb, ub = ph._get_variable_bounds(m)
    rlb, rub = _reference_bounds(m._variables)
    assert lb.tobytes() == rlb.tobytes() and ub.tobytes() == rub.tobytes()


@pytest.mark.parametrize("build", [_scalar_model, _mixed_model])
def test_integer_masks_equal_the_loops(build):
    from discopt.modeling.core import VarType
    from discopt.validation.feasibility import model_integer_mask

    m = build()
    ref = np.concatenate(
        [
            np.full(v.size, v.var_type in (VarType.INTEGER, VarType.BINARY), dtype=bool)
            for v in m._variables
        ]
    )
    np.testing.assert_array_equal(model_integer_mask(m), ref)
    free = np.concatenate(
        [np.full(v.size, ph._is_free_integer(v, m), dtype=bool) for v in m._variables]
    )
    np.testing.assert_array_equal(ph._get_integer_mask(m), free)


def test_empty_model_bounds():
    m = dm.Model("empty")
    lb, ub = MU.flat_bounds_of(m._variables)
    assert lb.size == 0 and ub.size == 0
    with pytest.raises(ValueError):
        ph._get_variable_bounds(m)  # the concatenation it replaced raised too


# ── the integer-row screen stops at its deadline and does not cache ──────────


def _int_rows_model(n=600):
    m = dm.Model("introws")
    z = [m.integer(f"z{i}", lb=0, ub=5) for i in range(n)]
    for i in range(n - 1):
        m.subject_to(z[i] + z[i + 1] <= 7)
    m.minimize(sum(z))
    return m


def test_integer_rows_stop_at_deadline_without_caching():
    m = _int_rows_model()
    mask = np.ones(len(m._variables), dtype=bool)
    ph._INT_ROW_CACHE.pop(m, None)
    part = ph._integer_linear_rows(m, mask, deadline=time.perf_counter() - 1.0)
    assert len(part) == 0  # past its deadline before the first row
    assert m not in ph._INT_ROW_CACHE
    full = ph._integer_linear_rows(m, mask)
    assert len(full) == len(m._constraints)
    assert ph._INT_ROW_CACHE[m][1] is full
    # A cached model answers in full whatever the deadline.
    assert ph._integer_linear_rows(m, mask, deadline=time.perf_counter() - 1.0) is full


def test_a_partial_screen_only_refutes_less():
    m = _int_rows_model(40)
    mask = np.ones(len(m._variables), dtype=bool)
    x = np.full(len(m._variables), 5.0)  # violates every row
    ph._INT_ROW_CACHE.pop(m, None)
    assert not ph._refuted_by_integer_rows(m, mask, x, 1e-6, time.perf_counter() - 1.0)
    assert ph._refuted_by_integer_rows(m, mask, x, 1e-6)


# ── the phase keeps the verification inside the cap ──────────────────────────


def _small_minlp():
    m = dm.Model("tail")
    x = m.continuous("x", lb=0, ub=4)
    z = m.integer("z", lb=0, ub=3)
    m.subject_to(x + z >= 1.5)
    m.minimize(x * x + z)
    return m


def test_heur_first_try_keeps_back_twice_one_verify(monkeypatch):
    m = _small_minlp()
    monkeypatch.setitem(S._HEUR_FIRST_VERIFY_S, m, 0.4)
    seen = {}

    def fake(model, *, start, time_limit, deterministic, **kw):
        seen["time_limit"] = time_limit
        seen["role1"] = S._ROLE1_DEADLINE.get()
        return HeuristicResult("fake", "not_found")

    monkeypatch.setattr("discopt.heuristics.round_and_fix", fake)
    t = time.perf_counter()
    got, status = S._heur_first_try(m, "round_and_fix", None, 3.0, t + 10.0, 10.0, None)
    assert got is None and status == "not_found"
    assert seen["time_limit"] == pytest.approx(3.0 - 0.8, abs=0.05)
    assert seen["role1"] <= t + 3.0 - 0.8 + 0.05


def test_heur_first_try_skips_a_cap_below_the_reserve(monkeypatch):
    m = _small_minlp()
    monkeypatch.setitem(S._HEUR_FIRST_VERIFY_S, m, 0.5)
    called = []
    monkeypatch.setattr(
        "discopt.heuristics.round_and_fix", lambda *a, **k: called.append(1) or None
    )
    before = S.HEUR_FIRST_STATS["round_and_fix:cap_below_verify_reserve"]
    got, status = S._heur_first_try(
        m, "round_and_fix", None, 1.0, time.perf_counter() + 10.0, 10.0, None
    )
    assert (got, status) == (None, "time_limit") and not called
    assert S.HEUR_FIRST_STATS["round_and_fix:cap_below_verify_reserve"] == before + 1


def test_verify_seconds_is_measured_once_on_a_point_that_reaches_the_rows(monkeypatch):
    import discopt.validation.feasibility as F

    m = _small_minlp()
    S._HEUR_FIRST_VERIFY_S.pop(m, None)
    calls = []
    real = F.verify_point

    def spy(model, x, **kw):
        res = real(model, x, **kw)
        calls.append((np.array(x), res.reason))
        return res

    monkeypatch.setattr(F, "verify_point", spy)
    s1 = S._heur_first_verify_seconds(m, None)
    s2 = S._heur_first_verify_seconds(m, None)
    assert s1 == s2 >= 0.0 and len(calls) == 1
    x, reason = calls[0]
    # The integer column was snapped, so the point got past bounds and integrality.
    assert float(x[1]) == round(float(x[1]))
    assert "integral" not in reason and "out of bounds" not in reason


# ── the bounds fingerprint compares exactly like the per-variable tuple ──────


def _old_bounds_key(m):
    from discopt._evaluator_cache import _value_bytes

    return tuple((_value_bytes(v.lb), _value_bytes(v.ub)) for v in m._variables)


def test_bounds_fingerprint_equality_matches_the_per_variable_tuple():
    from discopt._evaluator_cache import _bounds_bytes

    def pair(edit):
        a, b = _mixed_model(), _mixed_model()
        edit(b)
        return a, b

    def same(_b):
        pass

    def neg_zero(b):
        b._variables[0].lb = 0.0  # -0.0 declared on the other; folded equal (#1329)

    def one_bound(b):
        b._variables[3].ub = 6

    def block_entry(b):
        b._variables[5].ub = np.where(np.arange(6).reshape(2, 3) == 4, 9.0, 10.0)

    for edit in (same, neg_zero, one_bound, block_entry):
        a, b = pair(edit)
        old_equal = _old_bounds_key(a) == _old_bounds_key(b)
        new_equal = _bounds_bytes(a._variables) == _bounds_bytes(b._variables)
        assert new_equal == old_equal, edit.__name__
    assert _bounds_bytes(_scalar_model()._variables) != _bounds_bytes(_mixed_model()._variables)
