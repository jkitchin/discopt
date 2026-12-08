"""#2469 item 2: one setup budget shared by the optional pre-search passes, and the
cached canonical sort key that speeds up the native kernel's relaxation build."""

from __future__ import annotations

import logging

import pytest

import discopt.modeling as dm
import discopt.solver as S
from discopt._relax import canonical_expr as C


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("DISCOPT_SETUP_BUDGET", raising=False)
    monkeypatch.delenv("DISCOPT_SETUP_BUDGET_FRAC", raising=False)
    return monkeypatch


def test_setup_budget_is_off_by_default(clean_env):
    assert S._setup_budget_frac() == 0.0


def test_setup_budget_on_uses_the_default_share(clean_env):
    clean_env.setenv("DISCOPT_SETUP_BUDGET", "1")
    assert S._setup_budget_frac() == S._SETUP_BUDGET_DEFAULT_FRAC == 0.3


def test_setup_budget_share_is_settable(clean_env):
    clean_env.setenv("DISCOPT_SETUP_BUDGET", "1")
    clean_env.setenv("DISCOPT_SETUP_BUDGET_FRAC", "0.05")
    assert S._setup_budget_frac() == 0.05


@pytest.mark.parametrize("bad", ["0", "-0.1", "1.5", "nan", "abc"])
def test_a_share_outside_the_unit_interval_is_refused(clean_env, bad):
    clean_env.setenv("DISCOPT_SETUP_BUDGET", "1")
    clean_env.setenv("DISCOPT_SETUP_BUDGET_FRAC", bad)
    with pytest.raises(ValueError, match="DISCOPT_SETUP_BUDGET_FRAC"):
        S._setup_budget_frac()


def _integer_bilinear_model() -> dm.Model:
    """A nonconvex integer-bilinear MINLP small enough to solve exactly: the
    integer-bilinear reformulation is one of the gated optional passes."""
    m = dm.Model("t2469_setup")
    x = m.integer("x", lb=0, ub=6)
    y = m.integer("y", lb=0, ub=6)
    z = m.continuous("z", lb=-10.0, ub=10.0)
    m.subject_to(x * y - z >= 3.0)
    m.subject_to(x + y <= 7.0)
    m.minimize(x * y - 2.0 * x + 0.5 * z * z)
    return m


def test_a_spent_setup_budget_skips_the_optional_passes_and_stays_sound(clean_env, caplog):
    """With a share that is spent before the first gated pass, the passes are skipped
    (and say so), and the solve still reaches the same certified optimum."""
    ref = _integer_bilinear_model().solve(time_limit=60.0)
    assert ref.status == "optimal"

    clean_env.setenv("DISCOPT_SETUP_BUDGET", "1")
    clean_env.setenv("DISCOPT_SETUP_BUDGET_FRAC", "1e-9")
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        r = _integer_bilinear_model().solve(time_limit=60.0)
    assert any(
        "pre-solve structure passes gave up" in rec.getMessage() for rec in caplog.records
    ), "the shared setup budget never gated a pass"
    assert r.status == "optimal"
    assert r.objective == pytest.approx(ref.objective, abs=1e-6)
    assert r.bound <= r.objective + 1e-6


def test_the_sort_key_is_cached_and_equals_the_key_repr():
    m = dm.Model("t2469_sortkey")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.minimize(x * y + x * x + 3.0 * y)
    dag = C.canonicalize(m)
    node = dag.objective
    assert C._SORT_KEY_ATTR not in node.__dict__
    first = C._sort_key(node)
    assert first == repr(node.key)
    assert node.__dict__[C._SORT_KEY_ATTR] is first
    assert C._sort_key(node) is first
