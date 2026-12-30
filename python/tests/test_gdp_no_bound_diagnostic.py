"""The no-dual-bound diagnostic on a GDP states what is true.

Measured on main ``01b992112`` (the ``gdp_algorithms`` notebook's Trespalacios model,
whose disjuncts hold ``exp``, quadratic and reciprocal rows): ``gdp_method="ldsda"``
returned ``feasible`` with no bound and logged "No valid dual bound ... The model is
linear, so no relaxation envelope is involved." Two things were wrong:

* ``_is_linear_model`` read only the ordinary rows (the classifier skips disjunctions
  and indicator rows), so the GDP classified as an LP;
* the cause was known and recorded -- LD-SDA is a local search and proves no bound
  (``solver_stats["lb_invalid_reason"]``) -- and the message guessed another one.
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
from discopt.modeling.core import _is_linear_model


def _trespalacios():
    m = dm.Model("ex_633")
    x1 = m.continuous("x1", lb=0, ub=5)
    x2 = m.continuous("x2", lb=0, ub=3)
    m.minimize(5 + 0.2 * x1 - x2)
    m.either_or(
        [
            [
                x2 <= 0.4 * dm.exp(x1 / 2.0),
                x2 <= 0.5 * (x1 - 2.5) ** 2 + 0.3,
                x2 <= 6.5 / (x1 / 0.3 + 2.0) + 1.0,
            ],
            [
                x2 <= 0.3 * dm.exp(x1 / 1.8),
                x2 <= 0.7 * (x1 / 1.2 - 2.1) ** 2 + 0.3,
                x2 <= 6.5 / (x1 / 0.8 + 1.1),
            ],
        ],
        name="d1",
    )
    m.either_or(
        [
            [
                x2 <= 0.9 * dm.exp(x1 / 2.1),
                x2 <= 1.3 * (x1 / 1.5 - 1.8) ** 2 + 0.3,
                x2 <= 6.5 / (x1 / 0.8 + 1.1),
            ],
            [
                x2 <= 0.4 * dm.exp(x1 / 1.5),
                x2 <= 1.2 * (x1 - 2.5) ** 2 + 0.3,
                x2 <= 6.0 / (x1 / 0.6 + 1.0) + 0.5,
            ],
        ],
        name="d2",
    )
    return m


def _linear_gdp():
    m = dm.Model("linear_gdp")
    x = m.continuous("x", lb=0, ub=10)
    m.minimize(x)
    m.either_or([[x >= 2], [x >= 5, x <= 8]], name="d")
    return m


def _nonlinear_indicator():
    m = dm.Model("ind")
    x = m.continuous("x", lb=0, ub=3)
    z = m.binary("z")
    m.minimize(x - z)
    m.if_then(z, [dm.exp(x) <= 2])
    return m


def test_nonlinear_disjunct_rows_are_not_linear():
    assert _is_linear_model(_trespalacios()) is False


def test_nonlinear_indicator_row_is_not_linear():
    assert _is_linear_model(_nonlinear_indicator()) is False


def test_linear_gdp_is_still_linear():
    assert _is_linear_model(_linear_gdp()) is True


def test_a_row_the_reader_fails_on_counts_as_nonlinear_and_is_logged(monkeypatch, caplog):
    """The diagnostic is conservative: an unreadable row is "not linear", said in the log."""
    import discopt._relax.gdp_reformulate as gr

    def boom(*args, **kwargs):
        raise RuntimeError("unreadable row")

    monkeypatch.setattr(gr, "_extract_body_terms", boom)
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        assert _is_linear_model(_linear_gdp()) is False
    assert any("unreadable row" in r.getMessage() for r in caplog.records)


def test_ldsda_no_bound_message_names_the_local_search(caplog):
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        res = _trespalacios().solve(gdp_method="ldsda", time_limit=60)
    assert res.bound is None and res.status == "feasible"
    msgs = [r.getMessage() for r in caplog.records if "No valid dual bound" in r.getMessage()]
    assert len(msgs) == 1, msgs
    assert "model is linear" not in msgs[0]
    assert "LD-SDA is a local search; it proves no bound" in msgs[0]
    assert "gdpopt-ldsda" in msgs[0]
