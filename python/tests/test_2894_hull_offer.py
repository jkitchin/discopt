"""#2894: the big-M hull pass solves its relaxation NLP only if a block has a row to offer.

The point selects rows from the blocks' pools, so with every pool empty the pass returns
the model unchanged whatever the point is. On the MINLPLib ``crudeoil_lee*`` models the
NLP ran 12 to 30 s of a 30 s solve for that answer.
"""

from __future__ import annotations

from pathlib import Path

import discopt.modeling as dm
import pytest
from discopt._relax import bigm_hull as BH

RSYN = Path(__file__).parent / "data" / "issue_2588" / "rsyn0805m.nl"


def _tight_model(linear: bool = False):
    """Two modes whose rows already are their convex hull: nothing to offer."""
    m = dm.Model("tight")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=10.0)
    y = m.binary("y", shape=(2,))
    m.subject_to(x[0] <= 10.0 * y[0])
    m.subject_to(x[1] <= 10.0 * y[1])
    m.subject_to(y[0] + y[1] == 1)
    gain = x[0] + 0.5 * x[1]
    m.maximize(gain if linear else gain - 0.01 * x[0] ** 2)
    return m


def _loose_model():
    """The #2588 unit: big-M rows weaker than the hull, violated at the relaxation."""
    m = dm.Model("loose")
    x = m.continuous("x", lb=0.0, ub=175.0)
    z = m.continuous("z", lb=0.0, ub=148.75)
    y = m.binary("y", shape=(2,))
    for j, a in enumerate((0.80, 0.85)):
        m.subject_to(z - a * x <= 100.0 * (1 - y[j]))
        m.subject_to(a * x - z <= 100.0 * (1 - y[j]))
    m.subject_to(x <= 50.0 * y[0] + 175.0 * y[1])
    m.subject_to(z <= 40.0 * y[0] + 148.75 * y[1])
    m.subject_to(y[0] + y[1] <= 1)
    m.maximize(z - 0.5 * x)
    return m


def _rows(model):
    return [
        (c.name, str(c.body), c.rhs)
        for c in model._constraints
        if str(c.name).startswith(BH.ROW_PREFIX)
    ]


def _count_points(monkeypatch):
    calls = []
    real = BH._relaxation_point

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(BH, "_relaxation_point", counted)
    return calls


def test_no_row_on_offer_skips_the_relaxation_solve(monkeypatch):
    calls = _count_points(monkeypatch)
    m = _tight_model()
    pool, whole = BH.compute_hull_cuts(m)
    assert whole.n_blocks >= 1 and pool == []  # the premise: blocks, but no rows
    out, rep = BH.add_hull_cuts(m)
    assert out is m
    assert calls == []
    assert rep.skipped["no_row_on_offer"] == rep.n_blocks == whole.n_blocks
    assert rep.n_offer_lp_solves > 0


@pytest.mark.parametrize("build", [_tight_model, _loose_model, lambda: dm.from_nl(str(RSYN))])
def test_the_rows_are_those_of_the_pass_without_the_check(monkeypatch, build):
    m = build()
    new, _ = BH.add_hull_cuts(m)
    monkeypatch.setattr(BH, "_offers_a_row", lambda *a: None)
    old, _ = BH.add_hull_cuts(m)
    assert _rows(new) == _rows(old)
    assert (new is m) == (old is m)


def test_an_all_linear_model_skips_the_check(monkeypatch):
    """Its relaxation is an LP, cheaper than the blocks' geometry: on ``2122_p2`` the
    check cost more than the relaxation it is there to avoid."""

    def refuse(*a):
        raise AssertionError("the check ran on an all-linear model")

    monkeypatch.setattr(BH, "_offers_a_row", refuse)
    calls = _count_points(monkeypatch)
    m = _tight_model(linear=True)
    out, rep = BH.add_hull_cuts(m)
    assert out is m and calls and rep.n_blocks >= 1 and rep.n_offer_lp_solves == 0


def test_a_row_on_offer_still_solves_and_adds(monkeypatch):
    calls = _count_points(monkeypatch)
    out, rep = BH.add_hull_cuts(_loose_model())
    assert calls
    assert rep.n_cuts == len(_rows(out)) > 0


@pytest.mark.parametrize("stop", ["budget", "deadline"])
def test_an_undecided_check_does_not_skip(monkeypatch, stop):
    """Out of budget or time, "no row" is not proven, so the relaxation is still solved."""
    calls = _count_points(monkeypatch)
    if stop == "budget":
        monkeypatch.setattr(BH, "MAX_OFFER_LP_SOLVES", 0)
        _, rep = BH.add_hull_cuts(_tight_model())
    else:
        fired = iter([True])  # expired for the check only
        _, rep = BH.add_hull_cuts(_tight_model(), deadline=lambda: next(fired, False))
    assert calls
    assert "no_row_on_offer" not in rep.skipped
