"""#2417: the GDP selector repair must not run out of budget as pairs are added.

``complete_initial_point`` recovers the selector binaries a GDP lowering appends
by a best-neighbour search on total constraint violation. One search over every
appended column cost about ``2n`` evaluations per move for ``n`` complementarity
pairs, so the fixed budget stopped covering the moves above ~16 pairs: on ``bf153e9``
24 pairs left 26 rows violated and 32 pairs left 48, at a warm start that
satisfies every source row. The search is now split into blocks no row couples,
and one evaluation scores a move in every block at once.
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.gdp_reformulate import reformulate_gdp
from discopt._relax.primal_heuristics import row_violations
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.mpec import complementarity, register_relations
from discopt.transformations import get
from discopt.warm_start import _MAX_REPAIR_EVALS, complete_initial_point


def _pairs_model(n: int):
    m = dm.Model(f"pairs_{n}")
    x = m.continuous("x", shape=n, lb=0, ub=1)
    y = m.continuous("y", shape=n, lb=0, ub=1)
    for i in range(n):
        m.subject_to(x[i] + y[i] == 1)
    m.minimize(dm.sum(x * x))
    pairs = [complementarity(x[i], y[i], name=f"p{i}") for i in range(n)]
    register_relations(m, pairs)
    get("mpec.gdp").apply(m, pairs=pairs)
    m = reformulate_gdp(m)
    x0 = (np.arange(n) % 2).astype(float)
    head = np.concatenate([x0, 1 - x0])  # a feasible vertex of every source row
    return m, head


@pytest.mark.parametrize("n", [2, 16, 24, 32, 64])
def test_feasible_head_completes_to_a_feasible_point(n):
    m, head = _pairs_model(n)
    full = complete_initial_point(m, head)
    assert full is not None
    assert full.size - head.size == 2 * n  # the probe saw the selectors it targets
    np.testing.assert_array_equal(full[: head.size], head)
    viol = row_violations(make_evaluator(m), full)
    assert viol.size > 0
    assert float(viol.sum()) == 0.0, (n, int((viol > 1e-9).sum()))


def test_repair_cost_does_not_grow_with_the_pair_count(monkeypatch):
    """The evaluation count follows the largest block, not the number of blocks."""
    import discopt._relax.primal_heuristics as ph

    counts = {}
    real = ph.row_violations
    for n in (8, 64):
        calls = [0]

        def counting(*a, _calls=calls, **k):
            _calls[0] += 1
            return real(*a, **k)

        monkeypatch.setattr(ph, "row_violations", counting)
        m, head = _pairs_model(n)
        complete_initial_point(m, head)
        counts[n] = calls[0]
    monkeypatch.setattr(ph, "row_violations", real)
    assert counts[8] > 0
    assert counts[64] == counts[8], counts
    assert counts[64] < _MAX_REPAIR_EVALS


def test_infeasible_head_warns_above_info(caplog):
    """A completion that leaves selectors unassigned says so at WARNING."""
    m, head = _pairs_model(4)
    bad = head.copy()
    bad[0] = bad[4] = 0.5  # x0 = y0 = 0.5: no disjunct of pair 0 holds
    with caplog.at_level(logging.WARNING, logger="discopt.warm_start"):
        complete_initial_point(m, bad)
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("could not assign" in s for s in msgs), msgs


def test_caller_can_lower_the_unassigned_report(caplog):
    """A caller that overwrites the selectors itself (the GDP LOA proposer) asks for
    DEBUG, so the report does not reach WARNING on a solve that then succeeds."""
    m, head = _pairs_model(4)
    bad = head.copy()
    bad[0] = bad[4] = 0.5
    with caplog.at_level(logging.DEBUG, logger="discopt.warm_start"):
        complete_initial_point(m, bad, report_level=logging.DEBUG)
    reports = [r for r in caplog.records if "could not assign" in r.getMessage()]
    assert reports, "the probe must see the report it checks the level of"
    assert all(r.levelno == logging.DEBUG for r in reports)


def test_nlp_tolerance_head_is_not_reported_as_unassigned(caplog, monkeypatch):
    """#2417 review: an NLP-sourced start is feasible to ~1e-12, not exactly 0.

    Measured on POUNCE gh#776's flash drum: operands at ~2.6e-12 left every block
    with a 1e-11 residual, which the exact-zero test reported as 34 of 36 selectors
    unassigned although the point then passed the gate and was injected. A block
    within the gate's tolerance is repaired: no WARNING, and no further search.
    """
    import discopt._relax.primal_heuristics as ph

    n = 18
    m, head = _pairs_model(n)
    head = head.copy()
    head[head == 0.0] = 2.6e-12
    head[n:] = 1.0 - head[:n]
    calls = [0]
    real = ph.row_violations

    def counting(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(ph, "row_violations", counting)
    with caplog.at_level(logging.WARNING, logger="discopt.warm_start"):
        full = complete_initial_point(m, head)
    monkeypatch.setattr(ph, "row_violations", real)
    assert full is not None
    viol = real(make_evaluator(m), full)
    assert viol.size > 0
    assert float(viol.max()) < 1e-9  # the selectors the point implies, not a near miss
    assert float(viol.max()) > 0.0  # the probe really carries an NLP-size residual
    assert not [r for r in caplog.records if "could not assign" in r.getMessage()]
    _, exact_head = _pairs_model(n)
    calls_near = calls[0]
    calls[0] = 0
    monkeypatch.setattr(ph, "row_violations", counting)
    complete_initial_point(_pairs_model(n)[0], exact_head)
    monkeypatch.setattr(ph, "row_violations", real)
    assert calls_near == calls[0] > 0  # solved blocks stop searching
