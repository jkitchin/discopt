"""#1296 on the Rust crate's spatial route: a contradicted tree certifies nothing.

The crate's spatial search compares each point it accepts with the bounds it proved for the
regions holding the point. A point below such a bound shows that bound wrong, and then the
search keeps its point but withdraws its bounds and its ``optimal``
(``crates/discopt-core/src/bnb/spatial_tree.rs``, whose tests raise a bound on purpose
through a test-only hook). What reaches Python is the flag ``bound_contradicted`` of
``solve_model_py``'s dict, and these tests hold the Python side to it: the flag is there on
an honest solve and off, and when it is on the result is no proof.

No bound can be made wrong from Python, so the flagged dict is the honest one with the flag
set, as ``test_classes_crate_route.test_a_refuted_proof_of_infeasibility_is_told`` does.
"""

from __future__ import annotations

import logging
from pathlib import Path

import discopt.solver as S
import pytest
from discopt import _rust
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.requires_rust_solver

NL = Path(__file__).parent / "data" / "minlplib_nl" / "nvs13.nl"


@pytest.fixture(autouse=True)
def _the_crate(monkeypatch):
    # A lane of CI names a route of its own.
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_LP_BACKEND"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def honest(monkeypatch):
    """``nvs13`` (nonconvex, optimum -585.2) solved by the crate, and the dict it answered."""
    assert hasattr(_rust, "solve_model_py")
    seen = []
    inner = S._rust_result

    def spy(model, raw, **kw):
        seen.append(dict(raw))
        return inner(model, raw, **kw)

    monkeypatch.setattr(S, "_rust_result", spy)
    m = from_nl(str(NL))
    r = m.solve(time_limit=60)
    assert len(seen) == 1, "the solve did not go through the crate"
    return m, r, seen[0]


def test_an_honest_spatial_solve_is_not_contradicted(honest):
    _m, r, raw = honest
    assert raw["method"] == "spatial"
    assert raw["bound_contradicted"] is False
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-585.2, abs=1e-6)
    assert "tree/bound_contradicted" not in r.solver_stats


def test_a_contradicted_tree_certifies_nothing(honest, caplog):
    m, _r, raw = honest
    assert raw["status"] == "optimal" and raw["bound"] is not None
    # The crate never says "optimal" with the flag on; an old or wrong one still proves nothing.
    for status in ("optimal", "unresolved"):
        flagged = dict(raw, status=status, bound_contradicted=True)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="discopt.solver"):
            r = S._rust_result(m, flagged, wall_time=0.1, start=None)
        assert r.status == "feasible", status
        assert not r.gap_certified, status
        assert r.bound is None, status
        assert r.objective == pytest.approx(-585.2, abs=1e-6)
        assert r.solver_stats["tree/bound_contradicted"] == 1.0
        assert "nothing is certified (#1296)" in caplog.text
