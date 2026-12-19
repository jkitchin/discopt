"""#2492: undercover's linear-rows LP reference, batched fixing, and the shared-repr propagator.

``DISCOPT_UNDERCOVER_LP_REF`` puts the optimum of the LP over the model's linear rows
ahead of undercover's own fixing references (SCIP's ``fixingalts="li"``), fixed in
blocks with one FBBT per block. ``_BoxPropagator`` now propagates with
``PyModelRepr.fbbt_from`` on the shared read-only repr instead of a private, mutated
repr; that change must not move any result.
"""

from __future__ import annotations

from pathlib import Path

import discopt._rust as R
import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import undercover as UC
from discopt.modeling.core import from_nl
from discopt.validation.feasibility import verify_point

DATA = Path(__file__).parent / "data" / "minlplib_nl"


@pytest.fixture
def lp_ref_on(monkeypatch):
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "1")


@pytest.fixture
def lp_ref_off(monkeypatch):
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")


def test_flag_default_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_UNDERCOVER_LP_REF", raising=False)
    assert UC.undercover_lp_ref_enabled()
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    assert not UC.undercover_lp_ref_enabled()


@pytest.mark.parametrize("name", ["alan", "m3"])
def test_lp_reference_finds_what_the_nlp_reference_does_not(name, monkeypatch):
    """On these in-repo instances the NLP-relaxation fixing is refuted (alan) or leaves
    an infeasible sub-MIP (m3); the LP reference gives a verified point.

    ``chance`` was a third witness until #2538: its NLP-relaxation fixing was
    "refuted" only by FBBT's exact-rhs amplification, and the point that fixing
    leads to is feasible (objective 29.894, ``verify_point`` ok). See
    ``test_chance_nlp_fixing_is_no_longer_falsely_refuted``."""
    m = from_nl(str(DATA / f"{name}.nl"))
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    off = H.undercover(m, time_limit=20, deterministic=True)
    assert off.status != "found"
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "1")
    on = H.undercover(m, time_limit=20, deterministic=True)
    assert on.status == "found"
    assert on.stats["fixing"] == "linear_lp"
    assert verify_point(m, H._to_flat(m, on.x, "x")).ok


def test_chance_nlp_fixing_is_no_longer_falsely_refuted(monkeypatch):
    """#2538: on ``chance`` the NLP-relaxation fixing leads to a feasible point that
    FBBT used to refute (exact-rhs backward propagation against a tolerance-aware
    emptiness test). Both references must now give a verified point."""
    m = from_nl(str(DATA / "chance.nl"))
    checked = 0
    for flag, fixing in (("0", "nlp_relaxation"), ("1", "linear_lp")):
        monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", flag)
        r = H.undercover(m, time_limit=20, deterministic=True)
        assert r.status == "found", (flag, r.status)
        assert r.stats["fixing"] == fixing
        assert verify_point(m, H._to_flat(m, r.x, "x")).ok
        checked += 1
    assert checked == 2


def test_lp_reference_only_skips_the_nlp_start(lp_ref_off):
    """``lp_reference="only"`` computes no start: no NLP relaxation is solved."""
    m = from_nl(str(DATA / "alan.nl"))
    r = H.undercover(m, time_limit=20, deterministic=True, lp_reference="only")
    assert r.status == "found"
    assert "start" not in r.stats
    assert [s["fixing"] for s in r.stats["sub_mips"]] == ["linear_lp"]


def test_lp_reference_option_is_validated():
    m = from_nl(str(DATA / "alan.nl"))
    with pytest.raises(ValueError, match="lp_reference"):
        H.undercover(m, time_limit=5, lp_reference="sometimes")


def _small_bilinear() -> dm.Model:
    m = dm.Model("uc_small")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    z = m.continuous("z", lb=0, ub=10)
    m.subject_to(x + y + z <= 12)
    m.subject_to(x - y >= 1)
    m.subject_to(x * z == 6)
    m.minimize(-x - 2 * y + z)
    return m


def test_linear_reference_satisfies_the_linear_rows():
    m = _small_bilinear()
    x = UC.linear_reference(m)
    assert x is not None and x.shape == (3,)
    assert x[0] + x[1] + x[2] <= 12 + 1e-7
    assert x[0] - x[1] >= 1 - 1e-7
    assert np.all(x >= -1e-9) and np.all(x <= 10 + 1e-9)


def test_linear_reference_none_without_linear_rows():
    m = dm.Model("no_linear_rows")
    x = m.continuous("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.subject_to(x * y >= 2)
    m.minimize(x + y)
    assert UC.linear_reference(m) is None


def test_batched_fixing_fixes_every_cover_column():
    m = _small_bilinear()
    ev = H._evaluator(m)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    is_int = np.zeros(3, dtype=bool)
    cover = frozenset({0})
    ref = np.array([3.0, 1.0, 2.0])
    fx = UC.fix_and_propagate_batched(m, ref, cover, lb=lb, ub=ub, is_int=is_int)
    assert isinstance(fx, UC.Fixing)
    assert fx.ub[0] - fx.lb[0] <= 2 * UC._FIX_REL_WIDTH * 3.0 + 1e-12
    assert np.all(fx.lb >= lb - 1e-12) and np.all(fx.ub <= ub + 1e-12)
    # z = 6 / x at x = 3: propagation pins it.
    assert fx.lb[2] == pytest.approx(2.0, abs=1e-5) and fx.ub[2] == pytest.approx(2.0, abs=1e-5)


def test_batched_fixing_bisects_a_refuted_block():
    """x = 1.5 and z = 6 each lie in the propagated box but break x * z == 6
    together: the block of both cover columns is refuted and bisected (x first, which
    propagation turns into z = 4), and the point satisfies the row."""
    m = _small_bilinear()
    ev = H._evaluator(m)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    is_int = np.zeros(3, dtype=bool)
    fx = UC.fix_and_propagate_batched(
        m, np.array([1.5, 0.0, 6.0]), frozenset({0, 2}), lb=lb, ub=ub, is_int=is_int
    )
    assert isinstance(fx, UC.Fixing)
    # start, the refuted block, then the half holding x.
    assert fx.propagations >= 3
    assert fx.x[0] == pytest.approx(1.5, rel=1e-6)
    assert fx.x[0] * fx.x[2] == pytest.approx(6.0, rel=1e-5)


def test_fbbt_from_matches_tightened_fbbt():
    """``fbbt_from(box)`` is ``fbbt()`` on a repr tightened to that box, bit for bit."""
    m = from_nl(str(DATA / "haverly.nl"))
    a = R.model_to_repr(m, None)
    b = R.model_to_repr(m, None)
    n = int(a.n_var_blocks)
    lb = np.array([float(np.min(a.var_lb(i))) for i in range(n)])
    ub = np.array([float(np.max(a.var_ub(i))) for i in range(n)])
    mid = np.where(np.isfinite(lb) & np.isfinite(ub), 0.5 * (lb + ub), lb)
    lb2, ub2 = lb.copy(), ub.copy()
    lb2[0] = ub2[0] = mid[0]
    for j in range(n):
        a.tighten_var_bounds(j, [float(lb2[j])], [float(ub2[j])])
    want = a.fbbt(max_iter=20, tol=1e-9, time_limit_ms=None)
    got = b.fbbt_from(lb2, ub2, 20, 1e-9, None)
    assert np.array_equal(np.asarray(want[0]), np.asarray(got[0]))
    assert np.array_equal(np.asarray(want[1]), np.asarray(got[1]))
    # The shared repr is not mutated.
    assert float(np.min(b.var_lb(0))) == lb[0] and float(np.max(b.var_ub(0))) == ub[0]


def test_fbbt_from_rejects_a_wrong_length_box():
    m = from_nl(str(DATA / "haverly.nl"))
    rep = R.model_to_repr(m, None)
    with pytest.raises(ValueError, match="variable blocks"):
        rep.fbbt_from(np.zeros(1), np.ones(1), 20, 1e-9, None)


def test_heur_first_runs_lp_only_undercover_first(lp_ref_on, monkeypatch):
    """With the flag on, the heuristics-first phase calls undercover with
    ``lp_reference="only"`` before the schedule (right after the locks pre-slot,
    #2492), and the later undercover slot with ``lp_reference="off"``."""
    import discopt.solver as SV

    calls: list[tuple[str, dict]] = []

    def fake(name):
        def run(model, **kw):
            calls.append((name, {k: v for k, v in kw.items() if k == "lp_reference"}))
            return H.HeuristicResult(heuristic=name, status="not_found")

        return run

    names = {n for n, _ in SV._HEUR_FIRST_SCHEDULE} | {"lp_feasibility_pump"}
    for name in names:
        monkeypatch.setattr(H, name, fake(name))
    monkeypatch.setattr(H, "nonconvex_pump", fake("nonconvex_pump"))
    monkeypatch.setattr(H, "round_and_fix", fake("round_and_fix"))
    monkeypatch.setattr(H, "locks", fake("locks"))
    # The pre-phase runs only on the general schedule (#2491): a class schedule
    # keeps its own finders first. ex1224 is nonconvex and on the general one.
    m = from_nl(str(DATA / "ex1224.nl"))
    assert SV._heur_first_base_schedule(m) is SV._HEUR_FIRST_SCHEDULE
    SV._heur_first_point(m, time_limit=30.0)
    assert calls[0][0] == "locks"
    assert calls[1] == ("undercover", {"lp_reference": "only"})
    later = [kw for nm, kw in calls[2:] if nm == "undercover"]
    assert later == [{"lp_reference": "off"}]
