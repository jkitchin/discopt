"""#2492: undercover's fix-and-propagate with seeded watch-list FBBT.

``DISCOPT_UNDERCOVER_SEEDED_FBBT`` (default ON since its section 5 panel) makes each fixing of
``_SeedBoxPropagator`` propagate from the committed box with only the rows of the
fixed columns queued (``PyModelRepr.fbbt_watch().propagate``), instead of
re-propagating the whole model, and lets the linear-LP reference use the sequential
fixing that this makes affordable. Measured on MINLPLib pooling_sppb5stp: 165 ms per
whole-model FBBT against 1.2 ms per seeded one; the 30 s solve then gets a verified
point from undercover on both pooling_spp instances of #2492.
"""

from __future__ import annotations

from pathlib import Path

import discopt._rust as R
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import undercover as UC
from discopt.modeling.core import from_nl
from discopt.validation.feasibility import verify_point

DATA = Path(__file__).parent / "data" / "minlplib_nl"


def _declared_box(rep) -> tuple[np.ndarray, np.ndarray]:
    n = int(rep.n_var_blocks)
    lb = np.array([float(np.min(rep.var_lb(i))) for i in range(n)])
    ub = np.array([float(np.max(rep.var_ub(i))) for i in range(n)])
    return lb, ub


def test_flag_default_on_with_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", raising=False)
    assert UC.undercover_seeded_fbbt_enabled()
    for v in ("0", "false", "off", "NO"):
        monkeypatch.setenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", v)
        assert not UC.undercover_seeded_fbbt_enabled()
    monkeypatch.setenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", "1")
    assert UC.undercover_seeded_fbbt_enabled()


def test_seeded_propagation_lies_between_the_full_one_and_its_input():
    """From a propagated box with one column fixed, the seeded propagation is sound
    (it keeps the solution point) and never tighter than re-propagating everything."""
    m = from_nl(str(DATA / "haverly.nl"))
    rep = R.model_to_repr(m, None)
    lb, ub = _declared_box(rep)
    lb0, ub0 = (np.asarray(v) for v in rep.fbbt_from(lb, ub, 20, 1e-9, None))
    sol = m.solve(time_limit=30)
    x = np.asarray(H._to_flat(m, sol.x, "x"), dtype=np.float64)
    assert verify_point(m, x).ok
    watch = rep.fbbt_watch()
    checked = 0
    for j in range(len(lb0)):
        if not lb0[j] < ub0[j]:
            continue
        lo, hi = lb0.copy(), ub0.copy()
        lo[j] = hi[j] = x[j]
        fl, fu, infeasible, stopped = watch.propagate(lo, hi, [j])
        fl, fu = np.asarray(fl), np.asarray(fu)
        assert not infeasible and not stopped
        assert np.all(fl >= lo - 1e-12) and np.all(fu <= hi + 1e-12)
        assert np.all(x >= fl - 1e-6) and np.all(x <= fu + 1e-6), j
        full_l, full_u = (np.asarray(v) for v in rep.fbbt_from(lo, hi, 20, 1e-9, None))
        assert np.all(fl <= full_l + 1e-9) and np.all(fu >= full_u - 1e-9), j
        checked += 1
    assert checked >= 5


def test_seeded_propagation_refutes_an_infeasible_fixing():
    m = from_nl(str(DATA / "haverly.nl"))
    rep = R.model_to_repr(m, None)
    lb, ub = _declared_box(rep)
    lb0, ub0 = (np.asarray(v) for v in rep.fbbt_from(lb, ub, 20, 1e-9, None))
    watch = rep.fbbt_watch()
    refuted = 0
    for j in range(len(lb0)):
        if not (np.isfinite(ub0[j]) and lb0[j] < ub0[j]):
            continue
        # A value above the propagated upper bound is outside the box FBBT allows.
        lo, hi = lb0.copy(), ub0.copy()
        lo[j] = hi[j] = ub0[j] + 10.0 * max(1.0, abs(ub0[j]))
        _, _, infeasible, _ = watch.propagate(lo, hi, [j])
        full_l, full_u = (np.asarray(v) for v in rep.fbbt_from(lo, hi, 20, 1e-9, None))
        full_empty = bool(np.any(full_l > full_u + 1e-9))
        # Whatever the seeded pass refutes, the full one refutes too (both sound).
        assert not infeasible or full_empty
        refuted += int(infeasible)
    assert refuted >= 1


def test_watch_rejects_bad_input():
    m = from_nl(str(DATA / "haverly.nl"))
    rep = R.model_to_repr(m, None)
    lb, ub = _declared_box(rep)
    watch = rep.fbbt_watch()
    with pytest.raises(ValueError, match="variable blocks"):
        watch.propagate(lb[:-1], ub[:-1], [0])
    with pytest.raises(ValueError, match="out of range"):
        watch.propagate(lb, ub, [len(lb)])


def test_propagator_uses_the_seeded_pass_only_with_the_flag(monkeypatch):
    m = from_nl(str(DATA / "haverly.nl"))
    ev = H._evaluator(m)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    is_int = np.zeros(lb.shape[0], dtype=bool)
    j = int(np.flatnonzero(lb < ub)[0])
    for flag, want in (("0", 0), ("1", 1)):
        monkeypatch.setenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", flag)
        prop = UC._SeedBoxPropagator(m, lb, ub, is_int)
        assert prop.usable and prop.start(None)
        assert prop.trial(j, float(prop.lb[j]), None)
        assert prop.seeded_calls == want
        assert prop.lb[j] == prop.ub[j]


@pytest.mark.parametrize("name", ["alan", "m3"])
def test_linear_reference_is_fixed_sequentially_with_the_flag(name, monkeypatch):
    """OFF: the linear-LP reference is fixed in one block (start + one FBBT). ON: one
    seeded propagation per cover column, and the point still verifies."""
    m = from_nl(str(DATA / f"{name}.nl"))
    props = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", flag)
        r = H.undercover(m, time_limit=20, deterministic=True)
        assert r.status == "found"
        assert r.stats["fixing"] == "linear_lp"
        assert verify_point(m, H._to_flat(m, r.x, "x")).ok
        props[flag] = r.stats["sub_mips"][0]["propagations"]
    assert props["1"] > props["0"]


@pytest.mark.parametrize("name", ["alan", "chance"])
def test_seeded_fixing_keeps_the_nlp_reference_that_the_full_pass_refutes(name, monkeypatch):
    """Without the LP reference, the whole-model propagation refutes undercover's
    NLP-relaxation fixing on alan and chance; the seeded one, which visits only the
    rows each fixing reaches, does not, and the sub-MIP's point verifies."""
    m = from_nl(str(DATA / f"{name}.nl"))
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", "0")
    off = H.undercover(m, time_limit=20, deterministic=True)
    assert off.status != "found"
    assert off.stats["sub_mips"][0]["status"] == "refuted by propagation"
    monkeypatch.setenv("DISCOPT_UNDERCOVER_SEEDED_FBBT", "1")
    on = H.undercover(m, time_limit=20, deterministic=True)
    assert on.status == "found"
    assert on.stats["fixing"] == "nlp_relaxation"
    assert verify_point(m, H._to_flat(m, on.x, "x")).ok
