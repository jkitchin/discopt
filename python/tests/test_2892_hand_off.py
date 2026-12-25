"""#2892: work the solve has already done is used by the parts that run after it."""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest


def _cubic():
    m = dm.Model("cubic")
    x = m.continuous("x", lb=0.5, ub=3)
    k = m.integer("k", lb=0, ub=4)
    m.subject_to(x * x * x - 2 * k >= 1.0)
    m.minimize(x * k - x)
    return m


class _Dive:
    """A concurrent dive that already ended with ``out``."""

    t0 = 0.0

    def __init__(self, out):
        self.out, self.asked = out, 0

    def has_point(self):
        self.asked += 1
        return self.out is not None

    def result(self, deadline=None):
        return self.out


@pytest.mark.parametrize("flag", ["0", "1"])
def test_the_dives_point_ends_the_phase(flag, monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_DIVE_ENDS", flag)
    dive = _Dive((np.array([1.5, 1.0]), 0.0, "lp_dive"))
    out = S._heur_first_point(_cubic(), 20.0, convex_checked=True, dive=dive)
    assert out is not None
    if flag == "1":
        assert out[2] == "lp_dive" and dive.asked == 1
    else:
        assert out[2] != "lp_dive" and dive.asked == 0
    assert S._HEUR_FIRST_DIVE.get() is None


def test_a_dive_without_a_point_does_not_end_the_phase():
    dive = _Dive(None)
    out = S._heur_first_point(_cubic(), 20.0, convex_checked=True, dive=dive)
    assert out is not None and out[2] != "lp_dive"
    assert dive.asked >= 1


def test_the_seed_point_is_lifted_onto_the_kernels_columns():
    from discopt._relax.factorable_reform import factorable_reformulate

    m = dm.Model("lift")
    x = m.continuous("x", shape=(3,), lb=0.5, ub=2)
    m.subject_to((x[0] * x[1] + 1) ** 2 * (x[2] - 3) <= 40.0)
    m.minimize(-x[0] * x[1] * x[2])
    lifted = factorable_reformulate(m.clone())
    n = sum(v.size for v in lifted._variables)
    assert n > 3, "the reformulation must add columns for this test to say anything"
    point = np.array([1.1, 1.2, 1.3])
    token = S._HEUR_FIRST_SEED.set((m, point))
    try:
        full = S._heur_first_seed_point(lifted, n, (m, 3))
        assert S._heur_first_seed_point(lifted, n, None) is None
        assert np.array_equal(S._heur_first_seed_point(m, 3, None), point)
        other = _cubic()
        assert S._heur_first_seed_point(lifted, n, (other, 2)) is None
    finally:
        S._HEUR_FIRST_SEED.reset(token)
    assert full is not None and full.shape == (n,)
    assert np.array_equal(full[:3], point)
    from discopt.validation.feasibility import verify_point

    assert verify_point(lifted, full).ok


@pytest.mark.parametrize(
    "skip, reuse, proven, want",
    [("1", "1", True, True), ("0", "1", True, False), ("1", "0", True, False)],
)
def test_a_proof_the_solve_holds_is_not_repeated(skip, reuse, proven, want, monkeypatch):
    """ibs2: the 0.25 s allowance for the proof is less than the proof takes, although the
    convex kernel had just finished it."""
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", skip)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_ROUTE_SKIP", reuse)
    monkeypatch.setattr(S, "_HEUR_FIRST_CONVEX_PROOF_S", -1.0)
    m = dm.Model("convex")
    x = m.continuous("x", shape=(2,), lb=0, ub=4)
    b = m.binary("b")
    m.subject_to(dm.exp(x[0]) + x[1] ** 2 <= 9 + b)
    m.minimize(-x[0] - x[1] + b)
    assert S._heur_first_convex_skips_dive(m, 30.0, proven=proven) is want


@pytest.mark.parametrize(
    "name, read",
    [
        ("DISCOPT_HEUR_FIRST_DIVE_ENDS", S._heur_first_dive_ends_enabled),
        ("DISCOPT_HEUR_FIRST_ROUTE_SKIP", S._heur_first_route_skip_enabled),
        ("DISCOPT_KERNEL_HELD_SEED", S._kernel_held_seed_enabled),
        ("DISCOPT_KERNEL_SUBLEVEL_KEEP", S._kernel_sublevel_keep_enabled),
    ],
)
def test_flags(name, read, monkeypatch):
    monkeypatch.delenv(name, raising=False)
    assert read()
    monkeypatch.setenv(name, "0")
    assert not read()
    monkeypatch.setenv(name, "maybe")
    with pytest.raises(ValueError):
        read()
