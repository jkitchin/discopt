"""#2651: separable convex quadratic forms in the native spatial kernel.

The #1962 separator registers the objective's quadratic part as ONE certified convex
form and adds one aggregated tangent of it per round. On a separable objective,
``sum_i (x_i - t_i)^2`` over 100 variables, that is Kelley's method in 100
dimensions: most terms cost nothing at the LP point (the LP moves ``x_i`` for free
where ``w_i = 0`` is feasible), the aggregated tangent barely moves the LP, the
stall test ends the loop after one round, and the kernel never certified the model
the Python tree certifies in 5 nodes (``Model.solve`` without a time limit did not
return).

``DISCOPT_KERNEL_CONVEX_CUT_SPLIT`` registers every separable block of a form as a
form of its own, and a round's cut cap counts restrictions, not blocks
(``crates/discopt-core/src/bnb/convex_quad_cuts.rs``). Measured on the issue's
model: the kernel root goes from 2.88674 to 3.074116 (optimum 3.0741188) in 9
rounds and certifies at the root.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import solve_with_native_kernel

# The issue's model and its optimum (Python tree, 5 nodes; kernel with the split, 1).
OPT = 3.0741188275135563


def _issue_model() -> dm.Model:
    m = dm.Model("nlp_100")
    x = m.continuous("x", shape=(100,), lb=-5.0, ub=5.0)
    t = np.random.default_rng(7).standard_normal(100)
    m.minimize(sum((x[i] - float(t[i])) ** 2 for i in range(100)))
    for i in range(99):
        m.subject_to(x[i] + x[i + 1] >= -2.0)
    m.subject_to(dm.sin(x[0]) + x[1] >= -1.0)
    return m


def _kernel(split: bool) -> dict:
    r = solve_with_native_kernel(
        _issue_model(),
        cut_rounds_root=30,
        cut_rounds_node=3,
        cut_split_forms=split,
        max_nodes=300,
        deterministic=True,
    )
    assert r is not None, "the model did not reach the native kernel"
    return r


def test_split_closes_the_issue_models_root():
    """Whole form: one form, and after 300 nodes the bound is still more than 1%
    below the optimum. Split: 100 one-variable forms and the ROOT bound is within
    1e-4 of it. Every bound of both arms stays at or below the optimum (CLAUDE.md
    section 1). The kernel alone has no NLP incumbent here (no LP point is tight on
    the ``sin`` term), so certification is checked through ``Model.solve`` below."""
    off, on = _kernel(False), _kernel(True)
    b = {}
    for arm, r in (("off", off), ("on", on)):
        sign, offset = r["meta_obj_sense_sign"], r["meta_obj_offset"]
        b[arm] = (sign * (r["root_bound"] + offset), sign * (r["bound"] + offset))
        assert b[arm][0] <= OPT + 1e-6 and b[arm][1] <= OPT + 1e-6, (arm, b[arm])
    assert off["n_cut_forms"] == 1
    assert on["n_cut_forms"] == 100
    assert OPT - b["on"][0] <= 1e-4 * OPT, b
    assert OPT - b["off"][1] > 1e-2 * OPT, b
    assert len(b) == 2


@pytest.mark.usefixtures("python_routes")
def test_flag_reaches_the_kernel_by_default(monkeypatch):
    """``Model.solve`` passes the flag through: on by default (graduated in #2651)
    it registers one form per square and certifies, where the issue's default solve
    did not return."""
    monkeypatch.delenv("DISCOPT_KERNEL_CONVEX_CUT_SPLIT", raising=False)
    r1 = _issue_model().solve(nlp_solver="pounce", time_limit=60)
    s1 = r1.solver_stats or {}
    assert s1.get("tree/nodes") is not None, "solve did not take the native kernel"
    assert s1.get("tree/cut_forms") == 100.0
    assert r1.status == "optimal" and r1.gap_certified, (r1.status, r1.bound)
    assert r1.objective == pytest.approx(OPT, abs=1e-6)
    assert r1.bound <= OPT + 1e-6


def test_flag_opts_out(monkeypatch):
    """``=0`` keeps the single whole-form separator. Its own test: with the default arm
    in one call it came to 15 s on a slow CI runner, the fast lane's whole budget."""
    monkeypatch.setenv("DISCOPT_KERNEL_CONVEX_CUT_SPLIT", "0")
    # A node budget, not a wall clock: with `time_limit=2` a coverage-traced CI
    # runner ran out of the 2 s and returned without the kernel's stats
    # (`certificate/repair_declined: deadline`). The time limit is a backstop.
    r0 = _issue_model().solve(nlp_solver="pounce", max_nodes=5, deterministic=True, time_limit=120)
    s0 = r0.solver_stats or {}
    assert s0.get("tree/nodes") is not None, "solve did not take the native kernel"
    assert s0.get("tree/cut_forms") == 1.0
    assert r0.bound <= OPT + 1e-6
