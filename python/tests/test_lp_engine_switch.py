"""The LP/MILP engine switch: ``DISCOPT_LP_ENGINE=auto|highs|rust``.

``auto`` (the default) runs the in-house Rust engine and re-solves on HiGHS when the Rust
route returns ``error`` and ``highspy`` is importable (#2868; from the 2026-11-17 switch
until then it was HiGHS first with the Rust engine on ``error``). ``highs`` and ``rust``
pin one engine with no fallback. The per-seam variables still override the switch, and
``highs_options`` under ``auto`` are a request for HiGHS.

The two classes where HiGHS gives up and the Rust engine certifies (a coefficient or
bound near ``1e15``, refused at ``passModel``; a HiGHS ``kOptimal`` incumbent that fails
discopt's row check, the X-32 ``1e-13*y >= 5`` MILP) used to be the fallback cases. Under
the Rust default they are certified by the primary engine. The Rust engine has no known
natural ``error`` case, so the fallback itself is exercised by forcing one.
"""

import os
import subprocess
import sys

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solver import (
    _ENGINE_FALLBACK_NOTE,
    _lp_backend,
    _lp_engine,
    _lp_milp_backend,
)

pytest.importorskip("highspy")

_SEAM_VARS = (
    "DISCOPT_LP_ENGINE",
    "DISCOPT_LP_BACKEND",
    "DISCOPT_LP_MILP_BACKEND",
    "DISCOPT_IIS_ENGINE",
)


@pytest.fixture
def clean_env(monkeypatch):
    for v in _SEAM_VARS:
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def _huge_box_lp():
    """Feasible LP on a ``[1e15, 3e15]`` box (#1335's satisfiable twin)."""
    big = 1.0e15
    m = dm.Model("huge_box_lp")
    x = m.continuous("x", lb=big, ub=3 * big)
    y = m.continuous("y", lb=big, ub=3 * big)
    m.subject_to(x - y <= 10.0)
    m.subject_to(x - y >= 1.0)
    m.minimize(x + y)
    return m


def _tiny_coef_milp():
    """``1e-13*y >= 5``, ``y <= 1e14`` integer: optimum ``y = 5e13`` (X-32)."""
    m = dm.Model("tiny_int")
    y = m.integer("y", lb=0, ub=1e14)
    m.subject_to(1e-13 * y >= 5.0)
    m.minimize(y)
    return m


def _plain_milp():
    m = dm.Model("plain")
    x = m.integer("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.subject_to(x + y <= 7.5)
    m.maximize(2 * x + y)
    return m


def _plain_lp():
    m = dm.Model("plain_lp")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.subject_to(x + y <= 7.5)
    m.maximize(2 * x + y)
    return m


def _forced_error(route):
    def fn(*_a, **_k):
        from discopt.modeling.core import SolveResult

        return SolveResult(status="error", algorithm_route=f"{route}: forced error (test)")

    return fn


def test_default_is_auto_and_resolves_to_rust(clean_env):
    from discopt._iis_milp import _resolve_iis_engine

    assert _lp_engine() == "auto"
    assert (_lp_backend(), _lp_milp_backend(), _resolve_iis_engine(None)) == ("rust",) * 3


def test_auto_without_highspy_is_rust_with_no_fallback(clean_env):
    from discopt.solver import _lp_engine_falls_back

    clean_env.setitem(sys.modules, "highspy", None)
    assert _lp_backend() == "rust"
    assert _lp_milp_backend() == "rust"
    assert not _lp_engine_falls_back()


def test_rust_switch_pins_every_seam(clean_env):
    from discopt._iis_milp import _resolve_iis_engine

    clean_env.setenv("DISCOPT_LP_ENGINE", "rust")
    assert (_lp_backend(), _lp_milp_backend(), _resolve_iis_engine(None)) == ("rust",) * 3
    clean_env.setenv("DISCOPT_LP_ENGINE", "highs")
    assert (_lp_backend(), _lp_milp_backend(), _resolve_iis_engine(None)) == ("highs",) * 3


def test_per_seam_variable_overrides_the_switch(clean_env):
    clean_env.setenv("DISCOPT_LP_ENGINE", "rust")
    clean_env.setenv("DISCOPT_LP_MILP_BACKEND", "highs")
    assert _lp_milp_backend() == "highs"
    assert _lp_backend() == "highs"  # LP falls back to the joint variable
    clean_env.setenv("DISCOPT_LP_BACKEND", "rust")
    assert _lp_backend() == "rust"


def test_a_typo_is_refused(clean_env):
    clean_env.setenv("DISCOPT_LP_ENGINE", "higs")
    with pytest.raises(ValueError, match="DISCOPT_LP_ENGINE"):
        _lp_engine()


def _check_huge_box(r):
    assert r.status == "optimal", (r.status, r.algorithm_route)
    d = float(np.asarray(r.x["x"])) - float(np.asarray(r.x["y"]))
    assert 1.0 - 1e-6 <= d <= 10.0 + 1e-6


@pytest.mark.usefixtures("python_routes")
def test_ordinary_models_take_rust_without_fallback(clean_env):
    r = _plain_milp().solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(14.5)
    assert r.algorithm_route.startswith("native-milp"), r.algorithm_route
    assert _ENGINE_FALLBACK_NOTE not in r.algorithm_route
    r = _plain_lp().solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(15.0)
    assert r.algorithm_route.startswith("rust-lp"), r.algorithm_route
    assert _ENGINE_FALLBACK_NOTE not in r.algorithm_route


@pytest.mark.usefixtures("python_routes")
def test_auto_certifies_what_highs_refuses_on_the_primary_engine(clean_env):
    """The two former fallback classes are answered by the Rust engine directly."""
    r = _huge_box_lp().solve(time_limit=60)
    _check_huge_box(r)
    assert _ENGINE_FALLBACK_NOTE not in r.algorithm_route, r.algorithm_route
    r = _tiny_coef_milp().solve(time_limit=30)
    assert r.status in ("optimal", "feasible"), (r.status, r.error)
    assert r.objective == pytest.approx(5e13, rel=1e-6)
    assert r.algorithm_route.startswith("native-milp"), r.algorithm_route


def test_lp_pinned_highs_reports_the_error_without_fallback(clean_env):
    clean_env.setenv("DISCOPT_LP_ENGINE", "highs")
    r = _huge_box_lp().solve(time_limit=60)
    # HiGHS really does give up here; the opt-in reports it rather than retrying.
    assert r.status == "error", (r.status, r.algorithm_route)
    assert _ENGINE_FALLBACK_NOTE not in (r.algorithm_route or "")


def test_milp_pinned_highs_reports_the_error_without_fallback(clean_env):
    clean_env.setenv("DISCOPT_LP_ENGINE", "highs")
    r = _tiny_coef_milp().solve(time_limit=30)
    assert r.status == "error", (r.status, r.algorithm_route)


def test_explicit_milp_backend_keyword_gets_no_fallback(clean_env):
    r = _tiny_coef_milp().solve(time_limit=30, milp_backend="highs")
    assert r.status == "error", (r.status, r.algorithm_route)


@pytest.mark.usefixtures("python_routes")
def test_lp_auto_falls_back_to_highs_when_rust_errors(clean_env):
    import discopt.solver as S

    clean_env.setattr(S, "_solve_lp", _forced_error("rust-lp"))
    r = _plain_lp().solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(15.0)
    assert r.algorithm_route.startswith("highs-lp"), r.algorithm_route
    assert _ENGINE_FALLBACK_NOTE in r.algorithm_route
    assert r.solver_stats["lp/engine_fallback"] == 1


_UNDECIDED = """
import sys
sys.path.insert(0, sys.argv[1])
from discopt import Model, solver
from discopt.ml.predictor import add_predictor

# The fallback is the Python MILP route's; the crate answers a MILP first (it says
# infeasible here, as HiGHS does).
solver._crate_declines = lambda options: "the Python tree"
from test_np_tree_decomposition_defects import _stump_ensemble

m = Model()
x = m.continuous("x", shape=(1,), lb=0, ub=4)
add_predictor(m, x, _stump_ensemble(2.0))
m.subject_to(x[0] == 2.0)
m.minimize(x[0])
r = m.solve(time_limit=30)
print("RESULT", r.status, "|", r.algorithm_route)
"""


@pytest.mark.parametrize(
    "engine,status,route",
    [("auto", "infeasible", "highs-milp"), ("rust", "unknown", "native-milp")],
)
def test_an_undecided_rust_milp_falls_back_to_highs(clean_env, engine, status, route):
    """``unknown`` is the Rust engine giving up undecided: HiGHS answers, unless the engine
    is pinned. The case is #2868's stump ensemble with the proof that now decides it
    switched off; that switch is read once per process, hence the fresh one."""
    env = {**os.environ, "DISCOPT_LP_ENGINE": engine, "DISCOPT_MILP_TOL_ROBUST_ABS": "0"}
    out = subprocess.run(
        [sys.executable, "-c", _UNDECIDED, os.path.dirname(__file__)],
        env=env, capture_output=True, text=True, timeout=120, check=True,
    )  # fmt: skip
    got = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
    assert len(got) == 1, out.stdout + out.stderr
    assert got[0].startswith(f"RESULT {status} | {route}"), got[0]
    assert (_ENGINE_FALLBACK_NOTE in got[0]) == (engine == "auto"), got[0]


@pytest.mark.usefixtures("python_routes")
def test_milp_auto_falls_back_to_highs_when_rust_errors(clean_env):
    import discopt.solver as S

    clean_env.setattr(S, "_solve_milp_simplex", _forced_error("native-milp"))
    r = _plain_milp().solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(14.5)
    assert r.algorithm_route.startswith("highs-milp"), r.algorithm_route
    assert _ENGINE_FALLBACK_NOTE in r.algorithm_route
    assert r.solver_stats["lp/engine_fallback"] == 1


@pytest.mark.usefixtures("python_routes")
@pytest.mark.parametrize(
    "pin", [("DISCOPT_LP_ENGINE", "rust"), ("DISCOPT_LP_MILP_BACKEND", "rust")]
)
def test_a_pinned_rust_error_is_reported_not_retried(clean_env, pin):
    import discopt.solver as S

    clean_env.setenv(*pin)
    clean_env.setattr(S, "_solve_milp_simplex", _forced_error("native-milp"))
    assert _plain_milp().solve(time_limit=30).status == "error"
    clean_env.setattr(S, "_solve_lp", _forced_error("rust-lp"))
    assert _plain_lp().solve(time_limit=30).status == "error"


@pytest.mark.usefixtures("python_routes")
def test_no_fallback_without_highspy(clean_env):
    import discopt.solver as S

    clean_env.setitem(sys.modules, "highspy", None)
    clean_env.setattr(S, "_solve_milp_simplex", _forced_error("native-milp"))
    assert _plain_milp().solve(time_limit=30).status == "error"


@pytest.mark.usefixtures("python_routes")
def test_when_both_engines_error_the_rust_error_is_reported(clean_env):
    import discopt.solver as S

    clean_env.setattr(S, "_solve_lp", _forced_error("rust-lp"))
    clean_env.setattr(S, "_solve_lp_highs", _forced_error("highs-lp"))
    r = _plain_lp().solve(time_limit=30)
    assert r.status == "error"
    assert r.algorithm_route.startswith("rust-lp"), r.algorithm_route


def test_empty_selector_values_mean_unset(clean_env):
    """An exported-but-empty variable is "not set" for every selector: it neither
    breaks the solve nor counts as a per-seam override that blocks the fallback."""
    from discopt._iis_milp import _resolve_iis_engine
    from discopt.solver import _lp_engine_falls_back

    for v in _SEAM_VARS:
        clean_env.setenv(v, "  ")
    assert _lp_engine() == "auto"
    assert (_lp_backend(), _lp_milp_backend(), _resolve_iis_engine(None)) == ("rust",) * 3
    assert _lp_engine_falls_back("DISCOPT_LP_BACKEND", "DISCOPT_LP_MILP_BACKEND")


@pytest.mark.usefixtures("python_routes")
def test_lp_primary_gets_the_caller_gap_tolerances(clean_env):
    import discopt.solver as S

    seen = []
    real = S._solve_lp

    def spy(model, t_start, time_limit=None, gap_tolerance=None, abs_gap_tolerance=None):
        seen.append((gap_tolerance, abs_gap_tolerance))
        return real(model, t_start, time_limit, gap_tolerance, abs_gap_tolerance)

    clean_env.setattr(S, "_solve_lp", spy)
    r = _huge_box_lp().solve(time_limit=60, gap_tolerance=1e-3, abs_gap_tolerance=1e-5)
    _check_huge_box(r)
    assert seen == [(1e-3, 1e-5)], seen
    assert r.algorithm_route.startswith("rust-lp: discopt LP solve, "), r.algorithm_route


def test_highs_options_select_highs_and_report_its_error(clean_env):
    """``highs_options`` are a request for HiGHS: under ``auto`` the solve takes the
    HiGHS route, and a HiGHS error under them is reported, not answered by an engine
    that never saw the options."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the options must be used, not warned about
        r = _plain_milp().solve(time_limit=30, highs_options={"output_flag": False})
    assert r.status == "optimal" and r.algorithm_route.startswith("highs-milp")
    r = _huge_box_lp().solve(time_limit=60, highs_options={"output_flag": False})
    assert r.status == "error", (r.status, r.algorithm_route)
    assert _ENGINE_FALLBACK_NOTE not in (r.algorithm_route or "")
    r = _tiny_coef_milp().solve(time_limit=30, highs_options={"output_flag": False})
    assert r.status == "error", (r.status, r.algorithm_route)


def test_relu_native_cut_milp_falls_back_too(clean_env):
    """The #2157 ReLU native-cut MILP branch shares the auto fallback: a Rust error
    there is re-solved on HiGHS with root separation, not returned."""
    import discopt.solver as S
    from discopt.ml import DenseLayer, NetworkDefinition, NNFormulation

    rng = np.random.default_rng(0)
    layers = [
        DenseLayer(rng.normal(0, 1, (2, 4)), rng.normal(0, 0.3, 4), activation="relu"),
        DenseLayer(rng.normal(0, 1, (4, 1)), rng.normal(0, 0.3, 1), activation="linear"),
    ]
    net = NetworkDefinition(layers, input_bounds=(np.full(2, -1.0), np.full(2, 1.0)))

    def build():
        m = dm.Model("relu")
        nn = NNFormulation(m, net, strategy="relu_bigm", prefix="p", ideal_cuts=True)
        nn.formulate()
        m.minimize(nn.outputs[0])
        return m, nn

    m, nn = build()
    ref = m.solve(time_limit=60, cut_callback=nn.cut_callback)
    assert ref.status == "optimal" and ref.algorithm_route.startswith("native-relu-cuts")
    assert "Rust MILP engine" in ref.algorithm_route

    clean_env.setattr(S, "_solve_milp_simplex", _forced_error("native-milp"))
    m, nn = build()
    r = m.solve(time_limit=60, cut_callback=nn.cut_callback)
    assert r.status == "optimal", (r.status, r.algorithm_route)
    assert r.objective == pytest.approx(ref.objective, abs=1e-6)
    assert "HiGHS" in r.algorithm_route, r.algorithm_route
    assert _ENGINE_FALLBACK_NOTE in r.algorithm_route
    assert r.solver_stats["lp/engine_fallback"] == 1

    clean_env.setenv("DISCOPT_LP_ENGINE", "rust")  # pinned: no fallback
    m, nn = build()
    assert m.solve(time_limit=60, cut_callback=nn.cut_callback).status == "error"


def test_mip_nlp_trace_names_the_engine_that_answered(clean_env):
    import discopt.solver as S
    from discopt.modeling.core import SolveResult
    from discopt.solvers import mip_nlp

    fell_back = SolveResult(status="optimal", solver_stats={"lp/engine_fallback": 1})
    assert mip_nlp._answering_lp_engine(fell_back, S) == "highs"
    assert mip_nlp._answering_lp_engine(SolveResult(status="optimal"), S) == "rust"
