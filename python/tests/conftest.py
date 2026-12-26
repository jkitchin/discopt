"""Configure JAX for testing."""

import os

# Force CPU backend — Metal/GPU backend is experimental and may fail.
os.environ["JAX_PLATFORMS"] = "cpu"
# Enable 64-bit precision for float64 support.
os.environ["JAX_ENABLE_X64"] = "1"

import _openmp_isolation
import _sharding
import _time_budget
import pytest

# Hypothesis profiles for the WP-4 property and fuzz tests (serialization plan).
# `ci` (the default) keeps them inside the fast lane and is DERANDOMIZED (fixed
# examples, no example database): a reader bug nobody has found yet must not fail
# an unrelated PR at random. `slow` is the deep run and draws fresh examples --
# that is where new bugs are hunted:
# HYPOTHESIS_PROFILE=slow pytest python/tests/test_serialize_property.py ...
# Registered only where hypothesis is installed -- the jobs that run a single file
# (test_amp.py, the HiGHS route) do not install it, and the test modules that use
# it import it directly, so a lane that needs it fails loudly without it.
try:
    from hypothesis import HealthCheck as _HealthCheck
    from hypothesis import settings as _hyp_settings
except ImportError:
    pass
else:
    _suppress = [_HealthCheck.too_slow, _HealthCheck.data_too_large]
    _hyp_settings.register_profile(
        "ci",
        max_examples=50,
        deadline=None,
        suppress_health_check=_suppress,
        derandomize=True,
        database=None,
        print_blob=True,
    )
    _hyp_settings.register_profile(
        "slow",
        max_examples=2000,
        deadline=None,
        suppress_health_check=_suppress,
        print_blob=True,
    )
    _hyp_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@pytest.fixture
def other_routes(monkeypatch):
    """Keep ``Model.solve`` on the routes the Rust crate stands in for (#2610).

    For a test of one of those routes: its name in ``algorithm_route``, its tree, a spy on
    its parts. They stay the fallback and the ``=0`` side of ``DISCOPT_*_CRATE``.
    """
    for which in ("LP", "LINEAR", "CONVEX", "CONTINUOUS", "GEOMETRIC", "LOGIC", "SPATIAL"):
        monkeypatch.setenv(f"DISCOPT_{which}_CRATE", "0")


@pytest.fixture
def heterogeneous_array_bounds():
    """Shared fixture for the X-2 "variable block treated as a scalar" class (#413).

    Returns a factory ``make(shape=(3,), lb=..., ub=...)`` that builds a fresh
    ``Model`` with a single array variable ``x`` whose elements carry *distinct*
    per-element bounds, plus a trivial linear objective/constraint so the model
    is well-formed for classify/extract/export/reformulate consumers.

    Element 0's bounds are deliberately the *tightest* so that any consumer that
    collapses the block to element 0 (``v.lb.flat[0]`` / ``.first()`` /
    block-as-scalar) is exposed: it will illegally narrow the wider elements.
    Every code site that reads array-variable bounds should be exercised through
    this fixture (`.nl`/MPS/LP/GAMS export, FBBT seeding, big-M, classify).

    Returns
    -------
    callable
        ``make(shape=(3,), lb=[0,2,4], ub=[1,5,9]) -> (model, x, lb, ub)`` where
        ``lb``/``ub`` are the flattened float arrays actually applied.
    """
    import numpy as np
    from discopt import Model

    def make(shape=(3,), lb=(0.0, 2.0, 4.0), ub=(1.0, 5.0, 9.0), name="model"):
        lb_arr = np.asarray(lb, dtype=np.float64).reshape(shape)
        ub_arr = np.asarray(ub, dtype=np.float64).reshape(shape)
        if np.all(lb_arr == lb_arr.flat[0]) and np.all(ub_arr == ub_arr.flat[0]):
            raise ValueError(
                "heterogeneous_array_bounds fixture requires distinct per-element "
                "bounds (homogeneous bounds hide the collapse-to-element-0 bug)."
            )
        m = Model(name)
        x = m.continuous("x", shape=shape, lb=lb_arr, ub=ub_arr)
        first = tuple(0 for _ in shape) if len(shape) > 1 else 0
        m.minimize(x[first])
        m.subject_to(x[first] >= float(lb_arr.flat[0]))
        return m, x, lb_arr.ravel(), ub_arr.ravel()

    return make


# The convex kernel's per-instance solve budget in the correctness lane. It was
# 300 s, chosen when clay0303hfsg measured 194 s there. The feral 0.16.0 bump
# (#1025, threshold-Markowitz pivoting) moved that instance's rounding trajectory
# -- measured locally as 141 -> 207 nodes (+47%) and 7.00 s -> 9.03 s (+29%),
# sound in both (bound 26669.109557 / 26669.109563, optimum 26669.1095724859) --
# and 194 s became >=300 s, i.e. the budget itself started deciding the result.
# CI is ~30-40x this machine on this instance (9.4 s local vs 194 s pre-bump; the
# docstring in test_convex_kernel_perspective_865 records a 40x spread), so 600 s
# restores roughly 2x margin over the ~250-350 s the bumped solve should now take.
# This is a wall budget, not a correctness threshold: every caller still asserts
# `optimal`/`exhausted` and full bound soundness, and none of those assertions
# changes with a larger budget.
CONVEX_KERNEL_BUDGET_S = 600.0


@pytest.fixture(scope="session")
def convex_kernel_solve():
    """One convex-kernel solve per instance, shared across the correctness lane.

    Three tests in two files each ran ``build_convex_spec`` + ``solve_convex_tree``
    on clay0303hfsg with identical arguments, so the correctness lane paid for the
    same tree three times -- 900 s of a 1353 s lane once the solves started hitting
    their budget. ``test_convex_kernel_perspective_865`` already learned this lesson
    within one file ("an earlier split into two tests re-solved the same instance and
    added 251 s for nothing"); this extends it across files.

    Sharing is information-neutral only because the solve is deterministic, which is
    measured rather than assumed: three repeats returned byte-identical
    ``status='optimal'``, bound 26669.109563083734, incumbent 26669.109572474063 and
    207 nodes (8 executed comparisons; wall 9.37 s +/- 0.33 s). The env var
    ``DISCOPT_CONVEX_KERNEL`` does not enter into it -- it gates ``try_convex_solve``
    on the ``Model.solve()`` path, not these direct calls, which is why the 865 test
    reaches the same tree without the ``kernel_on`` fixture.

    Returns
    -------
    callable
        ``solve(name) -> {"model", "spec", "result"}`` for ``<name>.nl`` in the
        vendored MINLPLib corpus, memoized for the session. ``spec`` may be ``None``
        (callers assert kernel-eligibility themselves). The returned objects are
        shared: read them, do not mutate them.
    """
    import discopt.modeling as dm
    from discopt.solvers._convex_kernel import build_convex_spec, solve_convex_tree

    data_dir = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")
    cache: dict[str, dict] = {}

    def solve(name: str) -> dict:
        if name not in cache:
            model = dm.from_nl(os.path.join(data_dir, f"{name}.nl"))
            spec = build_convex_spec(model)
            result = (
                None
                if spec is None
                else solve_convex_tree(
                    spec, initial_incumbent=None, time_limit_s=CONVEX_KERNEL_BUDGET_S
                )
            )
            cache[name] = {"model": model, "spec": spec, "result": result}
        return cache[name]

    return solve


def pytest_addoption(parser):
    _sharding.addoption(parser)
    _time_budget.addoption(parser)


def pytest_configure(config):
    """Register custom markers, the CI shard selector and the time budget."""
    config.pluginmanager.register(_sharding.ShardPlugin(), "discopt-shard")
    _time_budget.configure(config)
    _openmp_isolation.configure(config)  # macOS cyipopt/torch libomp clash, #2205
    config.addinivalue_line("markers", "correctness: Known-optimum correctness validation")
    config.addinivalue_line("markers", "minlptests: MINLPTests.jl standardized NLP/MINLP problems")
    config.addinivalue_line("markers", "integration: solver-dependent integration tests")
    config.addinivalue_line("markers", "amp_benchmark: opt-in AMP benchmark/incidence tests")
    config.addinivalue_line("markers", "requires_cyipopt: requires cyipopt/Ipopt")
    config.addinivalue_line(
        "markers", "relaxation: per-operator relaxation soundness/coverage audit"
    )
    config.addinivalue_line(
        "markers",
        "amp_cert_heavy: AMP end-to-end certification tests whose in-house MILP "
        "B&B is pathologically slow (#606) and thrashes under accumulated XLA "
        "memory when packed into a shared multi-solve worker; the CI workflow "
        "runs these in a separate single-process step (fresh interpreter, no "
        "accumulation) so they execute at true speed as real gating tests",
    )
    config.addinivalue_line(
        "markers",
        "claim_boundary: relaxation claim-arbitration tests; run SERIALLY (-n0) "
        "so claimer collisions cannot be order-masked under pytest-xdist (#632)",
    )


@pytest.fixture(autouse=True)
def _guard_discopt_env_leaks():
    """Fail any test that mutates a ``DISCOPT_*`` env var without ``monkeypatch``.

    Claim-arbitration behaviour is read fresh from ``os.environ`` on every
    relaxation build (the ``DISCOPT_*`` atom/probing gates), and there is no
    module-level caching. A test that writes ``os.environ["DISCOPT_..."]``
    directly therefore leaks that setting into *every later test in the same
    xdist worker*, silently flipping claim behaviour and producing results that
    pass under ``-n>=2`` (leaker and victim land in different workers) yet fail
    serially or in CI. That is the order-masked-collision class issue #632 is
    about.

    This autouse fixture snapshots the ``DISCOPT_*`` environment before each
    test and, afterwards, (a) restores it so one leak cannot cascade to the next
    test, and (b) **fails the leaking test** with the diff, so the mutation is
    fixed at the source (use ``monkeypatch.setenv``/``delenv``, which revert
    automatically) rather than masked. Non-``DISCOPT_*`` vars are out of scope.
    """
    import os

    before = {k: v for k, v in os.environ.items() if k.startswith("DISCOPT_")}
    try:
        yield
    finally:
        after = {k: v for k, v in os.environ.items() if k.startswith("DISCOPT_")}
        if after != before:
            added = {k: after[k] for k in after.keys() - before.keys()}
            removed = {k: before[k] for k in before.keys() - after.keys()}
            changed = {
                k: (before[k], after[k])
                for k in before.keys() & after.keys()
                if before[k] != after[k]
            }
            # Restore first so the leak cannot cascade to unrelated later tests.
            for k in after.keys() - before.keys():
                del os.environ[k]
            for k, v in before.items():
                os.environ[k] = v
            raise AssertionError(
                "test leaked DISCOPT_* environment mutations (use "
                "monkeypatch.setenv/delenv instead of writing os.environ "
                "directly, so the change reverts automatically and cannot be "
                f"order-masked under xdist): added={added} removed={removed} "
                f"changed={changed}"
            )


@pytest.fixture(autouse=True)
def _clear_multilinear_facet_cache():
    """Reset the EP4a multilinear-facet memo (`multilinear_separation._FACET_CACHE`)
    before each test.

    The cache is module-level mutable state whose *result* is byte-identical to a
    cold derivation, but whose *observable backend behaviour* is not: on a warm
    hit neither the simplex nor the POUNCE fallback runs. Tests that assert on
    which backend was invoked (``test_f3_multilinear_separation_lp_backend``'s
    ``pounce_calls >= 1``) therefore pass or fail depending on whether an earlier
    test in the same xdist worker warmed the same atom/box/point key — the exact
    order-masked-collision class the ``_guard_discopt_env_leaks`` fixture above
    guards against. Clearing before each test makes those tests deterministic;
    the intra-solve caching benefit (recurring atoms within one solve) is
    unaffected, since that recurrence is within a single test.
    """
    try:
        from discopt._relax import multilinear_separation

        multilinear_separation._FACET_CACHE.clear()
    except Exception:
        pass
    yield


def _cyipopt_available() -> bool:
    """True iff the optional cyipopt/Ipopt stack imports cleanly."""
    import importlib.util

    try:
        return importlib.util.find_spec("cyipopt") is not None
    except (ImportError, ValueError):
        return False


def _rust_solver_built() -> bool:
    """True iff the extension holds the solver of ``Model.solve(solver="rust")``."""
    from discopt import _rust

    return hasattr(_rust, "solve_model_py")


def pytest_collection_modifyitems(config, items):
    """Auto-skip ``requires_cyipopt`` / ``requires_jax`` / ``requires_highs`` /
    ``requires_rust_solver`` tests when the stack is absent.

    The optional Ipopt system stack is installed via apt in CI, which can fail on
    a transient mirror outage. Marked tests should then SKIP (not ERROR) so a flaky
    install can't red the suite; locally, the same guard means the stack is only
    needed when actually running those tests.
    """
    # #632 federation cutover: build_milp_relaxation now routes through the uniform
    # factorable engine (uniform_relax.build_uniform_relaxation). The remaining
    # deferred tests fall in two honest classes, each carrying a *precise* reason
    # (see the dict below): (a) genuine deferred TIGHTNESS the static engine pass
    # does not yet reach — product-side RLT/PSD/edge-concave separators on synthetic
    # shapes, wide-unbounded-box instances (nvs05/nvs22/nvs16), piecewise/finite-
    # domain trig tables, the convex-claimer lift — all SOUND (feasible-point clean,
    # bound never crosses the oracle; verified) but looser, deferred to the uniform
    # OA loop (blueprint S8); and (b) federation-only MACHINERY the engine bypasses
    # by construction (incremental McCormick node patching, the cut-pool / LP-spatial
    # inheritance path). The soundness content these once carried is covered by
    # test_uniform_relax.py (per-kind feasible-point soundness, corpus 0-fallback)
    # and by the *_is_sound companion tests in the same files (which still run and
    # pass). Marked run=False so the (deterministic) failure does not execute; a
    # later engine that reaches the tightness will xpass and flag the removal.
    for item in items:
        reason = _CUTOVER_DEFERRED_TESTS.get(item.originalname)
        if reason is not None:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=False, run=False))

    # #1873: JAX is the optional discopt[jax] extra. A test that reaches JAX at
    # run time carries ``requires_jax``; a module that imports it at collection
    # time skips itself with ``pytest.importorskip("jax")``.
    from discopt._optional_jax import jax_available

    if not jax_available():
        skip_no_jax = pytest.mark.skip(reason="JAX not installed (the discopt[jax] extra)")
        for item in items:
            if "requires_jax" in item.keywords:
                item.add_marker(skip_no_jax)

    # highs-parity P6.3: highspy is the optional `discopt[highs]` extra. A test that
    # exercises a HiGHS route at run time carries ``requires_highs``; a module that
    # imports highspy at collection time uses ``pytest.importorskip("highspy")``.
    from discopt._optional_highs import highs_available

    if not highs_available():
        skip_no_highs = pytest.mark.skip(reason="HiGHS not installed (the discopt[highs] extra)")
        for item in items:
            if "requires_highs" in item.keywords:
                item.add_marker(skip_no_highs)

    # Every maturin build has the Rust solver of ``solver="rust"`` (pyproject.toml), so
    # locally its absence is a choice and in CI a broken build:
    # there no lane may pass by skipping its tests.
    if not _rust_solver_built():
        if os.environ.get("CI", "").lower() in ("1", "true"):
            raise pytest.UsageError(
                "discopt._rust was built without crates/discopt-solver; CI must test the "
                "extension that `[tool.maturin] features` in pyproject.toml describes"
            )
        skip_no_solver = pytest.mark.skip(reason="extension built without the Rust solver")
        for item in items:
            if "requires_rust_solver" in item.keywords:
                item.add_marker(skip_no_solver)

    if _cyipopt_available():
        return
    skip_no_cyipopt = pytest.mark.skip(reason="cyipopt/Ipopt not installed")
    for item in items:
        if "requires_cyipopt" in item.keywords:
            item.add_marker(skip_no_cyipopt)


# Tests deferred by the #632 uniform-engine cutover, each with a PRECISE reason
# (matched by function name, parametrisation-agnostic). Recovery/un-deferral is
# tracked in issue #640 (grouped by capability bucket, tied to blueprint S8).
# Two classes only:
#   (T) deferred TIGHTNESS — sound (feasible-point clean, bound never crosses the
#       oracle) but looser than the old separators; recovered by the uniform OA
#       loop / branch-and-reduce (blueprint S8), NOT by faking the bound; and
#   (M) federation-only MACHINERY the engine bypasses by construction.
# Whole-function deferrals live here; parametrised partial failures (e.g. only the
# nvs05/nvs22 wide-box instances of a corpus-parametrised soundness test) are marked
# xfail on the specific pytest.param IN the test file so the passing params keep
# running. See pytest_collection_modifyitems.
_CUTOVER_DEFERRED_TESTS: dict[str, str] = {
    # NOTE (#640 Bucket 1 — CLOSED): all eight Bucket 1 tests are un-deferred.
    #   * separable-objective floor (test_integer_affine_cos_*,
    #     test_x_exp_minlptests_*) — the federation separable-objective analyzer was
    #     ported back into milp_relaxation.py and wired into build_uniform_relaxation
    #     as a sound ``obj_lin >= sep_lb`` cut (added only when it strictly improves
    #     the box floor);
    #   * finite-domain trig-square selector tables
    #     (test_finite_domain_trig_square_tables_*) — exact one-hot ``λ`` encodings
    #     of sin/cos(int-affine)^2 over a small integer domain, emitted by the engine;
    #   * fixed-argument tightening (test_mixed_curvature_tan_*) — recovered EXACTLY
    #     by ``_fix_single_var_equalities`` collapsing an ``x == c`` box to a point;
    #   * the remaining piecewise-partition-structure tests
    #     (test_continuous_trig_square_*, test_mixed_curvature_affine_trig_*,
    #     test_partitioned_square_secants_*, test_gas_square_difference_*) were
    #     converted to assert the SOUND-but-looser contract the uniform engine
    #     produces (valid bound + envelope/constraint enforced), since the deleted
    #     piecewise-MILP tables are intentionally not reproduced (issue #640 DoD).
    # ── Bucket 2 (RLT/PSD/product-side) — RECOVERED except nvs22 ──
    # * PSD: registering the PURE product column for a SCALED bilinear/product in
    #   uniform_relax._build_product (separators need the column to equal x_i·x_j,
    #   not scalar·x_i·x_j; bound-neutral) recovered
    #   test_psd_cut_closes_indefinite_qcqp_root_gap,
    #   test_separator_emits_no_cut_at_a_consistent_moment_point,
    #   test_psd_closes_plain_mccormick_root_gap, and (side effect) ex1252.
    # * RLT: the quadratic constraint-factor RLT pass (uniform_relax.
    #   _emit_quadratic_rlt, gated on rlt_level1 + DISCOPT_RLT_QUAD) recovered
    #   test_quadratic_rlt_build_path_emits_lifted_rows and
    #   test_rlt_wide_box_lp_not_false_infeasible (the RLT audit in test_rlt_api.py
    #   verifies no cut removes a feasible point).
    # * nvs22: the node solver now falls back to the relaxation's rigorous
    #   box-interval objective floor when the conditioning clamp makes the fast
    #   simplex spuriously report ``unbounded`` on a provably-bounded objective —
    #   a sound global lower bound (test_nvs22_objective_term_lifts_to_sound_root_bound).
    # Bucket 2 is CLOSED.
    # ── Bucket 3 (incremental per-node McCormick caching) — RECOVERED ──
    # The incremental patch (incremental_mccormick.py) now reproduces the uniform
    # engine's per-atom envelope row-for-row: the monomial hull is the 4-row
    # secant+3-tangent form ``_emit_1d`` emits, affine squares ``(c·x+d)**2`` are
    # registered + patched, and the incremental reference build skips the two
    # box-dependent OBJECTIVE-level tightenings the closed-form patch cannot
    # regenerate (the separable floor and the composite convex lift) — both only
    # loosen the fast-path bound, never invent one. Degenerate (fixed-variable)
    # boxes are NaN-guarded. This recovered
    # test_monomial_patch_matches_cold_build, test_cube_negative_is_concave_and_covered,
    # test_incremental_active_for_integer_qcqp,
    # test_incremental_infeasible_node_pruned_without_cold_rebuild, and
    # test_incremental_node_bound_is_sound_and_matches_cold.
    # ── Bucket 4 (cut-pool / GMI / cut-inheritance) — RECOVERED, bucket CLOSED ──
    # * test_serial_convex_iteration_limit_does_not_certify was CONVERTED (renamed
    #   test_serial_convex_iteration_limit_certifies_only_soundly): the engine's node
    #   dual bound is the rigorous McCormick LP relaxation, not the (possibly non-KKT)
    #   NLP objective, so a degraded NLP can no longer inject an invalid bound — the
    #   engine legitimately certifies the true optimum, and the test now pins the
    #   sound contract (no false certificate; bound never crosses the primal).
    # * test_box_dependent_child_rows_would_be_invalid_and_are_excluded and
    #   test_root_pool_cuts_valid_on_every_child_feasible_point were RECOVERED: making
    #   a scaled product's aux the PURE product (carrying the scalar in the node rep,
    #   Envelope.rep_scale) plus a canonical-DAG fix that keeps scaled products monic
    #   (so commuted terms like -2*x0*x1 and -2*x1*x0 CSE to one lifted column) gives
    #   exactly one clean lifted column per product — which the cut pool's feasible-
    #   point samplers and column identities require.
}


@pytest.fixture
def no_presolve_apply(monkeypatch):
    """Turn the presolve route (``DISCOPT_PRESOLVE_APPLY``, default ON) off, for a test
    about a component that sees a different model, or another ``algorithm_route``
    string, when the model is reduced first."""
    monkeypatch.setenv("DISCOPT_PRESOLVE_APPLY", "0")


@pytest.fixture
def no_shor_step(monkeypatch):
    """Solve with ``DISCOPT_SHOR_CERTIFICATE=0``.

    The step settles a small nonconvex quadratic model before any search starts. A test of
    the search on such a model would check nothing, and could still pass."""
    monkeypatch.setenv("DISCOPT_SHOR_CERTIFICATE", "0")


@pytest.fixture
def forwarded_budget():
    """Expected ``time_limit`` reaching the default path, net of the #1346 convex check.

    ``DISCOPT_CONVEX_KERNEL`` graduated default-ON, so ``Model.solve`` consults the
    convex kernel before the default path on every **auto-routed** solve, and #911
    deducts that attempt's wall from the budget it forwards -- deliberately: the spec
    build *is* the convexity classification, and on the instances that hazard bites it
    is ~1 s. Every downstream share is therefore a fraction of ``limit - spent``, not
    of ``limit``.

    A test that hardcodes ``fraction * limit`` is asserting "nothing runs ahead of the
    default path", which stopped being true at graduation. Use this instead of widening
    a tolerance: the proportion stays pinned exactly, and the deduction stays visible
    rather than being absorbed into slack that would also hide a real regression.

    Since the large-instance sweep after #1921-#1929, ``Model.solve`` deducts all of
    its pre-work measured from its entry (evaluator build, snapshot, recursion
    sizing), of which the kernel attempt is one part; ``last_solve_prework_seconds``
    reports exactly what was deducted before the split, and (#2723)
    ``last_solve_kept_back_seconds`` what was deducted after it.

    (An **explicit** ``solver=`` skips the kernel check, so those tests expect the
    whole limit less the pre-work alone, ``limit - last_solve_prework_seconds()``.)

    Call it after the solve::

        m.solve(time_limit=40)
        assert captured["time_limit"] == forwarded_budget(40.0, 0.65)
    """

    def _expected(limit: float, fraction: float = 1.0, *, kept_back: bool = True):
        """``kept_back=False`` for a share the primary's deduction does not reach
        (the #917 incumbent extension is the fallback's reserve)."""
        from discopt.modeling.core import last_solve_kept_back_seconds, last_solve_prework_seconds
        from discopt.solvers._convex_kernel import last_attempt_seconds

        attempt = last_attempt_seconds()
        assert attempt < 0.10 * limit, (
            f"the convex-kernel check cost {attempt:.3f}s of a {limit}s budget; it is a "
            "classification on an auto-routed solve, not a solve"
        )
        # ``Model.solve`` deducts ALL of its pre-work (the kernel attempt included),
        # measured from its entry, not only the attempt.
        spent = last_solve_prework_seconds()
        assert attempt <= spent < 0.10 * limit + attempt
        # #2723: and what it keeps back after splitting (its later set-up, and the
        # time for the work after the search), also reported exactly.
        kept = last_solve_kept_back_seconds()
        assert 0.0 <= kept < 0.10 * limit
        return pytest.approx(fraction * (limit - spent) - (kept if kept_back else 0.0), rel=1e-6)

    return _expected


@pytest.fixture
def route_budget():
    """Expected ``time_limit`` reaching the convex-MINLP route (#2470).

    ``forwarded_budget`` less the wall ``solve_model`` spent before the route:
    since #2470 the route is handed what is left of the limit, not the limit
    (``discopt.solver.last_route_setup_seconds`` reports the difference). Call it
    after the solve, as ``forwarded_budget``.
    """

    def _expected(limit: float, fraction: float = 1.0, *, kernel_check: bool = True):
        from discopt.modeling.core import last_solve_kept_back_seconds, last_solve_prework_seconds
        from discopt.solver import last_route_setup_seconds

        setup = last_route_setup_seconds()
        assert 0.0 < setup < 0.25 * limit, setup
        spent = last_solve_prework_seconds()
        if kernel_check:
            from discopt.solvers._convex_kernel import last_attempt_seconds

            assert last_attempt_seconds() <= spent
        kept = last_solve_kept_back_seconds()
        return pytest.approx(fraction * (limit - spent - kept - setup), rel=1e-6)

    return _expected


def rerun_with_env(request, env: dict) -> bool:
    """Run this test in a fresh interpreter with ``env`` applied, unless it already is.

    For flags that are Rust ``OnceLock``s, read once per process. Returns True when this
    call delegated (the caller returns at once); False inside the delegated run.
    """
    import os
    import subprocess
    import sys

    if all(os.environ.get(k) == v for k, v in env.items()):
        return False
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "",
         request.node.nodeid],
        env={**os.environ, **env},
        cwd=str(request.config.rootpath),
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    return True


#: The opt-out basis factorization (``DISCOPT_LU_ENGINE``, default ``hfactor``), with
#: feral's ``Markowitz`` pivot order (``DISCOPT_LU_PIVOTING=markowitz``). Every premise
#: these reruns pin (an LP that breaks down, a retry that fires) was measured on that
#: order; #2708 made ``MarkowitzSuhl`` the default, whose different pivot order decides
#: some of those LPs outright (measured: the hda root LP certifies -7062.85 without the
#: row filter; the vendored nvs05 node LP certifies its optimum 5.470728 on the plain
#: engine), so the path the test is about is no longer taken.
LU_FERAL = {"DISCOPT_LU_ENGINE": "feral", "DISCOPT_LU_PIVOTING": "markowitz"}

#: Devex dual pricing, the default before 2026-12-02 (``DISCOPT_LP_DUAL_DSE=0``).
#: DSE (``choose``) takes a different pivot path, so a premise measured on Devex's
#: trajectory -- an LP that breaks down, a case that reaches the search -- is a
#: property of Devex's path; a test that pins it says what DSE measures there.
LP_DEVEX = {"DISCOPT_LP_DUAL_DSE": "0"}

#: The engine's own LP rescues off (see ``rerun_with_lp_rescue_off``).
LP_RESCUE_OFF = {
    "DISCOPT_LP_LOGICAL_DUAL_RESCUE": "0",
    "DISCOPT_LP_PRIMAL_DUAL_CLEANUP": "0",
    "DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES": "0",
    # #2894: the primal's pivot refusal decides the sliver node LPs too.
    "DISCOPT_LP_PRIMAL_PIVOT_REFUSAL": "0",
}


def rerun_on_feral(request, *, devex: bool = False) -> bool:
    """Run this test with ``DISCOPT_LU_ENGINE=feral``.

    For tests whose premise is a path the feral factorization takes and the default
    ``hfactor`` one does not: an LP breakdown that a retry rescues, an instance that
    reaches the search, a node-count relation measured on feral's pivot trajectory. The
    two factorizations take different pivot paths, so such a premise is a property of
    one of them. A test that pins one says what ``hfactor`` measures on the same
    subject, and the default's own behaviour there is pinned by a test of its own.
    With ``devex``, also on Devex pricing (``LP_DEVEX``).
    """
    return rerun_with_env(request, {**LU_FERAL, **(LP_DEVEX if devex else {})})


def rerun_with_lp_rescue_off(request, *, lu_feral: bool = False, devex: bool = False) -> bool:
    """Run this test in a subprocess with the engine's own LP rescues off:
    ``DISCOPT_LP_LOGICAL_DUAL_RESCUE=0``, ``DISCOPT_LP_PRIMAL_DUAL_CLEANUP=0``,
    ``DISCOPT_LP_PRIMAL_PIVOT_REFUSAL=0`` and ``DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES=0``
    (and, with ``lu_feral``, on the feral factorization; see ``rerun_on_feral``; with
    ``devex``, on Devex pricing, ``LP_DEVEX``).

    #2212 made the LP engine decide, by itself, node LPs that two caller-side retries
    (the spatial kernel's #1995 pre-propagation re-solve and #2202 slack retry) were
    written to rescue; with the engine stage on (the default) those retries no longer
    fire. #2236's dual clean-up of a bounds-refused cold primal decides more of them
    the same way, and #2858's dual routes (``DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES``) nearly
    all of the rest. Tests that pin the retries as safety nets therefore run with all of
    them off. The flags are Rust ``OnceLock``s read once per process, so that needs a fresh
    interpreter. Returns True when this call delegated (the caller returns at once);
    False inside the delegated run.
    """
    env = {**LP_RESCUE_OFF, **(LU_FERAL if lu_feral else {}), **(LP_DEVEX if devex else {})}
    return rerun_with_env(request, env)
