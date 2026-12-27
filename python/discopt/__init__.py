"""
discopt -- Mixed-Integer Nonlinear Programming with JAX and Rust.

A hybrid MINLP solver combining a Rust backend (LP solving, Branch & Bound tree
management), JAX (automatic differentiation, NLP relaxations, GPU acceleration),
and Python orchestration.

Quick Start
-----------
>>> import discopt
>>> m = discopt.Model("example")
>>> x = m.continuous("x", shape=(2,), lb=0, ub=10)
>>> y = m.binary("y")
>>> m.minimize(x[0] + 2 * x[1] + 5 * y)
>>> m.subject_to(x[0] + x[1] >= 3)
>>> result = m.solve()

Submodules
----------
modeling
    Model building API: Model, Variable, Expression, Constraint, math functions.
solver
    Solve orchestrator: Branch & Bound with NLP relaxations.
solvers
    NLP solver backends: POUNCE (pure-Rust Ipopt port, the default) and cyipopt (Ipopt).
"""

__version__ = "0.18.1.dev0"

# Allow external distributions (e.g. the ``discopt-aggregation`` plugin) to
# contribute submodules under the ``discopt`` namespace from a separate location
# on ``sys.path``.  This extends the package's search path (so ``import
# discopt.aggregation`` can resolve to a plugin) without changing anything the
# regular package itself provides.
__path__ = __import__("pkgutil").extend_path(__path__, __name__)

# Enable JAX 64-bit mode before any downstream discopt import triggers a
# jax import. IPOPT tolerances (default tol=1e-6, bound_relax_factor=1e-8)
# are incompatible with float32 residuals — silent truncation to float32
# causes NMPC failures and parameter-array warnings. Users who need float32
# can opt out by setting ``JAX_ENABLE_X64=0`` in the environment before
# importing discopt.
#
# We set the environment variable rather than importing jax here: JAX reads
# ``JAX_ENABLE_X64`` at its own (lazy) import time, so this keeps ``import
# discopt`` free of the multi-second jax import for code paths (e.g. the GAMS
# link's LP/MILP solves) that never touch jax.
import logging as _logging
import os as _os
import sys as _sys

if _os.environ.get("JAX_ENABLE_X64", "1") != "0":
    _os.environ.setdefault("JAX_ENABLE_X64", "1")
    # The env var only takes effect if jax has not been imported yet. If the
    # caller did ``import jax`` *before* ``import discopt``, jax already read the
    # (unset) variable and is in float32 — silently the wrong precision. Update
    # its live config directly in that case. Guarded on jax being a LOADED module
    # so this never forces the multi-second jax import on jax-free code paths.
    # ``sys.modules["jax"] = None`` -- the standard way to block an import, and
    # how a JAX-less environment is simulated (#1873) -- is not a loaded jax.
    _jax_mod = _sys.modules.get("jax")
    if _jax_mod is not None:
        try:
            _jax_mod.config.update("jax_enable_x64", True)
        except Exception as _exc:  # noqa: BLE001 - never make ``import discopt`` fail
            # Not optional telemetry: if this update is swallowed, jax stays in
            # float32 and every downstream relaxation/NLP number is computed at
            # the wrong precision. Warn rather than debug so the wrong-precision
            # regime is visible without opting into debug logging.
            _logging.getLogger(__name__).warning(
                "jax was imported before discopt and could not be switched to "
                "float64 (%s: %s); jax is running in float32, which degrades "
                "solver accuracy. Set JAX_ENABLE_X64=1 before importing jax.",
                type(_exc).__name__,
                _exc,
            )

# POUNCE's linear solver by default keeps what each column of a dense LP leaves it until the
# end of a factorization: 2.2 GB for 450 rows and 937 columns, 14 GB for 1,200 and 2,500. This
# has it add each as it comes. It reads the variable as a solve begins, and the factors have
# the same bits either way (``discopt.solvers._dense_rows``).
_os.environ.setdefault("POUNCE_FERAL_EARLY_ASSEMBLY", "wide_parents")

# Enable JAX's persistent (on-disk) compilation cache. A solve recompiles a
# handful of small XLA kernels (relaxation evaluators, NLP residual/Jacobian,
# McCormick envelopes); each is only ~15 ms but they are re-traced from scratch
# in every fresh process, so a short solve pays a fixed compile tax on every
# run. Caching the compiled artifacts keyed by HLO + backend + XLA version lets
# subsequent processes load them instead of recompiling — measured ~45% wall
# reduction on cold fresh-process solves (e.g. nvs06 1.5 s -> 0.82 s). The cache
# is purely a build-artifact reuse: it keys on the exact computation, so it can
# never change a solve's numerical result — correctness-neutral.
#
# As with JAX_ENABLE_X64 we only set environment variables (no jax import here)
# to keep ``import discopt`` free of the multi-second jax import. Notes:
#   * Respect a user-provided JAX_COMPILATION_CACHE_DIR (don't override it).
#   * Allow opt-out via DISCOPT_DISABLE_JAX_CACHE=1.
#   * JAX's default MIN_COMPILE_TIME_SECS is 1.0 s, which would skip discopt's
#     ~15 ms compiles entirely, and MIN_ENTRY_SIZE_BYTES defaults nonzero — set
#     both to 0 so the small-but-frequent kernels actually get cached.
if (
    _os.environ.get("JAX_COMPILATION_CACHE_DIR") is None
    and _os.environ.get("DISCOPT_DISABLE_JAX_CACHE", "0") == "0"
):
    _cache_root = _os.environ.get("XDG_CACHE_HOME") or _os.path.join(
        _os.path.expanduser("~"), ".cache"
    )
    _jax_cache = _os.path.join(_cache_root, "discopt", "jax-cache")
    try:
        _os.makedirs(_jax_cache, exist_ok=True)
    except OSError:
        # Unwritable cache location (read-only home, sandbox): skip silently —
        # the cache is a pure optimization, absence only costs recompilation.
        pass
    else:
        _min_time_set = "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" in _os.environ
        _min_size_set = "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES" in _os.environ
        _os.environ["JAX_COMPILATION_CACHE_DIR"] = _jax_cache
        _os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
        _os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
        # As with x64 above, the variables only reach a jax that is imported
        # *after* discopt. ``import jax`` first (the usual notebook order) left the
        # cache off, so every compile in the process was paid in full: #2625
        # measured ``estimate_parameters`` at 0.64 s per repeated call that way and
        # 0.21 s with the cache on. Set the live config instead, without
        # overriding a cache directory or threshold the caller already chose. If
        # jax has already compiled something, it has decided whether to use the
        # cache and this changes nothing; the cost is recompilation, never a
        # different result.
        _jax_mod = _sys.modules.get("jax")
        if _jax_mod is not None:
            try:
                if _jax_mod.config.jax_compilation_cache_dir is None:
                    _jax_mod.config.update("jax_compilation_cache_dir", _jax_cache)
                    if not _min_time_set:
                        _jax_mod.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
                    if not _min_size_set:
                        _jax_mod.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
            except Exception as _exc:  # noqa: BLE001 - never make ``import discopt`` fail
                _logging.getLogger(__name__).debug(
                    "could not enable jax's persistent compilation cache (%s: %s)",
                    type(_exc).__name__,
                    _exc,
                )

from discopt._relax.simplex_lowering import (
    disjunction_residuals as disjunction_residuals,
)
from discopt._relax.simplex_lowering import (
    selected_disjuncts as selected_disjuncts,
)
from discopt.callbacks import (
    CallbackContext as CallbackContext,
)
from discopt.callbacks import (
    CutResult as CutResult,
)
from discopt.convexity_report import (
    ConvexityReport as ConvexityReport,
)
from discopt.decomposition import (
    DecompositionStructure as DecompositionStructure,
)
from discopt.decomposition import (
    detect_decomposition as detect_decomposition,
)
from discopt.decomposition import (
    solve_benders as solve_benders,
)
from discopt.decomposition import (
    solve_gbd as solve_gbd,
)
from discopt.decomposition import (
    solve_lagrangian as solve_lagrangian,
)
from discopt.infeasibility import (
    IISResult as IISResult,
)
from discopt.infeasibility import (
    compute_iis as compute_iis,
)
from discopt.modeling import (
    Atan2BranchCutError as Atan2BranchCutError,
)
from discopt.modeling import (
    Constraint as Constraint,
)

# Recognised but unimplemented discontinuous intrinsics. Exported so that
# `discopt.floor` is a deliberate, self-explaining refusal rather than an
# AttributeError that reads as a missing export (issue #1237). Calling one
# raises DiscontinuousIntrinsicError, a NotImplementedError.
from discopt.modeling import (
    DiscontinuousIntrinsicError as DiscontinuousIntrinsicError,
)
from discopt.modeling import (
    DisjunctionSemantics as DisjunctionSemantics,
)
from discopt.modeling import (
    Expression as Expression,
)
from discopt.modeling import (
    Model as Model,
)
from discopt.modeling import (
    Parameter as Parameter,
)
from discopt.modeling import (
    ProductSet as ProductSet,
)
from discopt.modeling import (
    RangeSet as RangeSet,
)
from discopt.modeling import (
    Set as Set,
)
from discopt.modeling import (
    SolveResult as SolveResult,
)
from discopt.modeling import (
    Variable as Variable,
)
from discopt.modeling import (
    VarType as VarType,
)
from discopt.modeling import (
    acos as acos,
)
from discopt.modeling import (
    acosh as acosh,
)
from discopt.modeling import (
    asin as asin,
)
from discopt.modeling import (
    asinh as asinh,
)
from discopt.modeling import (
    atan as atan,
)
from discopt.modeling import (
    atan2 as atan2,
)
from discopt.modeling import (
    atanh as atanh,
)
from discopt.modeling import (
    ceil as ceil,
)
from discopt.modeling import (
    concatenate as concatenate,
)
from discopt.modeling import (
    cos as cos,
)
from discopt.modeling import (
    cosh as cosh,
)
from discopt.modeling import (
    erf as erf,
)
from discopt.modeling import (
    exp as exp,
)
from discopt.modeling import (
    expm1 as expm1,
)
from discopt.modeling import (
    floor as floor,
)
from discopt.modeling import (
    load as load,
)
from discopt.modeling import (
    log as log,
)
from discopt.modeling import (
    log1p as log1p,
)
from discopt.modeling import (
    log2 as log2,
)
from discopt.modeling import (
    log10 as log10,
)
from discopt.modeling import (
    maximum as maximum,
)
from discopt.modeling import (
    minimum as minimum,
)
from discopt.modeling import (
    register_function as register_function,
)
from discopt.modeling import (
    round_ as round_,
)
from discopt.modeling import (
    sigmoid as sigmoid,
)
from discopt.modeling import (
    sign as sign,
)
from discopt.modeling import (
    sin as sin,
)
from discopt.modeling import (
    sinh as sinh,
)
from discopt.modeling import (
    softplus as softplus,
)
from discopt.modeling import (
    solve_batch as solve_batch,
)
from discopt.modeling import (
    sqrt as sqrt,
)
from discopt.modeling import (
    stack as stack,
)
from discopt.modeling import (
    tan as tan,
)
from discopt.modeling import (
    tanh as tanh,
)
from discopt.modeling import (
    trunc as trunc,
)
from discopt.modeling import (
    xlogx as xlogx,
)
from discopt.modeling.core import (
    abs_ as abs_,
)
from discopt.modeling.examples import (
    example_assignment as example_assignment,
)
from discopt.modeling.examples import (
    example_multicommodity_flow as example_multicommodity_flow,
)
from discopt.modeling.examples import (
    example_simple_minlp as example_simple_minlp,
)
from discopt.modeling.examples import (
    example_transportation as example_transportation,
)
from discopt.sensitivity import (
    Sensitivity as Sensitivity,
)
from discopt.solver_tuning import (
    SolverTuning as SolverTuning,
)

# Lazy imports for optional modules (avoid import overhead at startup)


def estimate_parameters(*args, **kwargs):
    """Estimate unknown parameters from experimental data.

    See :func:`discopt.estimate.estimate_parameters` for full documentation.
    """
    from discopt.estimate import estimate_parameters as _ep

    return _ep(*args, **kwargs)


def chat(llm_model: str | None = None, verbose: bool = True):
    """Start an interactive LLM-powered model building session.

    Requires ``pip install discopt[llm]``.

    Parameters
    ----------
    llm_model : str, optional
        LLM model string (e.g. ``"anthropic/claude-sonnet-5"``).
    verbose : bool, default True
        Print LLM responses to stdout.

    Returns
    -------
    ChatSession
    """
    from discopt.llm.chat import chat as _chat

    return _chat(llm_model=llm_model, verbose=verbose)


# Opt-in eager imports (F7, perf-followup-plan §2). The first ``solve()`` in a
# fresh process lazily loads ~0.4 s of solve-path modules (jax.numpy, scipy
# sparse/linalg, and the discopt._relax / discopt.solvers relaxation+NLP stack);
# measured lazy-import cumtime 0.41 s (m3) / 0.42 s (nvs13) on the first solve.
# For batch/CLI/benchmark harnesses that pay import cost once and solve many
# instances, moving that tax to ``import discopt`` time drops the first-solve
# lazy-import tax to ~0.03 s (m3/nvs13). This is purely relocating import work
# — it changes no solver math (bound-neutral: node_count and certified
# objective are byte-identical with it on or off).
#
# Default OFF so a bare ``import discopt`` stays fast/lazy (jax-free code paths,
# e.g. the GAMS LP/MILP link, must not pay the multi-second jax import). Opt in
# with ``DISCOPT_EAGER_IMPORTS=1``. Every import is guarded: optional deps
# (jax, scipy, pounce) may be absent, and a failure here must never break
# ``import discopt`` — the eager path is a pure optimization whose absence only
# costs the lazy re-import at first solve.
def _eager_import_solve_path() -> None:
    import importlib

    # Ordered from the heaviest external deps (which dominate the lazy-import
    # tax) to the discopt solve-path modules that pull them in.
    #
    # ``jax.numpy`` was the first entry here until issue #75 took JAX off the
    # solve path: eagerly importing it pulled in 210 jax modules on a solve that
    # otherwise imports none, so ``DISCOPT_EAGER_IMPORTS=1`` silently undid the
    # whole JAX-free result. It is deliberately absent. Measured at that commit:
    # each of the eight modules below imports **0** jax modules on its own, so
    # dropping it costs this list nothing — the JAX opt-outs
    # (``DISCOPT_NLP_EVAL=jax`` / ``DISCOPT_SEPGRAD=jax``) just pay their own
    # lazy import at first solve, which is where that cost belongs.
    # Pinned by ``test_eager_imports_stay_jax_free`` in
    # ``python/tests/test_75_jax_free_solve_path.py``.
    for _name in (
        "scipy.sparse",
        "scipy.linalg",
        "scipy.sparse.linalg",
        "discopt.solver",
        "discopt._relax.milp_relaxation",
        "discopt._relax.primal_heuristics",
        "discopt._relax.nonlinear_bound_tightening",
        # The package itself imports nothing (#2757); these are what it used to load.
        "discopt._relax.convexity.rules",
        "discopt._relax.convexity.certificate",
        "discopt._relax.convexity.g_products_ratios",
        "discopt._relax.convexity.g_convex_cut",
        "discopt._relax.convexity.g_transform",
        "discopt._relax.convexity.log_lattice",
        "discopt.solvers.nlp_pounce",
        "discopt.solvers.lp_pounce",
        "discopt.solvers.amp",
    ):
        try:
            importlib.import_module(_name)
        except Exception as _exc:  # noqa: BLE001 - the eager path is a pure optimization
            # Optional dependency missing or a submodule import error: skip. The
            # lazy path will surface any real error at solve time, but record it
            # here so "eager imports made no difference" is never a mystery.
            _logging.getLogger(__name__).debug(
                "eager import of %s skipped: %s: %s", _name, type(_exc).__name__, _exc
            )


if _os.environ.get("DISCOPT_EAGER_IMPORTS", "0") == "1":
    _eager_import_solve_path()


# scipy-style array API (``discopt.optimize``) and the numpy namespace that can
# build expressions (``discopt.np``). Resolved on first access, so a bare
# ``import discopt`` does not pay for ``scipy.optimize`` (~0.4 s measured).
_OPTIMIZE_EXPORTS = frozenset({"linprog", "milp", "qp", "minimize"})
_LAZY_SUBMODULES = frozenset({"optimize", "np"})


def __getattr__(name: str):
    if name in _OPTIMIZE_EXPORTS:
        from discopt import optimize as _optimize

        return getattr(_optimize, name)
    if name in _LAZY_SUBMODULES:
        import importlib

        return importlib.import_module(f"discopt.{name}")
    raise AttributeError(f"module 'discopt' has no attribute {name!r}")
