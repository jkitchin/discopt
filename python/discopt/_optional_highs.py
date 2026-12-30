"""HiGHS reach, in one place: whether it is installed, and the error when it is not.

``highspy`` is a core dependency again since the 2026-11-17 engine switch (it was the
optional ``discopt[highs]`` extra from highs-parity P6.3), but discopt must still run
without it: Pyodide has no wheel, and there ``DISCOPT_LP_ENGINE=auto`` resolves to the
in-house Rust engine (``solver._lp_engine``). This module is
the single place that imports it, so every reach can be inventoried
(``docs/dev/highs-optional-inventory.md``) and fails at the entry point with a message
naming the feature and the extra instead of ``No module named 'highspy'`` from somewhere
inside it. No default path needs it: without it the pure LP/MILP routes and IIS run on
the in-house engine (``solver._engine_default``); the explicit HiGHS opt-ins raise.

:class:`MissingHighsError` subclasses ``ModuleNotFoundError`` (``name="highspy"``), so
code that already handles a missing optional package through ``except ImportError``
behaves exactly as it did when ``import highspy`` itself failed. The two historical
names, ``lp_milp_highs.HighsUnavailable`` and ``milp_highs.HighsBackendUnavailable``, are
aliases of it.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from types import ModuleType
from typing import Any, Callable

from discopt import _timing

logger = logging.getLogger(__name__)

HIGHS_EXTRA = "discopt[highs]"
INSTALL_HINT = f"pip install '{HIGHS_EXTRA}'"


class MissingHighsError(ModuleNotFoundError):
    """A HiGHS-backed feature was used on an install without ``highspy``."""


def highs_available() -> bool:
    """Whether ``highspy`` can be imported, without importing it.

    ``find_spec`` locates the package without executing it. A module already imported
    counts as available; ``sys.modules["highspy"] = None`` (the standard way to block an
    import, used by the tests that simulate a HiGHS-less install) does not. Not cached:
    those tests toggle the block within one process.
    """
    if "highspy" in sys.modules:
        return sys.modules["highspy"] is not None
    try:
        return importlib.util.find_spec("highspy") is not None
    except (ImportError, ValueError):
        return False


def missing_highs_error(feature: str) -> MissingHighsError:
    """The error :func:`require_highspy` raises, for callers that raise it lazily."""
    return MissingHighsError(
        f"{feature} needs HiGHS, which is not installed. Install it with `{INSTALL_HINT}` "
        "(highspy>=1.16).",
        name="highspy",
    )


def require_highspy(feature: str = "this HiGHS-backed feature") -> ModuleType:
    """Import and return ``highspy``, or raise :class:`MissingHighsError` naming
    ``feature``."""
    try:
        import highspy
    except ImportError as err:
        raise missing_highs_error(feature) from err
    mod: ModuleType = highspy
    return mod


# ---------------------------------------------------------------------------
# A model HiGHS's MIP solver crashes on
# ---------------------------------------------------------------------------
#: HiGHS's default ``large_matrix_value``: its LP solver takes no entry this large.
_LARGE_MATRIX_VALUE = 1e15
#: Ratio of the largest to the smallest entry below which :func:`mip_refusal` does not look.
#: Of 4,200 random models with 3e12 or less between their entries none crashed.
_WIDE_MATRIX = 1e9
#: Attribute on a ``highspy.Highs`` instance with the reason its last run was refused.
_REFUSAL_ATTR = "_discopt_refusal"


def mip_refusal(h: Any) -> str | None:
    """Why the MIP solver of HiGHS must not get the model of ``h``, or ``None``.

    HiGHS scales each row with a continuous column so that the largest of its continuous
    entries is near 1 (``HPresolve::scaleMIP``, also without presolve). An entry of an integer
    column can pass 1e15 by that. ``HighsLpRelaxation::loadModel`` does not look whether its LP
    solver took the matrix, and the search goes on with an empty LP: highspy 1.16.1 then reads
    past the end of its solution and ends the process (``HighsPrimalHeuristics::RENS``,
    ``HighsLpRelaxation::removeWorkerSpecificRows``), or calls the model infeasible. No option
    prevents it. Seven variables are enough, with entries of 1e9.

    So the scaled matrix is looked at first: after a presolve on a copy, or as given where
    presolve is off. A model whose entries are within ``_WIDE_MATRIX`` costs one pass over
    them, and an LP next to nothing (50 us with 50,000 entries). An LP relaxation of a model
    with integer columns (``solve_relaxation``) is an LP too: nothing scales it like that.
    """
    import numpy as np

    hs = require_highspy("the check of a MIP matrix")
    lp = h.getLp()
    is_integer = np.array([t != hs.HighsVarType.kContinuous for t in lp.integrality_], dtype=bool)
    if not is_integer.any() or h.getOptionValue("solve_relaxation")[1]:
        return None
    value = np.abs(np.asarray(lp.a_matrix_.value_, dtype=np.float64))
    value = value[value > 0.0]
    if not value.size or value.max() < _WIDE_MATRIX * value.min():
        return None
    if h.getOptionValue("presolve")[1] != "off":
        probe = hs.Highs()
        probe.passOptions(h.getOptions())
        probe.setOptionValue("output_flag", False)
        probe.passModel(h.getModel())
        with _timing.charge("highs"):
            probe.presolve()
        value = np.abs(np.asarray(probe.getPresolvedLp().a_matrix_.value_, dtype=np.float64))
        widest = float(value.max()) if value.size else 0.0
    else:
        widest = _widest_scaled_entry(lp.a_matrix_, is_integer, hs)
    if widest < _LARGE_MATRIX_VALUE:
        return None
    return (
        f"HiGHS would scale the matrix of this MIP to an entry of {widest:.3g}, which its LP "
        f"solver refuses (from {_LARGE_MATRIX_VALUE:g}) and its MIP solver crashes on; bring the "
        "coefficients of each constraint closer together"
    )


def _widest_scaled_entry(matrix: Any, is_integer: Any, hs: ModuleType) -> float:
    """The largest entry of an integer column in ``matrix`` after ``HPresolve::scaleMIP``.

    An entry of a continuous column ends near 1: its column is scaled after the rows."""
    import numpy as np
    import scipy.sparse as sp

    form = sp.csc_matrix if matrix.format_ == hs.MatrixFormat.kColwise else sp.csr_matrix
    start = np.asarray(matrix.start_, dtype=np.int64)
    parts = (np.asarray(matrix.value_), np.asarray(matrix.index_, dtype=np.int64), start)
    entries = form(parts, shape=(matrix.num_row_, matrix.num_col_)).tocoo()
    size = np.abs(entries.data)
    integer = is_integer[entries.col]
    largest = np.zeros(matrix.num_row_)
    np.maximum.at(largest, entries.row[~integer], size[~integer])
    scale = np.ones(matrix.num_row_)
    mixed = largest > 0.0
    scale[mixed] = np.exp2(np.round(-np.log2(largest[mixed])))
    scaled = (size * scale[entries.row])[integer]
    return float(scaled.max()) if scaled.size else 0.0


def _refused(h: Any) -> bool:
    """Whether :func:`mip_refusal` stops the run of ``h``. ``h`` then has no answer at all,
    not that of an earlier run."""
    why = mip_refusal(h)
    setattr(h, _REFUSAL_ATTR, why)
    if why is None:
        return False
    logger.warning(why)
    h.clearSolver()
    return True


def last_refusal(h: Any) -> str | None:
    """Why the last run of ``h`` did not take place, or ``None`` if it did."""
    why: str | None = getattr(h, _REFUSAL_ATTR, None)
    return why


# ---------------------------------------------------------------------------
# Exceptions raised inside a HiGHS callback (#2221)
# ---------------------------------------------------------------------------
#: Attribute on a ``highspy.Highs`` instance holding the exceptions its wrapped
#: callbacks raised that :func:`run_checked` has not re-raised yet.
_CALLBACK_ERRORS_ATTR = "_discopt_callback_errors"


def wrap_callback(h: Any, fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` as a callback of ``h`` whose exception :func:`run_checked` re-raises.

    Up to highspy 1.15 a Python exception raised inside a callback propagated out of
    ``Highs.run()``. From 1.16 ``Highs::run`` wraps the solve in ``try``/``catch
    (const std::exception&)``; pybind11's ``error_already_set`` is a
    ``std::exception``, so the exception is swallowed and ``run`` returns ``kError``
    with model status ``kSolveError``. Measured (#2221) on a two-variable MILP whose
    ``kCallbackMipImprovingSolution`` callback raises: highspy 1.15.1 raises it out of
    ``run``, 1.16.0 returns ``HighsStatus.kError``. A caller that maps ``kSolveError``
    to a status would then report a broken separator as an ordinary solver error
    (CLAUDE.md §7), so every Python callback discopt hands HiGHS goes through this
    wrapper and every ``run`` that can call one goes through
    :func:`run_checked`. The exception is still raised inside the callback,
    so HiGHS stops the solve as before on either version.
    """
    errors = getattr(h, _CALLBACK_ERRORS_ATTR, None)
    if errors is None:
        errors = []
        setattr(h, _CALLBACK_ERRORS_ATTR, errors)

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        # #2766: interpreted Python inside the ``charge("highs")`` region of
        # :func:`run_checked`, so the callback's time is not billed to HiGHS.
        with _timing.interpreted():
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                errors.append(exc)
                raise

    setattr(_wrapped, _timing.INTERPRETED_MARKER, True)
    return _wrapped


def run_checked(h: Any) -> Any:
    """``h.run()``, re-raising the first exception a :func:`wrap_callback` callback raised.

    The record is cleared before the run, so an exception from an earlier run of the
    same object (which on highspy <= 1.15 already left that run) is never re-raised
    here. After the run, ANY recorded exception is re-raised, whatever status HiGHS
    ended the run with: highspy 1.16 ends a run whose callback raised in ``kSolveError``
    (measured, #2221), but the guarantee does not rest on that detail, so an exception
    from an interrupt-style callback that a later release ended in, say,
    ``kInterrupt`` is not dropped either. On highspy <= 1.15 the exception leaves
    ``run`` itself and propagates unchanged; the record is cleared on the way out.
    Returns ``run``'s :class:`HighsStatus`.

    The run is charged to the ``highs`` timing bucket (#2766), like :func:`run_highs`.

    ``kError`` without a run for a model of :func:`mip_refusal`.
    """
    if _refused(h):
        return require_highspy("a HiGHS run").HighsStatus.kError
    errors = getattr(h, _CALLBACK_ERRORS_ATTR, None)
    if errors is not None:
        errors.clear()
    try:
        with _timing.charge("highs"):
            status = h.run()
    except BaseException:
        if errors is not None:
            errors.clear()
        raise
    if errors:
        exc = errors[0]
        errors.clear()
        raise exc
    return status


# ---------------------------------------------------------------------------
# Time inside HiGHS (#2766)
# ---------------------------------------------------------------------------
# HiGHS is native C++, so the time a solve spends in it belongs to the native side of
# the ``SolveResult`` partition (``rust_time``), with ``highs_time`` as its subset.
# Before #2766 no HiGHS call was charged and all of it read as ``python_time``:
# 21.5 s of a 30.3 s 800 x 20,000 LP solve, measured. Every ``Highs.run`` /
# ``Highs.presolve`` call in discopt goes through :func:`run_checked`,
# :func:`run_highs` or :func:`presolve_highs`;
# ``test_2766_highs_time_charged.py`` fails on a bare call.


def run_highs(h: Any) -> Any:
    """``h.run()`` charged to the ``highs`` timing bucket; returns its ``HighsStatus``.

    For a run that takes no Python callback. A run with a :func:`wrap_callback`
    callback uses :func:`run_checked`, which is charged the same way. A model of
    :func:`mip_refusal` gets ``kError`` without a run.
    """
    if _refused(h):
        return require_highspy("a HiGHS run").HighsStatus.kError
    with _timing.charge("highs"):
        return h.run()


def presolve_highs(h: Any) -> Any:
    """``h.presolve()`` charged to the ``highs`` timing bucket; returns its status."""
    with _timing.charge("highs"):
        return h.presolve()
