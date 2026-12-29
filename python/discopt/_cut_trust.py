"""What a solve may claim that rests on the cuts of a ``cut_callback`` (#2610).

A cut that the solver derives is a theorem; one that the caller returns is their word. The
solve checks it against every feasible point that it verifies, and the Rust solver looks
afterwards for a proof that the answer holds without it. A cut that stays unproven may have
removed the optimum, or every solution, so the result claims no proof that rests on one unless
the caller vouches for the cuts with ``trust_cuts=True``.

The claims are withdrawn once, from the finished result at the caller's own entry
(:func:`withholds_what_rests_on_unproven_cuts`), and not where a search ends: later steps of
``Model.solve`` close gaps and hand bounds from one engine to the next, and each of them
would have to know. The engines count the open cuts with :func:`note_unproven_cuts`.
"""

from __future__ import annotations

import functools
import inspect
import os
import warnings
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar, cast

import numpy as np

from discopt.status import ERROR, FEASIBLE, INFEASIBLE, OPTIMAL, UNBOUNDED, UNKNOWN

if TYPE_CHECKING:
    from discopt.modeling.core import SolveResult

_F = TypeVar("_F", bound=Callable[..., Any])

_HERE = os.path.dirname(__file__) + os.sep


class _Counted:
    """The ``cut_callback`` of one solve, and how many of its cuts stayed unproven.

    The count goes with the callback, so it reaches every engine that asks for cuts, and a
    solve that the callback itself starts has a count of its own. Attributes of the wrapped
    callable stay reachable, as in :class:`~discopt.callbacks._BoundCallback`.
    """

    def __init__(self, fn: Callable[..., Any]):
        self._fn = fn
        self._unproven = [0]

    def __call__(self, ctx: Any, model: Any) -> Any:
        return self._fn(ctx, model)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_fn":  # not while unpickling or copying
            raise AttributeError(name)
        return getattr(self._fn, name)


def _count_of(cut_callback: Any) -> Optional[list[int]]:
    """The count that ``cut_callback`` carries, also as ``Model.solve`` hands it on."""
    from discopt.callbacks import _BoundCallback

    while isinstance(cut_callback, _BoundCallback):
        cut_callback = cut_callback._fn
    return cut_callback._unproven if isinstance(cut_callback, _Counted) else None


def note_unproven_cuts(cut_callback: Any, count: int) -> None:
    """Count ``count`` cuts that a search used and that only the caller's word backs."""
    counted = _count_of(cut_callback)
    if counted is None:
        raise RuntimeError("cuts were used in a solve that keeps no count of the unproven ones")
    counted[0] += int(count)


def _vouched_for(cut_callback: Any, trust_cuts: Any) -> bool:
    """Whether the cuts need no proof: the caller says so, or discopt derives them itself
    (:class:`~discopt.ml.formulations.relu_partition.AndersonCutSeparator`)."""
    if not isinstance(trust_cuts, (bool, np.bool_)):
        raise TypeError(f"trust_cuts must be True or False, got {trust_cuts!r}")
    # ``is True``: a mock has every attribute.
    return bool(trust_cuts) or getattr(cut_callback, "cuts_are_theorems", False) is True


def _withhold(result: "SolveResult", count: int) -> None:
    """Take back what ``result`` claims to have proved with ``count`` unproven cuts. Its point
    was checked on the model without them, and stays."""
    if result.status in (UNBOUNDED, ERROR):
        return  # more rows make no model unbounded, and an error claims nothing
    lost = "a better solution"
    says = None
    if result.status == OPTIMAL:
        result.status = FEASIBLE
        says = "the status is 'feasible' and not 'optimal'"
    elif result.status == INFEASIBLE:
        result.status = UNKNOWN
        result.infeasibility_certificate = None
        says, lost = "the status is 'unknown' and not 'infeasible'", "every solution"
    elif result.bound is not None:
        says = "the bound is not certified"
    result.gap_certified = False
    result._set_bound(result.bound, valid=False)
    result.root_bound = None  # it has no flag of its own to say that it is unproven
    result.root_gap = None
    result.solver_stats = {
        **(result.solver_stats or {}),
        "certificate/unproven_cuts": float(count),
    }
    if says is not None:
        cuts = "1 cut of cut_callback is" if count == 1 else f"{count} cuts of cut_callback are"
        warnings.warn(
            f"{cuts} not proved valid, so {says}: a wrong cut can remove {lost}. Pass "
            "trust_cuts=True if you know that every feasible point satisfies your cuts.",
            UserWarning,
            skip_file_prefixes=(_HERE,),
        )


def withholds_what_rests_on_unproven_cuts(fn: _F) -> _F:
    """Judge the result of ``fn(model, ..., cut_callback=, trust_cuts=)`` by its cuts.

    For both public entries, ``Model.solve`` and ``solve_model``. A solve that one of them
    starts with its caller's callback counts for that caller, and only the entry they called
    judges. One that the callback starts, with cuts of its own, is judged by itself.
    """
    names = list(inspect.signature(fn).parameters)
    place = {name: names.index(name) for name in ("cut_callback", "trust_cuts")}

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        from discopt.modeling.core import SolveResult

        def given(name: str, default: Any) -> Any:
            at = place[name]
            return args[at] if len(args) > at else kwargs.get(name, default)

        cut_callback = given("cut_callback", None)
        vouched = _vouched_for(cut_callback, given("trust_cuts", False))
        if cut_callback is None or _count_of(cut_callback) is not None:
            return fn(*args, **kwargs)
        counted = _Counted(cut_callback)
        at = place["cut_callback"]
        if len(args) > at:
            args = (*args[:at], counted, *args[at + 1 :])
        else:
            kwargs["cut_callback"] = counted
        result = fn(*args, **kwargs)
        if counted._unproven[0] and not vouched and isinstance(result, SolveResult):
            _withhold(result, counted._unproven[0])
        return result

    return cast(_F, wrapper)
