"""A variable box passed as ``bounds=`` that also carries its two float arrays (#2706).

The LP/QP ``solve_lp`` contract takes ``bounds`` as a list of ``(lo, hi)`` pairs,
the scipy spelling every backend reads. The model-level LP route builds that list
from two float64 arrays, and three readers on the same solve (the Rust simplex
wrapper, the feasibility gate and the NS certificate) each turned it back into
arrays, one Python tuple at a time: four conversions of an ``n``-pair list per
solve. :class:`BoxBounds` is still that list, so every backend reads it
unchanged, and :func:`bounds_arrays` hands the arrays back to the readers that
know to ask, with the values the list holds (``tolist`` and ``np.array`` are
exact inverses on float64).

It refuses mutation, so the arrays cannot drift from the pairs.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


class BoxBounds(list):
    """``[(lo_0, hi_0), ...]`` with the same values as float64 arrays ``lo``/``hi``."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: np.ndarray, hi: np.ndarray) -> None:
        lo_a = np.array(lo, dtype=np.float64).reshape(-1)
        hi_a = np.array(hi, dtype=np.float64).reshape(-1)
        if lo_a.shape != hi_a.shape:
            raise ValueError(f"BoxBounds: lo {lo_a.shape} and hi {hi_a.shape} differ")
        super().__init__(zip(lo_a.tolist(), hi_a.tolist()))
        lo_a.setflags(write=False)
        hi_a.setflags(write=False)
        self.lo = lo_a
        self.hi = hi_a

    def __reduce__(self) -> tuple[Any, tuple[np.ndarray, np.ndarray]]:
        # ``list``'s default reduce rebuilds by ``extend``, which is refused here.
        return (BoxBounds, (np.array(self.lo), np.array(self.hi)))

    def _immutable(self, *_a: Any, **_k: Any) -> None:
        raise TypeError("BoxBounds is immutable; build a new one")

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _immutable  # type: ignore[assignment]
    append = extend = insert = pop = remove = clear = sort = reverse = _immutable  # type: ignore[assignment]


def bounds_arrays(bounds: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """``(lo, hi)`` (read-only) when ``bounds`` is a :class:`BoxBounds`, else ``None``."""
    if type(bounds) is BoxBounds:
        return bounds.lo, bounds.hi
    return None
