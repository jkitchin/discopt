"""Memory of POUNCE's factorizations of a model with dense rows.

FERAL, the linear solver of POUNCE, is a multifrontal method. A column that is in ``r`` rows
is a leaf of its elimination tree and leaves a block of ``r * r / 2`` numbers for its parent,
which FERAL by default keeps until the parent has all of them: a dense LP of ``m`` rows and
``n`` columns holds ``4 * n * m**2`` bytes, 14 GB for 1,200 rows and 2,500 columns, for a
factor of a few hundred MB. Two settings bound that. POUNCE documents both as changing the
schedule and no bit of the factors.

* Early assembly adds a block to its parent as it is made. ``import discopt`` asks for it with
  ``POUNCE_FERAL_EARLY_ASSEMBLY``, unless that is set.
* FERAL factors a tree with heavy leaves (a million operations, a column in about 1,000
  rows) with a driver for several threads that has no early assembly. :func:`wants_blocks_early`
  says when the blocks would take more than :data:`HELD_BLOCKS_MAX` bytes, and POUNCE is then
  told not to use that driver. The other one still divides the large front among the threads:
  an LP of 1,010 rows and 1,100 columns took 538 MB instead of 4,910 MB, and 41.4 s instead
  of 37.7 s on four threads (performance-plan section 279).

The NLP engine takes the second one as an option of the solve (:func:`tree_options`), and
``pounce.qp.solve_qp`` only from the environment (:func:`blocks_early`). A value the user set
stands in both.
"""

from __future__ import annotations

import contextlib
import os
import threading
from typing import Any, Iterator, Mapping

import numpy as np
import scipy.sparse as sp

_TREE_ENV = "POUNCE_FERAL_MIN_PAR_FLOPS"
_TREE_OPTION = "feral_min_par_flops"
#: More operations than any tree has.
_NO_TREE = 10**19

#: Bytes of blocks past which the driver without early assembly is not used.
HELD_BLOCKS_MAX = 2**30
#: A column in at most so many rows is no heavy leaf (FERAL's ``PAR_TASK_MIN_FLOPS`` is the
#: square of the size of its front, at 1e6).
_LIGHT_COLUMN = 990


def held_blocks_bytes(rows_of_column: np.ndarray) -> float:
    """The bytes of the blocks of the columns, given the number of rows each one is in."""
    r = np.asarray(rows_of_column, dtype=np.float64)
    return 4.0 * float(r @ r)


def wants_blocks_early(rows_of_column: np.ndarray) -> bool:
    """Whether the heavy leaves of these columns would hold too much."""
    r = np.asarray(rows_of_column)
    return held_blocks_bytes(r[r > _LIGHT_COLUMN]) > HELD_BLOCKS_MAX


def rows_of_columns(n: int, *matrices: Any) -> np.ndarray:
    """In how many rows of ``matrices``, dense or sparse or ``None``, each column is."""
    r = np.zeros(n, dtype=np.int64)
    for a in matrices:
        if a is None:
            continue
        r += a.getnnz(axis=0) if sp.issparse(a) else np.count_nonzero(np.asarray(a), axis=0)
    return r


def tree_options(n: int, m: int, columns: Any, options: Mapping[str, Any]) -> dict[str, float]:
    """The options to add to ``options`` for a problem of ``n`` columns and ``m`` rows.

    ``columns`` has the column of each entry of the Jacobian, or is a function that returns it,
    which is called only when there are enough rows."""
    if m <= _LIGHT_COLUMN or _TREE_OPTION in options or _TREE_ENV in os.environ:
        return {}
    cols = np.asarray(columns() if callable(columns) else columns, dtype=np.int64).ravel()
    if not wants_blocks_early(np.bincount(cols, minlength=n)):
        return {}
    return {_TREE_OPTION: float(_NO_TREE)}


_LOCK = threading.Lock()
_USERS = 0


@contextlib.contextmanager
def blocks_early(rows_of_column: np.ndarray) -> Iterator[None]:
    """Run ``pounce.qp.solve_qp`` for these columns without the driver that holds the blocks.

    Its settings come from the environment alone, read as a solve begins. Solves that overlap
    share the variable; another thread that begins a solve meanwhile gets another schedule and
    the same numbers."""
    global _USERS
    joined = wants_blocks_early(rows_of_column)
    if joined:
        with _LOCK:
            joined = _USERS > 0 or _TREE_ENV not in os.environ  # else it is the user's
            if joined:
                os.environ[_TREE_ENV] = str(_NO_TREE)
                _USERS += 1
    try:
        yield
    finally:
        if joined:
            with _LOCK:
                _USERS -= 1
                if _USERS == 0:
                    os.environ.pop(_TREE_ENV, None)
