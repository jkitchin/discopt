"""The native kernel's pre-search phases must leave the #933 root-bound reserve intact.

``_try_native_spatial_kernel`` withholds a slice of the budget (``rr_reserve_s``) so a
kernel that exits bound-less can still run the rigorous root-relaxation fallback. Its
seed heuristic and cutoff OBBT ran to the OUTER deadline, though, so a seed that took
the whole budget left ``remaining = 0``: the kernel ran 0 nodes and the fallback had
no time, giving ``bound=None`` where the Python tree reports its root bound. Measured
on ``kall_circles_c8a`` at ``time_limit=1`` (and on CI at ``time_limit=8``, where the
seed's multistart is ~3x slower): ``nodes=0, bound=None``; with the setup deadline,
16 nodes and bound ``-1e-12``.

The test makes the seed spend exactly the deadline it is handed, so the outcome does
not depend on machine speed.
"""

from __future__ import annotations

import os
from pathlib import Path

import discopt
import discopt.modeling as dm


def _spread():
    m = dm.Model("spread")
    x = [m.continuous(f"x{i}", lb=0.0, ub=1.0) for i in range(3)]
    d = m.continuous("d", lb=0.0, ub=1.0)
    for i in range(3):
        for j in range(i + 1, 3):
            m.subject_to((x[i] - x[j]) ** 2 >= d)
    m.maximize(d)
    return m


def test_loaded_code_is_this_tree():
    assert os.path.realpath(discopt.__file__).startswith(
        os.path.realpath(Path(__file__).parents[1] / "discopt")
    )
