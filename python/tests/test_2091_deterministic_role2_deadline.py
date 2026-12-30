"""#2091: under ``deterministic=True`` two root heuristics got a *duration* as an
absolute ``time.perf_counter()`` deadline.

``_role2_horizon`` returns the remaining role-1 time (seconds) in deterministic
mode. The native kernel seed and the root continuous multistart passed it an
absolute time and compared the result with the clock, so once the machine had been
up longer than the time limit the deadline was already in the past and neither
heuristic did any work -- whether they ran depended on machine uptime, which is
exactly what ``deterministic=True`` excludes. Both sites now use
``_role2_deadline``, the absolute form.
"""

from __future__ import annotations

import time
from unittest import mock

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.smoke


# The Python tree's multistart: the Rust crate honours ``deterministic`` (#2610) and would
# answer this solve itself.
@pytest.mark.usefixtures("python_routes")
def test_root_multistart_deadline_is_absolute_in_deterministic_mode():
    import discopt._relax.primal_heuristics as ph

    orig = ph.continuous_multistart
    calls: list = []

    def spy(model, *a, deadline=None, **k):
        calls.append((deadline, time.perf_counter()))
        return orig(model, *a, deadline=deadline, **k)

    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    m.subject_to(x**2 + y**2 >= 1)
    m.minimize((x - 0.3) * (y + 0.2) + dm.sin(3 * x) * dm.cos(2 * y))
    with mock.patch.object(ph, "continuous_multistart", spy):
        m.solve(time_limit=20, threads=1, deterministic=True, max_nodes=50)
    assert calls, "root continuous multistart did not run on this model"
    for deadline, now in calls:
        assert deadline > now, f"deadline {deadline} already past at {now}"
