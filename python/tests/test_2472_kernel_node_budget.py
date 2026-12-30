"""#2472: the ``max_nodes`` default does not cap the native spatial kernel.

``solve()`` defaults to ``max_nodes=100_000``. The kernel took it as given, so a
solve that named only a ``time_limit`` stopped at 100k nodes with most of its
clock unspent (12 MINLPLib instances at 30 s, e.g. ``kall_congruentcircles_c41``:
``node_limit`` at 6.1 s). With no caller-named cap the kernel is now uncapped and
the clock, the gap and the #2092 frontier memory budget govern; an explicit
``max_nodes`` is passed through exactly. ``DISCOPT_KERNEL_FULL_BUDGET=0`` restores
the 100k cap.
"""

import discopt._rust as _rust
import discopt.modeling as dm
import discopt.solver as solver
import pytest

pytestmark = pytest.mark.smoke

FLAG = "DISCOPT_KERNEL_FULL_BUDGET"
DEFAULT = solver._DEFAULT_MAX_NODES
UNCAPPED = solver._MILP_ENGINE_UNCAPPED_NODES


class TestProbeCharge:
    """The #1236 probe charged its nodes against the default too, turning it into
    ``100_000 - spent``, which then read as a caller's cap (#2010's bug class)."""

    def test_the_default_is_not_charged(self):
        assert solver._charge_probe_nodes(DEFAULT, 400) == DEFAULT

    def test_a_callers_cap_is_one_budget(self):
        assert solver._charge_probe_nodes(1000, 400) == 600
        assert solver._charge_probe_nodes(1000, 5000) == 1


def _nonconvex():
    """A small nonconvex NLP the native spatial kernel takes."""
    m = dm.Model("i2472")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=-2.0, ub=3.0)
    m.subject_to(x * y >= 1.0)
    m.subject_to(x + y <= 4.0)
    m.minimize(x * x * y - 2.0 * x + y)
    return m


def _kernel_max_nodes(monkeypatch, **solve_kw):
    seen = []
    real = _rust.solve_spatial_tree_py

    def spy(*args, **kwargs):
        seen.append(kwargs.get("max_nodes"))
        return real(*args, **kwargs)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", spy)
    r = _nonconvex().solve(time_limit=20, **solve_kw)
    assert seen, f"the kernel never ran (route {r.algorithm_route!r})"  # §6
    return seen, r
