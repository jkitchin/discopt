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


class TestNodeBudget:
    def test_the_default_is_uncapped_under_a_frontier_budget(self, monkeypatch):
        monkeypatch.delenv(FLAG, raising=False)
        assert solver._kernel_node_budget(DEFAULT, 5000) == UNCAPPED

    @pytest.mark.parametrize("named", [1, 500, 99_999, 100_001, 10**7])
    def test_a_callers_cap_is_passed_through(self, monkeypatch, named):
        monkeypatch.delenv(FLAG, raising=False)
        assert solver._kernel_node_budget(named, 5000) == named

    def test_no_frontier_budget_keeps_the_default_cap(self, monkeypatch):
        """The frontier budget is what bounds memory once the node cap is lifted."""
        monkeypatch.delenv(FLAG, raising=False)
        assert solver._kernel_node_budget(DEFAULT, None) == DEFAULT

    @pytest.mark.parametrize("off", ["0", "false", "no", "off"])
    def test_zero_opts_out(self, monkeypatch, off):
        monkeypatch.setenv(FLAG, off)
        assert solver._kernel_full_budget_enabled() is False
        assert solver._kernel_node_budget(DEFAULT, 5000) == DEFAULT

    def test_on_by_default(self, monkeypatch):
        monkeypatch.delenv(FLAG, raising=False)
        assert solver._kernel_full_budget_enabled() is True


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


@pytest.mark.usefixtures("other_routes")
def test_the_kernel_gets_no_node_cap_by_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv("DISCOPT_FRONTIER_MEMORY_MB", raising=False)
    seen, r = _kernel_max_nodes(monkeypatch)
    # The main search is the call with the largest budget; seeds and probes pass 1.
    assert max(seen) == UNCAPPED, seen
    assert r.status == "optimal" and r.gap_certified, r.status


@pytest.mark.usefixtures("other_routes")
def test_the_kernel_gets_an_explicit_cap_exactly(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    seen, _ = _kernel_max_nodes(monkeypatch, max_nodes=777)
    assert max(seen) == 777, seen


def test_the_opt_out_restores_the_default_cap(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    seen, _ = _kernel_max_nodes(monkeypatch)
    assert max(seen) == DEFAULT, seen
