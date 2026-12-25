"""#2472: two causes of a native-kernel dual bound that stalls however many nodes run.

Lifting the 100k default node cap (``test_2472_kernel_node_budget.py``) certified
none of the 12 MINLPLib instances it was meant for: their bound stopped moving.

* ``DISCOPT_KERNEL_HELD_WIDTH_SHARE`` -- a held univariate term (no envelope on the
  box, e.g. ``sin`` over more than one curvature region) outranks every other
  violation, and its gap was shared equally among its argument's columns, so the
  lowest column won every tie whatever its width. ``mathopt4`` split ``x1`` to width
  1e-4 while ``x2`` kept width 13.45: bound -454.76 against a nonnegative objective
  after 584k nodes. Shared by ``|coeff| * width``, it certifies in 261 nodes.
* ``DISCOPT_KERNEL_FORM_ROW_RANGE`` -- the operand of ``(x_i - x_j)^2`` was enclosed
  from the column box alone, so an ordering row ``x_i - x_j <= 0`` never made it
  sign-definite and ``(x_i - x_j)^2 >= 1`` never yielded ``x_j - x_i >= 1``.
  ``kall_congruentcircles_c41``: 935k nodes uncertified; 13 nodes with the flag.
* ``DISCOPT_KERNEL_BLF_WIDTH_SHARE`` -- the same equal share on the affine-form
  product/square path: the gap of ``(x_i - x_j)^2`` went half to each column, so
  coordinates already 1e-3 wide kept being split while their partners stayed 1 to 3
  wide. ``kall_congruentcircles_c51``: bound 0.118 after 310k nodes in 60 s;
  certified in 1,251 nodes with the flag.

Both graduated default ON after their section 5 panel (measurement in the flag
docstrings in ``solver.py``); ``=0`` opts out. These tests pin the mechanism on the
two MINLPLib files themselves (``data/issue_2472/``).
"""

import math
import os
import warnings

import discopt.solver as solver
import pytest
from conftest import rerun_with_env
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.smoke

HELD = "DISCOPT_KERNEL_HELD_WIDTH_SHARE"
FORM = "DISCOPT_KERNEL_FORM_ROW_RANGE"
BLF = "DISCOPT_KERNEL_BLF_WIDTH_SHARE"


DATA = os.path.join(os.path.dirname(__file__), "data", "issue_2472")


def _mathopt4():
    """MINLPLib ``mathopt4`` (``minlplib.org/nl``): optimum 0."""
    return from_nl(os.path.join(DATA, "mathopt4.nl"))


def _c41():
    """MINLPLib ``kall_congruentcircles_c41``: optimum ``4 - pi``. Built by hand in
    the modeling API without its epigraph ``objvar`` it certifies in 3,677 nodes
    either way; the file's formulation is the one that stalls."""
    return from_nl(os.path.join(DATA, "kall_congruentcircles_c41.nl"))


def _c51():
    """MINLPLib ``kall_congruentcircles_c51``: optimum ``5 - 5 pi / 4``."""
    return from_nl(os.path.join(DATA, "kall_congruentcircles_c51.nl"))


def _solve(model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.solve(**kw)


def _route_is_kernel(r):
    assert "native-spatial" in (r.algorithm_route or ""), r.algorithm_route  # §6


@pytest.mark.parametrize("flag", [HELD, FORM])
def test_flags_are_on_by_default_and_parse(monkeypatch, flag):
    fn = {
        HELD: solver._kernel_held_width_share_enabled,
        FORM: solver._kernel_form_row_range_enabled,
    }[flag]
    monkeypatch.delenv(flag, raising=False)
    assert fn() is True
    for on in ("1", "true", "yes", "on"):
        monkeypatch.setenv(flag, on)
        assert fn() is True
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv(flag, off)
        assert fn() is False


@pytest.mark.usefixtures("other_routes")
def test_held_width_share_certifies_mathopt4(monkeypatch):
    monkeypatch.delenv(HELD, raising=False)  # the default
    r = _solve(_mathopt4(), time_limit=60)
    _route_is_kernel(r)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.node_count)
    assert abs(r.objective) <= 1e-6
    assert r.bound <= 1e-6  # never past the optimum 0
    assert r.node_count < 5000, r.node_count


def test_without_the_held_share_mathopt4_stalls(monkeypatch):
    """The opt-out arm, on a deterministic node budget: the bound is far below 0."""
    monkeypatch.setenv(HELD, "0")
    r = _solve(_mathopt4(), time_limit=60, max_nodes=2000)
    _route_is_kernel(r)
    assert not r.gap_certified
    assert r.bound < -100.0, r.bound


@pytest.mark.usefixtures("other_routes")
def test_form_row_range_certifies_c41(monkeypatch):
    monkeypatch.delenv(FORM, raising=False)  # the default
    r = _solve(_c41(), time_limit=60)
    _route_is_kernel(r)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.node_count)
    opt = 4.0 - math.pi
    assert abs(r.objective - opt) <= 1e-6
    assert r.bound <= opt + 1e-6
    assert r.node_count < 1000, r.node_count


def test_without_the_form_row_range_c41_stalls(monkeypatch):
    """The FORM mechanism alone: the blf width share also certifies c41 (a second,
    independent route to the same bound), so it is held off here too."""
    monkeypatch.setenv(FORM, "0")
    monkeypatch.setenv(BLF, "0")
    r = _solve(_c41(), time_limit=60, max_nodes=2000)
    _route_is_kernel(r)
    assert not r.gap_certified
    assert r.bound < 0.5, r.bound


def test_blf_flag_is_on_by_default_and_parses(monkeypatch):
    fn = solver._kernel_blf_width_share_enabled
    monkeypatch.delenv(BLF, raising=False)
    assert fn() is True
    for on in ("1", "true", "yes", "on"):
        monkeypatch.setenv(BLF, on)
        assert fn() is True
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv(BLF, off)
        assert fn() is False


@pytest.mark.usefixtures("other_routes")
def test_blf_width_share_certifies_c51(monkeypatch):
    monkeypatch.delenv(BLF, raising=False)  # the default
    r = _solve(_c51(), time_limit=60)
    _route_is_kernel(r)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.node_count)
    opt = 5.0 - 5.0 * math.pi / 4.0
    assert abs(r.objective - opt) <= 1e-6
    assert r.bound <= opt + 1e-6
    assert r.node_count < 20000, r.node_count


def test_without_the_blf_share_c51_stalls(monkeypatch, request):
    # The LP path matters here: on #2858's dual routes c51 certifies without the share too
    # (1,309 nodes, against the 5,000 below). Pinned on the route the stall was found on.
    # Likewise #2894's pivot refusal in the primal (1,057 nodes).
    old_route = {
        "DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES": "0",
        "DISCOPT_LP_PRIMAL_PIVOT_REFUSAL": "0",
    }
    if rerun_with_env(request, old_route):
        return
    monkeypatch.setenv(BLF, "0")
    r = _solve(_c51(), time_limit=60, max_nodes=5000)
    _route_is_kernel(r)
    assert not r.gap_certified
    assert r.bound < 0.5, r.bound
