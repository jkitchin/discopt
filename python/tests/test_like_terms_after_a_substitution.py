"""Like terms that meet only after a column is substituted, or in a file (#2090's sequel).

``Model.validate`` collects the like terms of a row exactly, so ``2**60*x - 2*x - 2**60*x``
is ``-2*x`` for every method. Terms that become alike later are past that: ``-2*x*y`` with
``y`` fixed at 1, or ``(3e12 - 2)*x - 3e12*y`` with ``y == x``. The first was added up in
floating point when the smaller model was built, the second dropped as a cancellation
residual, and both certified an optimum a unit too high. The ``.nl`` writers, whose models
are not validated for a solve, lost the term too.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import from_nl
from discopt.validation.feasibility import verify_point

BIG = 2.0**60
ROUTES = [{}, {"solver": "rust"}]


def _solved(model, best, point, **kwargs):
    """The answer is ``best``, which ``point`` has, and its bound allows for it."""
    assert verify_point(model, np.array(point)), "the premise: the point is feasible"
    result = model.solve(time_limit=20, **kwargs)
    assert result.status == "optimal", result.algorithm_route
    assert result.objective == pytest.approx(best, abs=1e-6), result.algorithm_route
    assert result.bound <= best + 1e-6, result.algorithm_route


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("x_lb", [0, 1])
def test_a_product_with_a_fixed_column_is_added_up_exactly(route, x_lb):
    m = dm.Model("fixed")
    x = m.integer("x", lb=x_lb, ub=1)
    z = m.integer("z", lb=-1, ub=3)
    one = m.integer("one", lb=1, ub=1)
    m.subject_to(-2 * (x * one) + BIG * x - 2 * z - BIG * x <= -3.5)
    m.minimize(0.5 * z)
    _solved(m, 0.5, [1.0, 1.0, 1.0], **route)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("big", [1e6, 3e12, 1e15, 2.0**52])
@pytest.mark.parametrize("kind", ["integer", "continuous"])
def test_a_small_factor_that_an_equal_column_leaves_is_kept(route, big, kind):
    m = dm.Model("linked")
    x = m.integer("x", lb=0, ub=1)
    y = getattr(m, kind)("y", lb=0, ub=1)
    z = m.integer("z", lb=-1, ub=3)
    m.subject_to((big - 2.0) * x - big * y - 2 * z <= -3.5)
    m.subject_to(y == x)
    m.minimize(0.5 * z)
    _solved(m, 0.5, [1.0, 1.0, 1.0], **route)


def _cancelling():
    m = dm.Model("cancelling")
    x = m.integer("x", lb=0, ub=1)
    z = m.integer("z", lb=-1, ub=3)
    m.subject_to(-2 * x + BIG * x - 2 * z - BIG * x <= -3.5)
    m.minimize(0.5 * z + 3 * x + BIG * x - BIG * x - 3 * x)
    return m


@pytest.mark.parametrize("rust_writer", ["1", "0"])
def test_a_file_has_the_terms_that_large_ones_leave(tmp_path, monkeypatch, rust_writer):
    monkeypatch.setenv("DISCOPT_RUST_NL", rust_writer)
    path = tmp_path / "m.nl"
    _cancelling().to_nl(str(path))
    lines = path.read_text().splitlines()
    row = lines.index("J0 2")
    assert lines[row + 1 : row + 3] == ["0 -2.0", "1 -2.0"]
    assert from_nl(str(path)).solve(time_limit=20).objective == pytest.approx(0.5)


def test_the_maps_of_a_file_are_those_of_what_was_written(monkeypatch):
    from discopt.export.nl import nl_column_order, nl_row_order

    m = _cancelling()
    m.subject_to(m._variables[1] ** 2 <= 9)
    # The nonlinear row and its column come first in the file.
    assert nl_row_order(m).tolist() == [1, 0]
    assert nl_column_order(m).tolist() == [1, 0]


def test_a_file_whose_body_repeats_a_column_is_read_exactly(tmp_path):
    """A writer may leave linear terms in the ``C`` segment, where nothing merges them."""
    path = tmp_path / "m.nl"
    _cancelling().to_nl(str(path))
    text = path.read_text()
    body = "\n".join(
        ["C0", "o54", "3"]
        + [f"o2\nn{c!r}\nv0" for c in (-2.0, BIG, -BIG)]
        + ["O0 0"]
    )  # fmt: skip
    text = text.replace("C0\nn0\nO0 0", body).replace("J0 2\n0 -2.0", "J0 2\n0 0")
    assert "o54" in text and "0 -2.0" not in text, "the premise: the body has the terms"
    path.write_text(text)
    m = from_nl(str(path))
    result = m.solve(time_limit=20)
    assert (result.status, result.objective) == ("optimal", pytest.approx(0.5))


def test_rows_that_lose_nothing_are_still_a_matrix(tmp_path):
    """Only a model that needs it gives up the matrix form of its rows."""
    m = dm.Model("plain")
    x = m.integer("x", shape=(3,), lb=0, ub=5)
    m.subject_to(0.1 * x[0] + 0.2 * x[0] + x[1] >= 1.5)
    m.subject_to(dm.sum(x) == 4)
    m.minimize(x[0] + 2 * x[1] + 3 * x[2])
    path = tmp_path / "m.nl"
    m.to_nl(str(path))
    read = from_nl(str(path))
    assert not read._constraints and read._builder is not None
    assert np.isclose(read.solve(time_limit=20).objective, m.solve(time_limit=20).objective)
