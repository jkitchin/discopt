"""An exported file is the model: its numbers have all digits, and its boxes are the model's.

The MPS, LP and GAMS writers printed 15 digits, so ``2**60 * x`` came back 3,024 off; the MPS
writer called ``[1000000, 1000005]`` a fixed column, ``np.isclose`` having a relative
tolerance of 1e-5 by default; and like terms whose sum no float is were rounded.
"""

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.smoke

NUMBERS = [1 / 3, 0.1 + 0.2, 1234567890.1234567, 2.0**60, 123456789012345678.0, 1e-7 / 3, 5e-324]


@pytest.mark.parametrize("fmt", ["mps", "lp", "gams"])
def test_numbers_have_all_their_digits(fmt):
    m = dm.Model("digits")
    x = m.continuous("x", shape=(len(NUMBERS),), lb=1 / 7, ub=1e9 / 7)
    m.subject_to(sum(c * x[i] for i, c in enumerate(NUMBERS)) <= 2 / 3)
    m.minimize(sum(x[i] for i in range(len(NUMBERS))) * 0.7)
    text = getattr(m, f"to_{fmt}")().replace("*", " ").replace(";", " ").replace("(", " ")
    found = set()
    for word in text.replace(")", " ").split():
        try:
            found.add(abs(float(word)))
        except ValueError:
            continue
    assert found >= {*NUMBERS, 1 / 7, 1e9 / 7, 2 / 3, 0.7}


@pytest.mark.parametrize("box", [(1000000, 1000005), (-1000005, -1000000), (7, 7)])
def test_a_narrow_box_far_from_zero_is_no_fixed_column(box):
    m = dm.Model("narrow")
    x = m.integer("x", lb=box[0], ub=box[1])
    m.maximize(x)
    bounds = m.to_mps().split("BOUNDS\n")[1].split("ENDATA")[0].split("\n")[:-1]
    if box[0] == box[1]:
        assert bounds == [" FX BND  x  7"]
    else:
        assert bounds == [f" LO BND  x  {box[0]}", f" UP BND  x  {box[1]}"]


@pytest.mark.parametrize("rust_writer", ["1", "0"])
@pytest.mark.parametrize("fmt", ["nl", "mps", "lp"])
@pytest.mark.parametrize("where", ["row", "objective", "constant"])
def test_a_sum_that_no_number_is_is_refused(monkeypatch, fmt, where, rust_writer):
    monkeypatch.setenv("DISCOPT_RUST_NL", rust_writer)
    big = 2.0**60
    m = dm.Model("sum")
    x = m.integer("x", lb=0, ub=4)
    y = m.integer("y", lb=0, ub=4)
    m.subject_to(big * x + (2 * x if where == "row" else 0 * x) + y <= 3)
    m.minimize(big * y - x + (3 * y if where == "objective" else 0) + 1)
    if where == "constant":
        m.subject_to(big + x + 5 <= y + 2 * big)
    what = {"row": "coefficients of x", "objective": "coefficients of y", "constant": "constants"}
    with pytest.raises(ValueError, match=f"the {what[where]} in one row"):
        getattr(m, f"to_{fmt}")()


@pytest.mark.parametrize("fmt", ["nl", "mps", "lp"])
def test_a_sum_with_a_decimal_is_rounded_as_the_decimal_is(fmt):
    m = dm.Model("decimal")
    x = m.continuous("x", lb=0, ub=4)
    m.subject_to(1e9 * x + 0.1 * x + 1e6 / 3 <= 1e9 + 0.7)
    m.subject_to(2.0**53 * x - 1 * x <= 5.25 + 2.0**40)
    m.minimize(0.1 * x + 0.2 * x + 0.3)
    text = getattr(m, f"to_{fmt}")()
    assert repr(1e9 + 0.1) in text and "9007199254740991" in text


@pytest.mark.parametrize("rust_writer", ["1", "0"])
@pytest.mark.parametrize("fmt", ["nl", "mps", "lp"])
def test_only_the_whole_sum_counts(monkeypatch, fmt, rust_writer):
    """``2**53 + 1`` is no number, and ``2**53 + 2`` is: floating point stays at ``2**53``."""
    monkeypatch.setenv("DISCOPT_RUST_NL", rust_writer)
    m = dm.Model("whole")
    x = m.integer("x", lb=0, ub=4)
    m.subject_to(2.0**53 * x + 1 * x + 1 * x <= 2.0**53)
    m.minimize(x)
    assert "9007199254740994" in getattr(m, f"to_{fmt}")()


def _read_by_scip(tmp_path, m) -> tuple[str, float]:
    scip = pytest.importorskip("pyscipopt").Model()
    scip.hideOutput()
    m.to_lp(tmp_path / "m.lp")
    scip.readProblem(str(tmp_path / "m.lp"))
    scip.optimize()
    return scip.getStatus(), scip.getObjVal() if scip.getStatus() == "optimal" else 0.0


def test_scip_reads_a_square_of_an_lp_file(tmp_path):
    """It refuses ``x ^ 2``, which HiGHS and discopt read, and takes ``x ^2``."""
    m = dm.Model("square")
    x = m.continuous("x", lb=0, ub=4)
    m.minimize(x**2 - 3 * x + 1)
    status, value = _read_by_scip(tmp_path, m)
    assert status == "optimal" and value == pytest.approx(-1.25, abs=1e-6)


def test_scip_reads_a_quadratic_part_that_is_zero(tmp_path):
    m = dm.Model("empty")
    x = m.continuous("x", lb=1, ub=4)
    m.minimize(0.0 * x**2 + x)
    assert "[" not in m.to_lp()
    assert _read_by_scip(tmp_path, m) == ("optimal", pytest.approx(1.0))


def test_scip_reads_a_row_without_a_variable(tmp_path):
    m = dm.Model("row")
    x = m.continuous("x", lb=1, ub=4)
    m.subject_to(0.0 * x <= -1.0)
    m.minimize(x)
    assert _read_by_scip(tmp_path, m)[0] == "infeasible"


@pytest.mark.parametrize("factor", [None, 0.0])
def test_scip_reads_a_binary_that_nothing_uses(tmp_path, factor):
    """It refuses a name that it first meets under ``Binaries``."""
    m = dm.Model("unused")
    x = m.continuous("x", lb=1, ub=4)
    b = m.binary("b")
    m.minimize(x if factor is None else x + factor * b)
    assert _read_by_scip(tmp_path, m) == ("optimal", pytest.approx(1.0))
