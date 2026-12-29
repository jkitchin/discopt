"""An index or a product that numpy refuses is refused, with a reason.

A scalar took any index: ``y[0]`` built, and the solve ended in an ``IndexError`` of JAX, or in
a ``MissingJaxError`` where JAX is not installed. So did a product of shapes that do not fit.
A product and an index past the end of an array are refused where they are written; an index
on a scalar when the model is validated, because building it is let pass (#816).
"""

import discopt.modeling as dm
import numpy as np
import pytest


@pytest.fixture
def v():
    m = dm.Model()
    return {
        "m": m,
        "s": m.continuous("s", lb=0, ub=1),
        "p": m.parameter("p", 2.0),
        "c": m.continuous("c", shape=(3,), lb=0, ub=1),
        "a": m.continuous("a", shape=(2, 3), lb=0, ub=1),
        "ones": np.ones,
        "dm": dm,
    }


@pytest.mark.smoke
@pytest.mark.parametrize(
    "text", ["c[0][0]", "(a @ c)[2]", "(a @ c)[0, 0]", "(a @ ones(3))[-3]", "(c + 1)[3]"]
)
def test_an_index_that_an_array_does_not_have_is_refused(v, text):
    if text == "c[0][0]":  # an element is a scalar
        assert _refusal(v, eval(text, v)).endswith("is a scalar: it has no index 0")
        return
    with pytest.raises(IndexError):
        eval(text, v)


def _refusal(v, expression):
    """What a solve says of the model with ``expression`` in a row."""
    m = v["m"]
    m.minimize(v["s"])
    m.subject_to(expression >= 0)
    with pytest.raises(ValueError, match="is a scalar") as refused:
        m.solve(time_limit=10)
    return str(refused.value)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "text",
    ["s[0]", "s[-1]", "s[:]", "s[0, 0]", "p[0]", "(s + 1)[0]", "dm.exp(s)[0]"]
    + ["dm.sum(a)[0]", "(c @ c)[0]"],
)
def test_an_index_on_a_scalar_is_refused_by_the_solve(v, text):
    """Building it is let pass (#816)."""
    assert "it has no index" in _refusal(v, 2 * eval(text, v) + 1)


@pytest.mark.smoke
def test_the_scalar_is_named(v):
    assert _refusal(v, v["s"][0]) == "s is a scalar: it has no index 0"


@pytest.mark.smoke
@pytest.mark.parametrize(
    "text",
    ["a @ a", "c @ a", "a @ ones(2)", "ones(3) @ a", "(a @ c) @ c", "c[:2] @ c", "ones((3, 3)) @ a"]
    + ["a @ s", "a @ 2.0", "s @ a", "s @ s"],
)
def test_a_product_of_shapes_that_do_not_fit_is_refused(v, text):
    with pytest.raises(ValueError, match="matmul"):
        eval(text, v)


@pytest.mark.smoke
def test_what_numpy_takes_is_taken():
    """The values of the indices and products that are kept, against numpy's."""
    s, c, a = 0.5, np.array([0.1, 0.2, 0.3]), np.arange(6.0).reshape(2, 3) / 10
    texts = [
        "s[()]",
        "s[...]",
        "s[None]",
        "c[-1]",
        "c[1:]",
        "a @ c",
        "c @ c",
        "ones(2) @ a",
        "a @ ones((3, 2))",
    ]
    texts += ["(a @ c)[1]", "(a @ c)[-2]", "a[1] @ c", "a[:, 1:] @ c[1:]"]
    for text in texts:
        m = dm.Model()
        x = {"s": m.continuous("s", lb=0, ub=1), "c": m.continuous("c", shape=(3,), lb=0, ub=1)}
        x["a"] = m.continuous("a", shape=(2, 3), lb=0, ub=1)
        want = eval(text, {"s": np.float64(s), "c": c, "a": a, "ones": np.ones})
        built = eval(text, x | {"ones": np.ones})
        for name, value in (("s", s), ("c", c), ("a", a)):
            m.subject_to(x[name] == value)
        m.minimize(dm.sum(built))
        r = m.solve(time_limit=30)
        assert r.status == "optimal", text
        assert r.objective == pytest.approx(np.sum(want), abs=1e-6), text
