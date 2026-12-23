"""Input boxes and threshold ties of embedded trees.

* a linear-tree spec that stores no bounds takes the declared box of ``inputs``, as
  ``add_predictor`` documents, instead of being refused;
* ``input_bounds`` overrides the box a ``LinearTreeDefinition`` carries in the hull
  encoding too: its leaves held the old one, and the solve certified an optimum over it;
* an input fixed exactly on a split threshold has one side, not none;
* an integer input on the threshold of a split with decimal coefficients keeps its leaf;
* ``input_bounds`` given as lists.
"""

import itertools
import json

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.ml import DenseLayer, NetworkDefinition
from discopt.ml.formulations._splits import enumerated_split
from discopt.ml.linear_tree import LinearTreeDefinition
from discopt.ml.predictor import add_predictor
from discopt.ml.scaling import OffsetScaling
from discopt.ml.tree import DecisionTree, TreeEnsembleDefinition

pytestmark = pytest.mark.smoke


def _spec(T=((1.0,),), thr=1.0, leaves=((0.0, 1.0), (1.0, 2.0))):
    """One split ``x @ T <= thr``; the leaves are ``b + a (x @ T)``."""
    return dict(
        version=1,
        kind="hyperplane_tree",
        n_features_in=len(T),
        n_targets=1,
        transform_matrix=[list(row) for row in T],
        tree=dict(
            is_leaf=[False, True, True],
            feature=[0, 0, 0],
            threshold=[thr, 0.0, 0.0],
            left=[1, -1, -1],
            right=[2, -1, -1],
            leaf_params=[[[0.0], [0.0]]] + [[[b], [a]] for b, a in leaves],
        ),
    )


def _stump(thr=1.0):
    return TreeEnsembleDefinition(
        [
            DecisionTree(
                1,
                np.array([0, -1, -1]),
                np.array([thr, 0.0, 0.0]),
                np.array([1, -1, -1]),
                np.array([2, -1, -1]),
                np.array([0.0, 5.0, 9.0]),
            )
        ],
        1,
    )


def _best(predictor, lo, hi, *, sense="maximize", integer=False, **kw):
    lo, hi = np.atleast_1d(lo), np.atleast_1d(hi)
    m = dm.Model()
    make = m.integer if integer else m.continuous
    x = make("x", shape=lo.shape, lb=lo, ub=hi)
    y, _ = add_predictor(m, x, predictor, **kw)
    getattr(m, sense)(y[0])
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    return r.objective


@pytest.mark.parametrize("as_file", [False, True])
def test_spec_without_bounds_takes_the_inputs_box(tmp_path, as_file):
    spec = _spec()
    if as_file:
        path = tmp_path / "tree.json"
        path.write_text(json.dumps(spec))
        spec = path
    assert _best(spec, 0.0, 3.0) == pytest.approx(7.0, abs=1e-5)


def test_spec_without_bounds_needs_a_box_somewhere():
    m = dm.Model()
    with pytest.raises(ValueError, match="Input bounds are required"):
        add_predictor(m, m.continuous("x", shape=(1,)), _spec())
    with pytest.raises(ValueError, match="expects 1 features"):
        add_predictor(m, m.continuous("w", shape=(2,), lb=0, ub=1), _spec())


@pytest.mark.parametrize("method", ["hull", "bigm"])
def test_input_bounds_override_the_box_of_a_linear_tree(method):
    tree = LinearTreeDefinition.from_spec(_spec(), input_bounds=([0.0], [2.0]))
    assert _best(tree, 0.0, 3.0, method=method) == pytest.approx(5.0, abs=1e-5)
    wide = _best(tree, 0.0, 3.0, method=method, input_bounds=([0.0], [3.0]))
    assert wide == pytest.approx(7.0, abs=1e-5)
    assert tree.input_bounds[1] == [2.0]  # the caller's definition is untouched


@pytest.mark.parametrize("method", ["hull", "bigm"])
def test_a_linear_tree_input_fixed_on_the_threshold(method):
    # Both senses: only the leaf ``predict`` takes may be claimed.
    for sense in ("maximize", "minimize"):
        got = _best(_spec(thr=0.7), 0.7, 0.7, sense=sense, method=method)
        assert got == pytest.approx(0.7, abs=1e-6)


@pytest.mark.parametrize("factor", [1.0, -2.0])
def test_an_ensemble_input_fixed_on_the_threshold(factor):
    from discopt.ml import TreeFormulation

    for sense in ("maximize", "minimize"):
        assert _best(_stump(), 1.0, 1.0, sense=sense) == pytest.approx(5.0, abs=1e-6)
        ens = _stump()
        at = np.array([factor])  # reads x / factor == 1, the threshold
        ens.input_bounds = (at, at)
        m = dm.Model()
        one = np.ones(1)
        form = TreeFormulation(
            m, ens, scaling=OffsetScaling(np.zeros(1), np.array([factor]), np.zeros(1), one)
        )
        form.formulate()
        getattr(m, sense)(form.outputs[0])
        r = m.solve(time_limit=30)
        assert (r.status, r.objective) == ("optimal", pytest.approx(5.0, abs=1e-6))


@pytest.mark.parametrize("method", ["hull", "bigm"])
@pytest.mark.parametrize(
    "T, thr",
    [(((0.1,),), 0.2), (((0.1,),), 0.3), (((0.1,), (0.7,)), 0.9), (((0.3,), (-0.2,)), 0.1)],
)
def test_an_integer_input_on_a_decimal_threshold(method, T, thr):
    # The leaf on each side is best at the threshold, so losing the tie loses the optimum.
    spec = _spec(T, thr, leaves=((0.0, 1.0), (5.0, -1.0)))
    n = len(T)
    lo, hi = np.zeros(n), np.full(n, 4.0)
    tree = LinearTreeDefinition.from_spec(spec, input_bounds=(lo, hi))
    values = [tree.predict(np.array(p))[0] for p in itertools.product(range(5), repeat=n)]
    for sense, want in (("maximize", max(values)), ("minimize", min(values))):
        got = _best(tree, lo, hi, sense=sense, integer=True, method=method)
        assert got == pytest.approx(want, abs=1e-6)


def test_enumerated_split():
    def left(x):
        return bool(0.1 * x[0] <= 0.3)

    a, one = np.array([0.1, 0.0]), np.ones(2)
    ints = np.array([True, False])
    lo, hi = enumerated_split(a, 0.3, ints, 0 * one, 5 * one, 1e-6, left)
    # 0.1 * 3 is 0.30000000000000004, which the tree sends right.
    assert (lo, hi) == (0.2, 0.1 * 3)
    # A side nothing takes stays out of reach.
    lo, hi = enumerated_split(a, 9.0, ints, 0 * one, 5 * one, 1e-6, left)
    assert (lo, hi) == (0.5, 1.5)
    # Not settled by listing: a free column, too many points, sides too close.
    assert enumerated_split(a[::-1], 0.3, ints, 0 * one, 5 * one, 1e-6, left) is None
    assert enumerated_split(a, 0.3, ints, 0 * one, 1e12 * one, 1e-6, left) is None
    assert enumerated_split(a, 0.3, ints, 0 * one, 5 * one, 0.5, left) is None


def test_input_bounds_as_lists():
    net = NetworkDefinition([DenseLayer(np.ones((1, 1)), np.zeros(1), "relu")])
    assert _best(net, 0.0, 3.0, input_bounds=([0.0], [3.0])) == pytest.approx(3.0, abs=1e-6)
    with pytest.raises(ValueError, match="input_bounds must have shape"):
        TreeEnsembleDefinition(_stump().trees, 1, input_bounds=(0.0, 3.0))
