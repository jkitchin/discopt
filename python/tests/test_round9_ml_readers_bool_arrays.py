"""Round-9 regressions: scaling of tree ensembles, what the ONNX and sklearn readers
silently misread, and indexing of boolean arrays."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.ml import DecisionTree, TreeEnsembleDefinition, TreeFormulation
from discopt.ml.scaling import OffsetScaling


def _tree(thr=1.0, low=4.0, high=-2.0):
    return DecisionTree(
        1,
        np.array([0, -1, -1]),
        np.array([thr, 0.0, 0.0]),
        np.array([1, -1, -1]),
        np.array([2, -1, -1]),
        np.array([0.0, low, high]),
    )


def _solve_at(ens, scaling, x, integer=False):
    """The formulation's output with its input fixed at ``x``."""
    m = dm.Model()
    form = TreeFormulation(
        m, ens, scaling=scaling, integer_features=np.array([True]) if integer else None
    )
    form.formulate()
    if integer:
        k = m.integer("k", lb=-20, ub=20)
        m.subject_to(k == form.inputs[0])
    m.subject_to(form.inputs[0] == x)
    m.minimize(form.outputs[0])
    r = m.solve()
    assert r.status == "optimal"
    return r.objective


@pytest.mark.parametrize("x_factor", [3.0, 0.5, -2.0])
@pytest.mark.parametrize("y_factor", [5.0, -0.5])
def test_tree_scaling_is_applied(x_factor, y_factor):
    ens = TreeEnsembleDefinition(
        [_tree(), _tree(0.0, 1.0, 7.0)], 1, 0.5, (np.array([-9.0]), np.array([9.0]))
    )
    sc = OffsetScaling([-1.0], [x_factor], [2.0], [y_factor])
    for x in (-7.3, -2.2, 0.3, 4.4, 8.9):
        want = y_factor * ens.predict(np.array([(x + 1.0) / x_factor])) + 2.0
        assert _solve_at(ens, sc, x) == pytest.approx(want, abs=1e-5), x


@pytest.mark.parametrize("x_factor", [3.0, 0.1, -2.0])
def test_scaled_integer_split_keeps_the_threshold_value(x_factor):
    """An integer that lands exactly on a threshold gets the leaf ``predict`` gives it."""
    ens = TreeEnsembleDefinition([_tree()], 1, 0.0, (np.array([-9.0]), np.array([9.0])))
    # Every offset puts the threshold, x = x_factor + offset, on the integer 2.
    sc = OffsetScaling([2.0 - x_factor], [x_factor], [0.0], [1.0])
    values = set()
    for x in (1, 2, 3):
        want = ens.predict(np.array([(x - sc.x_offset[0]) / x_factor]))
        assert _solve_at(ens, sc, x, integer=True) == pytest.approx(want, abs=1e-5), x
        values.add(want)
    assert values == {4.0, -2.0}


def _load_onnx(tmp_path, nodes, inits, outputs=("y",), inputs=("x",)):
    onnx = pytest.importorskip("onnx")
    from discopt.ml.readers.onnx_reader import load_onnx
    from onnx import TensorProto, helper, numpy_helper

    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node(op, i, o, **kw) for op, i, o, kw in nodes],
        "g",
        [info(n, TensorProto.FLOAT, [1, 2]) for n in inputs],
        [info(n, TensorProto.FLOAT, [None, None]) for n in outputs],
        [numpy_helper.from_array(np.asarray(v, np.float32), k) for k, v in inits.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "net.onnx"
    onnx.save(model, str(path))
    return load_onnx(path)


W = [[1.0, 2.0], [3.0, -1.0]]


@pytest.mark.parametrize("bias", ["x", "z"])
def test_onnx_computed_gemm_bias_is_refused(tmp_path, bias):
    nodes = [("Gemm", ["x", "W", bias], ["y"], {})]
    with pytest.raises(ValueError, match="bias input"):
        _load_onnx(tmp_path, nodes, {"W": W}, inputs=("x", "z"))


@pytest.mark.parametrize("outputs", [("y",), ("y", "z")])
def test_onnx_output_must_be_the_end_of_the_path(tmp_path, outputs):
    nodes = [("Gemm", ["x", "W", "b"], ["y"], {}), ("Relu", ["y"], ["z"], {})]
    with pytest.raises(ValueError, match="graph outputs"):
        _load_onnx(tmp_path, nodes, {"W": W, "b": [0.0, 0.0]}, outputs=outputs)


@pytest.mark.parametrize("bias", [5.0, [5.0], [[5.0, 7.0]], [5.0, 7.0]])
def test_onnx_broadcast_bias(tmp_path, bias):
    x = np.array([1.0, 2.0])
    want = x @ np.array(W) + np.broadcast_to(bias, (1, 2))[0]
    gemm = [("Gemm", ["x", "W", "b"], ["y"], {})]
    add = [("MatMul", ["x", "W"], ["t"], {}), ("Add", ["t", "b"], ["y"], {})]
    for nodes in (gemm, add):
        net = _load_onnx(tmp_path, nodes, {"W": W, "b": bias})
        np.testing.assert_allclose(net.forward(x), want)


def _regression_data():
    X = np.random.RandomState(0).randn(60, 2)
    return X, 2 * X[:, 0] + X[:, 1] ** 2 + 3


@pytest.mark.parametrize("name", ["ExtraTreesRegressor", "RandomForestRegressor"])
def test_sklearn_forests_are_averaged(name):
    ensemble = pytest.importorskip("sklearn.ensemble")
    from discopt.ml.readers.sklearn_reader import load_sklearn_ensemble

    X, y = _regression_data()
    model = getattr(ensemble, name)(n_estimators=4, max_depth=3, random_state=0).fit(X, y)
    ens = load_sklearn_ensemble(model)
    np.testing.assert_allclose([ens.predict(x) for x in X[:20]], model.predict(X[:20]), rtol=1e-6)


@pytest.mark.parametrize("name", ["AdaBoostRegressor", "BaggingRegressor"])
def test_sklearn_ensembles_with_another_rule_are_refused(name):
    ensemble = pytest.importorskip("sklearn.ensemble")
    from discopt.ml.readers.sklearn_reader import load_sklearn_ensemble

    model = getattr(ensemble, name)(n_estimators=4, random_state=0).fit(*_regression_data())
    with pytest.raises(TypeError, match=name):
        load_sklearn_ensemble(model)


def test_sklearn_boosting_init():
    ensemble = pytest.importorskip("sklearn.ensemble")
    from discopt.ml.readers.sklearn_reader import load_sklearn_ensemble
    from sklearn.linear_model import LinearRegression

    X, y = _regression_data()
    for init in (None, "zero"):
        model = ensemble.GradientBoostingRegressor(n_estimators=4, init=init).fit(X, y)
        ens = load_sklearn_ensemble(model)
        np.testing.assert_allclose([ens.predict(x) for x in X[:9]], model.predict(X[:9]))
    model = ensemble.GradientBoostingRegressor(n_estimators=4, init=LinearRegression()).fit(X, y)
    with pytest.raises(ValueError, match="init="):
        load_sklearn_ensemble(model)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_boolean_array_code_does_not_depend_on_its_length(n):
    m = dm.Model()
    y = m.boolean("y", shape=(n,))
    assert len(y) == n and len(list(y)) == n
    for i in range(n):
        m.logical(y[i])
    m.minimize(dm.sum(y.variable))
    r = m.solve()
    assert r.objective == pytest.approx(n)


def test_boolean_of_shape_one_is_still_a_boolean():
    m = dm.Model()
    y, s = m.boolean("y", shape=(1,)), m.boolean("s")
    m.logical(y.implies(s))
    m.logical(y)
    m.minimize(s.variable)
    assert m.solve().objective == pytest.approx(1.0)
    # A scalar is one operand of ``atleast``, not a list of them.
    assert not hasattr(s, "__iter__")
    m.logical(dm.atleast(1, s))
    m.logical(dm.atleast(1, y))
    assert m.solve().objective == pytest.approx(1.0)


def test_boolean_matrix_iterates_by_row():
    m = dm.Model()
    y = m.boolean("y", shape=(2, 3))
    assert len(y) == 2
    for row in y:
        m.logical(dm.exactly(2, *row))
    m.logical(~y[0, 0])
    m.minimize(dm.sum(y.variable))
    r = m.solve()
    assert r.objective == pytest.approx(4.0)
    np.testing.assert_allclose(r.x["y"].sum(axis=1), 2.0, atol=1e-6)
    assert r.x["y"][0, 0] == pytest.approx(0.0, abs=1e-6)
