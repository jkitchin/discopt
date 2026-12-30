"""Callbacks see the user's own model, and the model does not share the user's arrays."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.callbacks import CutResult
from discopt.conflict import no_good_cut


def _model(kind):
    m = dm.Model(kind)
    x = m.integer("x", shape=(2,), lb=0, ub=2)
    if kind == "gdp":
        m.either_or([[x[0] >= 1], [x[1] >= 2]])
        m.minimize(x[0] + x[1])
    else:
        m.maximize(2 * x[0] + x[1] if kind == "linear" else x[0] + x[1] + x[0] * x[1])
    return m, x


# --- incumbent_callback ------------------------------------------------------------


@pytest.mark.parametrize("as_verdict", [bool, np.bool_, int, np.array])
@pytest.mark.parametrize("kind, best", [("linear", 4.0), ("product", 3.0)])
def test_a_false_verdict_of_any_type_rejects(kind, best, as_verdict):
    m, _ = _model(kind)
    r = m.solve(
        time_limit=20,
        incumbent_callback=lambda ctx, model, s: as_verdict(s["x"].sum() <= 2 + 1e-6),
    )
    assert r.objective == pytest.approx(best)
    assert r.bound >= best - 1e-6


def test_a_verdict_of_none_accepts():
    m, _ = _model("linear")
    r = m.solve(incumbent_callback=lambda ctx, model, s: None)
    assert (r.status, r.objective) == ("optimal", pytest.approx(6.0))


def test_a_verdict_without_a_truth_value_is_not_taken_as_accept():
    from discopt.solver import FeasibilityCallbackError

    m, _ = _model("linear")
    with pytest.raises(FeasibilityCallbackError):
        m.solve(incumbent_callback=lambda ctx, model, s: s["x"] <= 1)


def test_a_callback_may_change_what_it_is_given():
    m, _ = _model("linear")

    def scribble(ctx, model, solution):
        solution["x"][:] = 0
        ctx.x_relaxation[:] = 0
        return True

    r = m.solve(incumbent_callback=scribble)
    assert (r.status, r.objective) == ("optimal", pytest.approx(6.0))


# --- cuts --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "terms, rhs, best",
    [([(0, -1.0), (0, 2.0), (1, 1.0)], 2.0, 4.0), ([(0, 1.0), (0, 1.0), (1, 1.0)], 3.0, 3.0)],
)
def test_repeated_cut_terms_add_up(terms, rhs, best):
    m, x = _model("linear")

    def lazy(ctx, model):
        if sum(c * ctx.x_relaxation[i] for i, c in terms) <= rhs + 1e-6:
            return []
        return [CutResult([(x[i], c) for i, c in terms], "<=", rhs)]

    r = m.solve(lazy_constraints=lazy)
    assert (r.status, r.objective) == ("optimal", pytest.approx(best))


def test_an_array_term_adds_to_an_element_term():
    from discopt.callbacks import cut_result_to_dense

    m, x = _model("linear")
    coeffs, _, _ = cut_result_to_dense(CutResult([(x, 1.0), (x[1], 2.0)], "<=", 3.0), m)
    assert coeffs.tolist() == [1.0, 3.0]


@pytest.mark.parametrize("form", ["single", "generator"])
def test_cuts_may_come_as_one_cut_or_a_generator(form):
    m, x = _model("product")

    def lazy(ctx, model):
        cut = CutResult([(x, 1.0)], "<=", 2.0)
        violated = ctx.x_relaxation.sum() > 2 + 1e-6
        if form == "single":
            return cut if violated else None
        return (cut for _ in range(int(violated)))

    r = m.solve(lazy_constraints=lazy, time_limit=20)
    assert (r.status, r.objective) == ("optimal", pytest.approx(3.0))


# --- the model a callback sees -------------------------------------------------------


@pytest.mark.parametrize("kind", ["linear", "product", "gdp"])
def test_callbacks_get_the_declared_model_and_columns(kind):
    m, _ = _model(kind)
    seen = []

    def look(ctx, model, *solution):
        lengths = {
            len(v)
            for k in ("x_relaxation", "node_lb", "node_ub")
            if (v := getattr(ctx, k, None)) is not None
        }
        seen.append(model is m and lengths == {2} and all(list(s) == ["x"] for s in solution))
        return True if solution else []

    for hook in ("lazy_constraints", "incumbent_callback", "cut_callback"):
        before = len(seen)
        m.solve(time_limit=20, **{hook: look})
        if hook == "cut_callback":  # the default solver may have no node to call it for
            m.solve(time_limit=20, solver="bb", **{hook: look})
        assert len(seen) > before, hook
    assert all(seen)


def test_a_covering_check_on_the_whole_point_is_enforced():
    # The disjunction adds selector columns; counted into the sum, they hid the violation.
    m, x = _model("gdp")

    def lazy(ctx, model):
        short = ctx.x_relaxation.sum() < 2 - 1e-6
        return [CutResult([(x[0], 1.0), (x[1], 1.0)], ">=", 2.0)] if short else []

    r = m.solve(lazy_constraints=lazy, time_limit=20)
    assert (r.status, r.objective) == ("optimal", pytest.approx(2.0))


def test_a_callback_keeps_its_attributes():
    from discopt.callbacks import _BoundCallback

    class Separator:
        spec = 7

        def __call__(self, ctx, model):
            return []

    m, _ = _model("linear")
    bound = _BoundCallback(Separator(), m, cuts=True)
    assert bound.spec == 7
    assert getattr(bound, "absent", None) is None


# --- arrays and lists handed to the model ----------------------------------------------


def _box():
    m = dm.Model("box")
    return m, m.continuous("x", shape=(3,), lb=0, ub=4)


def test_parameters_do_not_share_the_callers_array():
    m, x = _box()
    buf = np.zeros(3)
    params = []
    for i in range(3):
        buf[:] = i + 1
        params.append(m.parameter(f"p{i}", value=buf))
    assert [p.value.tolist() for p in params] == [[1.0] * 3, [2.0] * 3, [3.0] * 3]
    params[0].value = buf
    buf[:] = 0
    m.subject_to(x <= params[0])
    m.maximize(dm.sum(x))
    assert m.solve().objective == pytest.approx(9.0)


@pytest.mark.parametrize("wrap", [lambda i: i, lambda i: (i,)])
@pytest.mark.parametrize("make", [np.array, list])
def test_an_index_does_not_share_the_callers_array(make, wrap):
    m, x = _box()
    i = make([0])
    for j in range(3):
        i[0] = j
        m.subject_to(x[wrap(i)] <= float(j + 1))
    m.maximize(dm.sum(x))
    assert m.solve().objective == pytest.approx(6.0)


@pytest.mark.parametrize("order, best", [(1, 12.0), (2, 20.0)])
def test_sos_sets_do_not_share_the_callers_list(order, best):
    m, x = _box()
    members = [x[0], x[1], x[2]]
    (m.sos1 if order == 1 else m.sos2)(members)
    members.reverse()
    members.pop()
    m.maximize(x[0] + 2 * x[1] + 3 * x[2])
    assert m.solve().objective == pytest.approx(best)


def test_either_or_does_not_share_the_callers_lists():
    m, x = _box()
    disjuncts = [[x[0] <= 1], [x[0] <= 2]]
    m.either_or(disjuncts)
    disjuncts[1].append(x[0] <= 0)
    disjuncts.append([x[0] <= 4])
    m.maximize(x[0])
    assert m.solve().objective == pytest.approx(2.0)


# --- external functions and no-good cuts ------------------------------------------------


def test_an_external_function_may_work_in_place_and_reuse_its_buffer():
    out = np.zeros(2)

    def f(v):
        v -= 1
        out[:] = v**2
        return out

    g = dm.external(
        f,
        jac=lambda v: np.diag(2 * (v - 1)),
        hess=lambda v: np.stack([2 * np.diag(e) for e in np.eye(2)]),
        shape=(2,),
    )
    m = dm.Model("ext")
    x = m.continuous("x", shape=(2,), lb=-2, ub=2)
    m.subject_to(g(x) <= np.array([0.25, 4.0]))
    m.minimize(-x[0] + x[1])
    assert m.solve(time_limit=20).objective == pytest.approx(-2.5, abs=1e-4)


def test_no_good_cut_takes_numpy_booleans():
    m = dm.Model("ng")
    y = m.binary("y", shape=(2,))
    m.maximize(2 * y[0] + y[1])
    m.subject_to(no_good_cut([(y[0], np.True_), (y[1], np.True_)]))
    assert m.solve().objective == pytest.approx(2.0)
