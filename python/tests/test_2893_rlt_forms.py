"""Linear-equality RLT rows through a product with a whole sum (#2893).

A blending model writes its quality balance as ``q * (stock + inflows)``: one column, and
no pair product of the mass balance's inflows. The rows must be found through that column,
hold at every feasible point, and add no column.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.uniform_relax import build_uniform_relaxation

PRICES = [[9.0, 5.0, 3.0], [8.0, 6.0, 4.0], [9.5, 5.5, 3.5]]
QUALITY = [1.0, 2.0, 3.5]


def _tanks(scale=1.0, initial=0.0):
    """Three periods of a tank: feeds in, a sale out, one blended quality per period."""
    m = dm.Model("tanks")
    periods = range(3)
    s = [m.continuous(f"s{t}", lb=0, ub=100) for t in periods]
    y = [m.continuous(f"y{t}", lb=0, ub=60) for t in periods]
    q = [m.continuous(f"q{t}", lb=0.5, ub=4) for t in periods]
    f = [[m.continuous(f"f{t}_{i}", lb=0, ub=60) for i in range(3)] for t in periods]
    load, profit = 0, 0
    for t in periods:
        inflow = f[t][0] + f[t][1] + f[t][2] + (s[t - 1] if t else initial)
        carried = s[t - 1] * q[t - 1] if t else 2.0 * initial
        m.subject_to(scale * s[t] + scale * y[t] == scale * inflow)
        m.subject_to(q[t] * inflow == carried + sum(QUALITY[i] * f[t][i] for i in range(3)))
        m.subject_to(q[t] <= 2.5)
        load = load + y[t] * q[t]
        profit = profit + 12 * y[t] - sum(PRICES[t][i] * f[t][i] for i in range(3)) - 0.3 * s[t]
    m.subject_to(load <= 300)
    m.maximize(profit)
    return m


def _box(m):
    return tuple(
        np.concatenate([np.ravel(getattr(v, side)).astype(float) for v in m._variables])
        for side in ("lb", "ub")
    )


def _relax(m, monkeypatch, forms):
    monkeypatch.setenv("DISCOPT_RLT_LINEQ_FORMS", forms)
    return build_uniform_relaxation(m, box=_box(m), rlt_lineq=True)


def _feasible_point(rng, initial):
    """Forward simulation of the tank, in the order the variables are declared."""
    s, y, q, f = [], [], [], []
    stock, quality = initial, 2.0
    for _ in range(3):
        feed = rng.uniform(1, 20, 3)
        total = stock + feed.sum()
        quality = (stock * quality + np.dot(QUALITY, feed)) / total
        sale = rng.uniform(0, 1) * total
        stock = total - sale
        s.append(stock), y.append(sale), q.append(quality), f.append(feed)
    return np.concatenate([s, y, q, *f])


def _lift(rel, x):
    """``x`` with every product column at its exact value."""
    z = np.full(rel.model._A_ub.shape[1], np.nan)
    z[: len(x)] = x
    pending = list(rel.bilinear_linform_specs)
    while pending:
        rest = []
        for w, a, a0, b, b0 in pending:
            va = a0 + sum(v * z[i] for i, v in a.items())
            vb = b0 + sum(v * z[i] for i, v in b.items())
            if np.isnan(va * vb):
                rest.append((w, a, a0, b, b0))
            else:
                z[w] = va * vb
        assert len(rest) < len(pending)
        pending = rest
    return z


@pytest.mark.parametrize("scale, initial", [(1.0, 0.0), (1.0, 30.0), (-2.5, 30.0)])
def test_rows_hold_at_feasible_points_and_add_no_column(monkeypatch, scale, initial):
    m = _tanks(scale, initial)
    off, on = _relax(m, monkeypatch, "0"), _relax(m, monkeypatch, "1")
    assert on.model._A_ub.shape[1] == off.model._A_ub.shape[1]
    new = sorted(set(on.nonenvelope_rows) - set(off.nonenvelope_rows))
    # One equality per period, as two rows; the last period's stock has no quality
    # product (nothing carries it on), so its row would need a new column.
    assert len(new) == 4
    A, b = on.model._A_ub.tocsr()[new], np.asarray(on.model._b_ub)[new]
    rng, checked = np.random.default_rng(0), 0
    for _ in range(50):
        z = np.nan_to_num(_lift(on, _feasible_point(rng, initial)))
        assert np.all(np.abs(A @ z - b) <= 1e-9 * (1.0 + abs(A) @ np.abs(z)))
        checked += 1
    assert checked == 50


def test_a_term_fixed_by_its_own_equality_needs_no_product(monkeypatch):
    m = _tanks()
    m.subject_to(m._variables[2] == 5.0)  # the last stock
    off, on = _relax(m, monkeypatch, "0"), _relax(m, monkeypatch, "1")
    assert len(on.nonenvelope_rows) - len(off.nonenvelope_rows) == 6


def test_a_balance_that_does_not_match_the_sum_adds_nothing(monkeypatch):
    m = dm.Model("mismatch")
    x = [m.continuous(f"x{i}", lb=0, ub=10) for i in range(4)]
    q = m.continuous("q", lb=1, ub=2)
    m.subject_to(q * (x[0] + x[1]) + q * x[2] + q * x[3] <= 20)
    m.subject_to(x[0] + 2 * x[1] == x[2] + x[3])
    m.minimize(-x[0] - x[1])
    off, on = _relax(m, monkeypatch, "0"), _relax(m, monkeypatch, "1")
    assert len(on.nonenvelope_rows) == len(off.nonenvelope_rows)


def test_unknown_flag_value_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="DISCOPT_RLT_LINEQ_FORMS"):
        _relax(_tanks(), monkeypatch, "yes")


@pytest.mark.correctness
def test_blending_model_certifies_in_fewer_nodes(monkeypatch, python_routes):
    results = {}
    for forms in ("0", "1"):
        monkeypatch.setenv("DISCOPT_RLT_LINEQ_FORMS", forms)
        results[forms] = _tanks().solve(time_limit=60, max_nodes=20_000)
    on, off = results["1"], results["0"]
    print(on.objective, on.node_count, off.objective, off.bound, off.node_count)
    assert on.gap_certified
    assert on.node_count < off.node_count
    assert off.bound >= on.objective - 1e-3
