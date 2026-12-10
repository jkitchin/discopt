"""#2492 step 3: ``DISCOPT_UNDERCOVER_SUBSTITUTE`` -- undercover on the rows with their
linearly defined columns substituted.

nd_netgen writes each rotated cone ``a f^2 <= s b`` as ``a f^2 + y^2 - z^2 <= 0`` with
``y = (s - b)/2`` and ``z = (s + b)/2``. Covered as written (``{f, y, z}``), the fixing
pins ``b = z - y`` and no LP-reference fixing survives; on the substituted rows
``a f^2 - s b`` the cover is ``{f}`` plus one of ``{s}, {b}``.
"""

from __future__ import annotations

import discopt._relax.undercover as UC
import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import verify_point

FLAG = "DISCOPT_UNDERCOVER_SUBSTITUTE"


def _rotated_cones(k: int = 6, demand: float = 7.0, cap: float = 5.0, seed: int = 0):
    """``k`` parallel arcs, each a design binary, a flow and a rotated cone written in
    standard form; scalar columns, as nd_netgen's (the Rust FBBT needs flat columns)."""
    rng = np.random.default_rng(seed)
    m = dm.Model("rotcone")
    b = [m.binary(f"b{i}") for i in range(k)]
    f = [m.continuous(f"f{i}", lb=0.0, ub=cap) for i in range(k)]
    s = [m.continuous(f"s{i}", lb=0.0) for i in range(k)]
    y = [m.continuous(f"y{i}", lb=-1e20, ub=1e20) for i in range(k)]
    z = [m.continuous(f"z{i}", lb=-1e20, ub=1e20) for i in range(k)]
    a = rng.uniform(1.0, 50.0, k)
    c = rng.uniform(5.0, 20.0, k)
    for i in range(k):
        m.subject_to(f[i] <= cap * b[i])
        m.subject_to(y[i] == 0.5 * s[i] - 0.5 * b[i])
        m.subject_to(z[i] == 0.5 * s[i] + 0.5 * b[i])
        m.subject_to(float(a[i]) * f[i] ** 2 + y[i] ** 2 - z[i] ** 2 <= 0)
    m.subject_to(sum(f) == demand)
    m.minimize(sum(float(c[i]) * b[i] for i in range(k)) + sum(s))
    return m


def _index(m):
    names: list[str] = []
    for v in m._variables:
        names += [v.name] if v.size == 1 else [f"{v.name}{i}" for i in range(v.size)]
    return {n: j for j, n in enumerate(names)}


def test_flag_default_on_and_parsing(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert UC.undercover_substitute_enabled() is True
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv(FLAG, off)
        assert UC.undercover_substitute_enabled() is False
    monkeypatch.setenv(FLAG, "1")
    assert UC.undercover_substitute_enabled() is True


def test_defined_columns_reads_the_cone_definitions():
    m = _rotated_cones(k=2)
    ix = _index(m)
    clauses = UC.cover_requirements(m)
    defs = UC.defined_columns(m, {j for cl in clauses for st in cl for j in st})
    assert set(defs) == {ix["y0"], ix["z0"], ix["y1"], ix["z1"]}
    rhs, c0, _row = defs[ix["y0"]]
    assert rhs == {ix["s0"]: 0.5, ix["b0"]: -0.5} and c0 == 0.0
    rhs, c0, _row = defs[ix["z1"]]
    assert rhs == {ix["s1"]: 0.5, ix["b1"]: 0.5} and c0 == 0.0


def test_defined_columns_refuses_chains_and_bounded_columns():
    """No defined column is on any definition's right-hand side (``v`` is on ``u``'s,
    so ``v == 2 p`` defines ``p``, not ``v``), and a column with a finite declared
    bound is never defined (``q`` in ``q == r``)."""
    m = dm.Model("chain")
    u, v, w, p = (m.continuous(n, lb=-1e20, ub=1e20) for n in ("u", "v", "w", "p"))
    q = m.continuous("q", lb=-5, ub=5)
    r = m.continuous("r", lb=-5, ub=5)
    m.subject_to(u == v + w)
    m.subject_to(v == 2 * p)
    m.subject_to(q == r)
    m.subject_to(u * u + v * v + w * w + p * p + q * q <= 10)
    m.minimize(u + r)
    ix = _index(m)
    clauses = UC.cover_requirements(m)
    defs = UC.defined_columns(m, {j for cl in clauses for st in cl for j in st})
    assert set(defs) == {ix["u"], ix["p"]}, defs
    on_rhs = {w_ for rhs, _c, _k in defs.values() for w_ in rhs}
    assert not on_rhs & set(defs)


def test_substituted_rows_agree_on_the_defining_subspace_and_shrink_the_cover():
    m = _rotated_cones(k=3)
    ix = _index(m)
    clauses = UC.cover_requirements(m)
    defs = UC.defined_columns(m, {j for cl in clauses for st in cl for j in st})
    sub, rewritten = UC.substituted_model(m, defs)
    assert rewritten == 3
    ev, ev_sub = make_evaluator(m), make_evaluator(sub)
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(20):
        x = rng.uniform(-3.0, 3.0, ev.n_variables)
        for j, (rhs, c0, _row) in defs.items():
            x[j] = sum(a * x[w] for w, a in rhs.items()) + c0
        np.testing.assert_allclose(
            ev_sub.evaluate_constraints(x), ev.evaluate_constraints(x), rtol=1e-12, atol=1e-9
        )
        checked += 1
    assert checked == 20
    cover_as_written = UC.compute_cover(clauses, ev.n_variables)
    cover_sub = UC.compute_cover(UC.cover_requirements(sub), ev.n_variables)
    assert {ix[f"y{i}"] for i in range(3)} <= set(cover_as_written.columns)
    assert len(cover_sub.columns) == 6 < len(cover_as_written.columns) == 9
    assert not set(cover_sub.columns) & set(defs)


@pytest.mark.parametrize("demand", [7.0, 10.0])
def test_lp_reference_undercover_finds_the_rotated_cone_point_only_with_the_flag(
    monkeypatch, demand
):
    monkeypatch.setenv(FLAG, "0")
    m = _rotated_cones(demand=demand)
    off = H.undercover(m, time_limit=20, lp_reference="only")
    assert off.status == "not_found", off.stats
    monkeypatch.setenv(FLAG, "1")
    m = _rotated_cones(demand=demand)
    on = H.undercover(m, time_limit=20, lp_reference="only")
    assert on.status == "found", on.stats
    assert on.stats["rows_substituted"] == 6
    assert verify_point(m, on.x_flat).ok


def test_free_boxed_lets_the_sub_mip_move_inside_a_fixing_box():
    """A continuous cover column fixed to a box of width: as written the sub-MIP
    evaluates the reference and a row over cover columns only fails by 5e-6; with
    ``free_boxed`` the column moves inside its box and the row holds."""
    m = dm.Model("box")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.continuous("y", lb=0.0, ub=10.0)
    m.subject_to(x == 2.000005)
    m.subject_to(x * x + y >= 1.0)
    m.minimize(y)
    ev = make_evaluator(m)
    lb = np.array([2.0, 0.0])
    ub = np.array([2.0 + 1e-5, 10.0])
    is_int = np.zeros(2, dtype=bool)
    x_fix = np.array([2.0, 0.0])
    cover = frozenset({0})
    off = UC.solve_sub_mip(ev, m, x_fix, cover, lb=lb, ub=ub, is_int=is_int)
    assert off.x is None and "violated by the fixing" in off.status
    on = UC.solve_sub_mip(ev, m, x_fix, cover, lb=lb, ub=ub, is_int=is_int, free_boxed=True)
    assert on.x is not None, on.status
    assert abs(on.x[0] - 2.000005) <= 1e-9
    assert verify_point(m, on.x).ok


def test_flag_changes_nothing_without_a_defined_column(monkeypatch):
    """With no linearly defined column the sub-MIP is the ``=0`` one: ``free_boxed``
    was measured only with the substitution, and alone it changed the chain model of
    ``test_issue_1970_spatial_branching`` (certified OFF, uncertified ON)."""
    m = dm.Model("chain")
    x, y, z, w, v = (m.continuous(n, lb=0, ub=2) for n in "xyzwv")
    m.subject_to(x + y + z + w + v <= 4)
    m.minimize(-x * y - y * z - z * w - w * v + 0.3 * x * v)
    seen = []
    real = UC.solve_sub_mip

    def spy(*args, **kwargs):
        seen.append(kwargs.get("free_boxed", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(UC, "solve_sub_mip", spy)
    monkeypatch.setenv(FLAG, "1")
    out = UC.run_undercover(m, make_evaluator(m), [], time_budget=10.0, lp_reference=True)
    assert out.stats["defined_columns"] == 0
    assert seen, "no sub-MIP ran, so the probe measured nothing"
    assert seen == [False] * len(seen)
