"""#2441 item 2: Undercover (Berthold and Gleixner 2014).

Layer 1 (soundness) and layer 2 (the method's invariants) of
``docs/dev/minlp-primal-heuristics-plan.md``. Before this change
``discopt.heuristics.undercover`` and ``discopt._relax.undercover`` did not exist.

The invariants are checked against an instrument that does not share the cover's
code path: a cover ``S`` is valid iff, with ``S`` fixed, the Jacobian and the
objective gradient on the free columns are constant, which is sampled at random
points; minimality is checked by enumerating every smaller subset with the same
instrument.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import undercover as uc
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import Expression
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.usefixtures("python_routes")


def _toy():
    """x*y <= 4, x^2 + z >= 1, exp(w) + z <= 10, min -(x + y) + z + w."""
    m = dm.Model("uc_toy")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    z = m.continuous("z", lb=0, ub=10)
    w = m.integer("w", lb=0, ub=2)
    m.subject_to(x * y <= 4)
    m.subject_to(x**2 + z >= 1)
    m.subject_to(dm.exp(w) + z <= 10)
    m.minimize(-(x + y) + z + w)
    return m


def _bilinear_chain():
    """x1 x2 + x2 x3 + x3 x4 <= 3 and x1 x4 >= 0.5: the minimum cover is
    {x1, x3} or {x2, x4} (size 2), while a greedy pick of x2 then x4 also is."""
    m = dm.Model("uc_chain")
    xs = [m.continuous(f"x{i}", lb=0, ub=2) for i in range(1, 5)]
    m.subject_to(xs[0] * xs[1] + xs[1] * xs[2] + xs[2] * xs[3] <= 3)
    m.subject_to(xs[0] * xs[3] >= 0.5)
    m.minimize(-(xs[0] + xs[1] + xs[2] + xs[3]))
    return m


def _sum_products():
    """(x + y) * (x + z) <= 4 and y*z >= 0.1 with one objective product u*v."""
    m = dm.Model("uc_sums")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    z = m.continuous("z", lb=0, ub=2)
    u = m.binary("u")
    v = m.continuous("v", lb=0, ub=3)
    m.subject_to((x + y) * (x + z) <= 4)
    m.subject_to(y * z >= 0.1)
    m.subject_to(v <= 2 + u)
    m.minimize(-u * v + x)
    return m


SMALL_MODELS = [_toy, _bilinear_chain, _sum_products]


def _affine_once_fixed(model, ev, fixed: set[int], *, samples: int = 6, seed: int = 0) -> bool:
    """With ``fixed`` held at a random point, are the Jacobian and the objective
    gradient on the other columns the same at every sample of those columns?"""
    rng = np.random.default_rng(seed)
    lb, ub = (np.asarray(v, dtype=float) for v in ev.variable_bounds)
    n = lb.shape[0]
    free = np.array([j not in fixed for j in range(n)])
    base = lb + (ub - lb) * rng.random(n)
    ref_j = ref_g = None
    for _ in range(samples):
        x = base.copy()
        x[free] = (lb + (ub - lb) * rng.random(n))[free]
        J = ev.evaluate_sparse_jacobian(x)
        J = J.toarray() if hasattr(J, "toarray") else np.asarray(J, dtype=float)
        g = np.asarray(ev.evaluate_gradient(x), dtype=float)
        Jf, gf = J[:, free], g[free]
        if ref_j is None:
            ref_j, ref_g = Jf, gf
            continue
        if not (np.allclose(Jf, ref_j, atol=1e-9) and np.allclose(gf, ref_g, atol=1e-9)):
            return False
    return True


# ------------------------------------------------------------------ layer 2
class TestCoverInvariants:
    @pytest.mark.parametrize("build", SMALL_MODELS, ids=lambda f: f.__name__)
    def test_cover_makes_every_row_affine(self, build):
        """Validity two ways: the clauses (DAG) and the sampled Jacobian."""
        m = build()
        ev = make_evaluator(m)
        clauses = uc.cover_requirements(m)
        cov = uc.compute_cover(clauses, len(ev.variable_bounds[0]))
        assert cov is not None
        assert uc.cover_is_valid(clauses, set(cov.columns))
        assert _affine_once_fixed(m, ev, set(cov.columns))
        # The instrument is not a rubber stamp: fixing nothing is not affine.
        assert not _affine_once_fixed(m, ev, set())

    @pytest.mark.parametrize("build", SMALL_MODELS, ids=lambda f: f.__name__)
    def test_cover_is_minimum_by_enumeration(self, build):
        m = build()
        ev = make_evaluator(m)
        n = len(ev.variable_bounds[0])
        cov = uc.compute_cover(uc.cover_requirements(m), n)
        assert cov is not None
        checked = 0
        for k in range(len(cov.columns)):
            for subset in itertools.combinations(range(n), k):
                checked += 1
                assert not _affine_once_fixed(m, ev, set(subset)), (
                    f"{set(subset)} (size {k}) is a smaller valid cover than {set(cov.columns)}"
                )
        assert checked > 0

    def test_known_cover_sizes(self):
        sizes = {}
        for build in SMALL_MODELS:
            m = build()
            n = len(make_evaluator(m).variable_bounds[0])
            sizes[build.__name__] = len(uc.compute_cover(uc.cover_requirements(m), n).columns)
        # toy: x (x*y and x^2) and w (exp); chain: two of four; sums: {x,y} or
        # {x,z} for the product of sums, plus u or v for the objective.
        assert sizes == {"_toy": 2, "_bilinear_chain": 2, "_sum_products": 3}

    def test_free_cost_prefers_fixed_columns(self):
        """A column with ``lb == ub`` costs nothing: x*y with y fixed covers by y."""
        m = dm.Model("uc_cost")
        x = m.continuous("x", lb=0, ub=2)
        y = m.continuous("y", lb=1, ub=1)
        m.subject_to(x * y <= 1)
        m.minimize(-x)
        cl = uc.cover_requirements(m)
        cov = uc.compute_cover(cl, 2, free_cost=np.array([1.0, 0.0]))
        assert cov.columns == frozenset({1})

    def test_affine_model_has_no_clause(self):
        m = dm.Model("uc_lin")
        x = m.continuous("x", lb=0, ub=2)
        y = m.integer("y", lb=0, ub=3)
        m.subject_to(2 * x + 3 * y <= 7)
        m.subject_to(-(x - y) / 2.0 <= 1)
        m.minimize(-x - y)
        assert uc.cover_requirements(m) == []

    def test_sub_mip_is_the_exact_restriction(self):
        """At the sub-MIP point the model's rows equal their linearisation: the
        sub-MIP's row activities are the model's, not an approximation."""
        m = _toy()
        ev = make_evaluator(m)
        lb, ub = (np.asarray(v, dtype=float) for v in ev.variable_bounds)
        cov = uc.compute_cover(uc.cover_requirements(m), 4)
        x_fix = np.array([1.5, 0.0, 0.0, 1.0])
        out = uc.solve_sub_mip(
            ev, m, x_fix, cov.columns, lb=lb, ub=ub, is_int=np.array([0, 0, 0, 1], bool)
        )
        assert out.x is not None
        assert out.x[0] == 1.5 and out.x[3] == 1.0  # the cover stayed fixed
        assert verify_point(m, out.x).ok
        # y <= 4/1.5 is tight at the sub-MIP optimum (maximise y).
        assert out.x[1] == pytest.approx(4 / 1.5)


# ------------------------------------------------------------------ public API
class TestPublic:
    def test_finds_a_verified_point(self):
        r = heuristics.undercover(_toy())
        assert r.status == "found" and r.verified
        assert r.stats["cover_size"] == 2
        assert r.stats["point"] in ("post_nlp", "sub_mip")
        assert verify_point(_toy(), r.x_flat).ok

    def test_post_nlp_off_returns_the_sub_mip_point(self):
        r = heuristics.undercover(_toy(), post_nlp=False)
        assert r.status == "found" and r.stats["point"] == "sub_mip"
        assert "post_nlp_objective" not in r.stats

    def test_incumbent_is_the_second_fixing_alternative(self):
        """The start fixes x = 1, where the sub-MIP is LP-infeasible but interval
        FBBT cannot tell: y + z, z + w, y + w >= 1 and x*y + z + w <= 1.4 over
        [0, 1] tighten no range, yet summing the first three gives y + z + w >= 1.5.
        The incumbent's x = 0 is the second alternative and works (``x**2`` puts x
        alone in the cover)."""
        m = dm.Model("uc_alt")
        x = m.continuous("x", lb=0, ub=3)
        y = m.continuous("y", lb=0, ub=1)
        z = m.continuous("z", lb=0, ub=1)
        w = m.continuous("w", lb=0, ub=1)
        m.subject_to(y + z >= 1)
        m.subject_to(z + w >= 1)
        m.subject_to(y + w >= 1)
        m.subject_to(x * y + z + w <= 1.4)
        m.subject_to(x**2 <= 9)
        m.minimize(-y)
        start = {"x": 1.0, "y": 0.5, "z": 0.5, "w": 0.5}
        # The legacy alternatives only: the #2492 LP reference would come first.
        r = heuristics.undercover(
            m,
            start=start,
            incumbent={"x": 0.0, "y": 1.0, "z": 0.7, "w": 0.7},
            lp_reference="off",
        )
        assert r.status == "found" and r.stats["fixing"] == "incumbent", r.stats
        first = r.stats["sub_mips"][0]
        assert first["fixing"] != "incumbent" and first["values_changed"] == 0
        assert "INFEASIBLE" in first["status"].upper()
        r0 = heuristics.undercover(m, start=start, lp_reference="off")
        assert r0.status == "not_found"

    def test_propagation_moves_a_refuted_fixing(self):
        """x1 + x2 + x3 == 2 over binaries with every x_i * v product: the cover
        is the binaries, and rounding the relaxation's (2/3, 2/3, 2/3) gives
        (1, 1, 1), which breaks the row. Fix-and-propagate fixes x1 = x2 = 1, after
        which FBBT forces x3 = 0 and the rounded value is never used."""
        m = dm.Model("uc_prop")
        xs = [m.binary(f"b{i}") for i in range(3)]
        v = m.continuous("v", lb=0, ub=5)
        m.subject_to(xs[0] + xs[1] + xs[2] == 2)
        m.subject_to(xs[0] * v + xs[1] * v + xs[2] * v <= 6)
        m.minimize(-v)
        ev = make_evaluator(m)
        lb, ub = (np.asarray(t, dtype=float) for t in ev.variable_bounds)
        ref = np.array([2 / 3, 2 / 3, 2 / 3, 1.0])
        is_int = np.array([True, True, True, False])
        cover = frozenset({0, 1, 2})
        fx = uc.fix_and_propagate(m, ref, cover, lb=lb, ub=ub, is_int=is_int)
        assert isinstance(fx, uc.Fixing) and fx.propagated
        assert fx.x[:3].tolist() == [1.0, 1.0, 0.0]
        # Without propagation the rounded fixing is refuted by the dead row.
        bare = uc.solve_sub_mip(ev, m, ref, cover, lb=lb, ub=ub, is_int=is_int)
        assert bare.x is None and bare.status.endswith("violated by the fixing")
        r = heuristics.undercover(m, start={"b0": 2 / 3, "b1": 2 / 3, "b2": 2 / 3, "v": 1.0})
        assert r.status == "found" and r.objective == pytest.approx(-3.0)

    def test_all_fixed_cover_returns_the_fixed_point(self):
        """Every column in the cover (a pure integer nonlinear model): the
        propagated fixing is the candidate, as SCIP checks it."""
        m = dm.Model("uc_allint")
        a = m.integer("a", lb=0, ub=4)
        b = m.integer("b", lb=0, ub=4)
        m.subject_to(a**2 + b**2 <= 13)
        m.subject_to(a + b >= 3)
        m.minimize(-a * b)
        r = heuristics.undercover(m, start={"a": 2.2, "b": 2.6})
        assert r.status == "found" and r.verified
        assert r.stats["sub_mips"][0]["status"] == "fixed point"

    def test_unknown_option_raises(self):
        with pytest.raises(TypeError, match="unknown options"):
            heuristics.undercover(_toy(), polish=True)

    def test_registered(self):
        assert heuristics.available()["undercover"] is heuristics.undercover

    def test_milp_declines(self):
        m = dm.Model("uc_milp")
        x = m.continuous("x", lb=0, ub=2)
        y = m.integer("y", lb=0, ub=3)
        m.subject_to(x + y <= 3)
        m.minimize(-x - y)
        r = heuristics.undercover(m, start={"x": 0.0, "y": 0.0})
        assert r.status == "declined" and "MILP" in r.reason


# ------------------------------------------------------------------ layer 1
class TestAdversarial:
    def test_a_lying_sub_mip_never_reaches_the_caller(self, monkeypatch):
        """The engine returns a point violating x*y <= 4: verification refuses it."""
        import discopt.solvers.milp_simplex as ms

        real = ms.solve_milp
        calls = {"n": 0}

        def liar(c, **kw):
            res = real(c, **kw)
            if len(c) == 2 and kw.get("A_eq") is None:  # the toy's sub-MIP over (y, z)
                calls["n"] += 1
                res.x = np.array([4.0, 10.0])[: len(c)]  # y = 4, z = 10: rows broken
            return res

        monkeypatch.setattr(ms, "solve_milp", liar)
        # The seam's engine list (#2492): the liar whichever engine the switch names.
        import discopt._relax.undercover as uc

        monkeypatch.setattr(uc, "_sub_mip_solvers", lambda: (("liar", liar),))
        r = heuristics.undercover(_toy(), post_nlp=False)
        assert calls["n"] >= 1
        assert r.status != "found"
        assert not r.verified

    def test_non_algebraic_row_declines(self):
        m = dm.Model("uc_sos")
        x = m.continuous("x", lb=0, ub=2)
        y = m.continuous("y", lb=0, ub=2)
        m.subject_to(x * y <= 1)
        m.sos1([x, y])
        m.minimize(-x - y)
        with pytest.raises(ValueError, match="non-algebraic"):
            uc.cover_requirements(m)
        r = heuristics.undercover(m, start={"x": 0.0, "y": 0.0})
        assert r.status == "declined" and "non-algebraic" in r.reason

    def test_unknown_expression_type_is_refused_not_called_affine(self):
        class Opaque(Expression):
            pass

        m = _toy()
        with pytest.raises(TypeError, match="refusing to call it affine"):
            uc._expression_requirements(Opaque(), m, [])

    def test_non_finite_reference_is_skipped(self):
        m = _toy()
        ev = make_evaluator(m)
        out = uc.run_undercover(
            m, ev, [("nan", np.full(4, np.nan))], post_nlp=False, lp_reference=False
        )
        assert out.candidates == [] and out.stats["sub_mips"] == []

    def test_wrong_length_reference_is_skipped(self):
        m = _toy()
        ev = make_evaluator(m)
        out = uc.run_undercover(m, ev, [("short", np.zeros(2))], post_nlp=False)
        assert out.candidates == []

    def test_non_cover_from_the_engine_is_loud(self, monkeypatch):
        import discopt.solvers.milp_simplex as ms

        real = ms.solve_milp

        def zero(c, **kw):
            res = real(c, **kw)
            res.x = np.zeros(len(c))
            return res

        monkeypatch.setattr(ms, "solve_milp", zero)
        with pytest.raises(RuntimeError, match="non-cover"):
            uc.compute_cover(uc.cover_requirements(_bilinear_chain()), 4)


# ------------------------------------------------------------------ regression + solve
_CORPUS = __import__("pathlib").Path(__file__).parent / "data" / "minlplib_nl"


class TestRegression:
    @pytest.mark.parametrize("name", ["tspn05", "nvs13"])
    def test_corpus_instance_found(self, name):
        """tspn05: the rounded relaxation breaks the degree rows, which only the
        binaries in the cover reach; without fix-and-propagate the alternative
        failed ("4 row(s) violated by the fixing"). nvs13: every column is in the
        cover; it used to decline."""
        from discopt.modeling import from_nl

        m = from_nl(str(_CORPUS / f"{name}.nl"))
        r = heuristics.undercover(m, time_limit=30, deterministic=True)
        assert r.status == "found" and r.verified, r.reason


class TestInSolve:
    def _model(self):
        from discopt.modeling import from_nl

        return from_nl(str(_CORPUS / "tspn05.nl"))

    @pytest.mark.usefixtures("python_routes")
    def test_default_on(self):
        """Graduated on its §5 panel: a plain solve calls it and attributes it."""
        r = self._model().solve(time_limit=30, max_nodes=5)
        h = (r.solver_stats or {}).get("heuristics", {}).get("undercover")
        assert h is not None and h["calls"] >= 1

    def test_off_opts_out(self):
        r = self._model().solve(time_limit=30, max_nodes=5, heuristics={"undercover": False})
        h = (r.solver_stats or {}).get("heuristics") or {}
        # The ledger is there and recorded the seed stage's other heuristics, so
        # the absence below is a real "not called", not a missing ledger (§6).
        assert "incumbent_source" in h and "linear_shift_repair" in h, sorted(h)
        assert "undercover" not in h

    def test_on_is_called_and_attributed(self):
        r = self._model().solve(time_limit=30, max_nodes=5, heuristics={"undercover": True})
        h = (r.solver_stats or {}).get("heuristics", {}).get("undercover")
        assert h is not None and h["calls"] >= 1 and h["found"] >= 1
        assert h["offered"] >= 1 and h["rejected"] == 0
