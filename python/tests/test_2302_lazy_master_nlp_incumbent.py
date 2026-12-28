"""#2302: the in-house LP/NLP-BB master never learned the fixed-NLP incumbent.

Its tree only knew the points its separator accepted, so after a veto whose fixed NLP
found a better incumbent it went on diving to integer points that incumbent had already
beaten: on the issue's gate-sizing model, 114 of the 119 points it offered had a master
objective at or above the running NLP incumbent (310 nodes, 119 fixed NLPs, against 36
and 7 on the HiGHS master). The separator now offers that incumbent to the tree
(``incumbent_callback`` / ``MilpLazyHook::incumbent_candidate``), which checks it against
its rows and re-separates it before adopting it.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from conftest import LP_DEVEX, rerun_with_env
from discopt.solvers import SolveStatus
from discopt.solvers.milp_simplex import solve_milp_with_lazy_cuts

#: The convex single tree on the in-house master, named explicitly: the automatic
#: convex-MINLP route that used to pick it is gone (the Rust solver answers instead).
_ROUTE = dict(solver="mip-nlp", mip_nlp_method="lp_nlp_bb", milp_solver="simplex")

# ── the driver hook ──────────────────────────────────────────────────────────


def _box_knapsack():
    # min -x0 - x1 over x integer in [0, 10]^2 with x0 + x1 <= 12.
    c = np.array([-1.0, -1.0])
    a_ub = sp.csr_matrix(np.array([[1.0, 1.0]]))
    return c, a_ub, np.array([12.0]), [(0.0, 10.0), (0.0, 10.0)], np.ones(2, dtype=np.int64)


@pytest.mark.smoke
def test_offered_incumbent_is_adopted_after_a_veto(monkeypatch):
    """A separator that vetoes ``x0 + x1 > 9`` (a lazy row) and offers the verified
    point (5, 4) gets it adopted, and the search still returns the true optimum 9."""
    monkeypatch.setenv("DISCOPT_MILP_LAZY_RESTARTS", "0")  # one tree, one counter set
    c, a_ub, b_ub, bounds, integ = _box_knapsack()
    offered = {"n": 0}

    def lazy(x):
        if x[0] + x[1] > 9.0 + 1e-9:
            return [(np.array([1.0, 1.0]), 9.0)]
        return []

    def offer():
        offered["n"] += 1
        return np.array([5.0, 4.0])

    r = solve_milp_with_lazy_cuts(
        c, a_ub, b_ub, None, None, bounds, integ, lazy_callback=lazy, incumbent_callback=offer
    )
    assert offered["n"] >= 1, "the driver never asked for an offer (CLAUDE.md §6)"
    assert r.callback_stats["incumbent_offers"] >= 1
    assert r.status == SolveStatus.OPTIMAL
    assert r.objective == pytest.approx(-9.0)


@pytest.mark.smoke
def test_an_infeasible_offer_is_never_adopted(monkeypatch):
    """An offer outside the rows is dropped by the driver's check; one the separator
    rejects is not adopted. Either way the answer is the true optimum."""
    monkeypatch.setenv("DISCOPT_MILP_LAZY_RESTARTS", "0")
    c, a_ub, b_ub, bounds, integ = _box_knapsack()
    seen: list[np.ndarray] = []

    def lazy(x):
        seen.append(np.asarray(x, dtype=float).copy())
        if x[0] + x[1] > 9.0 + 1e-9:
            return [(np.array([1.0, 1.0]), 9.0)]
        return []

    for bad in (np.array([10.0, 10.0]), np.array([6.0, 6.0])):
        seen.clear()
        r = solve_milp_with_lazy_cuts(
            c,
            a_ub,
            b_ub,
            None,
            None,
            bounds,
            integ,
            lazy_callback=lazy,
            incumbent_callback=lambda bad=bad: bad,
        )
        assert r.callback_stats["incumbent_offers"] >= 1
        assert r.status == SolveStatus.OPTIMAL
        assert r.objective == pytest.approx(-9.0)
        assert r.x[0] + r.x[1] <= 9.0 + 1e-6
    # (10, 10) violates x0 + x1 <= 12 and never reaches the separator. (6, 6) violates
    # the row x0 + x1 <= 9 the separator returned at the veto before the offer, and
    # since #2481 the driver screens every point against such rows before separating
    # it (a separator that reports only NEW rows would accept it): it never reaches the
    # separator either. Both offers were made (``incumbent_offers`` above).
    assert seen, "the separator never fired (CLAUDE.md section 6)"
    assert not any(np.allclose(p, [6.0, 6.0]) for p in seen)
    assert not any(np.allclose(p, [10.0, 10.0]) for p in seen)


def test_offer_of_the_wrong_length_raises():
    c, a_ub, b_ub, bounds, integ = _box_knapsack()

    def lazy(x):
        return [(np.array([1.0, 1.0]), 9.0)] if x[0] + x[1] > 9.0 + 1e-9 else []

    with pytest.raises(Exception, match="structural columns"):
        solve_milp_with_lazy_cuts(
            c,
            a_ub,
            b_ub,
            None,
            None,
            bounds,
            integ,
            lazy_callback=lazy,
            incumbent_callback=lambda: np.zeros(3),
        )


# ── the issue's model ─────────────────────────────────────────────────────────

_GATE = ["INV", "NAND2", "NOR2", "NAND2", "NOR2", "INV", "NAND2"]
_C_IN = {"INV": 3.0, "NAND2": 4.0, "NOR2": 5.0}
_C_PAR = {"INV": 3.0, "NAND2": 6.0, "NOR2": 6.0}
_A_UNIT = {"INV": 1.0, "NAND2": 1.5, "NOR2": 1.8}
_FANOUT = {0: [3], 1: [3, 4], 2: [4], 3: [5, 6], 4: [6], 5: [], 6: []}
_OUTPUTS = [5, 6]


def _gate_sizing(k_max: int = 5) -> dm.Model:
    """#2302's convex MINLP: log-form GP gate sizing, sizes restricted to 2**k."""
    r_drv, c_l, a_max, n_g = 4.0, 30.0, 40.0, len(_GATE)
    fanin = {i: [j for j in _FANOUT if i in _FANOUT[j]] for i in _FANOUT}

    def delay_terms(i):
        k = 0.69 * r_drv
        terms = [(k * _C_PAR[_GATE[i]], {})]
        terms += [(k * _C_IN[_GATE[j]], {f"x{j + 1}": 1, f"x{i + 1}": -1}) for j in _FANOUT[i]]
        if i in _OUTPUTS:
            terms.append((k * c_l, {f"x{i + 1}": -1}))
        return terms

    bounds = {
        **{f"x{i + 1}": (1.0, 32.0) for i in range(n_g)},
        **{f"t{i + 1}": (1.0, 1e4) for i in range(n_g)},
        "T": (1.0, 1e4),
    }
    rows = [[(1.0, {"T": 1})]]
    for i in range(n_g):
        d = delay_terms(i)
        tail = [[]] if not fanin[i] else [[(1.0, {f"t{j + 1}": 1})] for j in fanin[i]]
        for extra in tail:
            rows.append([(c, {**ex, f"t{i + 1}": -1}) for c, ex in d + extra])
    for i in _OUTPUTS:
        rows.append([(1.0, {f"t{i + 1}": 1, "T": -1})])
    rows.append([(_A_UNIT[_GATE[i]] / a_max, {f"x{i + 1}": 1}) for i in range(n_g)])

    names = list(bounds)
    m = dm.Model("gates_library")
    k = m.integer("k", shape=(n_g,), lb=0, ub=k_max)
    u = m.continuous(
        "u",
        shape=(len(names) - n_g,),
        lb=[math.log(bounds[v][0]) for v in names[n_g:]],
        ub=[math.log(bounds[v][1]) for v in names[n_g:]],
    )
    y = {v: (math.log(2.0) * k[j] if j < n_g else u[j - n_g]) for j, v in enumerate(names)}

    def aff(c, ex):
        return dm.sum([float(a) * y[v] for v, a in ex.items()]) + math.log(c) if ex else math.log(c)

    m.minimize(aff(*rows[0][0]))
    for terms in rows[1:]:
        z = [aff(c, ex) for c, ex in terms]
        m.subject_to(z[0] <= 0 if len(z) == 1 else dm.sum([dm.exp(t) for t in z]) <= 1)
    return m


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.usefixtures("lazy_tree")
def test_gate_sizing_master_prunes_on_the_nlp_incumbent(monkeypatch, request):
    """Certified T = 106.26 on the in-house master, with the offer adopted and far
    fewer fixed NLPs than the 119 the tree spent without it (13 measured).

    On Devex dual pricing everywhere: the NLP count is the master's pivot path.
    Measured 2026-12-02, offer on / off: Devex 8 / 63 fixed NLPs (0.79 / 2.71 s), DSE
    (the engine default since then) 53 / 143 (1.77 / 3.06 s), both certified at the
    same optimum. The master itself is pinned to Devex by default since #2415 (see
    ``test_gate_sizing_on_the_default_pricing``)."""
    if rerun_with_env(request, LP_DEVEX):
        return
    monkeypatch.delenv("DISCOPT_CONVEX_ROUTE_OA_MASTER", raising=False)
    monkeypatch.delenv("DISCOPT_OA_MASTER_NLP_INCUMBENT", raising=False)
    r = _gate_sizing().solve(**_ROUTE)
    assert r.status == "optimal" and r.gap_certified
    assert math.exp(r.objective) == pytest.approx(106.26, abs=5e-3)
    tr = r.mip_nlp_trace
    assert tr["milp_backend"] == "simplex"
    cs = tr["summary"]["callback_stats"]
    assert cs["nlp_incumbent_offer_wired"] is True
    assert cs["nlp_incumbent_adopted"] >= 1, cs
    assert tr["summary"]["nlp_subproblem_count"] <= 40


@pytest.mark.usefixtures("lazy_tree")
def test_gate_sizing_on_the_default_pricing(monkeypatch):
    """The same solve on the default path, unpinned: certified at the same optimum
    with the offer adopted, and the master on Devex pricing (#2415).

    With DSE the engine default (#2413) the master spent 53 fixed NLPs here (Devex:
    8), because pricing picks which optimal vertex of a degenerate master LP, and so
    which integer assignment, reaches the NLP. The master's pricing is now a per-seam
    choice (``DISCOPT_OA_MASTER_DUAL_PRICING``, default ``devex``). Measured
    2026-12-03: 8 fixed NLPs, the same as Devex everywhere.

    No fixed-NLP count is asserted, absolute or against DSE: on this instance the count
    is noise in the NLP solver's last digits, not a property of the pricing. Measured
    2026-12-16 on pounce main at 000315e, whose gh#1366 slack re-anchoring certifies
    one NLP an iteration earlier (point moved by ~1e-6, objective by 2e-8): Devex took
    17-22 fixed NLPs against 6-8 on pounce 0.20.0, and the ``<= 9`` bar this test had
    failed CI on every run. With every optimal NLP solution perturbed by +/-1e-7 (8
    seeds per arm), Devex took 67, 28, 18, 17, 14, 17, 20, 15 and DSE 18, 23, 21, 17,
    11, 14, 20, 15: Devex was below DSE on 1 seed of 8, and all 18 runs certified the
    same optimum. Whether Devex spends fewer fixed NLPs is a question for a
    multi-instance panel, not for one instance. What this test pins is that the
    default reaches the engine as Devex and that both pricings certify the optimum."""
    monkeypatch.delenv("DISCOPT_CONVEX_ROUTE_OA_MASTER", raising=False)
    monkeypatch.delenv("DISCOPT_OA_MASTER_NLP_INCUMBENT", raising=False)
    monkeypatch.delenv("DISCOPT_OA_MASTER_DUAL_PRICING", raising=False)
    # #2481: the bar measures pricing. The master's own heuristics (default ON) each
    # hand the separator a point, which is a fixed NLP: measured 2026-12-08, 6 fixed
    # NLPs with them off and 11 with them on (4 adopted NLP incumbents against 1),
    # both certified at 106.26. Pinned off so the count isolates the pricing effect.
    # Likewise the cut-LP fold under the lazy master (#2481, default ON) changes which
    # vertex, and so which assignment, reaches the NLP: measured 2026-12-08, 10 fixed
    # NLPs with it on, certified at 106.26. Pinned off for the same reason.
    monkeypatch.setenv("DISCOPT_MILP_LAZY_HEUR", "0")
    monkeypatch.setenv("DISCOPT_MILP_CUT_LP_LAZY", "0")
    # #2892: with a column per term of the separable rows, the rounds before the tree find
    # the optimum, so the tree has no NLP incumbent to adopt.
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_ROWS", "0")
    r = _gate_sizing().solve(**_ROUTE)
    n = 0
    assert r.status == "optimal" and r.gap_certified
    n += 1
    assert math.exp(r.objective) == pytest.approx(106.26, abs=5e-3)
    n += 1
    tr = r.mip_nlp_trace
    assert tr["milp_backend"] == "simplex"
    n += 1
    cs = tr["summary"]["callback_stats"]
    # The pin reached the engine (CLAUDE.md §6: prove the probe fired).
    assert cs["dual_pricing"] == "devex", cs
    n += 1
    assert cs["nlp_incumbent_adopted"] >= 1, cs
    n += 1
    # The engine default certifies the same optimum (no count: see the docstring).
    monkeypatch.setenv("DISCOPT_OA_MASTER_DUAL_PRICING", "default")
    ctl = _gate_sizing().solve(**_ROUTE)
    assert ctl.status == "optimal" and ctl.gap_certified
    n += 1
    assert math.exp(ctl.objective) == pytest.approx(106.26, abs=5e-3)
    n += 1
    ctl_cs = ctl.mip_nlp_trace["summary"]["callback_stats"]
    assert ctl_cs["dual_pricing"] != "devex", ctl_cs
    n += 1
    assert n == 8


@pytest.mark.usefixtures("lazy_tree")
def test_master_pricing_opt_out_follows_the_engine(monkeypatch):
    """``DISCOPT_OA_MASTER_DUAL_PRICING=default`` hands the master the engine's
    process-wide pricing (DSE since #2413): still certified at the same optimum,
    and the stats say no pin was sent. Measured 2026-12-03: 53 fixed NLPs."""
    monkeypatch.delenv("DISCOPT_CONVEX_ROUTE_OA_MASTER", raising=False)
    monkeypatch.delenv("DISCOPT_OA_MASTER_NLP_INCUMBENT", raising=False)
    monkeypatch.setenv("DISCOPT_OA_MASTER_DUAL_PRICING", "default")
    r = _gate_sizing().solve(**_ROUTE)
    assert r.status == "optimal" and r.gap_certified
    assert math.exp(r.objective) == pytest.approx(106.26, abs=5e-3)
    assert r.mip_nlp_trace["summary"]["callback_stats"]["dual_pricing"] == "default"


def test_master_pricing_refuses_unknown_values(monkeypatch):
    from discopt.solvers.oa import _oa_master_dual_pricing

    monkeypatch.delenv("DISCOPT_OA_MASTER_DUAL_PRICING", raising=False)
    assert _oa_master_dual_pricing() == "devex"
    monkeypatch.setenv("DISCOPT_OA_MASTER_DUAL_PRICING", "default")
    assert _oa_master_dual_pricing() is None
    monkeypatch.setenv("DISCOPT_OA_MASTER_DUAL_PRICING", "dse")
    with pytest.raises(ValueError, match="DISCOPT_OA_MASTER_DUAL_PRICING"):
        _oa_master_dual_pricing()


def test_lazy_entry_dual_pricing_is_validated_and_reported():
    """``dual_pricing=`` on the in-house lazy entry: each pin is reported in
    ``callback_stats`` and reaches the same optimum; an unknown name is refused on
    both sides of the binding, never defaulted."""
    c, a_ub, b_ub, bounds, integrality = _box_knapsack()
    seen = 0
    for pricing in (None, "devex", "dse"):
        r = solve_milp_with_lazy_cuts(
            c,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=bounds,
            integrality=integrality,
            lazy_callback=lambda x: None,
            dual_pricing=pricing,
        )
        assert r.status == SolveStatus.OPTIMAL
        assert r.objective == pytest.approx(-12.0)
        assert r.callback_stats["dual_pricing"] == (pricing or "default")
        seen += 1
    assert seen == 3
    with pytest.raises(ValueError, match="dual_pricing"):
        solve_milp_with_lazy_cuts(
            c,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=bounds,
            integrality=integrality,
            lazy_callback=lambda x: None,
            dual_pricing="steepest",
        )
    from discopt._rust import solve_milp_lazy_csc_py

    with pytest.raises(ValueError, match="dual_pricing"):
        solve_milp_lazy_csc_py(
            c=np.array([-1.0]),
            m=0,
            n=1,
            col_ptr=np.array([0, 0], dtype=np.int64),
            row_idx=np.array([], dtype=np.int64),
            vals=np.array([], dtype=np.float64),
            b=np.array([], dtype=np.float64),
            lb=np.array([0.0]),
            ub=np.array([1.0]),
            integer_cols=np.array([0], dtype=np.int64),
            n_struct=1,
            lazy_callback=lambda x: [],
            dual_pricing="steepest",
        )


def test_opt_out_wires_no_offer(monkeypatch):
    monkeypatch.delenv("DISCOPT_CONVEX_ROUTE_OA_MASTER", raising=False)
    monkeypatch.setenv("DISCOPT_OA_MASTER_NLP_INCUMBENT", "0")
    r = _gate_sizing().solve(**_ROUTE)
    assert r.status == "optimal" and r.gap_certified
    cs = r.mip_nlp_trace["summary"]["callback_stats"]
    assert cs["nlp_incumbent_offer_wired"] is False
    assert cs["nlp_incumbent_offered"] == 0
    assert cs.get("incumbent_offer_calls", 0) == 0


def test_gate_sizing_on_the_direct_rounds():
    """The same solve as the route runs it since #2895: plain MILP rounds, no lazy tree.
    The incumbent's value is what those rounds get as a cutoff, so few fixed NLPs are
    needed here too (4 measured; 15 on the lazy tree)."""
    r = _gate_sizing().solve(**_ROUTE)
    assert r.status == "optimal" and r.gap_certified
    assert math.exp(r.objective) == pytest.approx(106.26, abs=5e-3)
    summary = r.mip_nlp_trace["summary"]
    finish = summary["callback_stats"]["plain_finish"]
    assert finish["ran"] and finish["first_tree_nodes"] == 0 and finish["exit"] == "checkin"
    assert summary["nlp_subproblem_count"] <= 40
