"""#2225: the Rust IIS engine on captured MIPcc27 probes.

Two fixes, each pinned on a probe captured from the IIS engine (``python -m
discopt.mipcc``) with the set it was solving:

* ``DISCOPT_MILP_PRESOLVE_MIP_FEASTOL`` (default 1e-6, HiGHS's ``primal_feastol`` for a MIP).
  At the earlier 1e-9 the Rust MILP presolve called both sets infeasible; the
  presolve-off solve and HiGHS find them feasible, so the IIS engine's cross-check
  refuted the claim and restarted its filter with per-probe confirmation (on ``dell``,
  201 of 343 confirmations were refuted).
* ``DISCOPT_IIS_RUST_COMPACT`` (default on): a probe is solved on its own rows and
  columns, and its point is mapped back to the whole model.

The presolve tolerance is read once per process, so each setting runs in a subprocess.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

DATA = Path(__file__).parent / "data" / "iis_2225"

_SOLVE = r"""
import json, sys, numpy as np, scipy.sparse as sp
from discopt.solvers.milp_handle import MilpHandle
z = np.load(sys.argv[1])
A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
h = MilpHandle(np.zeros(A.shape[1]), A, z["row_lo"], z["row_hi"], z["col_lb"],
               z["col_ub"], z["is_int"].astype(bool))
r = h.solve(time_limit=120, presolve=True, presolve_infeasible_claim=True)
print(json.dumps({"status": r.status}))
"""


def _claim(npz: Path, feastol: str | None) -> str:
    env = dict(os.environ)
    env.pop("DISCOPT_MILP_PRESOLVE_MIP_FEASTOL", None)
    if feastol is not None:
        env["DISCOPT_MILP_PRESOLVE_MIP_FEASTOL"] = feastol
    out = subprocess.run(
        [sys.executable, "-c", _SOLVE, str(npz)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])["status"]


@pytest.mark.parametrize("name", ["dell_probe.npz", "kedron_probe.npz"])
def test_presolve_does_not_claim_a_feasible_probe_infeasible_2225(name):
    npz = DATA / name
    # ``dell`` still exercises the bug: the old tolerance makes the false claim. ``kedron``
    # did until #2948, where presolve began to allow for the rounding of integer rows with
    # large bounds; now neither tolerance claims it.
    old = _claim(npz, "1e-9")
    if name.startswith("dell"):
        assert old == "infeasible"
    else:
        assert old in ("optimal", "feasible")
    assert _claim(npz, None) in ("optimal", "feasible")


def _backend(npz: Path):
    from discopt._iis_backend import RustBackend

    z = np.load(npz)
    A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    b = RustBackend(A, z["row_lo"], z["row_hi"], z["col_lb"], z["col_ub"], z["is_int"])
    b.configure(z["row_lo"], z["row_hi"], z["col_lb"], z["col_ub"], z["is_int"])
    return b, A, z


def test_compacted_probe_maps_its_point_back_2225(monkeypatch):
    import time

    from discopt._iis_backend import OPTIMAL

    monkeypatch.setenv("DISCOPT_IIS_RUST_COMPACT", "1")
    b, A, z = _backend(DATA / "dell_probe.npz")
    # The probe leaves rows free, so it is compacted.
    xc = b._compact()
    assert xc is not None and int(xc[1].sum()) < A.shape[1]
    assert b.run("off", time.perf_counter() + 120) == OPTIMAL
    x = b.point()
    assert x.shape == (A.shape[1],)
    act = (z["row_lo"] > -1e20) | (z["row_hi"] < 1e20)
    ax = A @ x
    lo, hi = z["row_lo"][act], z["row_hi"][act]
    viol = np.maximum(lo - ax[act], ax[act] - hi)
    # The driver's row tolerance is relative to the side (measured: 1.2e-4 on a side
    # of 233.3, the same point with compaction off).
    scale = 1.0 + np.where(lo > -1e20, np.abs(lo), 0.0) + np.where(hi < 1e20, np.abs(hi), 0.0)
    assert (viol / scale).max() <= 1e-6
    assert np.all(x >= z["col_lb"] - 1e-6) and np.all(x <= z["col_ub"] + 1e-6)
    ints = z["is_int"].astype(bool)
    assert np.abs(x[ints] - np.round(x[ints])).max() <= 1e-5


def test_compaction_opt_out_solves_the_whole_model_2225(monkeypatch):
    monkeypatch.setenv("DISCOPT_IIS_RUST_COMPACT", "0")
    b, _, _ = _backend(DATA / "dell_probe.npz")
    assert b._compact_on is False
    monkeypatch.setenv("DISCOPT_IIS_RUST_COMPACT", "2")
    with pytest.raises(ValueError, match="DISCOPT_IIS_RUST_COMPACT"):
        _backend(DATA / "dell_probe.npz")


def _two_row_arrays():
    # x <= 0, x >= 1 (the IIS), and a redundant row x <= 5; x continuous in [-10, 10].
    A = sp.csr_matrix(np.array([[1.0], [1.0], [1.0]]))
    return (
        A,
        np.array([-1e20, 1.0, -1e20]),
        np.array([0.0, 1e20, 5.0]),
        {0: np.array([0]), 1: np.array([1]), 2: np.array([2])},
        np.array([-10.0]),
        np.array([10.0]),
        np.array([False]),
    )


@pytest.mark.parametrize("engine", ["rust", "highs"])
def test_anytime_answer_with_a_certificate_per_element_is_complete_2225(engine):
    """An incomplete (anytime) answer whose every element gets a checked certificate
    is irreducible: the post-pass reports it complete. Before #2225 it stayed
    incomplete (MIPcc27 kedron: the Rust engine's 12-element answer, 12 certificates,
    the size HiGHS's complete filter reaches). A set with a redundant element gets no
    certificate for it and stays incomplete."""
    import time

    from discopt._iis_milp import MilpIIS, _polish

    if engine == "highs":
        pytest.importorskip("highspy")
    kw = dict(cert_tol=1e-6, time_limit=30.0, engine=engine)
    iis = MilpIIS(
        constraints=[0, 1], bounds=[], integrality=[], complete=False, proven_irreducible=False
    )
    out = _polish(_two_row_arrays(), iis, deadline=time.perf_counter() + 30.0, **kw)
    assert len(out.certificates) == 2
    assert out.complete and out.completed_by_certificates and out.proven_irreducible

    loose = MilpIIS(
        constraints=[0, 1, 2], bounds=[], integrality=[], complete=False, proven_irreducible=False
    )
    out = _polish(_two_row_arrays(), loose, deadline=time.perf_counter() + 30.0, **kw)
    assert not out.complete and not out.completed_by_certificates


def _probe_engine(npz: Path):
    from discopt._iis_milp import _Engine

    z = np.load(npz)
    A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    m, n = A.shape
    groups = {i: np.array([i]) for i in range(m)}
    eng = _Engine(
        A,
        z["row_lo"],
        z["row_hi"],
        z["col_lb"],
        z["col_ub"],
        z["is_int"],
        groups,
        60.0,
        True,
        engine="rust",
    )
    cons = {i for i in range(m) if z["row_lo"][i] > -1e20 or z["row_hi"][i] < 1e20}
    bounds = {(j, "lower") for j in range(n) if z["col_lb"][j] > -1e20}
    bounds |= {(j, "upper") for j in range(n) if z["col_ub"][j] < 1e20}
    ints = {j for j in range(n) if z["is_int"][j]}
    return eng, cons, bounds, ints


_ENGINE_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
from test_2225_iis_rust_probes import _probe_engine
from pathlib import Path
eng, cons, bounds, ints = _probe_engine(Path(sys.argv[1]))
eng._configure(cons, bounds, ints)
out = {"choose": eng._solve("choose"), "off": eng._solve("off")}
out["plain"] = list(eng._probe_plain(cons, bounds, ints))
out["retries"] = eng.n_off_retries
print(json.dumps(out))
"""


def _engine_probe(name: str, **env_set: str) -> dict:
    env = dict(os.environ)
    env.pop("DISCOPT_MILP_CLAIM_UNDECIDED_FALLBACK", None)
    env.update(env_set)
    out = subprocess.run(
        [sys.executable, "-c", _ENGINE_PROBE, str(DATA / name), str(Path(__file__).parent)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_undecided_presolve_on_probe_is_decided_presolve_off_2225():
    """A MIPcc27 ``dell`` probe (infeasible: HiGHS, presolve on or off) on which the
    Rust presolve-on search stops undecided (``OTHER``): its reduced problem's node
    LPs have no exact Farkas certificate (free columns whose float rank is 15 and exact
    rank 16). Before #2225 the probe answered "undecided" after about 10 s; the engine
    now re-solves it presolve-off, which proves it infeasible. Shown with the #2720
    claim fallback opted out, which decides the presolve-on solve itself (next test)."""
    r = _engine_probe("dell_uncertifiable_probe.npz", DISCOPT_MILP_CLAIM_UNDECIDED_FALLBACK="0")
    # The fixture still shows the situation: presolve-on undecided, presolve-off decides.
    assert r["choose"] == "other"
    assert r["off"] == "infeasible"
    assert r["plain"] == [True, None]
    assert r["retries"] == 1


def test_claim_fallback_decides_the_presolve_on_solve_2720():
    """The same ``dell`` probe by default: the claim-mode reduced search stops at its
    first unresolved node and the original problem is solved instead, so the
    presolve-on solve answers ``infeasible`` itself and no presolve-off retry is needed
    (the engine's final confirmation requires both configurations)."""
    r = _engine_probe("dell_uncertifiable_probe.npz")
    assert r["choose"] == "infeasible"
    assert r["off"] == "infeasible"
    assert r["plain"] == [True, None]
    assert r["retries"] == 0


# --- #2225 round 3: hole10, misc05inf, vertex cover ------------------------------------
#
# Each probe is solved in a subprocess with ``DISCOPT_PROFILE=1`` (the counters are
# armed at import) and the switches under test set in its environment. The counters
# are the observable: each test shows the mechanism firing on the default and not on
# its opt-out, under a node cap so the run is short and deterministic.

_PROBE = r"""
import json, sys, time, numpy as np, scipy.sparse as sp
from discopt import _rust
from discopt._iis_backend import make_backend
z = np.load(sys.argv[1])
A = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
b = make_backend("rust", A, z["row_lo"], z["row_hi"], z["col_lb"], z["col_ub"], z["is_int"])
b.configure(z["row_lo"], z["row_hi"], z["col_lb"], z["col_ub"], z["is_int"])
st = b.run(sys.argv[2], time.perf_counter() + 120, max_nodes=int(sys.argv[3]))
print(json.dumps({"status": st, "nodes": b.last_nodes(), "ctr": _rust.profile_counters_py()}))
"""


def _probe(name: str, mode: str, max_nodes: int, **env_set: str) -> dict:
    env = dict(os.environ, DISCOPT_PROFILE="1", DISCOPT_PROFILE_QUIET="1")
    for k in list(env):
        if k in (
            "DISCOPT_MILP_ORBITOPE",
            "DISCOPT_MILP_SYM_ROOT_SYMMETRIZE",
            "DISCOPT_FARKAS_FLOAT_CERT",
            "DISCOPT_MILP_COMPLETION_WARM",
            "DISCOPT_HEUR_SKIP_DRIVE_OUT",
            "DISCOPT_FARKAS_EXPORT_CERTIFIED",
            "DISCOPT_SYM_DEEP_FIND",
            "DISCOPT_FARKAS_FRACTION_FREE",
            "DISCOPT_MILP_CLAIM_UNDECIDED_FALLBACK",
            "DISCOPT_SUBMIP_TRUST_LP_INFEASIBLE",
        ):
            env.pop(k)
    env.update(env_set)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(DATA / name), mode, str(max_nodes)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_roundoff_no_longer_breaks_the_orbits_of_a_presolve_off_probe_2225():
    """hole10, presolve off: propagation left an orbit's bounds a few ulps apart, every
    generator was dropped as symmetry-broken and orbital fixing never fired (the probe
    ran 59k nodes undecided at 60 s). The root box is now made exactly symmetric."""
    # No symmetry switch is pinned: since #2720 the branching-order methods are the
    # default again (with the static orbitope on, every counter below read 0).
    on = _probe("hole10_off_probe.npz", "off", 300)
    off = _probe("hole10_off_probe.npz", "off", 300, DISCOPT_MILP_SYM_ROOT_SYMMETRIZE="0")
    assert on["ctr"]["MilpSymOrbRootSymmetrized"] > 0
    assert on["ctr"]["MilpSymOrbBrokenCols"] == 0
    assert on["ctr"]["MilpSymOrbFixings"] > 0
    assert off["ctr"]["MilpSymOrbBrokenCols"] > 0
    assert off["ctr"]["MilpSymOrbFixings"] == 0


def test_row_form_exact_farkas_agrees_with_the_column_form_2225():
    """misc05inf: the exact final Farkas inequality by rows, checked against the column
    form on every call (``check`` panics on a disagreement), with the same search."""
    # This probe's refused rays are all in heuristic sub-MIPs, which since #2720 take the
    # float verdict before the exact test runs; opted out so the row form is exercised.
    keep = {"DISCOPT_SUBMIP_TRUST_LP_INFEASIBLE": "0"}
    chk = _probe(
        "misc05inf_exact_farkas_probe.npz",
        "choose",
        400,
        DISCOPT_FARKAS_FLOAT_CERT="check",
        **keep,
    )
    col = _probe(
        "misc05inf_exact_farkas_probe.npz", "choose", 400, DISCOPT_FARKAS_FLOAT_CERT="0", **keep
    )
    assert chk["ctr"]["FarkasRowFormCertified"] > 0
    assert chk["ctr"]["FarkasRowFormRefused"] > 0
    assert col["ctr"]["FarkasRowFormCertified"] == 0
    # Bound-neutral: the same verdict, nodes and exact rescues either way.
    assert (chk["status"], chk["nodes"]) == (col["status"], col["nodes"])
    assert chk["ctr"]["FarkasExactRescue"] == col["ctr"]["FarkasExactRescue"]


def test_fraction_free_exact_check_is_bound_neutral_2720():
    """#2720, misc05inf: the exact Farkas check's elimination and reduced costs on the
    fraction-free route (``DISCOPT_FARKAS_FRACTION_FREE``) are the rational reference's
    values in another representation. ``check`` runs the reference beside it on every
    solve and every exact reduced cost and panics on a disagreement; the search, its
    exact rescues and the rays it exports are those of ``=0``. The fraction-free
    elimination serves the legacy pivots only (#2722's Markowitz pivots stay rational),
    so both arms pin them with ``DISCOPT_FARKAS_SMALL_CORRECTION=0``."""
    legacy = {"DISCOPT_FARKAS_SMALL_CORRECTION": "0"}
    chk = _probe(
        "misc05inf_exact_farkas_probe.npz",
        "choose",
        400,
        DISCOPT_FARKAS_FRACTION_FREE="check",
        **legacy,
    )
    ref = _probe(
        "misc05inf_exact_farkas_probe.npz",
        "choose",
        400,
        DISCOPT_FARKAS_FRACTION_FREE="0",
        **legacy,
    )
    assert chk["ctr"]["FarkasFfAttempt"] > 0
    assert chk["ctr"]["FarkasFfSolve"] > 0
    assert ref["ctr"]["FarkasFfSolve"] == 0
    assert chk["ctr"]["FarkasFfOverCap"] == 0
    assert ref["ctr"]["FarkasFfAttempt"] == 0
    assert (chk["status"], chk["nodes"]) == (ref["status"], ref["nodes"])
    for k in ("FarkasExactAttempt", "FarkasExactRescue", "FarkasExactRayExported"):
        assert chk["ctr"][k] == ref["ctr"][k] > 0, k


def test_heuristic_completion_lps_are_warm_and_take_the_dual_verdict_2225():
    """vertex cover: the feasibility pump's linesearch solved every completion LP cold and
    re-solved each uncertified infeasible one with the cold primal (430,566 phase-1
    pivots, 14 s, measured with ``DISCOPT_MILP_COMPLETION_WARM=0
    DISCOPT_HEUR_SKIP_DRIVE_OUT=0``). HiGHS starts them from the first root basis and
    takes its dual simplex's verdict: 4,769 pivots, 2.3 s, same 136 nodes."""
    # #2720: a zero-objective probe now skips the root heuristics, the feasibility pump
    # included; pinned off so the probe still runs the completion LPs this test is about.
    on = _probe(
        "vertexcover_heuristic_lp_probe.npz",
        "choose",
        100_000,
        DISCOPT_MILP_FEASIBILITY_SEARCH_FIRST="0",
    )
    assert on["ctr"]["FixCompleteWarm"] > 0
    assert on["ctr"]["HeurDualUncertifiedKept"] > 0
    assert on["ctr"]["Phase1Pivots"] < 50_000
    assert on["status"] == "infeasible"


def test_exact_farkas_exports_the_ray_it_proved_2225():
    """jjliu_clique, presolve off (128 rows, 283 columns, 37 binaries, 132 free columns):
    the exact Farkas rung certified a corrected ray while the simplex exported the
    candidate it started from, which the driver's own test then refused (one open
    column with a reduced cost of 1 to 4 on its open side). Each such node LP was
    re-solved twice over the tolerance-relaxed rows and left unresolved. The certified
    ray is now the one exported, and a system proved once is not proved again one
    frame up."""
    # The #2674 bundle's node-basis restore and DSE weight carry (both default ON since)
    # each move this search off the nodes whose rays the old export refused; pinned off
    # in both arms so the probe keeps the search it was captured on (measured 2026-12-21).
    keep = {"DISCOPT_HIGHS_NODE_BASIS": "0", "DISCOPT_LP_DUAL_DSE_CARRY": "0"}
    on = _probe("jjliu_clique_off_probe.npz", "off", 400)
    off = _probe(
        "jjliu_clique_off_probe.npz", "off", 400, DISCOPT_FARKAS_EXPORT_CERTIFIED="0", **keep
    )
    assert on["ctr"]["FarkasExactRayExported"] > 0
    assert on["ctr"]["FarkasExactProvedAgain"] > 0
    assert on["ctr"]["TolRobustRelaxedSolves"] == 0
    assert on["ctr"]["TolRobustSidedRefused"] == 0
    assert off["ctr"]["FarkasExactRayExported"] == 0
    assert off["ctr"]["FarkasExactProvedAgain"] == 0
    assert off["ctr"]["TolRobustSidedRefused"] > 0
    # One exact proof per infeasible node LP instead of two.
    assert on["ctr"]["FarkasExactAttempt"] < off["ctr"]["FarkasExactAttempt"]


def test_probe_with_corrected_rays_is_proved_infeasible_2225():
    """The same probe to the end: it came back undecided (``node_limit`` with no budget
    spent, 9,657 nodes, the unresolved leaves of the refused rays) where HiGHS proves
    it infeasible in 772 nodes; it is now proved infeasible (6,136 nodes)."""
    res = _probe("jjliu_clique_off_probe.npz", "off", 1_000_000)
    assert res["status"] == "infeasible"
    assert res["ctr"]["TolRobustSidedRefused"] == 0
    assert res["ctr"]["FarkasExactRayExported"] > 0


def test_generators_are_found_past_the_first_individualisation_2225():
    """The symmetry finder paired the cells left by ONE individualise-refine step and
    gave up when that pairing was no automorphism: no generator on the vertex-cover
    probe (9 tried) and 8 of 16 on the hole10 one, where HiGHS finds 16. It now keeps
    individualising until the pairing verifies (``DISCOPT_SYM_DEEP_FIND``, ``=0`` opts
    out); ``verify`` still decides every generator."""
    on = _probe("vertexcover_heuristic_lp_probe.npz", "choose", 100_000)
    off = _probe("vertexcover_heuristic_lp_probe.npz", "choose", 100_000, DISCOPT_SYM_DEEP_FIND="0")
    assert off["ctr"]["MilpSymLexTried"] > 0
    assert off["ctr"]["MilpSymLexGenerators"] == 0
    assert on["ctr"]["MilpSymOrbGenerators"] > 0
    assert on["status"] == off["status"] == "infeasible"
    assert on["nodes"] < off["nodes"]
    hole_on = _probe("hole10_off_probe.npz", "choose", 100_000)
    hole_off = _probe("hole10_off_probe.npz", "choose", 100_000, DISCOPT_SYM_DEEP_FIND="0")
    assert hole_on["ctr"]["MilpSymLexGenerators"] == hole_on["ctr"]["MilpSymLexTried"] > 0
    assert hole_off["ctr"]["MilpSymLexGenerators"] < hole_on["ctr"]["MilpSymLexGenerators"]
    assert hole_on["status"] == hole_off["status"] == "infeasible"


# --- #2720: misc05inf presolve-on probes left undecided ---------------------------------


def test_claim_mode_reduced_search_falls_back_to_the_original_2720():
    """misc05inf probe 342 of the MIPcc27 ICB run: presolve's aggregator leaves
    cancellation leftovers on free columns, so some reduced-problem node LPs are
    infeasible only inside the #2142 exact-test margin and cannot be certified. Under the
    infeasibility claim the reduced search used to stop ``node_limit`` with those nodes
    unresolved (status ``other``; 94 nodes on the 2026-12-21 tree), and the engine's
    two-route rule then left the IIS incomplete. The reduced search now stops at its
    first unresolved floor without an incumbent and the driver solves the original,
    which proves it.

    #2722: with the exact check's Markowitz pivots (``DISCOPT_FARKAS_SMALL_CORRECTION``,
    the default) those node LPs are certified and the reduced search proves the probe
    infeasible itself (14 nodes, fallback on or off), so the fallback arms run on the
    legacy pivots, where the unresolved nodes remain."""
    legacy = {"DISCOPT_FARKAS_SMALL_CORRECTION": "0"}
    on = _probe("misc05inf_claim_undecided_probe.npz", "choose", 100000, **legacy)
    off = _probe(
        "misc05inf_claim_undecided_probe.npz",
        "choose",
        100000,
        DISCOPT_MILP_CLAIM_UNDECIDED_FALLBACK="0",
        **legacy,
    )
    default = _probe(
        "misc05inf_claim_undecided_probe.npz",
        "choose",
        100000,
        DISCOPT_MILP_CLAIM_UNDECIDED_FALLBACK="0",
    )
    assert default["status"] == "infeasible"
    assert default["ctr"]["ClaimReducedUndecided"] == 0
    plain = _probe("misc05inf_claim_undecided_probe.npz", "off", 100000)
    assert on["ctr"]["ClaimReducedUndecided"] > 0
    assert on["status"] == "infeasible"
    assert off["ctr"]["ClaimReducedUndecided"] == 0
    assert off["status"] == "other"
    assert plain["status"] == "infeasible"


def test_sub_mip_takes_the_float_lp_infeasible_verdict_2720():
    """Same probe: a heuristic sub-MIP issues no certificate, so its node LPs take the
    float infeasible verdict instead of the exact Farkas rescue (``FarkasSubMipTrusted``).
    The opt-out runs the rescue; the probe's verdict is the same either way."""
    on = _probe("misc05inf_claim_undecided_probe.npz", "choose", 100000)
    off = _probe(
        "misc05inf_claim_undecided_probe.npz",
        "choose",
        100000,
        DISCOPT_SUBMIP_TRUST_LP_INFEASIBLE="0",
    )
    assert on["ctr"]["FarkasSubMipTrusted"] > 0
    assert off["ctr"].get("FarkasSubMipTrusted", 0) == 0
    assert on["status"] == off["status"] == "infeasible"
