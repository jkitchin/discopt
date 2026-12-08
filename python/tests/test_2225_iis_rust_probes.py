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
    # The fixture still exercises the bug: the old tolerance makes the false claim.
    assert _claim(npz, "1e-9") == "infeasible"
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


def test_undecided_presolve_on_probe_is_decided_presolve_off_2225():
    """A MIPcc27 ``dell`` probe (infeasible: HiGHS, presolve on or off) on which the
    Rust presolve-on search stops undecided (``OTHER``): its reduced problem's node
    LPs have no exact Farkas certificate (free columns whose float rank is 15 and exact
    rank 16). Before #2225 the probe answered "undecided" after about 10 s; the engine
    now re-solves it presolve-off, which proves it infeasible."""
    from discopt import _iis_backend as bk

    eng, cons, bounds, ints = _probe_engine(DATA / "dell_uncertifiable_probe.npz")
    eng._configure(cons, bounds, ints)
    # The fixture still shows the situation: presolve-on undecided, presolve-off decides.
    assert eng._solve("choose") == bk.OTHER
    assert eng._solve("off") == bk.INFEASIBLE
    assert eng._probe_plain(cons, bounds, ints) == (True, None)
    assert eng.n_off_retries == 1
