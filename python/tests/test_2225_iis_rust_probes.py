"""#2225: the Rust IIS engine on captured MIPcc27 probes.

Two fixes, each pinned on a probe captured from the IIS engine (``python -m
discopt.mipcc``) with the set it was solving:

* ``DISCOPT_MILP_PRESOLVE_FEASTOL`` (default 1e-6, HiGHS's ``primal_feastol`` for a MIP).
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
    env.pop("DISCOPT_MILP_PRESOLVE_FEASTOL", None)
    if feastol is not None:
        env["DISCOPT_MILP_PRESOLVE_FEASTOL"] = feastol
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
