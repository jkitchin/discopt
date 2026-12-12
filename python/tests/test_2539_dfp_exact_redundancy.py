"""#2539: AMP certified a false optimum through the in-house MILP engine.

The fixture is one AMP master MILP (276 rows, 116 columns, 33 integer) from a
perturbation of the issue's model. Its true optimum is -1731.2083 (HiGHS, and the
unscaled Rust solve). After ``equilibrate_relaxation_lp`` the Rust MILP solve
returned "optimal" -1159.77 before the fix.

Measured chain: dual-fix probing in presolve flagged rows redundant with HiGHS's
tolerant test (``activitymax - up <= feastol``), dual-fixed their columns, and kept
the rows. The optimum's integer assignment then violated kept rows by up to 3.8e-6
in the reduced problem; exact node cuts removed it and a valid Farkas ray pruned
the subtree that held it. The fix makes the redundancy test exact (Rust unit test
``dual_fix_probing_redundancy_is_exact``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from discopt._relax import milp_relaxation as mr
from discopt.solvers.milp_simplex import solve_milp

FIXTURE = Path(__file__).parent / "data" / "issue_2539" / "amp_master.npz"
TRUE_OPT = -1731.2083  # HiGHS on the unscaled master; the unscaled Rust solve agrees
WRONG_OPT = -1159.77  # the pre-fix certified value on the equilibrated master


def _load():
    d = np.load(FIXTURE)
    A = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    bounds = [(float(lo), float(hi)) for lo, hi in d["bounds"]]
    return d["c"], A, d["b"], bounds, d["integrality"]


@pytest.mark.parametrize("equilibrate", [False, True])
def test_amp_master_optimum(equilibrate):
    c, A, b, bounds, ig = _load()
    assert A.shape == (276, 116) and int(np.sum(ig)) > 0
    if equilibrate:
        logging.disable(logging.WARNING)
        try:
            c, A, b, bounds, _ = mr.equilibrate_relaxation_lp(c, A, b, bounds, ig)
        finally:
            logging.disable(logging.NOTSET)
    r = solve_milp(c=c, A_ub=A, b_ub=b, bounds=bounds, integrality=ig)
    assert getattr(r.status, "value", r.status) == "optimal", r.status
    # Min sense: a certified objective above the true optimum is a false certificate.
    assert r.objective == pytest.approx(TRUE_OPT, abs=1e-3), (
        f"objective {r.objective} (pre-fix scaled value was {WRONG_OPT})"
    )
