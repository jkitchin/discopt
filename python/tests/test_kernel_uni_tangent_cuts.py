"""#2893 (MINLPLib gilbert): a separable convex objective over many atoms certifies at
the root.

This file tested ``DISCOPT_KERNEL_UNI_TANGENT_CUTS`` (tangent cuts of the native
spatial kernel's univariate atoms, ``crates/discopt-core/src/bnb/uni_tangent_cuts.rs``)
through ``Model.solve``. The Python entry to that kernel was removed in favour of the
``discopt-solver`` crate, so the flag's A/B arms went with it; the Rust unit tests in
that file still sample cut validity. The gilbert-shaped case stays as a default-path
check: measured on the crate, optimal at the root, bound 347.6402.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
from discopt import Model


def test_root_tangents_run_past_30_rounds_while_they_pay(monkeypatch):
    """#2893 (MINLPLib gilbert): a separable convex objective over many atoms needs more
    than the old flat cap of 30 root rounds; the kernel goes on while the bound rises.
    At a cap of 30 this root stops at 347.30 of 347.64, uncertified."""
    n = 300
    r = np.random.default_rng(0)
    c = r.uniform(-2, 2, n)
    row = r.uniform(0, 1, n)
    m = Model("sphere")
    x = m.continuous("x", shape=(n,), lb=-5, ub=5)
    m.minimize(
        dm.sum([float(abs(c[i]) + 0.2) * dm.exp(x[i]) + float(c[i]) * x[i] for i in range(n)])
    )
    m.subject_to(dm.sum([x[i] ** 2 for i in range(n)]) == float(n))
    m.subject_to(dm.sum([float(row[i]) * x[i] for i in range(n)]) >= 0.3 * n)
    res = m.solve(time_limit=60, max_nodes=1)
    assert res.gap_certified
    assert res.bound <= res.objective + 1e-6 * (1 + abs(res.objective))
    assert res.bound >= 347.6
