"""#2421: ``DISCOPT_KERNEL_SEED_ROOT_PROBE`` -- the kernel's root node runs once before
the seed phase, so the seed can stop when it has closed the gap to the root bound,
and never starts on a root LP that is infeasible.

Measured before the flag: otpop's first seed candidate (0.10 s) was already optimal
and the pure-continuous multistart spent 11.9 s more (kernel route 13.7 s, Python
tree 1.8 s); ex7_3_6's multistart spent 11.4 s on a model with no feasible point
before the kernel's root LP was infeasible in 0.0 s (19.1 s vs 7.0 s).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np

FLAG = "DISCOPT_KERNEL_SEED_ROOT_PROBE"


def _model():
    m = dm.Model("seed_probe")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    m.subject_to(dm.exp(x) + x * y >= 3)
    m.minimize(x * y + x)
    return m


def test_multistart_ends_when_stop_when_accepts():
    from discopt._relax.primal_heuristics import continuous_multistart
    from discopt.solvers import NLPResult, SolveStatus

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    calls: list = []

    def backend(ev, x0, options=None):
        calls.append(1)
        xs = np.array([0.3 + 0.1 / len(calls)])  # improves on every start
        return NLPResult(
            status=SolveStatus.OPTIMAL, x=xs, objective=float(ev.evaluate_objective(xs))
        )

    out = continuous_multistart(m, n_starts=8, backend=backend, stop_when=lambda xb: True)
    assert out is not None and len(calls) == 1
    calls.clear()
    out = continuous_multistart(m, n_starts=8, backend=backend)
    assert out is not None and len(calls) == 8
