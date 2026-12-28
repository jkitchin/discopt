"""Issue #902 — the native-kernel seed must enumerate GENERAL integers, not just 0/1.

The #764 seed enumerated ``itertools.product((0.0, 1.0), repeat=k)`` over ``free_int``,
a list filtered only by *span > 0.5* (i.e. "not pinned by presolve"). On the binary
models it was graduated against (tanksize: 9 integers, every box ``[0,0]``/``[0,1]``/
``[1,1]``) that is the right enumeration. On an all-general-integer model it pins every
variable to 0 or 1 regardless of its declared box, so on nvs17/19/24 (``[0, 200]``
integers) every candidate was a ``{0,1}`` corner point:

    nvs17 seed -312.6 (71.6% off)   nvs19 -315.0 (71.3% off)   nvs24 -292.6 (71.7% off)

and nvs19's -315.0 was *exactly* the incumbent the default-ON kernel reported after
9,303 nodes. The fix brackets each free integer's continuous-relaxation value instead.

These tests pin both halves of the contract:
  * the general-integer case is actually enumerated (the regression), and
  * the binary case is byte-for-byte the enumeration #764 graduated on (no collateral).
"""

import numpy as np
import pytest
from discopt import Model

_rust = pytest.importorskip("discopt._rust")
if not hasattr(_rust, "solve_spatial_tree_py"):
    pytest.skip("native spatial kernel binding not built", allow_module_level=True)

import discopt.solver as S  # noqa: E402

# --------------------------------------------------------------------------------
# _native_seed_bracket — the per-variable candidate set
# --------------------------------------------------------------------------------


# --------------------------------------------------------------------------------
# End-to-end: the seed on a general-integer model
# --------------------------------------------------------------------------------


def _wide_integer_model():
    """A general-integer model whose optimum is far from the ``{0,1}`` corner.

    Optimum 0 at ``(7, 12)``; the best point reachable with every variable pinned to 0
    or 1 is ``(1, 1)`` with objective ``36 + 121 = 157``. Synthetic and structural — the
    property under test is "the enumeration follows the box", which is a property of the
    variable class, not of any named instance (CLAUDE.md section 2).
    """
    m = Model()
    x = m.integer("x", lb=0, ub=20)
    y = m.integer("y", lb=0, ub=20)
    m.subject_to(x + y <= 30)
    m.minimize((x - 7) * (x - 7) + (y - 12) * (y - 12))
    return m


# --------------------------------------------------------------------------------
# The verification loop must not re-trace JAX per candidate
# --------------------------------------------------------------------------------


def test_verify_point_reuses_a_cached_evaluator(monkeypatch):
    """#902 profiling measured 697 JAX traces / 8.5 s inside a 12 s seed phase, because
    ``_native_kernel_verify_point`` built a fresh ``NLPEvaluator(model)`` per call — once
    per seed candidate. It now goes through ``cached_evaluator``.

    Asserted by construction count rather than by wall time: a timing assertion here
    would be a load-sensitive flake (CLAUDE.md section 9), while "how many evaluators
    did we build" is exactly the quantity that regressed.

    #75: counted on **both** backends. This probe used to hook only
    ``NLPEvaluator.__init__``; once the tape graduated to default ON that counter
    stayed at 0 and the ``after_first >= 1`` guard fired — the §6 guard doing its
    job, since a probe that counts constructions on the backend nobody is using
    would otherwise have reported "0 rebuilds" as a pass forever.
    """
    from discopt import _tape_nlp_evaluator as TE
    from discopt._relax import nlp_evaluator as NE

    m = _wide_integer_model()
    x_ok = np.array([7.0, 12.0])

    builds = {"n": 0}

    def _count(cls):
        real_init = cls.__init__

        def counting_init(self, *a, **kw):
            builds["n"] += 1
            return real_init(self, *a, **kw)

        monkeypatch.setattr(cls, "__init__", counting_init)

    _count(NE.NLPEvaluator)
    _count(TE.TapeNLPEvaluator)

    ok, _ = S._native_kernel_verify_point(m, x_ok)
    assert ok is True
    after_first = builds["n"]
    assert after_first >= 1, "probe never built an evaluator — it asserted nothing"

    for _ in range(25):
        assert S._native_kernel_verify_point(m, x_ok)[0] is True
    assert builds["n"] == after_first, (
        f"{builds['n'] - after_first} evaluator rebuilds across 25 repeat verifications "
        "— the seed's verification loop is re-tracing JAX again (issue #902)"
    )
