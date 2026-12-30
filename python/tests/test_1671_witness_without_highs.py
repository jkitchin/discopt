"""#1671 closed by the in-house engine: the HiGHS-presolve-cycle witness, solved without HiGHS.

#1671 recorded an upstream HiGHS bug: on the #1667 unit-commitment MILP (2904 x 4344,
240 binaries) HiGHS's MIP presolve cycles in ``fastPresolveLoop`` and ignores
``time_limit``; discopt's HiGHS route works around it by switching presolve rule 14
(sparsify) off. The owner's resolution (2026-11-08): the issue is irrelevant once
discopt's own engine solves that problem with no HiGHS at all. This test is that
condition, in a fresh interpreter whose import system refuses ``highspy``: a plain
``m.solve`` must take a Rust MILP route and certify the known optimum.

There are two such routes since #2610, and both are tested: the default is the MILP engine
of ``crates/discopt-solver`` (``rust-linear``), and the driver behind ``native-milp`` is what
runs when the crate gives no answer (the child is kept off the crate by
``PYTHON_ROUTES_PRELUDE``).
Measured 2026-12-28, highspy blocked, two at a time: both certified, in 15 s and 17 s.

Measured 2026-11-08 (highspy blocked, 3 runs): ``optimal`` 450623.7692106857, certified,
29.1-29.6 s, route ``native-milp ... (default; highspy is not installed)``. Since #2868
made ``auto`` Rust first, the route reads ``native-milp ... (default)`` whether or not
``highspy`` imports, so the test checks the route prefix and that ``highspy`` was never
imported. Re-measured
2026-11-17 (#2226): ``optimal`` 450643.769 at bound 450605.869 (gap 8.4e-5, inside the
default 1e-4), 11.2 s. Before the
highs-parity work the Rust route found no incumbent in 120 s (P0.7,
``docs/dev/data/highs-parity/uc-timelimit-fix/``). The 120 s limit is a backstop, sized
well above the measured time (CLAUDE.md, slow-lane rules), not the quality bar.
``test_1671_highs_presolve_cycle_canary.py`` keeps recording the upstream bug itself.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from conftest import PYTHON_ROUTES_PRELUDE

HERE = Path(__file__).parent
UC_OPT = 450623.7692106868

_BLOCK = textwrap.dedent(
    """\
    import sys
    class _NoHighs:
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] == "highspy":
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None
    sys.meta_path.insert(0, _NoHighs())
    """
)


def _uc_script(time_limit: float) -> str:
    src = (HERE / "test_1667_highs_sparsify_presolve_cycle.py").read_text()
    start = 'UC_SCRIPT = textwrap.dedent(\n    """\\\n'
    i = src.index(start) + len(start)
    j = src.index('    """\n)', i)
    body = textwrap.dedent(src[i:j])
    assert "res = m.solve(time_limit=20)" in body, "the #1667 witness script changed"
    body = body.replace("res = m.solve(time_limit=20)", f"res = m.solve(time_limit={time_limit})")
    return (
        _BLOCK
        + body
        + "import sys as _s\n"
        + "print('ROUTE', res.algorithm_route, flush=True)\n"
        + "print('CERT', bool(res.gap_certified), 'HIGHSPY', 'highspy' in _s.modules"
        + " and _s.modules['highspy'] is not None, flush=True)\n"
    )


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize(
    ("crate", "route"),
    [
        pytest.param(True, "rust-linear", marks=pytest.mark.requires_rust_solver),
        (False, "native-milp"),
    ],
)
def test_the_1671_witness_is_certified_without_highs(crate, route):
    script = _uc_script(120.0)
    p = subprocess.run(
        [sys.executable, "-u", "-c", script if crate else PYTHON_ROUTES_PRELUDE + script],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert p.returncode == 0, p.stderr[-3000:]
    out = {ln.split()[0]: ln.split(None, 1)[1] for ln in p.stdout.splitlines() if ln[:5] in (
        "RESUL", "ROUTE", "CERT ")}  # fmt: skip
    status, obj, bound, _wall = out["RESULT"].split()
    assert status == "optimal", p.stdout[-2000:]
    obj_f, bound_f = float(obj), float(bound)
    tol = 1e-6 * (1.0 + UC_OPT)
    # Soundness: no incumbent below the optimum, no bound above it.
    assert obj_f >= UC_OPT - tol, obj
    assert bound_f <= UC_OPT + tol, bound
    # The certificate a plain solve promises: the MILP driver's own default test,
    # ``(incumbent - bound) / max(|incumbent|, 1) <= gap_tolerance`` (1e-4;
    # ``TreeManager::gap`` / ``gap_closed`` in the Rust driver). #2226: this used to
    # pin the objective to 1e-6 of UC_OPT, stricter than the solve's contract; since
    # #2196 the engine stops at 450643.769 (bound 450605.869, gap 8.4e-5) -- a valid
    # certificate the pin read as a failure.
    assert (obj_f - bound_f) / max(abs(obj_f), 1.0) <= 1e-4, (obj, bound)
    assert out["CERT"].split()[0] == "True" and out["CERT"].split()[2] == "False", out["CERT"]
    # Since #2868 (``auto`` is Rust first) the route no longer notes the missing
    # ``highspy``. That HiGHS took no part is the ``HIGHSPY False`` check above.
    assert out["ROUTE"].startswith(route), out["ROUTE"]
