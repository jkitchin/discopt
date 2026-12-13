"""``DISCOPT_KERNEL_BLF_HOLD`` reaches the native kernel through the spec, not the env.

The kernel used to read the flag itself, once per process, into a Rust ``OnceLock``,
while the producer (``spatial_producer._blf_hold_enabled``) re-reads it on every
build. A process whose FIRST kernel solve ran under ``=0`` therefore kept emitting a
monomial's full ``_BIG``-payload rows for every later model the producer had admitted
under the default ON, a relaxation the producer never built.

Measured (Linux, CI's shard-1 order): ``test_1236_cheap_first_lift_gate``'s nvs14
solve pins ``DISCOPT_KERNEL_BLF_HOLD=0``; monkeypatch restores the env, but not the
``OnceLock``, so ``test_kernel_obj_floor::test_kernel_floor_closes_the_open_box`` on
the same xdist worker went from ``optimal`` in 328 nodes to ``node_limit`` at 20,000
(``n_obj_floor_tighter`` 10015, ``n_undecided`` 216, same ``spec_digest``). Which
worker got both tests depended on the shard balance, so it read as a flake.

The decision is now the spec key ``monomial_hold_big`` (emitted only when the flag is
OFF, so the default spec is unchanged), and the kernel never reads the env.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from test_kernel_obj_floor import _ex4_1_5_like

#: Enough for the default arm to certify (328 nodes measured) and small enough that
#: an arm running the OFF relaxation stops quickly at ``node_limit``.
MAX_NODES = 2_000

_PRIMED = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
os.environ["DISCOPT_KERNEL_OPEN_FACTORS"] = "1"
os.environ.pop("DISCOPT_KERNEL_BLF_HOLD", None)
from discopt import _rust
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from test_kernel_obj_floor import _ex4_1_5_like

spec = build_spatial_kernel_spec(_ex4_1_5_like(), open_factors=True)
assert spec is not None, "open-factor admission declined the model"
spec = {k: v for k, v in spec.items() if not k.startswith("meta_")}
# The first kernel solve of this process runs under =0 (as the nvs14 test's did) ...
os.environ["DISCOPT_KERNEL_BLF_HOLD"] = "0"
_rust.solve_spatial_tree_py(**spec, max_nodes=1)
# ... and the env is restored before the solve under test.
del os.environ["DISCOPT_KERNEL_BLF_HOLD"]
res = _rust.solve_spatial_tree_py(**spec, max_nodes=int(sys.argv[2]))
print(json.dumps([res["status"], res["node_count"], res["bound"]]))
"""


def _spec(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_OPEN_FACTORS", "1")
    monkeypatch.delenv("DISCOPT_KERNEL_BLF_HOLD", raising=False)
    spec = build_spatial_kernel_spec(_ex4_1_5_like(), open_factors=True)
    assert spec is not None, "open-factor admission declined the model"
    return {k: v for k, v in spec.items() if not k.startswith("meta_")}


def _outcome(res):
    return [res["status"], res["node_count"], res["bound"]]


def test_an_earlier_solve_under_the_opt_out_does_not_leak(monkeypatch):
    """Fails before the fix: the primed process ran the OFF relaxation."""
    from discopt import _rust

    spec = _spec(monkeypatch)
    control = _outcome(_rust.solve_spatial_tree_py(**spec, max_nodes=MAX_NODES))
    assert control[0] == "optimal", control

    env = {k: v for k, v in os.environ.items() if k != "DISCOPT_KERNEL_BLF_HOLD"}
    out = subprocess.run(
        [sys.executable, "-c", _PRIMED, str(Path(__file__).parent), str(MAX_NODES)],
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    primed = json.loads(out.stdout.strip().splitlines()[-1])
    assert primed == control, (
        f"a kernel solve under DISCOPT_KERNEL_BLF_HOLD=0 earlier in the process changed "
        f"a later default solve of the same spec: {primed} vs {control}"
    )


def test_the_spec_key_decides_and_the_env_does_not(monkeypatch):
    """The key is wired (an unknown keyword before the fix) and the env is ignored."""
    from discopt import _rust

    spec = _spec(monkeypatch)
    default = _outcome(_rust.solve_spatial_tree_py(**spec, max_nodes=MAX_NODES))
    # The env no longer reaches the kernel: same spec, same outcome.
    monkeypatch.setenv("DISCOPT_KERNEL_BLF_HOLD", "0")
    under_env = _outcome(_rust.solve_spatial_tree_py(**spec, max_nodes=MAX_NODES))
    assert under_env == default
    # The key does: the full `_BIG` rows are a different relaxation of this model.
    monkeypatch.delenv("DISCOPT_KERNEL_BLF_HOLD")
    off = _outcome(
        _rust.solve_spatial_tree_py(**spec, monomial_hold_big=False, max_nodes=MAX_NODES)
    )
    on = _outcome(_rust.solve_spatial_tree_py(**spec, monomial_hold_big=True, max_nodes=MAX_NODES))
    assert on == default
    assert off != default, "monomial_hold_big=False did not change the kernel's relaxation"


@pytest.mark.parametrize("flag,expected", [(None, None), ("1", None), ("0", False)])
def test_the_producer_emits_the_key_only_under_the_opt_out(monkeypatch, flag, expected):
    """Default spec unchanged (no key); ``=0`` carries ``monomial_hold_big=False``."""
    if flag is None:
        monkeypatch.delenv("DISCOPT_KERNEL_BLF_HOLD", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_KERNEL_BLF_HOLD", flag)
    # A closed box: admitted with the hold off as well as on.
    spec = build_spatial_kernel_spec(_ex4_1_5_like(open_box=False))
    assert spec is not None
    assert spec.get("monomial_hold_big") is expected
