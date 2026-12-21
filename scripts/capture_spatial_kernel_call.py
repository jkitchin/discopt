"""Capture the native spatial kernel's main call of a solve as a test fixture.

Writes the last ``solve_spatial_tree_py`` call that carried an incumbent to an
``.npz`` (array arguments as arrays, scalar arguments as a JSON string under
``__scalars__``; callables such as ``primal_hook`` are dropped), loadable with
``allow_pickle=False``. It regenerates
``python/tests/data/maxmineig2_kernel_call.npz``:

    python scripts/capture_spatial_kernel_call.py \\
        python/tests/data/maxmineig2_box.nl python/tests/data/maxmineig2_kernel_call.npz

The captured call depends on everything upstream of the kernel (presolve, root
OBBT, the heuristics that supply the incumbent), so a regenerated fixture is a
different test input: re-check the test's measured preconditions after one.
"""

from __future__ import annotations

import json
import sys

import numpy as np


def main(nl_path: str, out_path: str, time_limit: float = 60.0) -> int:
    import discopt._rust as rust

    orig = rust.solve_spatial_tree_py
    calls: list[dict] = []

    def wrap(**kw):
        out = orig(**kw)
        calls.append(kw)
        return out

    rust.solve_spatial_tree_py = wrap
    from discopt.modeling.core import from_nl

    from_nl(nl_path).solve(time_limit=time_limit)
    with_incumbent = [kw for kw in calls if kw.get("initial_incumbent") is not None]
    if not with_incumbent:
        print(f"no kernel call with an incumbent among {len(calls)} calls", file=sys.stderr)
        return 1
    kw = with_incumbent[-1]
    arrays: dict[str, np.ndarray] = {}
    scalars: dict[str, object] = {}
    for key, value in kw.items():
        if callable(value) or value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            scalars[key] = value
        else:
            arrays[key] = np.asarray(value)
    np.savez_compressed(out_path, __scalars__=np.array(json.dumps(scalars)), **arrays)
    print(f"wrote {out_path}: {len(arrays)} arrays, {len(scalars)} scalars")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
