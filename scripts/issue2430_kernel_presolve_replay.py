"""#2430: replay one native-kernel tree with and without the kernel presolve.

Captures the MAIN ``solve_spatial_tree_py`` call of a default solve of an
``.nl`` instance, then replays it twice to a fixed node budget: once as given
and once after ``presolve_spec`` (propagation, doubleton aggregation and the
#2430 compaction).  It prints node-LP time and pivots for each arm, which is
the throughput measurement in performance-plan section 125.

    python -u scripts/issue2430_kernel_presolve_replay.py orth_d3m6.nl \
        --capture-time 20 --nodes 1500

Per CLAUDE.md section 6 it exits non-zero unless both arms ran and their
bounds were compared.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import discopt._rust as R
from discopt._relax.spatial_presolve import _KNOWN_KEYS, presolve_spec
from discopt.modeling.core import from_nl


def capture(path: str, time_limit: float) -> dict:
    calls: list[dict] = []
    orig = R.solve_spatial_tree_py

    def spy(*a, **k):
        calls.append({kk: vv for kk, vv in k.items() if not callable(vv)})
        return orig(*a, **k)

    R.solve_spatial_tree_py = spy
    try:
        from_nl(path).solve(time_limit=time_limit)
    finally:
        R.solve_spatial_tree_py = orig
    main = [c for c in calls if (c.get("max_nodes") or 0) > 1]
    if not main:
        sys.exit(f"no main kernel call captured ({len(calls)} calls): instance not on the kernel")
    return max(main, key=lambda c: c["max_nodes"])


def replay(call: dict, nodes: int, incumbent: float | None) -> dict:
    call = dict(call)
    call["max_nodes"] = nodes
    call["time_limit_s"] = None
    call["bound_time_extension_s"] = None
    if incumbent is not None:
        call["initial_incumbent"] = incumbent
    t = time.perf_counter()
    res = R.solve_spatial_tree_py(**call)
    res["wall"] = time.perf_counter() - t
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("nl")
    ap.add_argument("--capture-time", type=float, default=20.0)
    ap.add_argument("--nodes", type=int, default=1500)
    ap.add_argument("--incumbent", type=float, default=None)
    a = ap.parse_args()

    base = capture(a.nl, a.capture_time)
    sub = {k: v for k, v in base.items() if k in _KNOWN_KEYS}
    out = presolve_spec(sub)
    if out is None:
        sys.exit("presolve declined this spec")
    red, _expand, info = out
    pre = {k: v for k, v in base.items() if k not in sub}
    pre.update(red)
    print(
        f"presolve: cols {info['n_cols_before']} -> {info['n_cols_after']}, "
        f"rows {info['n_rows_before']} -> {info['n_rows_after']}, {info['stats']}",
        flush=True,
    )
    compared = 0
    results = {}
    for arm, call in (("base", base), ("presolve", pre)):
        r = replay(call, a.nodes, a.incumbent)
        results[arm] = r
        print(
            f"{arm}: nodes {r['node_count']} bound {r['bound']:.6g} status {r['status']} "
            f"wall {r['wall']:.2f}s node_lp_s {r['node_lp_s']:.2f} "
            f"pivots {r['n_node_pivots']} lps {r['n_lp_solves']}",
            flush=True,
        )
        if os.environ.get("REPLAY_ALL_COUNTERS"):
            print(
                {
                    k: v
                    for k, v in r.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
            )
    b0, b1 = results["base"]["bound"], results["presolve"]["bound"]
    print(f"bound difference presolve - base: {b1 - b0:.3g}")
    compared += 1
    print(f"executed comparisons: {compared}")
    return 0 if compared else 1


if __name__ == "__main__":
    raise SystemExit(main())
