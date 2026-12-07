"""CLAUDE.md §5 panel for a route flag: ``DISCOPT_LP_NLP_BB_MASTER_PRIMAL`` (#2432) by
default, any other ``--flag NAME`` set to ``0`` OFF and ``1`` ON. (#2445 used it for
``DISCOPT_HIGHS_SEARCH_LAZY`` before that flag was retired, and for
``DISCOPT_HIGHS_DIVE_RELIABILITY_RESET``.)

Runs every ``.nl`` instance under each directory given, flag OFF and ON, interleaved
(OFF then ON per instance), one solve per subprocess, and judges both bars:

* cert-clean: every returned point passes ``verify_point`` on a freshly parsed model;
  no objective better than an ``=opt=`` reference; no bound past a reference optimum;
  no instance certified OFF and uncertified ON.
* not harmful: per-instance nodes and wall, plus totals.

usage::

    python -u scripts/panel_2432_master_point_primal.py --solu minlplib.solu \\
        --time-limit 30 --jobs 3 --out rows.jsonl [--flag NAME] DIR [DIR ...]

The reference file is MINLPLib's ``minlplib.solu``. Rows go to ``--out`` (keep it in a
scratch directory: run data is not committed). Exits non-zero when no check executed
(CLAUDE.md §6) or when any soundness check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FLAG = "DISCOPT_LP_NLP_BB_MASTER_PRIMAL"

_CHILD = r"""
import json, os, sys, time
import numpy as np
from discopt.modeling.core import ObjectiveSense, from_nl
from discopt.validation.feasibility import verify_point
path, tl = sys.argv[1], float(sys.argv[2])
m = from_nl(path)
t0 = time.perf_counter()
r = m.solve(time_limit=tl)
row = dict(status=str(r.status), obj=r.objective, bound=r.bound, nodes=int(r.node_count),
           wall=time.perf_counter() - t0, gap_certified=bool(getattr(r, "gap_certified", False)),
           route=r.algorithm_route)
chk = from_nl(path)
row["maximize"] = chk._objective is not None and chk._objective.sense == ObjectiveSense.MAXIMIZE
if r.x is not None and r.objective is not None:
    x = np.concatenate([np.asarray(r.x[v.name], dtype=float).ravel() for v in chk._variables])
    row["verified"] = bool(verify_point(chk, x).ok)
print("ROW " + json.dumps(row), flush=True)
os._exit(0)
"""


def _solu(path: str) -> dict[str, tuple[str, float]]:
    out: dict[str, tuple[str, float]] = {}
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 3 and p[0] in ("=opt=", "=best=", "=inf="):
                out[p[1]] = (p[0], float(p[2]) if p[0] != "=inf=" else float("nan"))
    return out


def _run(path: Path, arm: str, time_limit: float, flag: str = FLAG) -> dict:
    env = dict(os.environ)
    env[flag] = "1" if arm == "on" else "0"
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), str(time_limit)],
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit * 6 + 120,
    )
    rows = [ln[4:] for ln in proc.stdout.splitlines() if ln.startswith("ROW ")]
    if not rows:
        return {"error": (proc.stderr or "")[-400:], "returncode": proc.returncode}
    return json.loads(rows[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--solu", required=True)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flag", default=FLAG)
    args = ap.parse_args()
    ref = _solu(args.solu)
    paths = sorted(p for d in args.dirs for p in Path(d).glob("*.nl"))
    jobs = [(p, arm) for p in paths for arm in ("off", "on")]
    print(f"{len(paths)} instances, {len(jobs)} solves", flush=True)

    def one(job):
        p, arm = job
        row = _run(p, arm, args.time_limit, args.flag)
        row.update(name=p.stem, arm=arm)
        print(json.dumps(row), flush=True)
        return row

    with ThreadPoolExecutor(args.jobs) as pool, open(args.out, "w") as fh:
        rows = []
        for row in pool.map(one, jobs):
            fh.write(json.dumps(row) + "\n")
            rows.append(row)

    checks = 0
    problems: list[str] = []
    by = {(r["name"], r["arm"]): r for r in rows}
    tol = lambda v: 1e-4 * max(1.0, abs(v)) + 1e-6  # noqa: E731
    for r in rows:
        if "error" in r:
            problems.append(f"{r['name']}/{r['arm']}: child failed: {r['error'][-200:]}")
            continue
        sgn = -1.0 if r.get("maximize") else 1.0
        if r.get("obj") is not None:
            checks += 1
            if not r.get("verified"):
                problems.append(f"{r['name']}/{r['arm']}: returned point fails verify_point")
        rf = ref.get(r["name"])
        if rf and rf[0] == "=opt=":
            if r.get("obj") is not None:
                checks += 1
                if sgn * (r["obj"] - rf[1]) < -tol(rf[1]):
                    problems.append(
                        f"{r['name']}/{r['arm']}: objective {r['obj']} past opt {rf[1]}"
                    )
            if r.get("bound") is not None:
                checks += 1
                if sgn * (r["bound"] - rf[1]) > tol(rf[1]):
                    problems.append(f"{r['name']}/{r['arm']}: bound {r['bound']} past opt {rf[1]}")
        if rf and rf[0] == "=inf=" and r.get("obj") is not None:
            problems.append(f"{r['name']}/{r['arm']}: point on an infeasible instance")
    for p in paths:
        off, on = by.get((p.stem, "off")), by.get((p.stem, "on"))
        if off and on and "error" not in off and "error" not in on:
            checks += 1
            if off.get("gap_certified") and not on.get("gap_certified"):
                problems.append(f"{p.stem}: certified OFF, uncertified ON")

    def tot(arm, key):
        return sum(float(r.get(key) or 0) for r in rows if r["arm"] == arm and "error" not in r)

    def count(arm, pred):
        return sum(1 for r in rows if r["arm"] == arm and "error" not in r and pred(r))

    print("\n== summary ==")
    for arm in ("off", "on"):
        print(
            f"{arm:3s}: points {count(arm, lambda r: r.get('obj') is not None)}"
            f"  certified {count(arm, lambda r: r.get('gap_certified'))}"
            f"  nodes {tot(arm, 'nodes'):.0f}  wall {tot(arm, 'wall'):.1f} s"
        )
    gained = [
        p.stem
        for p in paths
        if (by.get((p.stem, "on")) or {}).get("obj") is not None
        and (by.get((p.stem, "off")) or {}).get("obj") is None
    ]
    lost = [
        p.stem
        for p in paths
        if (by.get((p.stem, "off")) or {}).get("obj") is not None
        and (by.get((p.stem, "on")) or {}).get("obj") is None
    ]
    print(f"points gained ON: {len(gained)} {gained}")
    print(f"points lost ON:   {len(lost)} {lost}")
    cert = {
        arm: {p.stem for p in paths if (by.get((p.stem, arm)) or {}).get("gap_certified")}
        for arm in ("off", "on")
    }
    print(f"certified gained ON: {sorted(cert['on'] - cert['off'])}")
    print(f"certified lost ON:   {sorted(cert['off'] - cert['on'])}")
    print(f"checks executed: {checks}; problems: {len(problems)}")
    for line in problems:
        print("  PROBLEM", line)
    if checks == 0:
        return 2
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
