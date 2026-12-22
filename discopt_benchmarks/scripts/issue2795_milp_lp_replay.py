"""#2795: the same LPs, from the same start bases, in the Rust simplex and in HiGHS.

A tree-level comparison of the two MILP engines mixes the cost of a pivot with the
search path. This fixes the path: ``capture`` solves a model on the Rust MILP engine
with ``DISCOPT_LP_DUMP_WARM`` set, which writes a sample of the search's warm dual
solves with their start bases; ``run`` re-solves each one in both engines and compares
pivots, time per pivot and, for Rust, the time of each stage of a pivot.

What the comparison holds fixed, and what it does not:

* Both engines get the LP in the space Rust solved it (scaled if the search scaled it),
  HiGHS with each row's slack column folded back into row bounds, which is how it holds
  an LP itself. Both optima must agree or the run fails.
* Neither engine gets the factorization or the pricing weights the search would have
  carried over, so set-up is dearer than in a tree in both. It is timed apart from the
  pivots: HiGHS by a first run with an iteration limit of 1, Rust by its
  ``DISCOPT_PROFILE`` phases. (A limit of 0 returns before HiGHS computes its
  steepest-edge weights, which then count as pivot time: 1.4x too much on
  edgecross10-040.) The first run's one pivot is not in HiGHS's pivot count.
* HiGHS runs the serial dual simplex on one thread, presolve off.

Usage::

    python -u .../issue2795_milp_lp_replay.py capture --nl X.nl --out <new dir> --every 50
    python -u .../issue2795_milp_lp_replay.py run <dir> [<dir> ...] --reps 3
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

INF = 1e20
BASIC, AT_LOWER, AT_UPPER = 1, 0, 2  # crates/discopt-core/src/lp/basis.rs
_SOLVE = """
import sys
from discopt.modeling.core import from_nl
r = from_nl(sys.argv[1]).solve(time_limit=float(sys.argv[2]))
print("solve:", r.status, r.objective, r.algorithm_route, flush=True)
"""


def capture(nl: str, out: Path, every: int, tl: float) -> int:
    out.mkdir(parents=True)  # refuses an existing directory: two captures must not mix
    env = {**os.environ, "DISCOPT_LP_ENGINE": "rust", "DISCOPT_LP_DUMP_WARM": str(out)}
    env["DISCOPT_LP_DUMP_WARM_EVERY"] = str(every)
    subprocess.run([sys.executable, "-W", "ignore", "-c", _SOLVE, nl, str(tl)], env=env, check=True)
    n = len(list(out.glob("warm_*.json")))
    print(f"EXECUTED: captured {n} LPs in {out}")
    return 0 if n else 2


def load(d: Path) -> list[dict]:
    recs = []
    for f in sorted(d.glob("warm_*.json")):
        r = json.loads(f.read_text())
        for k in ("vals", "c", "l", "u", "b"):
            r[k] = np.array(r[k], dtype=float)
        for k in ("col_ptr", "row_idx", "basic_vars"):
            r[k] = np.array(r[k], dtype=np.int64)
        r["col_status"] = np.array(r["col_status"], dtype=np.int8)
        r["file"] = f.name
        recs.append(r)
    return recs


def fold(r: dict) -> dict:
    """The LP with one zero-cost singleton column per row turned into row bounds."""
    m, n, cp, ri = r["m"], r["n"], r["col_ptr"], r["row_idx"]
    slack = np.full(m, -1)
    for j in range(n - 1, -1, -1):
        if cp[j + 1] - cp[j] == 1 and r["c"][j] == 0.0 and slack[ri[cp[j]]] < 0:
            slack[ri[cp[j]]] = j
    lo, up = r["b"].copy(), r["b"].copy()
    row_status = np.full(m, AT_LOWER)
    for i in np.flatnonzero(slack >= 0):
        j = slack[i]
        w = r["vals"][cp[j]]
        ends = [
            -math.copysign(math.inf, v) * w if abs(v) >= INF else r["b"][i] - w * v
            for v in (r["l"][j], r["u"][j])
        ]
        lo[i], up[i] = min(ends), max(ends)
        st = r["col_status"][j]
        if st == BASIC:
            row_status[i] = BASIC
        else:  # a slack at its lower bound puts the row at its upper one when w > 0
            row_status[i] = AT_UPPER if (st == AT_LOWER) == (w > 0) else AT_LOWER
    keep = np.setdiff1d(np.arange(n), slack[slack >= 0])
    parts = [np.arange(cp[j], cp[j + 1]) for j in keep]
    at = np.concatenate(parts) if parts else np.zeros(0, dtype=int)
    start = np.concatenate([[0], np.cumsum(cp[keep + 1] - cp[keep])])
    return {
        "keep": keep,
        "lo": lo,
        "up": up,
        "row_status": row_status,
        "start": start,
        "index": ri[at],
        "value": r["vals"][at],
    }


def solve_highs(r: dict, f: dict, clocks: bool = False) -> dict:
    import highspy

    kb = highspy.HighsBasisStatus
    names = {BASIC: kb.kBasic, AT_LOWER: kb.kLower, AT_UPPER: kb.kUpper}

    def status(st: int, lo: float, up: float):
        free = st != BASIC and not np.isfinite(lo) and not np.isfinite(up)
        return kb.kZero if free else names[int(st)]

    h = highspy.Highs()
    for k, v in (
        ("output_flag", False),
        ("presolve", "off"),
        ("solver", "simplex"),
        ("simplex_strategy", 1),
        ("parallel", "off"),
        ("threads", 1),
    ):
        h.setOptionValue(k, v)
    if clocks:  # HiGHS's own simplex clocks, printed to stdout at the end of each run
        h.setOptionValue("output_flag", True)
        h.setOptionValue("highs_analysis_level", 8)
    keep = f["keep"]
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(keep), r["m"]
    lp.col_cost_ = r["c"][keep]
    lo = np.where(r["l"][keep] <= -INF, -np.inf, r["l"][keep])
    up = np.where(r["u"][keep] >= INF, np.inf, r["u"][keep])
    lp.col_lower_, lp.col_upper_ = lo, up
    lp.row_lower_, lp.row_upper_ = f["lo"], f["up"]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = f["start"].astype(np.int32)
    lp.a_matrix_.index_ = f["index"].astype(np.int32)
    lp.a_matrix_.value_ = f["value"]
    assert h.passModel(lp) != highspy.HighsStatus.kError
    basis = highspy.HighsBasis()
    st = r["col_status"][keep]
    basis.col_status = [status(s, a, b) for s, a, b in zip(st, lo, up, strict=True)]
    basis.row_status = [
        status(s, a, b) for s, a, b in zip(f["row_status"], f["lo"], f["up"], strict=True)
    ]
    basis.valid = True
    h.setOptionValue("simplex_iteration_limit", 1)
    t0 = time.perf_counter()
    assert h.setBasis(basis) == highspy.HighsStatus.kOk, r["file"]
    h.run()
    t1 = time.perf_counter()
    h.setOptionValue("simplex_iteration_limit", 2**31 - 1)
    h.run()
    t2 = time.perf_counter()
    info = h.getInfo()
    return {
        "optimal": h.getModelStatus() == highspy.HighsModelStatus.kOptimal,
        "obj": info.objective_function_value,
        "piv": max(info.simplex_iteration_count, 0),
        "setup_s": t1 - t0,
        "pivot_s": t2 - t1,
    }


def solve_rust(r: dict) -> dict:
    import discopt._rust as rust

    t0 = time.perf_counter()
    st, _x, obj, it, *_ = rust.solve_lp_warm_csc_py(
        r["c"],
        r["m"],
        r["n"],
        r["col_ptr"],
        r["row_idx"],
        r["vals"],
        r["b"],
        r["l"],
        r["u"],
        start_col_status=r["col_status"],
        start_basic_vars=r["basic_vars"],
        milp_members=True,
    )
    return {"optimal": st == "optimal", "obj": obj, "piv": it, "s": time.perf_counter() - t0}


def rust_child(d: str) -> None:
    """Solve every LP of ``d``; the caller reads the phase dumps from stderr."""
    out = [solve_rust(r) for r in load(Path(d))]
    print(json.dumps(out))


_PHASE = re.compile(r"^  (\S+)\s+(\d+) calls\s+([\d.]+) ms$")


def rust_run(d: Path, profile: bool) -> tuple[list[dict], dict[str, float], dict[str, int]]:
    env = {k: v for k, v in os.environ.items() if k != "DISCOPT_PROFILE"}
    if profile:
        env["DISCOPT_PROFILE"] = "1"
    p = subprocess.run(
        [sys.executable, __file__, "_rust", str(d)], env=env, capture_output=True, text=True
    )
    if p.returncode:
        raise SystemExit(p.stderr[-4000:])
    ms: dict[str, float] = collections.defaultdict(float)
    calls: dict[str, int] = collections.defaultdict(int)
    for ln in p.stderr.splitlines():
        if hit := _PHASE.match(ln):
            calls[hit[1]] += int(hit[2])
            ms[hit[1]] += float(hit[3])
    if profile and not ms:
        raise SystemExit("DISCOPT_PROFILE printed no phase")
    return json.loads(p.stdout.splitlines()[-1]), dict(ms), dict(calls)


_CLOCK = re.compile(r"^SimplexInner-time\s+(\S+)\s*:\s*([\d.e+-]+) .*:\s*(\d+)\s")


#: Printed before each LP, through C's stdout like HiGHS's own output, so the order holds.
_LP_MARK = "@@LP"


def highs_stages(d: Path, n: int) -> dict[str, float]:
    """HiGHS's inner simplex clocks, ms, over the second (pivoting) run of every LP."""
    p = subprocess.run(
        [sys.executable, __file__, "_highs", str(d)], capture_output=True, text=True, check=True
    )
    lps = p.stdout.split(_LP_MARK)[1:]
    assert len(lps) == n, (len(lps), n)
    ms: dict[str, float] = collections.defaultdict(float)
    for text in lps:
        # One table per run. An LP that the set-up run ends has no second one.
        tables = text.split("SimplexInner-time  Operation")[1:]
        if len(tables) < 2:
            continue
        for ln in tables[-1].splitlines():
            if hit := _CLOCK.match(ln):
                ms[hit[1]] += 1e3 * float(hit[2])
    if not ms:
        raise SystemExit("HiGHS printed no simplex clock")
    return dict(ms)


#: A pivot's stages: label, Rust phases, HiGHS clocks.
STAGES = [
    ("choose row", ["DualChuzr"], ["CHUZR_DUAL"]),
    ("BTRAN row", ["DualBtran"], ["BTRAN"]),
    ("price", ["DualPrice"], ["PRICE"]),
    ("ratio test", ["DualRatio"], [f"CHUZC{k}" for k in range(6)]),
    ("FTRAN column", ["DualFtran"], ["FTRAN"]),
    ("DSE FTRAN+update", ["DualDseUpdate"], ["FTRAN_DSE", "UPDATE_DSE_WEIGHT"]),
    (
        "flips, x, d",
        ["DualUpdate"],
        ["FTRAN_BFRT", "UPDATE_PRIMAL", "UPDATE_DUAL", "UPDATE_PIVOTS", "UPDATE_MATRIX"],
    ),
    ("factor update", ["DualLuUpdate"], ["UPDATE_FACTOR"]),
    (
        "refactor, refresh, end",
        ["DualRefactor", "DualRefresh", "DualFinish"],
        ["INVERT", "BTRAN_FULL", "PRICE_FULL"],
    ),
]


def replay(d: Path, reps: int) -> int:
    recs = load(d)
    folded = [fold(r) for r in recs]
    rust, highs, phases = [], [], []
    for _ in range(reps):  # interleaved
        rust.append(rust_run(d, False)[0])
        highs.append([solve_highs(r, f) for r, f in zip(recs, folded, strict=True)])
        phases.append(rust_run(d, True)[1:])
    for runs in (rust, highs):
        assert all([x["piv"] for x in run] == [x["piv"] for x in runs[0]] for run in runs)
    both = [i for i in range(len(recs)) if rust[0][i]["optimal"] and highs[0][i]["optimal"]]
    differ = [
        i
        for i in range(len(recs))
        if rust[0][i]["optimal"] != highs[0][i]["optimal"]
        or i in set(both)
        and abs(rust[0][i]["obj"] - highs[0][i]["obj"]) > 1e-6 * (1 + abs(highs[0][i]["obj"]))
    ]
    print(f"== {d.name}: EXECUTED {len(recs)} LPs, optimal in both {len(both)}")
    if not recs:
        return 2
    m = statistics.median(r["m"] for r in recs)
    print(f"  median rows {m:.0f}, columns {statistics.median(r['n'] for r in recs):.0f}")
    whole = [i for i, r in enumerate(recs) if r["objective_bound"] is None]
    same = sum(rust[0][i]["piv"] == recs[i]["iters"] for i in whole)
    print(f"  in-tree pivots reproduced: {same}/{len(whole)} LPs without an objective bound")
    pr, ph = (sum(x["piv"] for x in run[0]) for run in (rust, highs))

    def spread(v: list[float]) -> str:
        return f"{statistics.mean(v):8.1f} +/- {statistics.stdev(v) if len(v) > 1 else 0:.1f}"

    loop = [ms.get("DualPivotLoop", 0.0) for ms, _ in phases]
    total = [1e3 * sum(x["s"] for x in run) for run in rust]
    h_loop = [1e3 * sum(x["pivot_s"] for x in run) for run in highs]
    h_total = [1e3 * sum(x["pivot_s"] + x["setup_s"] for x in run) for run in highs]
    print(f"  pivots: rust {pr}, highs {ph}, ratio {pr / max(ph, 1):.2f}")
    print(f"  total ms: rust {spread(total)}, highs {spread(h_total)}")
    print(f"  pivot-loop ms: rust (profiled) {spread(loop)}, highs {spread(h_loop)}")
    a, b = statistics.mean(loop) / max(pr, 1), statistics.mean(h_loop) / max(ph, 1)
    print(f"  us per pivot: rust {1e3 * a:.1f}, highs {1e3 * b:.1f}, ratio {a / b:.2f}")
    hs = highs_stages(d, len(recs))
    print("  us per pivot by stage:      rust    highs")
    for label, rk, hk in STAGES:
        x = statistics.mean(sum(ms.get(k, 0.0) for k in rk) for ms, _ in phases)
        y = sum(hs.get(k, 0.0) for k in hk)
        print(f"    {label:24s} {1e3 * x / max(pr, 1):7.2f}  {1e3 * y / max(ph, 1):7.2f}")
    print("  rust phases, ms (calls), us per pivot:")
    for k in sorted(phases[0][0], key=lambda k: -phases[0][0][k]):
        v = statistics.mean(ms.get(k, 0.0) for ms, _ in phases)
        print(f"    {k:16s} {v:9.1f} ({phases[0][1][k]:7d}) {1e3 * v / max(pr, 1):7.2f}")
    for i in differ:
        print(f"  DIFFERS {recs[i]['file']}: rust {rust[0][i]} highs {highs[0][i]}")
    return 1 if differ else 0


def main() -> int:
    if sys.argv[1:2] == ["_rust"]:
        rust_child(sys.argv[2])
        return 0
    if sys.argv[1:2] == ["_highs"]:
        for rec in load(Path(sys.argv[2])):
            ctypes.CDLL(None).puts(_LP_MARK.encode())
            solve_highs(rec, fold(rec), clocks=True)
        return 0
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--nl", required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--every", type=int, default=50)
    c.add_argument("--time-limit", type=float, default=30.0)
    r = sub.add_parser("run")
    r.add_argument("dirs", nargs="+", type=Path)
    r.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "capture":
        return capture(a.nl, a.out, a.every, a.time_limit)
    return max(replay(d, a.reps) for d in a.dirs)


if __name__ == "__main__":
    sys.exit(main())
