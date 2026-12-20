"""#2705 panel: refactorize on HiGHS's synthetic clock vs every 48 updates.

Solves the LP relaxation of each MIPLIB instance given on the command line with discopt's
Rust simplex (``solve_lp_warm_csc_py``, ``cold_dual=True``: the dual from HiGHS's slack
start), once per arm, each solve in a fresh process (both gates are read once per process),
arms interleaved with the order rotated per instance:

* ``OFF``: ``DISCOPT_LP_REFAC_SYNTHETIC_CLOCK=0`` (refactorize every 48 updates);
* ``ON``:  ``DISCOPT_LP_REFAC_SYNTHETIC_CLOCK=1`` (HiGHS's rule, ``HEkk::updateFactor``).

Per solve it records the status, objective, pivots, wall, and the refactorization counters
by cause (``DISCOPT_PROFILE=1``; profiling only counts, it does not change the path). Each
objective is checked against raw HiGHS on the same LP (``highspy``), relative 1e-6.

Usage::

    python -u refac_clock_panel.py --out panel.jsonl --time-limit 120 a.mps.gz b.mps.gz ...
    python refac_clock_panel.py --report panel.jsonl

Discipline (CLAUDE.md §6-§10): nothing is caught, progress prints per solve, the build under
test is asserted by marker, the load is printed per row, and the run exits non-zero when it
executed no comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

MARKER = "DISCOPT_LP_REFAC_SYNTHETIC_CLOCK"
ARMS = {"OFF": "0", "ON": "1"}
COUNTERS = (
    "DualPivots",
    "Phase1Pivots",
    "Phase2Pivots",
    "DualRefactorizations",
    "DualRefacCap",
    "DualRefacClock",
    "DualRefacUpdateLimit",
    "DualRefacFtFail",
    "Refactorizations",
    "RefacCap",
    "RefacClock",
    "RefacUpdateLimit",
    "RefacFtFail",
    "LuHFactorFactorizations",
    "LuSparseFactorizations",
)


def _standard_form(path: str):
    import lp_milp_loader as L  # noqa: N812
    import numpy as np
    import scipy.sparse as sp

    inst = L.read_instance(path)
    m = inst.m
    c = inst.c * (-1.0 if inst.maximize else 1.0)
    a = sp.hstack([inst.A.tocsc(), -sp.identity(m, format="csc")], format="csc")
    a.sort_indices()
    big = 1e20
    lo = np.concatenate([inst.col_lo, inst.row_lo])
    hi = np.concatenate([inst.col_hi, inst.row_hi])
    lo = np.where(np.isfinite(lo), lo, -big)
    hi = np.where(np.isfinite(hi), hi, big)
    return inst, c, a, lo, hi


def worker(path: str, time_limit: float) -> None:
    import discopt._rust as _rust
    import numpy as np

    with open(_rust.__file__, "rb") as f:
        blob = f.read()
    assert MARKER.encode() in blob, f"build under test lacks {MARKER}: {_rust.__file__}"
    inst, c, a, lo, hi = _standard_form(path)
    m, n = inst.m, inst.n
    c_std = np.concatenate([c, np.zeros(m)])
    _rust.profile_reset_py()
    t0 = time.perf_counter()
    status, _x, obj, iters, _cs, _bv, _dual, _ray = _rust.solve_lp_warm_csc_py(
        np.ascontiguousarray(c_std),
        m,
        n + m,
        np.ascontiguousarray(a.indptr, dtype=np.int64),
        np.ascontiguousarray(a.indices, dtype=np.int64),
        np.ascontiguousarray(a.data, dtype=np.float64),
        np.zeros(m),
        np.ascontiguousarray(lo),
        np.ascontiguousarray(hi),
        None,
        None,
        time_limit_s=time_limit,
        cold_dual=True,
    )
    wall = time.perf_counter() - t0
    ctr = _rust.profile_counters_py()
    obj = float(obj) + inst.offset if status == "optimal" else None
    if obj is not None and inst.maximize:
        obj = -float(obj) + 2 * inst.offset
    rec = {"status": status, "obj": obj, "iters": int(iters), "wall": wall, "m": m, "n": n}
    rec.update({k: int(ctr.get(k, 0)) for k in COUNTERS})
    # Every pivot the solve took, dual and primal (``iters`` is the returned route's own).
    rec["pivots"] = rec["DualPivots"] + rec["Phase1Pivots"] + rec["Phase2Pivots"]
    print(json.dumps(rec), flush=True)


def highs_obj(path: str):
    import highspy
    import numpy as np

    inst, c, a, lo, hi = _standard_form(path)
    m, n = inst.m, inst.n
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    # The oracle gets a limit too: on the largest LPs (rail02) HiGHS alone runs for tens
    # of minutes; a row without a reference is reported as such, never as agreeing.
    h.setOptionValue("time_limit", 300.0)
    lp = highspy.HighsLp()
    lp.num_col_ = n + m
    lp.num_row_ = m
    lp.col_cost_ = np.concatenate([c, np.zeros(m)])
    lp.col_lower_ = np.where(lo <= -1e20, -np.inf, lo)
    lp.col_upper_ = np.where(hi >= 1e20, np.inf, hi)
    lp.row_lower_ = np.zeros(m)
    lp.row_upper_ = np.zeros(m)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = a.indptr
    lp.a_matrix_.index_ = a.indices
    lp.a_matrix_.value_ = a.data
    h.passModel(lp)
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None
    v = h.getInfo().objective_function_value + inst.offset
    return -v + 2 * inst.offset if inst.maximize else v


def run(args) -> int:
    import discopt

    print(f"# discopt {discopt.__file__}", flush=True)
    executed = 0
    with open(args.out, "a") as fh:
        for k, path in enumerate(args.instances):
            name = Path(path).name.split(".")[0]
            ref = highs_obj(path)
            order = list(ARMS) if k % 2 == 0 else list(ARMS)[::-1]
            for arm in order:
                env = dict(os.environ, DISCOPT_PROFILE="1", **{MARKER: ARMS[arm]})
                load = os.getloadavg()[0]
                p = subprocess.run(
                    [sys.executable, "-u", str(HERE), "--worker", path, str(args.time_limit)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=args.time_limit * 3 + 120,
                )
                if p.returncode != 0:
                    raise RuntimeError(f"{name} {arm}: worker failed\n{p.stderr}")
                rec = json.loads(p.stdout.strip().splitlines()[-1])
                rec.update({"name": name, "arm": arm, "ref": ref, "load": load})
                if rec["obj"] is not None and ref is not None:
                    rec["agree"] = abs(rec["obj"] - ref) <= 1e-6 * max(1.0, abs(ref))
                    executed += 1
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                refac = rec["DualRefactorizations"] + rec["Refactorizations"]
                print(
                    f"{name:<24} {arm:<3} {rec['status']:<10} obj={rec['obj']} ref={ref} "
                    f"agree={rec.get('agree')} piv={rec['pivots']} refac={refac} "
                    f"(cap {rec['DualRefacCap'] + rec['RefacCap']}, clock "
                    f"{rec['DualRefacClock'] + rec['RefacClock']}, ft "
                    f"{rec['DualRefacFtFail'] + rec['RefacFtFail']}) "
                    f"wall={rec['wall']:.2f}s load={load:.1f}",
                    flush=True,
                )
    print(f"executed comparisons: {executed}", flush=True)
    return 0 if executed else 1


def report(path: str) -> int:
    with open(path) as f:
        rows = [json.loads(x) for x in f]
    by = {}
    for r in rows:
        by.setdefault(r["name"], {})[r["arm"]] = r
    pairs = [(v["OFF"], v["ON"]) for v in by.values() if "OFF" in v and "ON" in v]
    disagree = [r["name"] for o, n in pairs for r in (o, n) if r.get("agree") is False]
    status_diff = [o["name"] for o, n in pairs if o["status"] != n["status"]]

    def gm(xs):
        xs = [x for x in xs if x > 0]
        return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")

    both_opt = [(o, n) for o, n in pairs if o["status"] == n["status"] == "optimal"]
    refac = lambda r: r["DualRefactorizations"] + r["Refactorizations"]  # noqa: E731
    big = [(o, n) for o, n in both_opt if max(o["wall"], n["wall"]) >= 1.0]
    print(f"instances: {len(pairs)}; both optimal: {len(both_opt)}")
    print(f"objective disagreements with HiGHS (1e-6 rel): {disagree}")
    print(f"status differs OFF vs ON: {status_diff}")
    for o, n in pairs:
        print(
            f"  {o['name']:<24} {o['status']:>8}/{n['status']:<8} piv {o['pivots']:>7}/"
            f"{n['pivots']:<7} refac {refac(o):>5}/{refac(n):<5} wall {o['wall']:8.2f}/"
            f"{n['wall']:<8.2f}"
        )
    print(
        f"refactorizations total: {sum(refac(o) for o, _ in pairs)} -> "
        f"{sum(refac(n) for _, n in pairs)}"
    )
    piv = gm([n["pivots"] / o["pivots"] for o, n in both_opt if o["pivots"]])
    print(f"pivots geomean ratio ON/OFF: {piv:.3f}")
    rs = [n["wall"] / o["wall"] for o, n in big]
    if rs:
        mu = sum(map(math.log, rs)) / len(rs)
        sd = math.sqrt(sum((math.log(x) - mu) ** 2 for x in rs) / max(1, len(rs) - 1))
        print(f"wall geomean ON/OFF (both >=1s, n={len(rs)}): {math.exp(mu):.3f} (sd log {sd:.3f})")
    w_off, w_on = sum(o["wall"] for o, _ in pairs), sum(n["wall"] for _, n in pairs)
    print(f"total wall: {w_off:.1f} -> {w_on:.1f}")
    print(f"executed comparisons: {len(pairs)}")
    return 0 if pairs else 1


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], float(sys.argv[3]))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--report")
    ap.add_argument("instances", nargs="*")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
