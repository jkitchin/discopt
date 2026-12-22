"""#2793 graduation panel (CLAUDE.md §5): ``DISCOPT_DW_AUTO`` 1 against 0.

Each instance is solved with ``decomposition="auto"`` in both arms, back to back, the order
alternating. Reported: false results against ``--solu``, certificates lost and gained,
objective drift, how often the flag changed the route, and wall time.

    python discopt_benchmarks/scripts/dw_auto_panel.py OUT.jsonl GLOB [GLOB ...] --solu FILE \
        [--time-limit 10] [--jobs 2] [--only-hits]

``--only-hits`` solves only the instances where the flag changes the recommendation; the
others run the same code in both arms.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw_entry_detect import load  # noqa: E402
from dw_entry_gap import read_solu  # noqa: E402


def _pick(path, flag):
    os.environ["DISCOPT_DW_AUTO"] = flag
    ranked = load(path).analyze_decomposition().ranked()
    return next((r.candidate.method.value for r in ranked if r.recommended), "none")


def _arm(path, flag, limit):
    from discopt.validation.feasibility import verify_point

    os.environ["DISCOPT_DW_AUTO"] = flag
    m = load(path)
    t = time.time()
    r = m.solve(decomposition="auto", time_limit=limit)
    out = dict(status=r.status, obj=r.objective, bound=r.bound, cert=bool(r.gap_certified))
    out.update(t=round(time.time() - t, 2), route=str(r.algorithm_route)[:60], nodes=r.node_count)
    if r.x is not None:
        fresh = load(path)
        x = np.concatenate([np.ravel(r.x[v.name]) for v in fresh._variables]).astype(float)
        out["feasible"] = bool(verify_point(fresh, x).ok)
    return out


def _work(path, limit, order, only, q):
    try:
        out = dict(pick={f: _pick(path, f) for f in ("0", "1")})
        if not only or out["pick"]["0"] != out["pick"]["1"]:
            for f in order:
                out[f] = _arm(path, f, limit)
        q.put(out)
    except BaseException as exc:  # noqa: BLE001 - recorded per instance, never dropped
        q.put(dict(error=f"{type(exc).__name__}: {exc}"[:300]))


def one(job):
    path, limit, order, only = job
    q = mp.Queue()
    p = mp.Process(target=_work, args=(path, limit, order, only, q))
    p.start()
    try:
        out = q.get(timeout=4 * limit + 60)
    except Exception:  # noqa: BLE001 - queue.Empty: the cap, recorded as such
        out = dict(error="cap")
    if p.is_alive():
        p.terminate()
    p.join()
    return dict(name=os.path.basename(path).split(".")[0], path=path, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--solu", required=True)
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only-hits", action="store_true")
    a = ap.parse_args()
    opt = read_solu(a.solu)
    paths = sorted({p for g in a.globs for p in glob.glob(g, recursive=True)}, key=os.path.getsize)
    from concurrent.futures import ThreadPoolExecutor

    n = solved = wrong = lost = gained = moved = errors = drift = 0
    wall = {"0": 0.0, "1": 0.0}
    jobs = [(p, a.time_limit, "01" if i % 2 else "10", a.only_hits) for i, p in enumerate(paths)]
    with open(a.out, "w") as fh, ThreadPoolExecutor(a.jobs) as ex:
        for row in ex.map(one, jobs):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            errors += "error" in row
            if "0" not in row or "1" not in row:
                continue
            solved += 1
            moved += row["0"]["route"] != row["1"]["route"]
            ref = opt.get(row["name"])
            for f in "01":
                r = row[f]
                wall[f] += r["t"]
                bad = r["cert"] and ref is not None and r["obj"] is not None
                bad = bad and abs(r["obj"] - ref) > 1e-4 * max(1.0, abs(ref)) + 1e-6
                if bad or r.get("feasible") is False:
                    wrong += 1
                    print("CHECK", row["name"], f, r, "reference", ref, flush=True)
            lost += row["0"]["cert"] and not row["1"]["cert"]
            gained += row["1"]["cert"] and not row["0"]["cert"]
            if row["0"]["cert"] and row["1"]["cert"] and row["0"]["obj"] is not None:
                d = abs(row["0"]["obj"] - row["1"]["obj"])
                drift += d > 1e-4 * max(1.0, abs(row["0"]["obj"])) + 1e-6
            if row["0"]["route"] != row["1"]["route"]:
                print(row["name"], "OFF", row["0"], "ON", row["1"], flush=True)
    print(f"instances {n}, solved in both arms {solved}, errors {errors}, route changed {moved}")
    print(f"to check {wrong}, certificates lost {lost}, gained {gained}, drift {drift}")
    print(f"wall OFF {wall['0']:.0f} s, ON {wall['1']:.0f} s")
    sys.exit(1 if solved == 0 or wrong else 0)


if __name__ == "__main__":
    main()
