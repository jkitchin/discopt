"""#2793 P0, steps 3-4: the root gap the Dantzig-Wolfe relaxation closes.

For every block-angular hit of ``dw_entry_detect.py`` with a known optimum ``z*``, and at
most ``--max-vars`` columns: the root bound of the Dantzig-Wolfe route on the best detected
structure, of the default solve, and of SCIP (each with one node and ``--time-limit``), and
``(z_DW - z_root) / (z* - z_root)``. A bound past ``z*`` is counted and fails the run.

    python discopt_benchmarks/scripts/dw_entry_gap.py OUT.jsonl DETECT.jsonl --solu FILE \
        [--which advisor] [--max-vars 300] [--time-limit 15] [--jobs 2]
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw_entry_detect import load  # noqa: E402


def read_solu(path):
    out = {}
    for line in open(path):
        t = line.split()
        if len(t) >= 3 and t[0] == "=opt=":
            out[t[1]] = float(t[2])
    return out


def scip_root(path, limit):
    from pyscipopt import Model

    m = Model()
    m.hideOutput()
    m.readProblem(path)
    m.setParam("limits/nodes", 1)
    m.setParam("limits/time", limit)
    m.optimize()
    return m.getDualbound()


def _work(path, limit, arms, q):
    try:
        from discopt.decomposition import solve_dantzig_wolfe

        out = {}
        for arm in arms:
            t = time.time()
            try:
                if arm == "dw":
                    r = solve_dantzig_wolfe(load(path), time_limit=limit, max_nodes=1)
                    s = r.solver_stats["dantzig_wolfe"]
                    out["blocks"], out["coupling"] = s["blocks"], s["coupling_rows"]
                    out["rounds"], out["uncertified"] = s["root_rounds"], s.get("uncertified")
                    out[arm] = r.bound
                elif arm == "root":
                    r = load(path).solve(time_limit=limit, max_nodes=1)
                    out[arm] = r.bound
                else:
                    out[arm] = scip_root(path, limit)
            except NotImplementedError as exc:  # a refusal, recorded
                out[arm + "_refused"] = str(exc)[:200]
            out["t_" + arm] = round(time.time() - t, 2)
        q.put(out)
    except BaseException as exc:  # noqa: BLE001 - recorded per instance, never dropped
        q.put(dict(error=f"{type(exc).__name__}: {exc}"[:300]))


def one(job):
    path, limit, arms = job
    q = mp.Queue()
    p = mp.Process(target=_work, args=(path, limit, arms, q))
    p.start()
    try:
        out = q.get(timeout=4 * limit + 30)
    except Exception:  # noqa: BLE001 - queue.Empty: the cap, recorded as such
        out = dict(error="cap")
    if p.is_alive():
        p.terminate()
    p.join()
    return dict(path=path, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("detect")
    ap.add_argument("--solu", required=True)
    ap.add_argument("--which", default="advisor")
    ap.add_argument("--max-vars", type=int, default=300)
    ap.add_argument("--time-limit", type=float, default=15.0)
    ap.add_argument("--arms", default="dw,root,scip", help="SCIP cannot read .qplib")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    opt = read_solu(a.solu)
    jobs = []
    for line in open(a.detect):
        r = json.loads(line)
        b = (r.get(a.which) or {}).get("best")
        stem = r["name"].split(".")[0]
        if b and b["blocks"] >= 2 and b["frac"] <= 0.2 and r["n"] <= a.max_vars and stem in opt:
            jobs.append((r["path"], stem))
    print(len(jobs), "hits with a known optimum", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    closed, versus, wrong, n = [], [], 0, 0
    with open(a.out, "w") as fh, ThreadPoolExecutor(a.jobs) as ex:
        todo = [(p, a.time_limit, a.arms.split(",")) for p, _ in jobs]
        for (path, stem), row in zip(jobs, ex.map(one, todo)):
            row["name"], row["opt"] = stem, opt[stem]
            sense = 1.0
            if row.get("root") is not None or row.get("dw") is not None:
                from discopt.modeling.core import ObjectiveSense

                if load(path)._objective.sense != ObjectiveSense.MINIMIZE:
                    sense = -1.0
            z = {k: sense * row[k] for k in ("dw", "root", "scip") if row.get(k) is not None}
            z = {k: v for k, v in z.items() if math.isfinite(v) and abs(v) < 1e19}
            zopt = sense * opt[stem]
            tol = 1e-5 * max(1.0, abs(zopt))
            for k in ("dw", "root"):
                if k in z and z[k] > zopt + tol:
                    wrong += 1
                    row.setdefault("past_optimum", []).append(k)
            for ref, into in (("root", closed), ("scip", versus)):
                if ref in z:
                    gap = zopt - z[ref]
                    if gap > tol:
                        got = max(0.0, (z["dw"] - z[ref]) / gap) if "dw" in z else 0.0
                        row["closed_vs_" + ref] = got
                        into.append(got)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            print(n, json.dumps({k: v for k, v in row.items() if k != "path"})[:400], flush=True)
    for name, v in (("discopt root", closed), ("SCIP root", versus)):
        if v:
            print(
                f"gap closed vs {name}: mean {sum(v) / len(v):.1%} over {len(v)} open gaps, ",
                f"{sum(x > 0.01 for x in v)} above 1%",
            )
    print("executed instances:", n, "bounds past the optimum:", wrong)
    sys.exit(1 if n == 0 or wrong else 0)


if __name__ == "__main__":
    main()
