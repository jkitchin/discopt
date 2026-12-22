"""#2793 P0, step 1-2: how much of a corpus is block-angular?

For every instance: the shipped advisor's best coupling candidate (``advisor``), and the
Dantzig-Wolfe detectors (``dw``, ``decomposition/dantzig_wolfe/detect.py``) when they are
importable. An instance counts when a candidate has >= 2 blocks and a coupling-row
fraction <= 0.2. One process per instance with a wall cap, one JSON line each:

    python discopt_benchmarks/scripts/dw_entry_detect.py OUT.jsonl GLOB [GLOB ...] \
        [--cap 60] [--jobs 3] [--which advisor,dw]
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time


def load(path):
    if path.endswith(".nl"):
        from discopt.modeling.core import from_nl

        return from_nl(path)
    if path.endswith(".qplib"):
        from discopt.interfaces.qplib import from_qplib

        return from_qplib(path)
    from discopt.modeling._linear_files import from_mps

    return from_mps(path)


def advisor_row(model):
    adv = model.analyze_decomposition()
    rep = adv.structure()
    best = None
    for c in adv.candidates():
        if c.method.value != "lagrangian":
            continue
        frac = len(c.structure.coupling_constraints) / max(1, rep.num_constraints)
        row = dict(blocks=c.num_blocks, frac=frac, prov=c.provenance)
        if best is None or (row["blocks"] >= 2 and frac < best["frac"]):
            best = row
    return dict(nonlinear=rep.model_is_nonlinear, truncated=rep.coupling_scan_truncated, best=best)


def dw_row(model):
    from discopt.decomposition.dantzig_wolfe.detect import detect_dw_structures

    cands = detect_dw_structures(model, time_limit=30.0)
    ok = [c for c in cands if c.num_blocks >= 2]
    if not ok:
        return dict(best=None)
    b = ok[0]
    return dict(
        best=dict(blocks=b.num_blocks, frac=b.coupling_fraction, prov=b.detector, score=b.score)
    )


def _work(path, which, q):
    t0 = time.time()
    try:
        model = load(path)
        out = dict(
            t_load=time.time() - t0,
            n=int(sum(v.size for v in model._variables)),
            m=len(model._constraints),
        )
        for w in which:
            t = time.time()
            out[w] = advisor_row(model) if w == "advisor" else dw_row(model)
            out[w]["t"] = time.time() - t
        q.put(out)
    except BaseException as exc:  # noqa: BLE001 - recorded per instance, never dropped
        q.put(dict(error=f"{type(exc).__name__}: {exc}"[:300]))


def one(args):
    path, which, cap = args
    q = mp.Queue()
    p = mp.Process(target=_work, args=(path, which, q))
    p.start()
    try:
        out = q.get(timeout=cap)
    except Exception:  # noqa: BLE001 - queue.Empty: the cap, recorded as such
        out = dict(error="cap")
    if p.is_alive():
        p.terminate()
    p.join()
    return dict(name=os.path.basename(path), path=path, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--cap", type=float, default=60.0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--which", default="advisor,dw")
    a = ap.parse_args()
    paths = sorted({p for g in a.globs for p in glob.glob(g, recursive=True)}, key=os.path.getsize)
    which = a.which.split(",")
    n = 0
    from concurrent.futures import ThreadPoolExecutor

    with open(a.out, "w") as fh, ThreadPoolExecutor(a.jobs) as ex:
        for row in ex.map(one, [(p, which, a.cap) for p in paths]):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if n % 50 == 0:
                print(n, len(paths), flush=True)
    rows = [json.loads(line) for line in open(a.out)]
    for w in which:
        done = [r for r in rows if w in r]
        hit = [
            r
            for r in done
            if r[w]["best"] and r[w]["best"]["blocks"] >= 2 and r[w]["best"]["frac"] <= 0.2
        ]
        print(
            f"{w}: {len(rows)} instances, {len(done)} analyzed, {len(hit)} block-angular "
            f"({100 * len(hit) / max(1, len(rows)):.1f}%)"
        )
    print("executed comparisons:", n)
    sys.exit(0 if n else 1)


if __name__ == "__main__":
    main()
