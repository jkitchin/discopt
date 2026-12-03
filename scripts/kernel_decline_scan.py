"""Why the native spatial kernel declines each instance, measured inside a real solve.

For each MINLPLib name in the input file, a subprocess solves the instance
(``time_limit=3``) with ``build_spatial_kernel_spec`` wrapped. The first producer
call runs under ``sys.settrace``, which records the line where the producer
returns and the relaxation's lifted maps and univariate atom names. The record
also holds the bounds the solver passed (how many are infinite), whether the
kernel accepted, and the route the solve took. A solve that never calls the
producer (convex route, MILP, presolve) has ``ncalls == 0``.

Usage:  python -u scripts/kernel_decline_scan.py names.txt out.jsonl

Return lines are line numbers in ``spatial_producer.py`` at the commit measured;
map them back to decline sites before comparing runs across commits.
See docs/dev/kernel-decline-families.md.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CORPUS = os.path.expanduser("~/Dropbox/projects/discopt-minlp-benchmark/minlplib/nl")
PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python", "discopt")

CHILD = r"""
import json, sys
import numpy as np
import discopt
assert discopt.__file__.startswith(sys.argv[2]), (discopt.__file__, sys.argv[2])
from discopt.modeling import from_nl
import discopt._relax.spatial_producer as spm

code = spm.build_spatial_kernel_spec.__code__
out = {}

def local(frame, ev, arg):
    if ev == "return":
        out["line"] = frame.f_lineno
        out["none"] = arg is None
        rel = frame.f_locals.get("rel")
        if rel is not None:
            d = {}
            for k in ("trilinear_map", "multilinear_map", "ratio_map", "composite_multivar_specs"):
                v = getattr(rel, k, None)
                if v:
                    d[k] = len(v)
            d["atoms"] = sorted({a[0] for a in getattr(rel, "univariate_atom_specs", [])})
            out["rel"] = d
        if "free_cols" in frame.f_locals:
            out["free_cols"] = len(frame.f_locals["free_cols"])
    return local

def glob(frame, ev, arg):
    return local if frame.f_code is code else None

def n_infinite(bounds):
    lo, hi = (np.asarray(b, dtype=np.float64) for b in bounds)
    bad = ~np.isfinite(lo) | ~np.isfinite(hi) | (np.abs(lo) >= 1e19) | (np.abs(hi) >= 1e19)
    return int(bad.sum())

real = spm.build_spatial_kernel_spec
calls = []

def wrap(model, bounds=None, deadline=None, **kw):
    first = not calls
    if first:
        sys.settrace(glob)
    try:
        s = real(model, bounds=bounds, deadline=deadline, **kw)
    finally:
        if first:
            sys.settrace(None)
    ninf = None if bounds is None else n_infinite(bounds)
    calls.append(dict(ok=s is not None, ninf=ninf))
    return s

spm.build_spatial_kernel_spec = wrap
r = from_nl(sys.argv[1]).solve(time_limit=3.0)
out["calls"] = calls[:3]
out["ncalls"] = len(calls)
out["accepted"] = bool(calls) and calls[0]["ok"]
out["route"] = (r.algorithm_route or "")[:30]
print(json.dumps(out))
"""


def one(name: str) -> dict:
    try:
        cp = subprocess.run(
            [sys.executable, "-c", CHILD, f"{CORPUS}/{name}.nl", PKG],
            capture_output=True,
            text=True,
            timeout=120,
        )
        # The solve may print its own lines; the record is the last JSON object.
        recs = [x for x in cp.stdout.strip().splitlines() if x.startswith('{"')]
        if recs:
            d = json.loads(recs[-1])
        else:
            d = dict(err=(cp.stderr.strip().splitlines() or ["noout"])[-1][:160])
    except subprocess.TimeoutExpired:
        d = dict(err="timeout")
    d["name"] = name
    return d


def main() -> None:
    names = [s.strip() for s in open(sys.argv[1]) if s.strip()]
    n = 0
    with ThreadPoolExecutor(5) as ex, open(sys.argv[2], "w") as fo:
        for d in ex.map(one, names):
            fo.write(json.dumps(d) + "\n")
            fo.flush()
            n += 1
            print(n, d["name"], d.get("line"), d.get("err", ""), flush=True)
    print("EXECUTED", n)
    if n == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
