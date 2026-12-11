"""Why the native spatial kernel declines each instance, measured inside a real solve.

For each MINLPLib name in the input file, a subprocess solves the instance
(``time_limit=3`` unless ``--time-limit`` says otherwise) with
``build_spatial_kernel_spec`` wrapped. The first producer
call runs under ``sys.settrace``. For each nested ``_attempt`` that declines
(``attempts``) it records the return line, the relaxation's lifted maps and
univariate atom names (``rel``) and the free-column count (``free_cols``), when
the attempt got that far; an exception leaving ``_attempt`` is recorded in
``attempt_exceptions`` instead. The record also holds the bounds the solver
passed (how many are infinite), whether the kernel accepted, and the route the
solve took. A solve that never calls the
producer (convex route, MILP, presolve) has ``ncalls == 0``.

Usage:  python -u scripts/kernel_decline_scan.py names.txt out.jsonl [--time-limit T]
        [--corpus DIR]

The producer declines inside its nested ``_attempt``, so the outer function's
return line (``line``) is the same for every decline. ``attempt_lines`` holds the
line of each ``_attempt`` call that returned ``None`` (the probe-box attempt, then
the #2421 sub-box retry); that is the decline site. A model whose setup outlasts
the time limit never reaches the producer (``ncalls == 0``); raise
``--time-limit`` before classifying it (gastrans582: 0 calls at 3 s, accepted at
30 s).

Return lines are line numbers in ``spatial_producer.py`` at the commit measured;
map them back to decline sites before comparing runs across commits.
See docs/dev/kernel-decline-families.md.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CORPUS = os.path.expanduser("~/Dropbox/projects/discopt-minlp-benchmark/minlplib/nl")
PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python", "discopt")

CHILD = r"""
import dis, json, sys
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
    return local

def rel_summary(rel):
    d = {}
    for k in ("trilinear_map", "multilinear_map", "ratio_map", "composite_multivar_specs"):
        v = getattr(rel, k, None)
        if v:
            d[k] = len(v)
    d["atoms"] = sorted({a[0] for a in getattr(rel, "univariate_atom_specs", [])})
    return d

# One entry per ``_attempt`` call that returned ``None``: its return line and the
# relaxation / free-column state it had (both are ``_attempt`` locals since #2421).
# An exception that leaves ``_attempt`` also fires a ``return`` event with
# ``arg=None``; it is recorded in ``attempt_exceptions``, not as a decline. An
# ``exception`` event followed by a ``line`` event was caught inside the frame.
attempts = []
attempt_exceptions = []
pending_exc = {}

def attempt_local(frame, ev, arg):
    key = id(frame)
    if ev == "exception":
        pending_exc[key] = arg[0].__name__
    elif ev == "return":
        # A ``line`` event cannot clear the exception: on Python 3.12 an exception
        # that escapes a ``try: ... except SomeError:`` fires a ``line`` event at
        # the ``except`` line during the type check. The opcode the frame returns
        # at is decisive: RETURN_VALUE / RETURN_CONST for a real return, RERAISE
        # (or another raise) for an escaping exception.
        exc = pending_exc.pop(key, None)
        op = dis.opname[frame.f_code.co_code[frame.f_lasti]]
        if not op.startswith("RETURN_"):
            attempt_exceptions.append(dict(line=frame.f_lineno, exc=exc, op=op))
        elif arg is None:
            rec = dict(line=frame.f_lineno)
            rel = frame.f_locals.get("rel")
            if rel is not None:
                rec["rel"] = rel_summary(rel)
            if "free_cols" in frame.f_locals:
                rec["free_cols"] = len(frame.f_locals["free_cols"])
            attempts.append(rec)
    return attempt_local


def glob(frame, ev, arg):
    if frame.f_code is code:
        return local
    if frame.f_code.co_name == "_attempt" and frame.f_code.co_filename == code.co_filename:
        return attempt_local
    return None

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
r = from_nl(sys.argv[1]).solve(time_limit=float(sys.argv[3]))
out["calls"] = calls[:3]
out["attempt_lines"] = [a["line"] for a in attempts]
out["attempts"] = attempts
out["attempt_exceptions"] = attempt_exceptions
out["ncalls"] = len(calls)
out["accepted"] = bool(calls) and calls[0]["ok"]
out["route"] = (r.algorithm_route or "")[:30]
print(json.dumps(out))
"""


def one(name: str, time_limit: float, corpus: str = CORPUS) -> dict:
    try:
        cp = subprocess.run(
            [sys.executable, "-c", CHILD, f"{corpus}/{name}.nl", PKG, str(time_limit)],
            capture_output=True,
            text=True,
            timeout=120 + 2 * time_limit,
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names")
    ap.add_argument("out")
    ap.add_argument("--time-limit", type=float, default=3.0)
    ap.add_argument("--corpus", default=CORPUS, help="directory holding <name>.nl")
    args = ap.parse_args()
    names = [s.strip() for s in open(args.names) if s.strip()]
    n = 0
    traced = 0  # records with a solve that ran to the end (CLAUDE.md section 6)
    with ThreadPoolExecutor(5) as ex, open(args.out, "w") as fo:
        for d in ex.map(lambda nm: one(nm, args.time_limit, args.corpus), names):
            fo.write(json.dumps(d) + "\n")
            fo.flush()
            n += 1
            traced += "err" not in d
            print(n, d["name"], d.get("attempt_lines"), d.get("err", ""), flush=True)
    print("EXECUTED", n, "TRACED", traced)
    if traced == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
