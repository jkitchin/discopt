#!/usr/bin/env python
"""SCIP reference runs for the MINLP primal heuristics (#2441 step 0).

Two modes, one subprocess per instance (a crash or hang costs one row), one JSON
line per instance written and flushed as it finishes:

``--attribution``
    Default SCIP with a time limit. Records which heuristic found SCIP's first
    and best solution (``found by <...>`` in SCIP's statistics), and per
    heuristic its calls, solutions found and incumbent improvements ("Best"),
    from the ``Primal Heuristics`` table. This picks each discopt heuristic's
    fixtures: instances where SCIP's incumbent comes from that heuristic.

``--heuristic NAME``
    Every SCIP heuristic off except ``NAME`` (``heuristics/NAME/freq`` kept at
    its default, or ``--freq``), stopping at the first solution
    (``limits/solutions = 1``). Records whether ``NAME`` found a point, and the
    time. This is the like-for-like success set a discopt heuristic is compared
    against (layer 3 of ``docs/dev/minlp-primal-heuristics-plan.md``). A point
    SCIP finds through anything other than ``NAME`` (e.g. an LP solution that
    happens to be feasible) is recorded under its own source, not credited to
    ``NAME``.

Usage::

    python -u scripts/scip_heuristic_reference.py --attribution names.txt out.jsonl
    python -u scripts/scip_heuristic_reference.py --heuristic undercover names.txt out.jsonl

``names.txt`` holds one instance name per line; ``<nl-dir>/<name>.nl`` is read
(``--nl-dir``, default the in-repo corpus). Output stays in the scratchpad
(CLAUDE.md: no run data in the repo). Prints an executed count and exits
non-zero when no instance ran (CLAUDE.md §6).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

DEFAULT_NL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "python", "tests", "data", "minlplib_nl"
)

_FOUND_BY = re.compile(
    r"^\s*(First Solution|Primal Bound)\s*:\s*(\S+).*?found by <([^>]+)>", re.MULTILINE
)
_HEUR_ROW = re.compile(r"^\s{2}(\S[^:]*?)\s*:\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")


def parse_statistics(text: str) -> dict:
    """``first_by``, ``best_by``, ``first_obj``, ``best_obj`` and the heuristic table."""
    out: dict = {"first_by": None, "best_by": None, "first_obj": None, "best_obj": None}
    for label, obj, heur in _FOUND_BY.findall(text):
        key = "first" if label == "First Solution" else "best"
        out[f"{key}_by"] = heur
        try:
            out[f"{key}_obj"] = float(obj)
        except ValueError:
            pass
    table: dict = {}
    section = re.search(r"^Primal Heuristics\s*:.*?\n(.*?)(?=^\S)", text, re.MULTILINE | re.DOTALL)
    if section:
        for line in section.group(1).splitlines():
            m = _HEUR_ROW.match(line)
            if not m:
                continue
            name, _exec, _setup, calls, found, best = m.groups()
            if calls == "-":
                calls = "0"
            try:
                table[name.strip()] = {
                    "calls": int(calls),
                    "found": int(found),
                    "best": int(best),
                    "exec_time": float(_exec),
                }
            except ValueError:
                continue
    out["heuristics"] = table
    return out


def run_one(nl_path: str, mode: str, heuristic: str | None, time_limit: float, freq) -> dict:
    """One SCIP run in this process (called in the child)."""
    import pyscipopt

    s = pyscipopt.Model()
    s.hideOutput()
    s.readProblem(nl_path)
    s.setParam("limits/time", float(time_limit))
    s.setParam("randomization/randomseedshift", 0)
    if mode == "heuristic":
        s.setHeuristics(pyscipopt.SCIP_PARAMSETTING.OFF)
        param = f"heuristics/{heuristic}/freq"
        try:
            default = s.getParam(param)
        except Exception as exc:  # an unknown heuristic name is a usage error
            raise SystemExit(f"SCIP has no heuristic {heuristic!r} ({param}): {exc}")
        s.setParam(param, int(freq) if freq is not None else max(int(default), 1))
        s.setParam("limits/solutions", 1)
    t0 = time.perf_counter()
    s.optimize()
    wall = time.perf_counter() - t0
    with tempfile.NamedTemporaryFile("r", suffix=".txt", delete=False) as fh:
        path = fh.name
    try:
        s.writeStatistics(path)
        stats = parse_statistics(open(path).read())
    finally:
        os.unlink(path)
    rec = {
        "scip_version": str(s.version()),
        "status": s.getStatus(),
        "n_sols": int(s.getNSols()),
        "wall": wall,
        **stats,
    }
    if s.getNSols():
        rec["obj"] = float(s.getObjVal())
        rec["first_sol_time"] = min(float(s.getSolTime(x)) for x in s.getSols())
    if mode == "heuristic":
        row = stats["heuristics"].get(heuristic, {})
        rec["heuristic"] = heuristic
        rec["heuristic_calls"] = row.get("calls", 0)
        rec["heuristic_found"] = row.get("found", 0) > 0
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--attribution", action="store_true")
    g.add_argument("--heuristic", help="SCIP heuristic name, e.g. undercover, subnlp, mpec")
    ap.add_argument("names", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--nl-dir", default=DEFAULT_NL_DIR)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--freq", type=int, default=None)
    ap.add_argument("--child", nargs=1, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    mode = "attribution" if args.attribution else "heuristic"

    if args.child:
        rec = run_one(args.child[0], mode, args.heuristic, args.time_limit, args.freq)
        print("RESULT " + json.dumps(rec), flush=True)
        return 0

    if args.names is None or args.out is None:
        ap.error("names and out are required")
    names = [ln.strip() for ln in open(args.names) if ln.strip() and not ln.startswith("#")]
    executed = 0
    with open(args.out, "w") as out:
        for name in names:
            nl = os.path.join(args.nl_dir, f"{name}.nl")
            if not os.path.exists(nl):
                print(f"{name}: missing {nl}", flush=True)
                continue
            cmd = [sys.executable, "-u", os.path.abspath(__file__), "--child", nl]
            cmd += ["--attribution"] if args.attribution else ["--heuristic", args.heuristic]
            cmd += ["--time-limit", str(args.time_limit)]
            if args.freq is not None:
                cmd += ["--freq", str(args.freq)]
            try:
                p = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=args.time_limit * 3 + 60
                )
                lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
                if lines:
                    rec = json.loads(lines[-1][len("RESULT ") :])
                else:
                    rec = {"error": (p.stderr or p.stdout)[-500:], "returncode": p.returncode}
            except subprocess.TimeoutExpired:
                rec = {"error": "timeout"}
            rec = {"name": name, "mode": mode, **rec}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            executed += 1
            print(
                f"{name}: {rec.get('status', rec.get('error'))} "
                f"first_by={rec.get('first_by')} best_by={rec.get('best_by')} "
                f"found={rec.get('heuristic_found')}",
                flush=True,
            )
    print(f"EXECUTED {executed}", flush=True)
    return 0 if executed else 1


if __name__ == "__main__":
    sys.exit(main())
