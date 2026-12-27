#!/usr/bin/env python3
"""Run the ``discopt-solver`` command on MINLPLib, one process per instance, as panel rows.

The command is the Python-free Rust solver (``crates/discopt-solver``). Each instance is one
process, timed as SCIP is in ``scip_parity_panel.py``::

    discopt-solver -q <name>.nl time_limit=<T> threads=1 rel_gap=1e-4

Rows go to ``<out>/results.jsonl`` (``arm="cli"``), one per instance, appended as each ends,
so a rerun with the same ``--out`` resumes. A row has the status, objective and bound of the
command's result block, the process wall, ``solve_wall`` from its ``time:`` line, the node
count, the build's commit (``solver_commit``) and ``cli_version`` from ``--version``. A
process past ``time_limit + grace`` is killed (``killed=true``); a run with no ``status:``
line is an ``error`` row carrying the tail of stderr. ``scip_parity_panel.classify`` scores
the rows exactly as it scores discopt and SCIP, and ``minlplib_profiles.py --cli-from``
draws them (docs/dev/minlplib-benchmark-runbook.md §9).

Build the command first, in release mode (``cargo build --release -p discopt-solver``), and
pass its path and the commit it was built at. The script prints each instance as it ends and,
at the end, how many rows it wrote; it exits 1 when there was work and it wrote none.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _num(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, re.M)
    if not m:
        return None
    try:
        return float(m[1])
    except ValueError:
        return None


def parse(stdout: str) -> dict:
    """The fields of the command's result block (``status:``, ``objective:``, ...)."""
    m = re.search(r"^status: +(\S+)$", stdout, re.M)
    return {
        "status": m[1] if m else "error",
        "objective": _num(r"^objective: +(\S+)$", stdout),
        "bound": _num(r"^bound: +(\S+)$", stdout),
        "solve_wall": _num(r"^time: +(\S+) s$", stdout),
        "nodes": _num(r"^nodes: +([0-9]+)$", stdout),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bin", required=True, help="the discopt-solver executable")
    ap.add_argument("--corpus", required=True, help="directory of MINLPLib .nl files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--grace", type=float, default=30.0, help="seconds past the limit to kill")
    ap.add_argument("--commit", default="", help="the commit the binary was built at")
    ap.add_argument("--instances", help="comma-separated names (default: every .nl)")
    a = ap.parse_args(argv)

    version = subprocess.run([a.bin, "--version"], capture_output=True, text=True).stdout
    version = version.strip().split()[-1] if version.strip() else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        done = {json.loads(ln)["name"] for ln in res.read_text().splitlines() if ln.strip()}
    names = sorted(p.stem for p in Path(a.corpus).glob("*.nl"))
    if a.instances:
        wanted = set(a.instances.split(","))
        names = [n for n in names if n in wanted]
    todo = [n for n in names if n not in done]
    print(f"{len(names)} instances, {len(todo)} to run, {a.workers} workers, {a.bin}", flush=True)
    lock = threading.Lock()
    count, wrote = [len(done)], [0]

    def one(name: str) -> None:
        cmd = [
            a.bin,
            "-q",
            str(Path(a.corpus) / f"{name}.nl"),
            f"time_limit={a.time_limit:g}",
            "threads=1",
            "rel_gap=1e-4",
        ]
        t0 = time.perf_counter()
        killed = False
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            so, se = p.communicate(timeout=a.time_limit + a.grace)
        except subprocess.TimeoutExpired:
            p.kill()
            so, se = p.communicate()
            killed = True
        wall = time.perf_counter() - t0
        row = {
            "name": name,
            "arm": "cli",
            "rep": 0,
            "wall": wall,
            "rc": p.returncode,
            "killed": killed,
            "time_limit": a.time_limit,
            "solver_commit": a.commit,
            "cli_version": version,
            **parse(so),
        }
        if row["status"] == "error":
            row["error"] = (se or "").strip()[-400:] or f"rc={p.returncode}, no status line"
        with lock:
            with res.open("a") as f:
                f.write(json.dumps(row) + "\n")
            count[0] += 1
            wrote[0] += 1
            print(
                f"[{count[0]}/{len(names)}] {name} {row['status']} obj={row['objective']} "
                f"bound={row['bound']} wall={wall:.2f}",
                flush=True,
            )

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print(f"EXECUTED rows written: {wrote[0]}", flush=True)
    return 0 if wrote[0] or not todo else 1


if __name__ == "__main__":
    sys.exit(main())
