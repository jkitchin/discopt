#!/usr/bin/env python3
"""Run the ``discopt-solver`` command and SCIP's own binary on MINLPLib, paired, as panel rows.

The fair way to set the two side by side (docs/dev/minlplib-benchmark-runbook.md §10). For
each instance one worker runs both solvers back to back, in an order drawn per instance from
a fixed seed, so the pair sees the same machine load. The two arms get identical treatment:

* one process per instance, reading the same ``.nl`` file;
* one thread, time limit ``T``, relative gap ``1e-4``, absolute gap ``1e-6``;
* killed at ``T + grace`` (row ``killed="timeout"``) or when its RSS passes the same
  ``--rss-cap-mb`` (``killed="rss"``, polled every 0.25 s);
* ``solve_wall`` is the solver's own clock, which for both leaves out reading the model;
  ``wall`` is the process wall, start-up and read included.

The commands::

    discopt-solver -q <name>.nl time_limit=T threads=1 rel_gap=1e-4 abs_gap=1e-6
    scip -s <out>/scip.set -c "read <name>.nl" -c optimize -c "display statistics" -c quit

where ``scip.set`` holds ``limits/time``, ``limits/gap``, ``limits/absgap``,
``parallel/maxnthreads = 1`` and ``lp/threads = 1``, and nothing else (SCIP's defaults
otherwise, as discopt's). Rows go to ``<out>/results.jsonl`` with ``arm="cli"`` or
``arm="scip"`` as each ends, so a rerun with the same ``--out`` resumes. They are scored by
``scip_parity_panel.classify`` and drawn by ``minlplib_profiles.py --out <out> --arm cli``.

The script prints each row as it ends and, at the end, how many it wrote; it exits 1 when
there was work and it wrote none.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCIP_STATUS = {
    "optimal solution found": "optimal",
    "infeasible": "infeasible",
    "gap limit reached": "gaplimit",
    "time limit reached": "time_limit",
}


def _num(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, re.M)
    if not m:
        return None
    try:
        return float(m[1])
    except ValueError:
        return None


def _rss_mb(pid: int) -> float | None:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip()) / 1024
    except ValueError:
        return None


def _run(cmd: list[str], limit: float, rss_cap_mb: float) -> dict:
    """Run ``cmd``; kill it past ``limit`` seconds or ``rss_cap_mb``."""
    t0 = time.perf_counter()
    killed, peak, box = None, 0.0, {}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    reader = threading.Thread(
        target=lambda: box.update(zip(("so", "se"), proc.communicate(), strict=True))
    )
    reader.start()
    while reader.is_alive():
        reader.join(0.25)
        if not reader.is_alive():
            break
        rss = _rss_mb(proc.pid)
        if rss is not None:
            peak = max(peak, rss)
            if rss > rss_cap_mb and killed is None:
                killed = "rss"
                proc.kill()
        if time.perf_counter() - t0 > limit and killed is None:
            killed = "timeout"
            proc.kill()
    reader.join()
    return {
        "so": box.get("so") or "",
        "se": box.get("se") or "",
        "wall": time.perf_counter() - t0,
        "killed": killed,
        "peak_rss_mb": round(peak),
        "rc": proc.returncode,
    }


def run_cli(binary: str, nl: str, a: argparse.Namespace) -> dict:
    cmd = [binary, "-q", nl, f"time_limit={a.time_limit}", "threads=1", "rel_gap=1e-4"]
    cmd.append("abs_gap=1e-6")
    p = _run(cmd, a.time_limit + a.grace, a.rss_cap_mb)
    so = p["so"]
    m = re.search(r"^status: +(\S+)$", so, re.M)
    row = {
        "status": m[1] if m else "error",
        "objective": _num(r"^objective: +(\S+)$", so),
        "bound": _num(r"^bound: +(\S+)$", so),
        "solve_wall": _num(r"^time: +(\S+) s$", so),
        "nodes": _num(r"^nodes: +([0-9]+)$", so),
        "solver_commit": a.commit,
        "cli_version": a.cli_version,
    }
    if not m and not p["killed"]:
        row["error"] = p["se"].strip()[-400:] or f"rc={p['rc']}, no status line"
    return {**row, **{k: p[k] for k in ("wall", "killed", "peak_rss_mb", "rc")}}


def run_scip(settings: Path, nl: str, a: argparse.Namespace) -> dict:
    cmd = ["scip", "-s", str(settings), "-c", f"read {nl}", "-c", "optimize"]
    cmd += ["-c", "display statistics", "-c", "quit"]
    p = _run(cmd, a.time_limit + a.grace, a.rss_cap_mb)
    so = p["so"]
    m = re.search(r"^SCIP Status +: .*\[(.+)\]$", so, re.M)
    status = SCIP_STATUS.get(m[1], m[1]) if m else "error"
    nsol = _num(r"^Primal Bound +: \S+ \(([0-9]+) solutions?\)", so)
    primal = _num(r"^Primal Bound +: (\S+) \(", so)
    dual = _num(r"^Dual Bound +: (\S+)$", so)

    def finite(v: float | None) -> bool:
        return v is not None and abs(v) < 1e20  # SCIP prints its infinity as 1e+20

    row = {
        "status": status,
        "objective": primal if nsol and finite(primal) else None,
        "bound": dual if status != "infeasible" and finite(dual) else None,
        "solve_wall": _num(r"^Solving Time \(sec\) +: (\S+)$", so),
        "nodes": _num(r"^  nodes \(total\) +: +([0-9]+)", so),
        "scip_version": a.scip_version,
    }
    if not m and not p["killed"]:
        row["error"] = (p["se"] + so).strip()[-400:] or f"rc={p['rc']}, no status line"
    return {**row, **{k: p[k] for k in ("wall", "killed", "peak_rss_mb", "rc")}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bin", required=True, help="the discopt-solver binary")
    ap.add_argument("--corpus", required=True, help="directory of <name>.nl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4, help="pairs run at once")
    ap.add_argument("--grace", type=float, default=30.0)
    ap.add_argument("--rss-cap-mb", type=float, default=8000.0)
    ap.add_argument("--commit", default="", help="the commit the binary was built at")
    ap.add_argument("--seed", type=int, default=2026, help="seeds the per-instance order")
    a = ap.parse_args(argv)

    version = subprocess.run(["scip", "--version"], capture_output=True, text=True).stdout
    m = re.search(r"SCIP version (\S+)", version)
    if not m:
        print("scip --version printed no version; is SCIP's binary on PATH?", file=sys.stderr)
        return 2
    a.scip_version = m[1]
    a.cli_version = subprocess.run(
        [a.bin, "--version"], capture_output=True, text=True
    ).stdout.strip()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    settings = out / "scip.set"
    settings.write_text(
        f"limits/time = {a.time_limit}\nlimits/gap = 0.0001\nlimits/absgap = 1e-06\n"
        "parallel/maxnthreads = 1\nlp/threads = 1\n"
    )
    done = set()
    if res.exists():
        done = {
            (r["name"], r["arm"])
            for r in (json.loads(ln) for ln in res.read_text().splitlines() if ln.strip())
        }
    names = sorted(p.stem for p in Path(a.corpus).glob("*.nl"))
    arms = {"cli": lambda nl: run_cli(a.bin, nl, a), "scip": lambda nl: run_scip(settings, nl, a)}
    total = len(arms) * len(names)
    print(
        f"{len(names)} instances, {len(done)} rows already done, {a.workers} workers, "
        f"SCIP {a.scip_version}, discopt-solver {a.bin}",
        flush=True,
    )
    lock = threading.Lock()
    wrote = [0]

    def one(name: str) -> None:
        nl = str(Path(a.corpus) / f"{name}.nl")
        order = list(arms)
        random.Random(f"{a.seed}:{name}").shuffle(order)
        for arm in order:
            if (name, arm) in done:
                continue
            row = arms[arm](nl)
            row.update(name=name, arm=arm, rep=0, time_limit=a.time_limit, first=order[0])
            with lock:
                with res.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                wrote[0] += 1
                print(
                    f"[{len(done) + wrote[0]}/{total}] {name} {arm} {row['status']} "
                    f"obj={row['objective']} bound={row['bound']} wall={row['wall']:.2f}"
                    + (f" KILLED={row['killed']}" if row["killed"] else ""),
                    flush=True,
                )

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, names))
    print(f"EXECUTED rows written: {wrote[0]}", flush=True)
    return 0 if wrote[0] or len(done) == total else 1


if __name__ == "__main__":
    sys.exit(main())
