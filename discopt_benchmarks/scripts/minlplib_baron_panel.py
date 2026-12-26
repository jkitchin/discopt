#!/usr/bin/env python3
"""BARON on the full MINLPLib corpus, written as ``scip_parity_panel.py`` rows.

The panel (docs/dev/minlplib-benchmark-runbook.md) runs discopt and SCIP from the
``.nl`` files. BARON cannot join it there: the AMPL BARON binary is demo-licensed
(10 variables, 10 constraints) and refuses anything larger without saying so in a
way the harness sees. The full license lives inside GAMS, which reads ``.gms``. So
this script runs, per instance,

    gams <name>.gms minlp=baron optcr=1e-4 optca=1e-6 reslim=<T> threads=1

with the panel's gap settings (``scip_parity_panel.GAP``/``ABSGAP``), reads the GAMS
trace record, and appends one row per instance to ``<out>/results.jsonl`` in the
panel's format (``arm="baron"``). ``scip_parity_panel.classify`` and
``minlplib_profiles.py`` then score and plot BARON exactly like the other arms.

The ``.gms`` sources come from ``minlplib.org/gms/<name>.gms`` (the canonical GAMS
models, so no ``.nl`` conversion). They are cached in ``--gms-dir``; ``--fetch``
downloads missing ones with a generic User-Agent (``DISCOPT_BENCH_UA`` overrides it).

Each instance is checked for the license: a row whose listing does not name the
full license, or that names the demo license, stops the run (exit 3). That is the
failure signature recorded in CLAUDE.md ("The 3-way head-to-head").

Runs are serial: each BARON job takes a seat of a floating network license.
Rerunning with the same ``--out`` resumes, skipping instances already written.

Usage::

    python -u discopt_benchmarks/scripts/minlplib_baron_panel.py --out <dir> \\
        --corpus $M/minlplib/nl --time-limit 30 [--fetch] [--names-file list.txt]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_GMS_DIR = REPO / "reports" / "gms_cache"
DEFAULT_GAMS = "/Library/Frameworks/GAMS.framework/Versions/Current/Resources/gams"
GMS_URL = "https://www.minlplib.org/gms/{name}.gms"
GAP, ABSGAP = 1e-4, 1e-6  # scip_parity_panel.GAP / ABSGAP
KILL_GRACE_S = 60.0
FULL_LICENSE = "Floating Network License"
DEMO = re.compile(r"demo license|community license", re.I)
VERSION = re.compile(r"BARON version (\S+)\.")

# GAMS model statuses. 1 is a proved global optimum for BARON; 4, 10 and 19 assert
# that no feasible point exists. 5 and 6 (locally/intermediate infeasible) do not.
OPTIMAL = {1}
INFEASIBLE = {4, 10, 19}
TRACE_FIELDS = [
    "InputFileName",
    "ModelType",
    "SolverName",
    "NLP",
    "MIP",
    "JulianDate",
    "Direction",
    "NumberOfEquations",
    "NumberOfVariables",
    "NumberOfDiscreteVariables",
    "NumberOfNonZeros",
    "NumberOfNonlinearNonZeros",
    "OptionFile",
    "ModelStatus",
    "SolverStatus",
    "ObjectiveValue",
    "ObjectiveValueEstimate",
    "SolverTime",
    "NumberOfIterations",
    "NumberOfDomainViolations",
    "NumberOfNodes",
]


def _num(s: str | None) -> float | None:
    """A finite trace number, else ``None`` (GAMS writes ``NA`` and +/-1e300 sentinels)."""
    if s is None:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) and abs(v) < 1e19 else None


def parse_trace(text: str) -> dict[str, str]:
    """The one data record of a ``traceopt=3`` trace file, keyed by field name."""
    recs = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("*")]
    if len(recs) != 1:
        raise ValueError(f"expected one trace record, found {len(recs)}")
    vals = next(csv.reader([recs[0]]))
    return dict(zip(TRACE_FIELDS, vals, strict=False))


def row_from_trace(tr: dict[str, str]) -> dict[str, Any]:
    """Panel fields from a trace record: status, objective, bound, maximize, times."""
    ms = int(float(tr["ModelStatus"]))
    obj = _num(tr.get("ObjectiveValue"))
    if ms in OPTIMAL:
        status = "optimal"
    elif ms in INFEASIBLE:
        status, obj = "infeasible", None
    else:
        status = "time_limit" if obj is not None else "no_solution"
    return {
        "status": status,
        "objective": obj,
        "bound": _num(tr.get("ObjectiveValueEstimate")),
        "maximize": tr.get("Direction") == "1",
        "solve_wall": _num(tr.get("SolverTime")),
        "nodes": int(_num(tr.get("NumberOfNodes")) or 0),
        "model_status": ms,
        "solver_status": int(float(tr["SolverStatus"])),
    }


def fetch(name: str, gms_dir: Path) -> Path | None:
    dst = gms_dir / f"{name}.gms"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    ua = os.environ.get("DISCOPT_BENCH_UA", "discopt-bench")
    req = urllib.request.Request(GMS_URL.format(name=name), headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if not data:
        return None
    gms_dir.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    time.sleep(0.2)
    return dst


def run_one(gams: str, gms: Path, tl: float) -> dict[str, Any]:
    """One BARON solve in a scratch directory; the panel row minus name/arm/rep."""
    with tempfile.TemporaryDirectory(prefix="baron_") as td:
        work = Path(td)
        shutil.copy(gms, work / gms.name)
        cmd = [
            gams, gms.name, "minlp=baron", "miqcp=baron", "nlp=baron", "qcp=baron",
            "mip=baron", "lp=baron", f"optcr={GAP}", f"optca={ABSGAP}", f"reslim={tl}",
            "threads=1", "lo=0", "trace=t.trc", "traceopt=3",
        ]  # fmt: skip
        t0 = time.perf_counter()
        killed = False
        try:
            subprocess.run(cmd, cwd=work, capture_output=True, timeout=tl + KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            killed = True
        wall = time.perf_counter() - t0
        lst = work / gms.with_suffix(".lst").name
        lst_text = lst.read_text(errors="replace") if lst.is_file() else ""
        row: dict[str, Any] = {"wall": wall, "killed": killed, "time_limit": tl}
        m = VERSION.search(lst_text)
        row["baron_version"] = m.group(1) if m else None
        row["license_full"] = FULL_LICENSE in lst_text
        row["license_demo"] = bool(DEMO.search(lst_text))
        trc = work / "t.trc"
        if killed or not trc.is_file():
            row.update(status="error", error="killed" if killed else "no trace record")
            return row
        try:
            row.update(row_from_trace(parse_trace(trc.read_text())))
        except (ValueError, KeyError) as exc:
            row.update(status="error", error=f"trace: {exc}")
        return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True, help="the MINLPLib .nl directory (names)")
    ap.add_argument("--names-file", help="one instance name per line; default: the corpus")
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--gms-dir", default=str(DEFAULT_GMS_DIR))
    ap.add_argument("--gams", default=os.environ.get("GAMS", DEFAULT_GAMS))
    ap.add_argument("--fetch", action="store_true", help="download missing .gms sources")
    a = ap.parse_args(argv)

    if a.names_file:
        names = [s.strip() for s in Path(a.names_file).read_text().split() if s.strip()]
    else:
        names = sorted(p.stem for p in Path(a.corpus).glob("*.nl"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = set()
    if res.is_file():
        done = {json.loads(ln)["name"] for ln in res.read_text().splitlines() if ln.strip()}
    gams_version = subprocess.run([a.gams, "?"], capture_output=True, text=True).stdout
    gv = re.search(r"GAMS Base Module (\S+)", gams_version)
    gms_dir = Path(a.gms_dir)

    ran = 0
    todo = [n for n in names if n not in done]
    print(f"{len(names)} names, {len(done)} already in {res}, {len(todo)} to run", flush=True)
    for i, name in enumerate(todo, 1):
        gms = fetch(name, gms_dir) if a.fetch else gms_dir / f"{name}.gms"
        base = {"name": name, "arm": "baron", "rep": 0, "gams_version": gv and gv.group(1)}
        if gms is None or not gms.is_file():
            row = {**base, "status": "error", "error": "no .gms source", "wall": 0.0}
        else:
            row = {**base, **run_one(a.gams, gms, a.time_limit)}
            if row["license_demo"] or (row["status"] != "error" and not row["license_full"]):
                print(f"LICENSE: {name} did not run under the full BARON license; stopping")
                return 3
        with res.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        ran += 1
        print(
            f"[{i}/{len(todo)}] {name} {row['status']} obj={row.get('objective')} "
            f"bound={row.get('bound')} wall={row['wall']:.2f}",
            flush=True,
        )
    print(f"EXECUTED: {ran} instances run, {len(done) + ran} rows in {res}", flush=True)
    return 0 if ran or done else 2


if __name__ == "__main__":
    raise SystemExit(main())
