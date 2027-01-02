#!/usr/bin/env python3
"""SCIP-parity panel: discopt vs SCIP on every MINLPLib ``.nl`` (SP-0 of
``docs/dev/scip-parity-plan.md``).

The instrument behind the plan's scoreboard (§5), bucket table, route table and
protect list. Extends ``scip_wins_screen.py`` (which screens small instances) to
the whole corpus under the plan's measurement rules:

* every instance is solved by every arm before the next one starts, in an arm
  order shuffled per instance (seeded by its name), so the arms interleave;
* ``--workers`` instances run at once, and a new one starts only while the
  1-minute load average is at most ``--max-load``;
* every child gets ``OMP/OPENBLAS/MKL/RAYON_NUM_THREADS=1`` and SCIP
  ``parallel/maxnthreads=1``, but a discopt solve on HiGHS still runs several threads
  unless ``--pin`` is given (tls4: 14.6 CPU seconds in 4.8 s of wall);
* every solve runs at ``gap = 1e-4``, ``absgap = 1e-6``;
* a child is killed at ``time_limit + 60`` s or when its RSS exceeds
  ``--rss-cap-mb`` (default 4.5 GB), and the row records which;
* every discopt incumbent is ``verify_point``-ed on a fresh parse, at any status;
* rows carry ``discopt.__file__``, its version and git commit, the solve's
  ``algorithm_route`` and ``root_time``, and SCIP and pyscipopt versions.

Results are appended to ``<out>/results.jsonl`` as each arm finishes, so a rerun
resumes. ``analyze`` classifies every row against ``minlplib.solu`` (abs 1e-6,
rel 1e-4; SCIP ``gaplimit`` scores as optimal; a finite bound crossing a known
value is ``wrong`` at any status) and prints the four-way split, the SCIP-only
bucket and route tables, the protect list, wall overruns and an executed-row
count. It exits non-zero on zero rows, on any discopt ``wrong`` and on any
discopt incumbent that fails verification.

SCIP rows are reused across iterations while the pyscipopt version is unchanged:
``--scip-from <results.jsonl>`` reads the SCIP arm from an earlier run (and
``import-scip-csv`` converts the plan's first SCIP export once). ``analyze``
refuses to mix pyscipopt versions.

Usage::

    python -u discopt_benchmarks/scripts/scip_parity_panel.py run --out <dir> \\
        --corpus <minlplib>/nl --arms discopt --time-limit 30 --workers 3
    python discopt_benchmarks/scripts/scip_parity_panel.py analyze --out <dir> \\
        --solu <minlplib>/minlplib.solu --sense-csv <minlplib>/instancedata.csv \\
        --scip-from <earlier>/results.jsonl

A flag A/B uses the same driver: ``--arms base,cand --env cand:DISCOPT_X=1``.
Arm names other than ``scip`` run discopt.

Two discopt arms, measured with repetitions (#2795)::

    python -u discopt_benchmarks/scripts/scip_parity_panel.py run --out <dir> \\
        --corpus <nl dir> --names-file <names> --arms highs,rust \\
        --env rust:PYTHONPATH=<dir whose sitecustomize.py blocks highspy> \\
        --reps 4 --permute --pin --workers 2
    python discopt_benchmarks/scripts/scip_parity_panel.py compare --out <dir> \\
        --solu <minlplib>/minlplib.solu --base highs --cand rust

* ``--reps N`` solves every instance N times per arm. With ``--permute``, repetition
  ``r >= 1`` solves a copy with rows and columns permuted by seed ``r``
  (``permute_nl``), the same copy in every arm: a deterministic solve repeats itself, so
  only a reordering shows how much of a result is the path.
* ``--pin`` gives each worker one core of its own (Linux). ``OMP_NUM_THREADS=1`` does not
  reach HiGHS, which runs a worker thread per second core it may use; how much that is
  worth depends on the model (one core against two: edgecross10-040 6.5 against 6.3 s,
  toroidal2g20_5555 20 against 8 s). Pinned, an arm that uses HiGHS and one that does not
  get the same hardware; unpinned, the comparison is of what a user gets. Say which one a
  number comes from. Every row records ``cpu_s``.
* ``compare`` prints certified counts, the wall ratio over the solves both arms certified
  (geometric mean over instances, 95 % bootstrap interval over instances), and the
  instances where ``cand`` certified less often.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import queue
import random
import resource
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

GAP = 1e-4
ABSGAP = 1e-6
KILL_GRACE_S = 60.0
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}
MARK = "@@RESULT@@"
CORE_VAR = "SCIP_PARITY_PANEL_CORE"

# --------------------------------------------------------------------------- #
# Children: one solve, one JSON line on stdout.
# --------------------------------------------------------------------------- #


def _finite(v: Any) -> float | None:
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) and abs(v) < 1e19 else None


def _git(cwd: Path, *args: str) -> str | None:
    """``git <args>`` in ``cwd``; ``None`` when git or the checkout is absent."""
    try:
        out = subprocess.run(
            ["git", "-C", str(cwd), *args], capture_output=True, text=True, timeout=10
        )
    except OSError:  # no git executable: the row records None, never a guess
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _provenance(discopt_file: str) -> dict:
    """Which code a discopt row measured.

    ``git_commit`` is the checkout's HEAD; ``solver_commit`` is the newest commit
    touching the solver (``python/discopt``, ``crates``), which stays the same when
    only scripts, tests or docs move on; ``solver_dirty`` flags uncommitted solver
    changes, which make both commits an understatement.
    """
    pkg = Path(discopt_file).resolve().parent
    top = _git(pkg, "rev-parse", "--show-toplevel")
    if not top:
        return {"git_commit": None, "solver_commit": None, "solver_dirty": None}
    paths = ["python/discopt", "crates"]
    dirty = _git(Path(top), "status", "--porcelain", "--", *paths)
    return {
        "git_commit": _git(Path(top), "rev-parse", "HEAD"),
        "solver_commit": _git(Path(top), "log", "-1", "--format=%H", "--", *paths),
        "solver_dirty": None if dirty is None else bool(dirty),
    }


def child_discopt(nl: str, tl: float) -> dict:
    import discopt
    from discopt.modeling.core import ObjectiveSense, from_nl

    out: dict[str, Any] = {
        "discopt_file": discopt.__file__,
        "discopt_version": getattr(discopt, "__version__", None),
        **_provenance(discopt.__file__),
    }
    t = time.perf_counter()
    m = from_nl(nl)
    out["parse_s"] = time.perf_counter() - t
    out["maximize"] = m._objective is not None and m._objective.sense == ObjectiveSense.MAXIMIZE
    r = m.solve(time_limit=tl)
    out.update(
        status=str(r.status),
        objective=_finite(r.objective),
        bound=_finite(r.bound),
        gap=_finite(r.gap),
        solve_wall=_finite(r.wall_time),
        nodes=getattr(r, "node_count", None),
        gap_certified=getattr(r, "gap_certified", None),
        route=getattr(r, "algorithm_route", None),
        root_time=_finite(getattr(r, "root_time", None)),
    )
    if r.x is not None and r.objective is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from scip_wins_screen import _verify_incumbent  # fresh parse, verify_point

        out.update(_verify_incumbent(nl, r.x))
    return out


def child_scip(nl: str, tl: float) -> dict:
    import pyscipopt

    m = pyscipopt.Model()
    m.hideOutput()
    out: dict[str, Any] = {
        "scip_version": str(m.version()),
        "pyscipopt_version": pyscipopt.__version__,
    }
    t = time.perf_counter()
    m.readProblem(nl)
    out["parse_s"] = time.perf_counter() - t
    m.setParam("limits/time", tl)
    m.setParam("limits/gap", GAP)
    m.setParam("limits/absgap", ABSGAP)
    m.setParam("parallel/maxnthreads", 1)
    m.optimize()
    st = {"timelimit": "time_limit"}.get(m.getStatus(), m.getStatus())
    has = m.getNSols() > 0
    out.update(
        status=st,
        objective=_finite(m.getPrimalbound()) if has else None,
        bound=_finite(m.getDualbound()),
        gap=_finite(m.getGap()),
        solve_wall=m.getSolvingTime(),
        nodes=m.getNNodes(),
    )
    return out


def child_main(kind: str, nl: str, tl: float) -> None:
    core = os.environ.get(CORE_VAR)
    if core is not None:  # before any solver import: HiGHS sizes its thread pool from it
        os.sched_setaffinity(0, {int(core)})
    # No except here: a crash is the parent's to record (non-zero rc, stderr kept).
    out = child_scip(nl, tl) if kind == "scip" else child_discopt(nl, tl)
    use = resource.getrusage(resource.RUSAGE_SELF)
    out["cpu_s"] = round(use.ru_utime + use.ru_stime, 3)
    print(MARK + json.dumps(out, default=str), flush=True)


# --------------------------------------------------------------------------- #
# Driver.
# --------------------------------------------------------------------------- #


def _rss_mb(pid: int) -> float | None:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    s = out.stdout.strip()
    return float(s) / 1024.0 if s else None


def _run_child(python: str, kind: str, nl: str, tl: float, env: dict, rss_cap_mb: float) -> dict:
    cmd = [python, "-u", str(Path(__file__).resolve()), "_child", kind, nl, str(tl)]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    killed: list[str] = []
    peak = [0.0]

    def watch() -> None:
        while proc.poll() is None:
            if time.perf_counter() - t0 > tl + KILL_GRACE_S:
                killed.append("timeout")
                proc.kill()
                return
            rss = _rss_mb(proc.pid)
            if rss is not None:
                peak[0] = max(peak[0], rss)
                if rss > rss_cap_mb:
                    killed.append("rss")
                    proc.kill()
                    return
            time.sleep(1.0)

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    stdout, stderr = proc.communicate()
    wall = time.perf_counter() - t0
    w.join()
    row: dict[str, Any] = {
        "wall": round(wall, 3),
        "rc": proc.returncode,
        "killed": killed[0] if killed else None,
        "peak_rss_mb": round(peak[0]),
    }
    lines = [ln for ln in stdout.splitlines() if ln.startswith(MARK)]
    if lines:
        row.update(json.loads(lines[-1][len(MARK) :]))
    else:
        row["error"] = "no result line"
        row["stderr_tail"] = stderr[-2000:]
    return row


def _parse_env(specs: list[str]) -> dict[str, dict[str, str]]:
    per: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for s in specs:
        arm, kv = s.split(":", 1)
        k, v = kv.split("=", 1)
        per[arm][k] = v
    return per


def _done(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    rows = map(json.loads, path.read_text().splitlines())
    return {(r["name"], r["arm"], r.get("rep", 0)) for r in rows}


def _physical_cores() -> list[int]:
    """One allowed CPU per physical core (hyperthread siblings share one)."""
    if not hasattr(os, "sched_getaffinity"):
        raise SystemExit("--pin needs sched_setaffinity (Linux)")
    seen: set[str] = set()
    out = []
    for c in sorted(os.sched_getaffinity(0)):
        f = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        sib = f.read_text().strip() if f.is_file() else str(c)
        if sib not in seen:
            seen.add(sib)
            out.append(c)
    return out


def _copy_of(corpus: Path, name: str, rep: int, permute: bool, out: Path) -> Path:
    """The ``.nl`` repetition ``rep`` solves: the original, or its seed-``rep`` permutation."""
    src = corpus / f"{name}.nl"
    if rep == 0 or not permute:
        return src
    dst = out / "permuted" / f"{name}_p{rep}.nl"
    if not dst.is_file():
        from discopt.validation.nl_invariance import permute_nl

        dst.parent.mkdir(exist_ok=True)
        text = permute_nl(src.read_text(encoding="latin-1"), rep)[0]
        dst.write_text(text, encoding="latin-1")
    return dst


def cmd_run(a: argparse.Namespace) -> int:
    corpus = Path(a.corpus)
    if a.names_file:
        names = [ln.strip() for ln in Path(a.names_file).read_text().split() if ln.strip()]
    else:
        names = sorted(p.stem for p in corpus.glob("*.nl"))
    missing = [n for n in names if not (corpus / f"{n}.nl").is_file()]
    if missing:
        raise SystemExit(f"missing .nl for {len(missing)} names, e.g. {missing[:5]}")
    arms = a.arms.split(",")
    envs = _parse_env(a.env)
    pythons = dict(s.split("=", 1) for s in a.python)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = _done(res)
    todo = [
        (n, rep)
        for rep in range(a.reps)
        for n in names
        if any((n, arm, rep) not in done for arm in arms)
    ]
    cores: queue.SimpleQueue[int] = queue.SimpleQueue()
    if a.pin:
        have = _physical_cores()
        if len(have) < a.workers:
            raise SystemExit(f"--pin: {a.workers} workers but {len(have)} cores")
        for c in have[: a.workers]:
            cores.put(c)
    print(f"{len(names)} instances x {a.reps}, {len(todo)} to run, arms {arms}", flush=True)
    if a.permute:  # before the first timed solve, and a model it cannot permute stops here
        for n, rep in todo:
            _copy_of(corpus, n, rep, True, out)
    lock = threading.Lock()
    count = [0]

    def one(job: tuple[str, int]) -> None:
        name, rep = job
        core = cores.get() if a.pin else None
        try:
            _one(name, rep, core)
        finally:
            if core is not None:
                cores.put(core)

    def _one(name: str, rep: int, core: int | None) -> None:
        nl = str(_copy_of(corpus, name, rep, a.permute, out))
        pin = {} if core is None else {CORE_VAR: str(core)}
        while os.getloadavg()[0] > a.max_load:
            time.sleep(5.0)
        order = list(arms)
        random.Random(f"{name}/{rep}" if rep else name).shuffle(order)
        for arm in order:
            if (name, arm, rep) in done:
                continue
            env = {**os.environ, **THREAD_ENV, **envs.get(arm, {}), **pin}
            kind = "scip" if arm == "scip" else "discopt"
            py = pythons.get(arm, sys.executable)
            row = _run_child(py, kind, nl, a.time_limit, env, a.rss_cap_mb)
            row.update(name=name, arm=arm, time_limit=a.time_limit, env=envs.get(arm, {}))
            row.update(rep=rep, permuted=bool(a.permute and rep), core=core)
            with lock:
                with res.open("a") as fh:
                    fh.write(json.dumps(row, default=str) + "\n")
                count[0] += 1
                print(
                    f"[{count[0]}] {name} r{rep} {arm} {row.get('status')} wall={row['wall']}"
                    + (f" KILLED={row['killed']}" if row.get("killed") else "")
                    + (f" ERROR={row.get('error')}" if row.get("error") else ""),
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, todo))
    print(f"EXECUTED {count[0]}", flush=True)
    return 0 if count[0] or not todo else 2


def cmd_import_scip_csv(a: argparse.Namespace) -> int:
    """Convert the plan's first SCIP export (one CSV row per instance) to result rows."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "results.jsonl").open("a") as fh:
        with open(a.csv) as src:
            csv_rows = list(csv.DictReader(src))
        for r in csv_rows:
            row = {
                "name": r["instance"],
                "arm": "scip",
                "status": {"timelimit": "time_limit"}.get(r["scip_status"], r["scip_status"]),
                "objective": _finite(r["objective"]) if r["objective"] else None,
                "bound": _finite(r["dual_bound"]) if r["dual_bound"] else None,
                "wall": float(r["wall_s"]),
                "nodes": int(float(r["nodes"])) if r["nodes"] else None,
                "killed": r["killed"] or None,
                "error": r["error"] or None,
                "pyscipopt_version": a.pyscipopt_version,
                "time_limit": a.time_limit,
                "imported_from": str(a.csv),
            }
            fh.write(json.dumps(row) + "\n")
            n += 1
    print(f"EXECUTED {n}")
    return 0 if n else 2


# --------------------------------------------------------------------------- #
# Analysis.
# --------------------------------------------------------------------------- #


#: Minima that are known better than in ``minlplib.solu``: the ``=best=`` there, and the
#: ends between which the minimum is proved to lie. The published points meet
#: ``|v|^2 <= t^2`` within 1e-8 to 1e-10, which lets ``t`` be up to 1e-4 short, so their
#: values are below the minimum. The ends are from ``issue2893_emfl_exact_optimum.py``: a
#: dual vector and a feasible point, both checked in rational arithmetic. An entry needs a
#: proof like that, which trusts no solver; that a solver disagrees is no reason for one.
PROVED_MINIMA: dict[str, tuple[float, float, float]] = {
    "emfl050_3_3": (10.40173793, 10.401752120, 10.401752132),
    "emfl050_5_5": (18.91165289, 18.913632936, 18.913632956),
    "emfl100_3_3": (18.13236088, 18.132653104, 18.132653124),
    "emfl100_5_5": (32.63818348, 32.638190298, 32.638190355),
}


def load_reference(solu: Path) -> dict[str, dict[str, Any]]:
    """The rows of ``minlplib.solu``, with ``PROVED_MINIMA`` in the place of values that they
    show to be too low. It applies to every solver, and only while the file still has the
    value that was corrected."""
    ref: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    for ln in solu.read_text().splitlines():
        p = ln.split()
        if len(p) >= 2:
            ref[p[1]][p[0].strip("=")] = float(p[2]) if len(p) > 2 else True
    if not ref:
        raise SystemExit(f"no oracle rows in {solu}")
    for name, (published, _, high) in PROVED_MINIMA.items():
        if name in ref and ref[name].get("best") == published:
            ref[name] = {"opt": high}
            print(f"{name}: scored against its proved minimum {high}, not {published}")
    return ref


def load_sense(path: Path) -> dict[str, str]:
    rows = list(csv.DictReader(path.open(), delimiter=";"))
    if not rows or "objsense" not in rows[0]:
        raise SystemExit(f"{path}: no objsense column")
    return {r["name"]: r["objsense"] for r in rows}


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABSGAP, GAP * max(abs(a), abs(b)))


def classify(row: dict, ref: dict, maximize: bool) -> str:
    """``solved`` / ``wrong`` / ``feasible`` / ``other`` against the oracle."""
    if row.get("killed") or row.get("error"):
        return "other"
    st = (row.get("status") or "").lower()
    if st == "gaplimit":
        st = "optimal"
    obj, bd = row.get("objective"), row.get("bound")

    def better(x: float, y: float) -> bool:
        return x > y if maximize else x < y

    opt, best, bdual, inf = ref.get("opt"), ref.get("best"), ref.get("bestdual"), "inf" in ref
    known = opt if opt is not None else best
    if bd is not None and known is not None and better(known, bd) and not _close(bd, known):
        return "wrong"
    if st == "optimal":
        if inf:
            return "wrong"
        if obj is None:
            return "other"
        if opt is not None:
            return "solved" if _close(obj, opt) else "wrong"
        if bdual is not None and better(obj, bdual) and not _close(obj, bdual):
            return "wrong"
        if best is not None:
            return "solved" if _close(obj, best) or better(obj, best) else "wrong"
        return "solved"
    if st == "infeasible":
        if inf:
            return "solved"
        return "wrong" if known is not None else "other"
    return "feasible" if obj is not None else "other"


def bucket(row: dict, ref: dict, maximize: bool) -> str:
    """SCIP-only bucket: A no point / B optimal incumbent, bound open / C suboptimal,
    bound open / D suboptimal, bound at the optimum."""
    known = ref.get("opt", ref.get("best"))
    obj, bd = row.get("objective"), row.get("bound")
    if obj is None:
        return "A"
    inc_ok = known is not None and (
        _close(obj, known) or (obj > known if maximize else obj < known)
    )
    bd_ok = bd is not None and known is not None and _close(bd, known)
    if inc_ok:
        return "B"
    return "D" if bd_ok else "C"


def _route_family(route: str | None) -> str:
    """The route's leading tag (``algorithm_route`` reads ``"<tag>: <description>"``)."""
    return route.split(":", 1)[0].strip() if route else "none"


def cmd_analyze(a: argparse.Namespace) -> int:
    ref = load_reference(Path(a.solu))
    sense = load_sense(Path(a.sense_csv))
    rows = [json.loads(ln) for ln in Path(a.out, "results.jsonl").read_text().splitlines()]
    if a.scip_from:
        prior = [json.loads(ln) for ln in Path(a.scip_from).read_text().splitlines()]
        rows = [r for r in rows if r["arm"] != "scip"] + [r for r in prior if r["arm"] == "scip"]
    by: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    extra = sum(bool(r.get("rep")) for r in rows)
    if extra:
        print(f"repetition 0 only: {extra} later rows are for compare")
    for r in rows:
        if r.get("rep"):
            continue
        by[r["name"]][r["arm"]] = r
    arm = a.arm
    names = sorted(n for n in by if arm in by[n] and "scip" in by[n])
    print(f"EXECUTED rows: {len(names)} instances with both {arm} and scip")
    if not names:
        return 2
    # A SCIP child that died before printing its result line (read error, RSS cap,
    # timeout kill) reports no version. It still counts, as unsolved, through
    # ``classify``; only rows that reported a version take part in the mix check,
    # and the crashed ones are listed so they cannot pass unnoticed.
    crashed = sorted(n for n in names if by[n]["scip"].get("pyscipopt_version") is None)
    pv = {by[n]["scip"]["pyscipopt_version"] for n in names if n not in crashed}
    if len(pv) != 1:
        raise SystemExit(f"SCIP rows mix pyscipopt versions {pv}; rerun the SCIP arm")
    print(f"SCIP rows without a result line: {len(crashed)}")
    for n in crashed:
        r = by[n]["scip"]
        print(f"  {n} error={r.get('error')} killed={r.get('killed')}")
    commits = collections.Counter(
        (by[n][arm].get("solver_commit") or by[n][arm].get("git_commit")) for n in names
    )
    print(f"{arm} solver commits: {dict(commits)}; pyscipopt {pv.pop()}")
    cls = {
        n: {k: classify(by[n][k], ref.get(n, {}), sense.get(n) == "max") for k in (arm, "scip")}
        for n in names
    }
    for k in (arm, "scip"):
        c = collections.Counter(cls[n][k] for n in names)
        print(
            f"{k:8s} " + " ".join(f"{w} {c[w]}" for w in ("solved", "wrong", "feasible", "other"))
        )
    both = [n for n in names if cls[n][arm] == "solved" and cls[n]["scip"] == "solved"]
    scip_only = [n for n in names if cls[n][arm] != "solved" and cls[n]["scip"] == "solved"]
    d_only = [n for n in names if cls[n][arm] == "solved" and cls[n]["scip"] != "solved"]
    neither = [n for n in names if cls[n][arm] != "solved" and cls[n]["scip"] != "solved"]
    print(
        f"split both/scip-only/{arm}-only/neither: "
        + " / ".join(str(len(x)) for x in (both, scip_only, d_only, neither))
    )
    bk = collections.Counter(
        bucket(by[n][arm], ref.get(n, {}), sense.get(n) == "max") for n in scip_only
    )
    print("SCIP-only buckets A/B/C/D: " + " / ".join(str(bk[b]) for b in "ABCD"))
    rt = collections.Counter(_route_family(by[n][arm].get("route")) for n in scip_only)
    print("SCIP-only routes: " + ", ".join(f"{k} {v}" for k, v in rt.most_common()))
    protect = sorted(d_only + [n for n in both if (by[n][arm].get("wall") or 0) > 20.0])
    Path(a.out, f"protect_{arm}.txt").write_text("\n".join(protect) + "\n")
    print(f"protect list: {len(protect)} -> protect_{arm}.txt")
    tl = by[names[0]][arm].get("time_limit") or 30.0
    over = [(n, by[n][arm]["wall"]) for n in names if (by[n][arm].get("wall") or 0) > tl + 5]
    print(f"{arm} wall overruns above {tl + 5:g} s: {len(over)}")
    for n, w in sorted(over, key=lambda t: -t[1])[:20]:
        print(f"  {n} {w}")
    sw = [by[n][arm]["wall"] for n in names if cls[n][arm] == "solved"]
    print(
        f"{arm} median solved wall {statistics.median(sw) if sw else float('nan'):.2f} s, "
        f"total wall {sum(by[n][arm].get('wall') or 0 for n in names) / 3600:.2f} h"
    )
    wrong = [n for n in names if cls[n][arm] == "wrong"]
    unverified = [
        n
        for n in names
        if by[n][arm].get("objective") is not None and by[n][arm].get("verified") is not True
    ]
    for n in wrong:
        r = by[n][arm]
        print(
            f"WRONG {n} status={r.get('status')} obj={r.get('objective')} "
            f"bound={r.get('bound')} ref={ref.get(n)}"
        )
    for n in unverified:
        print(f"UNVERIFIED {n} obj={by[n][arm].get('objective')}")
    returned = [n for n in names if by[n][arm].get("objective") is not None]
    print(
        f"{arm} incumbents returned: {len(returned)}, verified: {len(returned) - len(unverified)}"
    )
    # A row with no result line has an unknown incumbent: it is scored `other`,
    # never solved, and listed here so it is never silently folded away.
    for k in (arm, "scip"):
        cut = [n for n in names if by[n][k].get("killed") or by[n][k].get("error")]
        kinds = collections.Counter(
            by[n][k].get("killed") or by[n][k].get("error", "")[:40] for n in cut
        )
        print(f"{k} killed or no result: {len(cut)} {dict(kinds)}")
    # A crash is a non-zero exit the harness did not cause (no kill).
    crashed = [n for n in names if by[n][arm].get("rc") and not by[n][arm].get("killed")]
    for n in crashed:
        tail = (by[n][arm].get("stderr_tail") or "").strip().splitlines()[-1:]
        print(f"CRASHED {n} rc={by[n][arm]['rc']} {tail}")
    # An instance with no oracle row cannot be scored wrong; count what was
    # scored on it so a missing oracle is visible.
    no_ref = [n for n in names if not ref.get(n)]
    if no_ref:
        solved = {k: sum(cls[n][k] == "solved" for n in no_ref) for k in (arm, "scip")}
        print(f"no oracle in solu: {len(no_ref)} instances; scored solved there: {solved}")
    return 1 if wrong or unverified or crashed else 0


def _wall(r: dict) -> float:
    """The solve's own wall time; the child's, with its start-up, for a row without one."""
    w = r.get("solve_wall")
    return max(float(r["wall"] if w is None else w), 0.1)


def _geo_interval(logs: list[float], draws: int = 10000) -> tuple[float, float, float]:
    """Geometric mean of ``exp(logs)`` with its 95 % bootstrap interval (seeded)."""
    rng = random.Random(0)
    n = len(logs)
    means = sorted(sum(rng.choices(logs, k=n)) / n for _ in range(draws))
    lo, hi = means[int(0.025 * draws)], means[int(0.975 * draws) - 1]
    return math.exp(sum(logs) / n), math.exp(lo), math.exp(hi)


def cmd_compare(a: argparse.Namespace) -> int:
    """``--cand`` against ``--base`` over every repetition both arms ran."""
    ref = load_reference(Path(a.solu))
    arms = (a.base, a.cand)
    by: dict[tuple[str, int], dict[str, dict]] = collections.defaultdict(dict)
    for ln in Path(a.out, "results.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["arm"] in arms:
            by[r["name"], r.get("rep", 0)][r["arm"]] = r
    pairs = {k: v for k, v in sorted(by.items()) if len(v) == 2}
    print(f"EXECUTED pairs: {len(pairs)} ({len(by) - len(pairs)} with one arm only, left out)")
    if not pairs:
        return 2
    wrong, no_ref, unverified = [], set(), []
    cert: dict[tuple[str, int], dict[str, bool]] = {}
    for (n, rep), v in pairs.items():
        cert[n, rep] = {}
        if not ref.get(n):
            no_ref.add(n)
        for arm, r in v.items():
            c = classify(r, ref.get(n, {}), bool(r.get("maximize")))
            if c == "wrong":
                wrong.append(f"{n} r{rep} {arm} obj={r.get('objective')} bound={r.get('bound')}")
            if r.get("objective") is not None and r.get("verified") is not True:
                unverified.append(f"{n} r{rep} {arm}")
            cert[n, rep][arm] = c == "solved" and r.get("gap_certified") is not False
    names = sorted({n for n, _ in pairs})
    ratios, fewer = [], []
    print(f"{'instance':28s} {a.base + ' cert, wall':>22s} {a.cand + ' cert, wall':>22s}  ratio")
    for n in names:
        keys = [k for k in pairs if k[0] == n]
        got = {arm: sum(cert[k][arm] for k in keys) for arm in arms}
        logs = [
            math.log(_wall(pairs[k][a.cand]) / _wall(pairs[k][a.base]))
            for k in keys
            if all(cert[k].values())
        ]
        if logs:
            ratios.append(sum(logs) / len(logs))
        if got[a.cand] < got[a.base]:
            fewer.append(n)
        cells = [
            f"{got[arm]}/{len(keys)} {statistics.median(_wall(pairs[k][arm]) for k in keys):6.1f}"
            for arm in arms
        ]
        ratio = f"{math.exp(ratios[-1]):.2f}" if logs else "-"
        print(f"{n:28s} {cells[0]:>22s} {cells[1]:>22s}  {ratio}")
    for arm in arms:
        rows = [v[arm] for v in pairs.values()]
        cpu = [r["cpu_s"] / _wall(r) for r in rows if r.get("cpu_s")]
        print(
            f"{arm}: certified {sum(c[arm] for c in cert.values())}/{len(pairs)}, "
            f"total wall {sum(map(_wall, rows)):.0f} s"
            + (f", median cpu/wall {statistics.median(cpu):.2f}" if cpu else "")
        )
    reps = sorted({rep for _, rep in pairs})
    for rep in reps:
        ks = [k for k in pairs if k[1] == rep]
        print(f"  rep {rep}: " + ", ".join(f"{x} {sum(cert[k][x] for k in ks)}" for x in arms))
    if ratios:
        g, lo, hi = _geo_interval(ratios)
        print(
            f"wall {a.cand}/{a.base}, both certified: geomean {g:.3f} "
            f"[{lo:.3f}, {hi:.3f}] over {len(ratios)} instances"
        )
    print(f"{a.cand} certified less often: {len(fewer)} {fewer}")
    if no_ref:
        print(f"no oracle in solu: {sorted(no_ref)}")
    for w in wrong:
        print("WRONG", w)
    for u in unverified:
        print("UNVERIFIED", u)
    return 1 if wrong or unverified else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_child":
        child_main(argv[1], argv[2], float(argv[3]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--corpus", required=True, help="directory of <name>.nl files")
    r.add_argument("--arms", default="discopt,scip")
    r.add_argument("--env", action="append", default=[], help="ARM:KEY=VAL, repeatable")
    r.add_argument("--python", action="append", default=[], help="ARM=interpreter, repeatable")
    r.add_argument("--names-file")
    r.add_argument("--time-limit", type=float, default=30.0)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--max-load", type=float, default=3.5)
    r.add_argument("--rss-cap-mb", type=float, default=4500.0)
    r.add_argument("--reps", type=int, default=1, help="solves per instance and arm")
    r.add_argument("--permute", action="store_true", help="permute repetitions 1, 2, ...")
    r.add_argument("--pin", action="store_true", help="one core per worker (Linux)")
    i = sub.add_parser("import-scip-csv")
    i.add_argument("--out", required=True)
    i.add_argument("--csv", required=True)
    i.add_argument("--pyscipopt-version", required=True)
    i.add_argument("--time-limit", type=float, default=30.0)
    z = sub.add_parser("analyze")
    z.add_argument("--out", required=True)
    z.add_argument("--solu", required=True)
    z.add_argument("--sense-csv", required=True, help="MINLPLib instancedata.csv (objsense)")
    z.add_argument("--scip-from", help="results.jsonl whose SCIP rows to reuse")
    z.add_argument("--arm", default="discopt", help="the discopt arm compared with scip")
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("--solu", required=True)
    c.add_argument("--base", required=True)
    c.add_argument("--cand", required=True)
    a = ap.parse_args(argv)
    commands = {
        "run": cmd_run,
        "import-scip-csv": cmd_import_scip_csv,
        "analyze": cmd_analyze,
        "compare": cmd_compare,
    }
    return commands[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
