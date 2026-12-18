"""Where a discopt GDP solve spends its wall, per phase and per engine (GDP kernel plan P0).

One fresh process per (instance, method, rep). The worker wraps the solve's phase
entry points and engine boundaries with ``perf_counter`` wrappers (module attributes,
patched before the solve; every target is looked up by attribute at call time, so the
wrapper sees every call) and reports, per phase, the call count, the **inclusive**
wall and the **self** wall (inclusive minus the wrapped phases nested inside it).
Self walls of all phases plus the unwrapped remainder partition the solve wall.

Phases (``PHASES``): the GDP lowering, the heuristics-first phase, the native kernel
(spec build, seed, the Rust spatial tree), root OBBT, and the whole ``solve_model``.
Engines (``ENGINES``): POUNCE NLP solves, HiGHS ``run``, the Rust LP and MILP
bindings. A Python-tree route has no single tree entry point: its tree is the
``solve_model`` self wall (named ``solve_model (remainder)``), stated per row by the
route string.

A nested call is keyed by its path (``kernel_seed>tree_native``), so the native tree
the seed runs for its LNS dives is not counted as the main tree.

Driver::

    python -u discopt_benchmarks/scripts/gdp_attrib.py \\
        --instances cstr,pyomo.eight_process --methods big-m,hull \\
        --reps 3 --jobs 2 --time-limit 300 --deterministic --out attrib.jsonl

Rows are appended (flushed) per run with the 1-minute load average at start and end;
``--max-load`` waits (polling ``os.getloadavg``) before starting a run, and a run
started above it anyway (``--max-wait`` exceeded) is marked ``load_gated``. Walls from
a loaded host are shares, not timing claims (CLAUDE.md §9); ``--report`` prints each
(instance, method)'s mean and sd of every phase's self wall and its share of the
solve, over the reps.

Worker (one run, prints ``@@RESULT {json}`` and ``@@ASSERTS n``, exits non-zero when
no wrapper fired)::

    python -u gdp_attrib.py --worker NAME METHOD TIME_LIMIT DETERMINISTIC(0|1)
"""

from __future__ import annotations

import argparse
import collections
import functools
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
BENCH = HERE.parents[1]

#: (module, attribute, phase key). Looked up at patch time; a missing target is an
#: error (the script would otherwise silently measure nothing, CLAUDE.md §6).
PHASES = (
    ("discopt.solver", "solve_model", "solve_model"),
    ("discopt._relax.gdp_reformulate", "reformulate_gdp", "reformulate_gdp"),
    ("discopt.solver", "_heur_first_point", "heur_first"),
    ("discopt.solver", "_try_native_spatial_kernel", "kernel_try"),
    ("discopt._relax.spatial_producer", "build_spatial_kernel_spec", "kernel_spec"),
    ("discopt.solver", "_native_kernel_seed", "kernel_seed"),
    ("discopt._relax.obbt", "obbt_tighten_root", "obbt_root"),
    ("discopt._rust", "solve_spatial_tree_py", "tree_native"),
)
ENGINES = (
    ("discopt.solvers.nlp_pounce", "_run_solve", "nlp_pounce"),
    ("discopt._rust", "solve_lp_py", "rust_lp"),
    ("discopt._rust", "solve_lp_warm_py", "rust_lp"),
    ("discopt._rust", "solve_lp_warm_csc_py", "rust_lp"),
    ("discopt._rust", "solve_lp_batch_py", "rust_lp"),
    ("discopt._rust", "solve_milp_py", "rust_milp"),
    ("discopt._rust", "solve_milp_csc_py", "rust_milp"),
    ("discopt._rust", "solve_milp_lazy_csc_py", "rust_milp"),
)


class _Recorder:
    """Inclusive and self wall per call path; self = inclusive - wrapped children."""

    def __init__(self) -> None:
        self.stack: list[list] = []  # [key, child_seconds]
        self.n: collections.Counter = collections.Counter()
        self.incl: collections.defaultdict = collections.defaultdict(float)
        self.self_: collections.defaultdict = collections.defaultdict(float)

    def wrap(self, fn, key: str):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            path = f"{self.stack[-1][0]}>{key}" if self.stack else key
            frame = [path, 0.0]
            self.stack.append(frame)
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                self.stack.pop()
                if self.stack:
                    self.stack[-1][1] += dt
                self.n[path] += 1
                self.incl[path] += dt
                self.self_[path] += dt - frame[1]

        return wrapper


def _patch(rec: _Recorder) -> int:
    patched = 0
    for mod_name, attr, key in PHASES + ENGINES:
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, attr)  # AttributeError is the point: a renamed target
        setattr(mod, attr, rec.wrap(fn, key))
        patched += 1
    try:
        import highspy
    except ImportError:
        return patched
    highspy.Highs.run = rec.wrap(highspy.Highs.run, "highs")
    return patched + 1


def _short(path: str) -> str:
    # Drop the ``solve_model`` root so keys read as phases (``kernel_try>kernel_seed``).
    return path.split(">", 1)[1] if path.startswith("solve_model>") else path


def worker(name: str, method: str, time_limit: float, deterministic: bool) -> int:
    import warnings

    sys.path.insert(0, str(BENCH))
    sys.path.insert(0, str(HERE.parent))
    import discopt
    from discopt import _timing
    from discopt.pyomo.gdp import convert_pyomo_gdp

    from benchmarks import gdplib_runner as gr

    load0 = os.getloadavg()[0]
    specs = gr.discover_models(include=[name])
    if not specs:
        raise LookupError(f"no builder for {name!r}")
    t0 = time.perf_counter()
    pm = specs[0].builder()
    t1 = time.perf_counter()
    conv = convert_pyomo_gdp(pm)
    t2 = time.perf_counter()
    rec = _Recorder()
    n_patched = _patch(rec)
    from discopt import solver as _solver

    _solver.HEUR_FIRST_WALLS.clear()
    _solver.HEUR_FIRST_STATS.clear()
    extra: dict = {"deterministic": True} if deterministic else {}
    snap = _timing.snapshot()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = conv.model.solve(gdp_method=method, time_limit=time_limit, **extra)
    t3 = time.perf_counter()
    buckets = _timing.since(snap)
    solve_s = t3 - t2
    phases = {
        _short(p): {
            "n": rec.n[p],
            "incl": round(rec.incl[p], 4),
            "self": round(rec.self_[p], 4),
        }
        for p in sorted(rec.n)
    }
    asserts = 0
    assert "solve_model" in phases, "solve_model wrapper never fired"
    asserts += 1
    covered = sum(v["self"] for v in phases.values())
    # The wrapped self walls partition the solve_model wall; the rest (convert of the
    # result, Model.solve's own pre/post) is outside solve_model.
    assert covered <= solve_s + 1e-3, (covered, solve_s)
    asserts += 1
    row = {
        "instance": name,
        "method": method,
        "discopt": discopt.__file__,
        "route": r.algorithm_route,
        "status": r.status,
        "objective": None if r.objective is None else float(r.objective),
        "bound": None if r.bound is None or not math.isfinite(r.bound) else float(r.bound),
        "node_count": getattr(r, "node_count", None),
        "deterministic": deterministic,
        "time_limit": time_limit,
        "build_s": round(t1 - t0, 4),
        "convert_s": round(t2 - t1, 4),
        "solve_s": round(solve_s, 4),
        "outside_solve_model_s": round(solve_s - covered, 4),
        "phases": phases,
        "buckets": {k: round(v, 4) for k, v in buckets.items()},
        "heur_first_walls": {k: round(v, 4) for k, v in _solver.HEUR_FIRST_WALLS.items()},
        "heur_first_stats": dict(_solver.HEUR_FIRST_STATS),
        # The per-solve heuristic ledger (#2441): calls / wall / found per heuristic,
        # the incumbent's source and the time to the first accepted incumbent.
        "heuristics": (getattr(r, "solver_stats", None) or {}).get("heuristics"),
        "n_patched": n_patched,
        "load1_start": load0,
        "load1_end": os.getloadavg()[0],
    }
    print("@@RESULT " + json.dumps(row), flush=True)
    print(f"@@ASSERTS {asserts}", flush=True)
    return 0 if asserts else 1


def _git_head() -> str:
    out = subprocess.run(
        ["git", "-C", str(BENCH.parent), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return out.stdout.strip()


def _wait_for_load(max_load: float, max_wait: float) -> bool:
    """True when the 1-minute load fell to ``max_load`` within ``max_wait`` s."""
    t_end = time.monotonic() + max_wait
    while os.getloadavg()[0] > max_load:
        if time.monotonic() >= t_end:
            return False
        time.sleep(15)
    return True


def _run_one(job: tuple, args) -> dict:
    name, method, rep = job
    gated = False
    if args.max_load is not None:
        gated = not _wait_for_load(args.max_load, args.max_wait)
    cmd = [
        sys.executable,
        "-u",
        str(HERE),
        "--worker",
        name,
        method,
        str(args.time_limit),
        "1" if args.deterministic else "0",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=args.time_limit + args.grace
        )
        out, err, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code = "timeout"
    row: dict = {"instance": name, "method": method, "rep": rep}
    for line in out.splitlines():
        if line.startswith("@@RESULT "):
            row.update(json.loads(line[len("@@RESULT ") :]))
        elif line.startswith("@@ASSERTS "):
            row["asserts"] = int(line.split()[1])
    if "solve_s" not in row:
        row["error"] = {"code": code, "stderr_tail": err[-2000:]}
    row["wall_s"] = round(time.perf_counter() - t0, 3)
    row["load_gated"] = gated
    row["git_head"] = args.git_head
    return row


def drive(args) -> int:
    from concurrent.futures import ThreadPoolExecutor

    args.git_head = _git_head()
    # Interleaved: rep outermost, then instance, then method (CLAUDE.md §9).
    jobs = [
        (name, method, rep)
        for rep in range(args.reps)
        for name in args.instances.split(",")
        for method in args.methods.split(",")
    ]
    out = Path(args.out)
    n_ok = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, out.open("a") as fh:
        for row in pool.map(lambda j: _run_one(j, args), jobs):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            ok = "error" not in row
            n_ok += ok
            tag = row.get("status") if ok else f"ERROR {row['error']['code']}"
            print(f"{row['instance']} {row['method']} rep{row['rep']}: {tag}", flush=True)
    print(f"executed runs: {n_ok}/{len(jobs)}", flush=True)
    return 0 if n_ok else 1


def report(path: Path) -> int:
    groups: dict = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "error" not in row:
            groups[(row["instance"], row["method"])].append(row)
    n = 0
    for (name, method), rows in sorted(groups.items()):
        solve = [r["solve_s"] for r in rows]
        keys = sorted({k for r in rows for k in r["phases"]})
        print(f"{name} {method}  reps={len(rows)}  route={rows[0]['route']}")
        sd = statistics.stdev(solve) if len(solve) > 1 else 0.0
        mean = statistics.mean(solve)
        print(f"  solve {mean:.2f} s (sd {sd:.2f})  nodes={rows[0]['node_count']}")
        for k in keys:
            shares = [r["phases"].get(k, {}).get("self", 0.0) / r["solve_s"] for r in rows]
            m = statistics.mean(shares)
            s = statistics.stdev(shares) if len(shares) > 1 else 0.0
            if m >= 0.01:
                print(f"    {k}: {100 * m:.1f}% (sd {100 * s:.1f})")
        n += 1
    print(f"executed groups: {n}")
    return 0 if n else 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--worker":
        return worker(argv[1], argv[2], float(argv[3]), argv[4] == "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instances")
    ap.add_argument("--methods", default="big-m,hull")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--grace", type=float, default=120.0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--max-load", type=float, default=None)
    ap.add_argument("--max-wait", type=float, default=1800.0)
    ap.add_argument("--out", default="gdp_attrib.jsonl")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.report:
        return report(Path(args.out))
    if not args.instances:
        ap.error("--instances is required")
    return drive(args)


if __name__ == "__main__":
    sys.exit(main())
