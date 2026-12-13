#!/usr/bin/env python3
"""Two-sided discopt-vs-SCIP scoreboard: who wins where, with a run-to-run spread.

``scip_wins_screen.py`` finds instances SCIP solves and discopt does not; it is
one-sided by construction, so it can show the losses shrinking but never parity.
This scoreboard runs both solvers on one fixed population, ``--reps`` times, and
reports wins in **both** directions, certified counts, SGM, the median over solved
instances and total wall, each as mean and standard deviation over the repetitions.

Subcommands::

    # 1. a deterministic population file (tab-separated "name<TAB>group")
    python discopt_benchmarks/scripts/scip_parity_scoreboard.py population \\
        --out pop.tsv --extra-list loss_pop.tsv --sample 60 --seed 20261212

    # 2. run it (resumable; one fresh subprocess per solve)
    python -u discopt_benchmarks/scripts/scip_parity_scoreboard.py run \\
        --pop pop.tsv --out runs.jsonl --time-limit 30 --reps 3 --jobs 4 \\
        --tree <checkout with a built discopt/_rust>

    # 3. the scoreboard
    python discopt_benchmarks/scripts/scip_parity_scoreboard.py summarize \\
        --pop pop.tsv --out runs.jsonl --time-limit 30

**Run discipline** (CLAUDE.md section 6-9). Each discopt worker asserts that
``discopt.__file__`` lies under ``--tree`` (section 8). The two solvers are
interleaved per instance, and their order alternates between repetitions, so a
change in machine load lands on both (section 9). Before every solve the 1-minute
load average is compared with ``--load-gate``: above it the run waits up to
``--load-wait`` seconds, then runs anyway and the record is marked
``load_flagged``; ``summarize`` reports how many runs were flagged. ``summarize``
prints the number of solves it read and exits 3 when there are none (section 6).

**Definitions.** A solve *certifies* when discopt reports ``gap_certified`` or
``optimal``/``infeasible``, or SCIP reports ``optimal``/``infeasible``/``gaplimit``.
On one instance and one repetition, a solver *wins* against the other by

- ``point``: it has a feasible point and the other has none;
- ``proof``: otherwise, it certifies and the other does not;
- ``>=10x``: otherwise, both certify and the other's wall is above 10 times its own
  and above 2 s.

An instance's verdict is the majority over repetitions; an instance whose
repetitions disagree is also counted as *unstable*. SGM uses shift 1 s over
every instance, with ``time_limit`` for an uncertified solve (PAR1). Every solve
is also checked against ``minlplib.solu`` by ``scip_wins_screen.verdict``, and
discopt's incumbent is ``verify_point``-ed on a fresh parse; any ``WRONG*``
verdict is listed. A certified wrong answer is not a win.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCH = Path(
    os.environ.get(
        "DISCOPT_MINLP_BENCHMARK_DIR",
        Path.home() / "Dropbox" / "projects" / "discopt-minlp-benchmark",
    )
)
HERE = Path(__file__).resolve().parent
GLOBAL50 = HERE.parent / "config" / "baron_global50.txt"
GAP = 1e-4
SLOW_FACTOR = 10.0
SLOW_MIN_S = 2.0
SGM_SHIFT = 1.0
HARD_SLACK_S = 120.0

_spec = importlib.util.spec_from_file_location("scip_wins_screen", HERE / "scip_wins_screen.py")
_screen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_screen)


# --------------------------------------------------------------------------- worker
def _worker(solver: str, nl: str, tl: float, marker: str) -> None:
    """Subprocess entry: one solve, one ``RESULT {json}`` line on stdout."""
    out: dict = {"solver": solver}
    if solver == "scip":
        import pyscipopt

        t0 = time.perf_counter()
        m = pyscipopt.Model()
        m.hideOutput()
        m.readProblem(nl)
        m.setParam("limits/time", tl)
        m.setParam("limits/gap", GAP)
        m.setParam("limits/memory", 4000)
        m.optimize()
        sols = m.getSols()
        out.update(
            status=m.getStatus(),
            objective=m.getObjVal() if m.getNSols() > 0 else None,
            bound=m.getDualbound(),
            nodes=m.getNNodes(),
            sense="max" if m.getObjectiveSense() == "maximize" else "min",
            first_sol_s=min((m.getSolTime(s) for s in sols), default=None),
            wall=time.perf_counter() - t0,
        )
    else:
        import discopt

        # CLAUDE.md section 8: the tree under test, not whatever is installed.
        assert discopt.__file__.startswith(marker), (discopt.__file__, marker)
        from discopt.modeling.core import ObjectiveSense, from_nl

        model = from_nl(nl)
        t0 = time.perf_counter()
        r = model.solve(time_limit=tl, gap_tolerance=GAP)
        wall = time.perf_counter() - t0
        h = (r.solver_stats or {}).get("heuristics")
        out.update(
            discopt_file=discopt.__file__,
            status=str(r.status),
            objective=r.objective,
            bound=r.bound,
            nodes=r.node_count,
            gap_certified=bool(r.gap_certified),
            route=r.algorithm_route,
            sense=(
                "max"
                if model._objective is not None
                and model._objective.sense == ObjectiveSense.MAXIMIZE
                else "min"
            ),
            first_sol_s=h.get("time_to_first_feasible") if isinstance(h, dict) else None,
            wall=wall,
        )
        if r.x is not None and r.objective is not None:
            out.update(_screen._verify_incumbent(nl, r.x))
    print("RESULT " + json.dumps(out, default=float), flush=True)


# ----------------------------------------------------------------------- population
def _read_list(path: Path) -> list[str]:
    names = []
    for ln in path.read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            names.append(ln.split()[0])
    return names


def build_population(
    extra: list[Path], sample: int, seed: int, lists: list[str], nl_dir: Path
) -> list[tuple[str, str]]:
    """Deterministic population: ``extra`` lists (``name[<TAB>group]``), then
    global50, then ``sample`` names drawn with ``seed`` from the benchmark
    directory's ``problems_<list>.txt`` files, excluding names already chosen.
    Names without an ``.nl`` in ``nl_dir`` are dropped and reported."""
    pop: dict[str, str] = {}
    for path in extra:
        for ln in path.read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                parts = ln.rstrip("\n").split("\t")
                pop.setdefault(parts[0], parts[1] if len(parts) > 1 else path.stem)
    for n in _read_list(GLOBAL50):
        pop.setdefault(n, "global50")
    pool = sorted(
        {n for lst in lists for n in _read_list(BENCH / f"problems_{lst}.txt")} - set(pop)
    )
    pool = [n for n in pool if (nl_dir / f"{n}.nl").exists()]
    for n in random.Random(seed).sample(pool, min(sample, len(pool))):
        pop[n] = f"random_s{seed}"
    missing = [n for n in pop if not (nl_dir / f"{n}.nl").exists()]
    for n in missing:
        print(f"dropped (no .nl): {n}", file=sys.stderr)
    return [(n, g) for n, g in pop.items() if n not in missing]


def read_population(path: Path) -> list[tuple[str, str]]:
    rows = [ln.rstrip("\n").split("\t") for ln in path.read_text().splitlines() if ln.strip()]
    return [(r[0], r[1] if len(r) > 1 else "") for r in rows]


# ------------------------------------------------------------------------------ run
def _wait_for_load(gate: float, max_wait: float) -> bool:
    """Wait until load1 <= gate, at most ``max_wait`` s. True if still above."""
    t_end = time.time() + max_wait
    while os.getloadavg()[0] > gate:
        if time.time() >= t_end:
            return True
        time.sleep(5.0)
    return False


def run(args: argparse.Namespace) -> int:
    tree = Path(args.tree).resolve()
    marker = str(tree / "python" / "discopt")
    env = dict(os.environ, PYTHONPATH=str(tree / "python"))
    pop = read_population(args.pop)
    done = set()
    if args.out.exists():
        for ln in args.out.read_text().splitlines():
            d = json.loads(ln)
            done.add((d["name"], d["solver"], d["rep"]))
    jobs = []
    for rep in range(args.reps):
        order = ("discopt", "scip") if rep % 2 == 0 else ("scip", "discopt")
        for name, _ in pop:
            jobs += [(name, s, rep) for s in order if (name, s, rep) not in done]
    print(
        f"{len(pop)} instances x {args.reps} reps; {len(done)} solves done, "
        f"{len(jobs)} to run; tree {tree}",
        flush=True,
    )

    def one(job):
        name, solver, rep = job
        flagged = _wait_for_load(args.load_gate, args.load_wait)
        load0 = os.getloadavg()[0]
        t0 = time.time()
        cmd = [
            sys.executable,
            "-u",
            __file__,
            "_worker",
            solver,
            str(args.nl_dir / f"{name}.nl"),
            str(args.time_limit),
            marker,
        ]
        try:
            cp = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=args.time_limit + HARD_SLACK_S,
            )
            lines = [ln for ln in cp.stdout.splitlines() if ln.startswith("RESULT ")]
            rec = (
                json.loads(lines[-1][7:])
                if lines
                else {
                    "solver": solver,
                    "status": "crash",
                    "error": f"rc={cp.returncode}",
                    "stderr": cp.stderr[-1500:],
                }
            )
        except subprocess.TimeoutExpired:
            rec = {"solver": solver, "status": "hard_timeout"}
        rec.update(
            name=name,
            rep=rep,
            proc_wall=time.time() - t0,
            load1_start=load0,
            load1_end=os.getloadavg()[0],
            load_flagged=flagged,
        )
        return rec

    n = 0
    with args.out.open("a") as f, ThreadPoolExecutor(args.jobs) as ex:
        for rec in ex.map(one, jobs):
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            n += 1
            print(
                f"[{n}/{len(jobs)}] r{rec['rep']} {rec['name']} {rec['solver']} "
                f"{rec.get('status')} {rec.get('wall', rec['proc_wall']):.1f}s "
                f"load {rec['load1_start']:.1f}{' FLAGGED' if rec['load_flagged'] else ''}",
                flush=True,
            )
    print(f"DONE {n} solves", flush=True)
    return 0 if n or not jobs else 3


# ------------------------------------------------------------------------ summarize
def certified(rec: dict) -> bool:
    st = str(rec.get("status", "")).lower()
    if rec.get("solver") == "scip":
        return st in ("optimal", "infeasible", "gaplimit")
    return bool(rec.get("gap_certified")) or st in ("optimal", "infeasible")


def has_point(rec: dict) -> bool:
    return rec.get("objective") is not None


def pair_outcome(d: dict, s: dict) -> tuple[str | None, str | None]:
    """``(winner, kind)`` for one instance and repetition; ``(None, None)`` on a tie."""
    for a, b, who in ((d, s, "discopt"), (s, d, "scip")):
        if has_point(a) and not has_point(b):
            return who, "point"
    for a, b, who in ((d, s, "discopt"), (s, d, "scip")):
        if certified(a) and not certified(b):
            return who, "proof"
    if certified(d) and certified(s):
        for a, b, who in ((d, s, "discopt"), (s, d, "scip")):
            if b["wall"] > SLOW_FACTOR * a["wall"] and b["wall"] > SLOW_MIN_S:
                return who, ">=10x"
    return None, None


def sgm(times: list[float], shift: float = SGM_SHIFT) -> float:
    if not times:
        return float("nan")
    return math.exp(sum(math.log(t + shift) for t in times) / len(times)) - shift


def par1(rec: dict, tl: float) -> float:
    return min(float(rec["wall"]), tl) if certified(rec) and "wall" in rec else tl


def load_oracle(path: Path) -> dict[str, tuple[str, float | None]]:
    """``name -> (tag, value)`` from ``minlplib.solu`` (=opt=, =best=, =inf=)."""
    out: dict[str, tuple[str, float | None]] = {}
    for ln in path.read_text().splitlines():
        t = ln.split()
        if len(t) >= 2 and t[0] in ("=opt=", "=best=", "=inf="):
            out[t[1]] = (t[0], float(t[2]) if len(t) > 2 else None)
    return out


def oracle_verdict(rec: dict, oracle: dict, sense: str) -> str | None:
    tag, val = oracle.get(rec["name"], (None, None))
    if tag is None:
        return None
    res = dict(rec, status=str(rec.get("status", "crash")))
    return _screen.verdict(res, val, sense, proven=tag in ("=opt=", "=inf="))


def _mean_sd(xs: list[float]) -> str:
    if not xs:
        return "n/a"
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.fmean(xs):.2f} +- {sd:.2f}"


def credit(rec: dict, oracle: dict | None, sense: str) -> tuple[dict, str | None]:
    """The record as the scoreboard counts it, and why it was discredited (or None).

    A solve whose oracle verdict is ``WRONG*``, or whose incumbent failed
    ``verify_point`` (``verified`` False or ``verify_error``, with or without a
    ``.solu`` row), has neither a point nor a certificate: a wrong answer is never
    a win, and must not lift the certified count or the SGM."""
    why = None
    if rec.get("verified") is False or "verify_error" in rec:
        why = "WRONG_UNVERIFIED_POINT"
    if oracle is not None:
        v = oracle_verdict(rec, oracle, sense)
        if v and v.startswith("WRONG"):
            why = v
    if why is None:
        return rec, None
    return dict(rec, objective=None, gap_certified=False, status="wrong"), why


def summarize(
    records: list[dict], pop: list[tuple[str, str]], tl: float, oracle: dict | None = None
) -> dict:
    """The scoreboard as a dict (pure: no I/O)."""
    names = [n for n, _ in pop]
    group = dict(pop)
    by = {(r["name"], r["solver"], r["rep"]): r for r in records}
    reps = sorted({r["rep"] for r in records})
    wrong: list[tuple] = []
    per_rep: dict[int, dict] = {}
    outcomes: dict[str, list[tuple]] = defaultdict(list)
    for rep in reps:
        cnt: Counter = Counter()
        t = {"discopt": [], "scip": []}
        solved_t = {"discopt": [], "scip": []}
        total = {"discopt": 0.0, "scip": 0.0}
        for n in names:
            d, s = by.get((n, "discopt", rep)), by.get((n, "scip", rep))
            if d is None or s is None:
                continue
            cnt["pairs"] += 1
            sense = s.get("sense") or d.get("sense") or "min"
            d, why_d = credit(d, oracle, sense)
            s, why_s = credit(s, oracle, sense)
            for solver, why in (("discopt", why_d), ("scip", why_s)):
                if why:
                    wrong.append((n, solver, rep, why))
            w, k = pair_outcome(d, s)
            outcomes[n].append((w, k))
            if w:
                cnt[f"{w}_wins"] += 1
                cnt[f"{w}_wins_{k}"] += 1
            for solver, rec in (("discopt", d), ("scip", s)):
                cnt[f"{solver}_certified"] += certified(rec)
                cnt[f"{solver}_point"] += has_point(rec)
                t[solver].append(par1(rec, tl))
                total[solver] += float(rec.get("wall", rec.get("proc_wall", tl)))
                if certified(rec):
                    solved_t[solver].append(float(rec["wall"]))
        per_rep[rep] = {
            **cnt,
            "sgm": {k: sgm(v) for k, v in t.items()},
            "median_solved": {
                k: statistics.median(v) if v else float("nan") for k, v in solved_t.items()
            },
            "total_wall": total,
        }
    verdicts: Counter = Counter()
    unstable = []
    loss_groups: dict[str, Counter] = {"scip": Counter(), "discopt": Counter()}
    for n, outs in outcomes.items():
        winners = Counter(w for w, _ in outs)
        top, c = winners.most_common(1)[0]
        if len(winners) > 1:
            unstable.append(n)
        if c * 2 > len(outs) and top:
            kind = Counter(k for w, k in outs if w == top).most_common(1)[0][0]
            verdicts[f"{top}:{kind}"] += 1
            loss_groups[top][group.get(n, "")] += 1
        elif c * 2 > len(outs):
            verdicts["tie"] += 1
        else:
            verdicts["no_majority"] += 1
    return {
        "n_solves": len(records),
        "reps": reps,
        "per_rep": per_rep,
        "verdicts": dict(verdicts),
        "wins_by_group": {k: dict(v) for k, v in loss_groups.items()},
        "unstable": sorted(unstable),
        "wrong": wrong,
        "load_flagged": sum(1 for r in records if r.get("load_flagged")),
        "load1_max": max((r.get("load1_start", 0.0) for r in records), default=0.0),
    }


def _print_summary(sb: dict) -> None:
    pr = sb["per_rep"]
    print(
        f"solves read: {sb['n_solves']}; reps {sb['reps']}; runs over the load gate: "
        f"{sb['load_flagged']} (max load1 at start {sb['load1_max']:.1f})"
    )

    def row(label, f):
        print(f"  {label:28s} {_mean_sd([f(v) for v in pr.values()])}")

    print("per repetition, mean +- sd over reps:")
    row("instances compared", lambda v: v.get("pairs", 0))
    for w in ("scip", "discopt"):
        row(f"{w} wins", lambda v, w=w: v.get(f"{w}_wins", 0))
        for k in ("point", "proof", ">=10x"):
            row(f"  {w} wins by {k}", lambda v, w=w, k=k: v.get(f"{w}_wins_{k}", 0))
    for s in ("discopt", "scip"):
        row(f"{s} certified", lambda v, s=s: v.get(f"{s}_certified", 0))
        row(f"{s} has a point", lambda v, s=s: v.get(f"{s}_point", 0))
        row(f"{s} SGM PAR1 (s)", lambda v, s=s: v["sgm"][s])
        row(f"{s} median solved (s)", lambda v, s=s: v["median_solved"][s])
        row(f"{s} total wall (s)", lambda v, s=s: v["total_wall"][s])
    print("instance verdicts (majority over reps):", sb["verdicts"])
    print("wins by population group:", sb["wins_by_group"])
    print(f"unstable across reps: {len(sb['unstable'])}")
    print(f"WRONG verdicts: {len(sb['wrong'])}")
    for w in sb["wrong"]:
        print("   ", w)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        _worker(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    nl_default = BENCH / "minlplib" / "nl"

    p = sub.add_parser("population")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra-list", type=Path, action="append", default=[])
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--lists", default="short,medium")
    p.add_argument("--nl-dir", type=Path, default=nl_default)

    r = sub.add_parser("run")
    r.add_argument("--pop", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--tree", required=True, help="checkout whose python/discopt is measured")
    r.add_argument("--time-limit", type=float, default=30.0)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--load-gate", type=float, default=float(os.cpu_count() or 8))
    r.add_argument("--load-wait", type=float, default=300.0)
    r.add_argument("--nl-dir", type=Path, default=nl_default)

    s = sub.add_parser("summarize")
    s.add_argument("--pop", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--time-limit", type=float, default=30.0)
    s.add_argument("--solu", type=Path, default=BENCH / "minlplib.solu")
    s.add_argument("--json", type=Path, help="also write the scoreboard as JSON")

    a = ap.parse_args()
    if a.cmd == "population":
        pop = build_population(a.extra_list, a.sample, a.seed, a.lists.split(","), a.nl_dir)
        a.out.write_text("".join(f"{n}\t{g}\n" for n, g in pop))
        print(f"{len(pop)} instances -> {a.out}: {dict(Counter(g for _, g in pop))}")
        return 0
    if a.cmd == "run":
        return run(a)
    records = [json.loads(ln) for ln in a.out.read_text().splitlines() if ln.strip()]
    if not records:
        print("no solves read: the scoreboard measured nothing", file=sys.stderr)
        return 3
    oracle = load_oracle(a.solu) if a.solu.exists() else None
    sb = summarize(records, read_population(a.pop), a.time_limit, oracle)
    _print_summary(sb)
    if a.json:
        a.json.write_text(json.dumps(sb, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
