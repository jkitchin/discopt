#!/usr/bin/env python3
"""#2792 panel: the refactorization clock ON vs OFF over a whole ``.nl`` corpus.

``DISCOPT_LP_REFAC_SYNTHETIC_CLOCK`` changes a solve only once a factor takes 48 updates
(the fixed interval of the OFF arm), so most of a corpus cannot tell the arms apart. Each
instance is solved OFF first, with ``DISCOPT_PROFILE=1`` (counters only; the path does not
change). When the interval never fired (``DualRefacCap + RefacCap == 0``) and the solve
started no child process (whose counters are not visible), the ON solve would be the same
solve: it is recorded as ``same`` and not run. ``--both`` runs it anyway, and ``report``
then checks that claim on every pair certified in both arms.

Names are taken in a seeded random order, so a stopped run is an unbiased sample of the
corpus. Rows are appended as they finish; rerunning the command resumes.

``perturb`` is the per-instance control for path variance: both arms are solved at the
same randomly drawn shifts (1e-12 to 1e-8). ``--kind objective`` multiplies the objective
by ``1 + shift`` (any route); ``--kind cutoff`` adds it to the cutoff that the native
kernel's root box is tightened with (#1871). None of the shifts matters to the answer, so
the certified rates over them are what the arms can be compared on, where one solve per
arm cannot.

Usage::

    python -u refac_clock_corpus_panel.py run --corpus <nl dir> --out <dir> \\
        --time-limit 30 --workers 3 [--names-file f] [--both] [--rep r2]
    python refac_clock_corpus_panel.py report --out <dir> --solu minlplib.solu \\
        --sense-csv instancedata.csv [--rep r2]
    python -u refac_clock_corpus_panel.py perturb --corpus <nl dir> --names a,b \\
        --kind objective --shifts 14 --time-limit 30 --workers 4

Every command exits non-zero when it compared nothing, and ``report`` also on a wrong
answer or an incumbent that fails verification.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import scip_parity_panel as spp  # noqa: E402

FLAG = "DISCOPT_LP_REFAC_SYNTHETIC_CLOCK"
ARMS = {"OFF": "0", "ON": "1"}
COUNTERS = ("DualRefacCap", "RefacCap", "DualRefacClock", "RefacClock", "DualPivots")


def child(nl: str, tl: float, kind: str | None, shift: float) -> None:
    import discopt._rust as _rust
    import discopt.modeling.core as core
    import discopt.solver as solver

    with open(_rust.__file__, "rb") as f:
        assert FLAG.encode() in f.read(), f"build under test lacks {FLAG}: {_rust.__file__}"
    children = [0]
    popen_init = subprocess.Popen.__init__

    def counting_init(self, *a, **k):
        cmd = a[0] if a else k.get("args")
        if not (isinstance(cmd, list) and cmd[:1] == ["git"]):  # _provenance's own calls
            children[0] += 1
        return popen_init(self, *a, **k)

    subprocess.Popen.__init__ = counting_init  # type: ignore[method-assign]
    fired = [0]
    if kind == "cutoff":
        box = solver._kernel_cutoff_obbt_box

        def shifted(model, lb, ub, cutoff, deadline):
            fired[0] += 1
            return box(model, lb, ub, cutoff + shift, deadline)

        solver._kernel_cutoff_obbt_box = shifted
    elif kind == "objective":
        parse = core.from_nl

        def scaled(path):
            m = parse(path)
            obj = m._objective
            (m.minimize if obj.sense.name == "MINIMIZE" else m.maximize)(
                obj.expression * (1.0 + shift)
            )
            fired[0] += 1
            return m

        core.from_nl = scaled
    _rust.profile_reset_py()
    out = spp.child_discopt(nl, tl)
    ctr = _rust.profile_counters_py()
    # ``[k]``, not ``.get``: a renamed counter must fail here, not read as "never fired".
    out.update({k: int(ctr[k]) for k in COUNTERS}, children=children[0], shift_fired=fired[0])
    print(spp.MARK + json.dumps(out, default=str), flush=True)


def solve(nl: Path, arm: str, tl: float, kind: str | None = None, shift: float = 0.0) -> dict:
    env = dict(os.environ, DISCOPT_PROFILE="1", **spp.THREAD_ENV, **{FLAG: ARMS[arm]})
    cmd = [sys.executable, "-u", str(HERE), "_child", str(nl), str(tl)]
    if kind is not None:
        cmd += [kind, repr(shift)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=tl + 60)
        got = [s for s in p.stdout.splitlines() if s.startswith(spp.MARK)]
        if got:
            row = json.loads(got[-1][len(spp.MARK) :])
        else:
            row = {"error": f"rc={p.returncode} {p.stderr[-800:]}"}
    except subprocess.TimeoutExpired:
        row = {"killed": "time"}
    row.update(name=nl.stem, arm=arm, proc_wall=time.perf_counter() - t0, load=os.getloadavg()[0])
    return row


def reaches_clock(row: dict) -> bool:
    """Whether the ON arm can differ from this OFF row; ``True`` when it cannot be told."""
    if "DualRefacCap" not in row:
        return True
    return row["DualRefacCap"] + row["RefacCap"] > 0 or row["children"] > 0


def _rows(out: str, rep: str) -> tuple[Path, dict[str, dict[str, dict]]]:
    path = Path(out) / f"refac_clock_{rep}.jsonl"
    by: dict[str, dict[str, dict]] = {}
    if path.exists():
        with open(path) as f:
            for r in map(json.loads, f):
                by.setdefault(r["name"], {})[r["arm"]] = r
    return path, by


def cmd_run(a: argparse.Namespace) -> int:
    path, by = _rows(a.out, a.rep)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = (
        Path(a.names_file).read_text().split()
        if a.names_file
        else sorted(p.stem for p in Path(a.corpus).glob("*.nl"))
    )
    random.Random(2792).shuffle(names)
    with open(path, "a") as fh:

        def one(name: str) -> None:
            have = by.get(name, {})
            for arm in ARMS:
                if arm in have:
                    continue
                if arm == "ON" and not a.both and not reaches_clock(have["OFF"]):
                    row = {"name": name, "arm": "ON", "same": True}
                else:
                    row = solve(Path(a.corpus) / f"{name}.nl", arm, a.time_limit)
                have[arm] = row
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(
                    f"{name:<32} {arm:<3} "
                    + (
                        "same (interval never fired)"
                        if row.get("same")
                        else f"{row.get('status')} obj={row.get('objective')} "
                        f"bound={row.get('bound')} nodes={row.get('nodes')} "
                        f"{row['proc_wall']:.1f}s load={row['load']:.1f} "
                        f"{row.get('error', '')[-120:]}"
                    ),
                    flush=True,
                )

        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, names))
    print(f"instances: {len(names)}", flush=True)
    return 0 if names else 1


def cmd_report(a: argparse.Namespace) -> int:
    _, by = _rows(a.out, a.rep)
    ref, sense = spp.load_reference(Path(a.solu)), spp.load_sense(Path(a.sense_csv))
    pairs = {n: (v["OFF"], v["ON"]) for n, v in by.items() if len(v) == 2}
    ran = {n: p for n, p in pairs.items() if not p[1].get("same")}
    cls: dict[str, tuple[str, str]] = {}
    bad = []
    for n, (off, on) in pairs.items():
        on = off if on.get("same") else on
        c = tuple(spp.classify(r, ref.get(n, {}), sense.get(n) == "max") for r in (off, on))
        cls[n] = (c[0], c[1])
        for arm, r, k in (("OFF", off, c[0]), ("ON", on, c[1])):
            if k == "wrong" or (r.get("objective") is not None and r.get("verified") is not True):
                bad.append((n, arm, k, r.get("status"), r.get("objective"), r.get("bound")))
    print(
        f"pairs: {len(pairs)}; ON arm run: {len(ran)}; same by construction: "
        f"{len(pairs) - len(ran)}"
    )
    for i, arm in enumerate(ARMS):
        rows = [(p[i] if not p[i].get("same") else p[0]) for p in pairs.values()]
        print(
            f"{arm}: solved {sum(c[i] == 'solved' for c in cls.values())}, wrong "
            f"{sum(c[i] == 'wrong' for c in cls.values())}, errors "
            f"{sum('error' in r for r in rows)}, killed {sum('killed' in r for r in rows)}, "
            f"incumbents verified {sum(r.get('verified') is True for r in rows)}"
        )
    for label, want in (("lost ON", (True, False)), ("gained ON", (False, True))):
        got = sorted(n for n, c in cls.items() if (c[0] == "solved", c[1] == "solved") == want)
        print(f"{label}: {len(got)}")
        for n in got:
            o, w = pairs[n]
            print(
                f"  {n:<32} {o['proc_wall']:6.1f}/{w['proc_wall']:<6.1f} s  nodes "
                f"{o.get('nodes')}/{w.get('nodes')}  bound {o.get('bound')}/{w.get('bound')}"
                f"  obj {o.get('objective')}/{w.get('objective')}  {str(o.get('route'))[:24]}"
            )
    both = [ran[n] for n in ran if cls[n] == ("solved", "solved")]
    if both:
        import math
        import statistics

        logs = [math.log(w["proc_wall"] / o["proc_wall"]) for o, w in both]
        print(
            f"both solved and run: {len(both)}; wall geomean ON/OFF "
            f"{math.exp(statistics.fmean(logs)):.3f} (sd log {statistics.pstdev(logs):.3f})"
        )
        gt1 = [(o["nodes"], w["nodes"]) for o, w in both if o.get("nodes") and w.get("nodes")]
        logs = [math.log(w / o) for o, w in gt1]
        print(
            f"  nodes geomean ON/OFF {math.exp(statistics.fmean(logs)):.3f} (n={len(gt1)}; "
            f"fewer {sum(w < o for o, w in gt1)}, more {sum(w > o for o, w in gt1)})"
        )
    better = worse = 0
    for n, (o, w) in ran.items():
        x, y = o.get("bound"), w.get("bound")
        if "solved" in cls[n] or x is None or y is None:
            continue
        d = (x - y) if sense.get(n) == "max" else (y - x)
        if abs(d) > 1e-4 * max(1.0, abs(x), abs(y)):
            better, worse = better + (d > 0), worse + (d < 0)
    print(f"solved by neither, dual bound ON better/worse: {better}/{worse}")
    # The `same` rule, checked wherever `--both` ran the pair it would have skipped.
    checked = [
        (n, o, w)
        for n, (o, w) in ran.items()
        if not reaches_clock(o) and cls[n] == ("solved", "solved")
    ]
    drift = [n for n, o, w in checked if (o["nodes"], o["bound"]) != (w["nodes"], w["bound"])]
    print(f"`same` rule checked on {len(checked)} pairs, drift on {drift}")
    print(f"WRONG or unverified: {len(bad)}")
    for b in bad:
        print("  ", *b)
    return 0 if pairs and not bad and not drift else 1


def cmd_perturb(a: argparse.Namespace) -> int:
    rng = random.Random(a.seed)
    shifts = [rng.choice((-1, 1)) * 10 ** rng.uniform(-12, -8) for _ in range(a.shifts)]
    jobs = [(n, s, arm) for s in shifts for n in a.names.split(",") for arm in ARMS]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(
            ex.map(
                lambda j: solve(Path(a.corpus) / f"{j[0]}.nl", j[2], a.time_limit, a.kind, j[1]),
                jobs,
            )
        )
    compared = 0
    for n in a.names.split(","):
        for arm in ARMS:
            got = [(s, r) for (m, s, k), r in zip(jobs, rows, strict=True) if (m, k) == (n, arm)]
            assert all(r["shift_fired"] for _, r in got), f"{n}: the perturbation never ran"
            compared += len(got)
            cert = sum(r["status"] == "optimal" for _, r in got)
            print(
                f"{n:<28} {arm:<3} certified {cert}/{len(got)}  nodes "
                f"{[r['nodes'] if r['status'] == 'optimal' else '-' for _, r in got]}"
            )
    print(f"executed solves: {compared}")
    return 0 if compared else 1


def main() -> int:
    if sys.argv[1:2] == ["_child"]:
        kind = sys.argv[4] if len(sys.argv) > 4 else None
        child(sys.argv[2], float(sys.argv[3]), kind, float(sys.argv[5]) if kind else 0.0)
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--names-file")
    r.add_argument("--both", action="store_true")
    r.set_defaults(fn=cmd_run)
    z = sub.add_parser("report")
    z.add_argument("--solu", required=True)
    z.add_argument("--sense-csv", required=True)
    z.set_defaults(fn=cmd_report)
    c = sub.add_parser("perturb")
    c.add_argument("--names", required=True)
    c.add_argument("--kind", choices=("objective", "cutoff"), default="objective")
    c.add_argument("--shifts", type=int, default=14)
    c.add_argument("--seed", type=int, default=2792)
    c.set_defaults(fn=cmd_perturb)
    for p in (r, z):
        p.add_argument("--out", required=True)
        p.add_argument("--rep", default="r1")
    for p in (r, c):
        p.add_argument("--corpus", required=True)
        p.add_argument("--time-limit", type=float, default=30.0)
        p.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
