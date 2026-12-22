#!/usr/bin/env python3
"""Configuration headroom: would per-instance solver settings be worth learning?

Before anyone builds a model (random forest, GNN, ...) that recommends settings, this
measures the most such a model could gain: the gap between the best *single*
configuration and the best configuration *per instance*, over a family-balanced sample
of MINLPLib. If the gap is small, no recommender can help and the idea stops here.

Three commands::

    H=discopt_benchmarks/scripts/config_headroom.py
    python $H select --corpus <minlplib>/nl --instancedata <minlplib>/instancedata.csv \\
        --solu <minlplib>/minlplib.solu --out <out>
    python -u $H run --corpus <minlplib>/nl --out <out> [--dry-run]
    python $H analyze --out <out> --solu <minlplib>/minlplib.solu \\
        --instancedata <minlplib>/instancedata.csv

``run`` is ``scip_parity_panel.py``'s driver (interleaved arms, load gate, time and RSS
kills, incumbents verified on a fresh parse) with one arm per configuration and
repetition, named ``<config>@<rep>``. It appends and resumes.

**How the gap is measured.** The minimum over K noisy timings is below the best
configuration's true time even when all K are the same solver, so the usual "virtual
best" overstates the headroom. Every configuration therefore runs at least twice: the
winner is chosen on the other repetitions and *scored on the held-out one*. This
cross-fitted figure is the one the verdict uses. It errs low (a noisy choice is
sometimes the wrong one); the naive figure is printed next to it and errs high.

* Score: ``log(time + 1 s)``, with an unsolved run charged ``2 x time_limit``. "Solved"
  is ``scip_parity_panel.classify`` against ``minlplib.solu``. Time is parse + solve,
  excluding interpreter start-up and the incumbent check.
* Families (leading letters of the name) weigh equally, so 48 ``syn*`` count once.
* The single-configuration baseline is picked for each family from the *other* families,
  or is the default if that does better.
* The 95% interval resamples families.

**Verdict**, against ``--min-gain`` (default 10%, set before running: published learned
selectors for global MINLP solvers report 8-9%, so an *oracle* below that leaves nothing
to learn): GO if the whole interval is above it, STOP if the whole interval is below,
INCONCLUSIVE otherwise. An incomplete run, or one with fewer than ``--min-families``
families, gets no verdict.

**Soundness.** A configuration that returns a wrong result or an unverified incumbent on
an instance the default gets right is removed from the comparison and named, and the
command exits 1. An instance the default gets wrong is removed for every configuration,
since scoring it as "unsolved" would invent headroom.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scip_parity_panel as panel  # noqa: E402

DEFAULT = "default"
SHIFT_S = 1.0
PAR = 2.0

# Each entry is a trade-off that could plausibly go either way per instance. Only opt-outs
# of shipped defaults and documented alternatives are here; default-OFF gates that never
# passed the CLAUDE.md section 5 panel (DISCOPT_CUT_INHERIT, DISCOPT_NODE_PROBING, ...) are not
# candidates for a recommender, however fast they are.
#
# A setting only counts if it reaches the route the solve takes. DISCOPT_RLT,
# DISCOPT_PSD_COST_GATE, DISCOPT_NODE_NLP_STRIDE and the MULTILINEAR/SQUARE/EDGE_CONCAVE
# separators are read by the Python spatial path only: on the default native kernel they
# gave a bit-identical bound, incumbent and node count (nvs05, nvs17, st_e31, 40 nodes,
# deterministic). They therefore appear only together with DISCOPT_NATIVE_SPATIAL_KERNEL=0.
# `analyze` prints how often each configuration changed a search; check it after an edit.
_PYTHON_PATH = {"DISCOPT_NATIVE_SPATIAL_KERNEL": "0"}
CONFIGS: dict[str, dict[str, str]] = {
    DEFAULT: {},
    # Relaxation strength against cost per node.
    "cuts_light": {
        "DISCOPT_RLT_LINEQ": "0",
        "DISCOPT_RLT_INEQ": "0",
        "DISCOPT_KERNEL_CONVEX_CUTS": "0",
    },
    # Root bound tightening against tree search.
    "reduce_light": {"DISCOPT_KERNEL_CUTOFF_OBBT": "0", "DISCOPT_ROOT_FIXPOINT": "0"},
    # Which variable to branch on.
    "branch_plain": {
        "DISCOPT_KERNEL_PSEUDOCOST": "0",
        "DISCOPT_SPATIAL_SCORE_UNIVARIATE": "0",
        "DISCOPT_OBJ_BRANCH_PRIORITY": "0",
    },
    # Time spent looking for incumbents.
    "primal_light": {
        "DISCOPT_HEUR_RINS": "0",
        "DISCOPT_HEUR_RENS": "0",
        "DISCOPT_HEUR_LOCAL_BRANCHING": "0",
        "DISCOPT_HEUR_INTEGER_LOCAL_SEARCH": "0",
        "DISCOPT_HEUR_CONTINUOUS_MULTISTART": "0",
        "DISCOPT_HEUR_UNDERCOVER": "0",
        "DISCOPT_NATIVE_NLP_PRIMAL": "0",
        "DISCOPT_KERNEL_INT_PROBE": "0",
    },
    # The Python spatial path, as shipped and at both ends of its relaxation effort.
    "python_spatial": _PYTHON_PATH,
    "python_light": {
        **_PYTHON_PATH,
        "DISCOPT_RLT_LINEQ": "0",
        "DISCOPT_RLT_INEQ": "0",
        "DISCOPT_MULTILINEAR_SEPARATE": "0",
        "DISCOPT_SQUARE_SEPARATE": "0",
        "DISCOPT_EDGE_CONCAVE": "0",
    },
    "python_rich": {**_PYTHON_PATH, "DISCOPT_RLT": "1", "DISCOPT_PSD_COST_GATE": "0"},
    # Which algorithm a convex MINLP gets.
    "convex_oa": {"DISCOPT_CONVEX_ROUTE_METHOD": "oa"},
    "convex_nlpbb": {"DISCOPT_CONVEX_MINLP_ROUTE": "0"},
}


def family(name: str) -> str:
    """Leading letters of an instance name (``rsyn0805m`` -> ``rsyn``, ``4stufen`` -> ``stufen``).

    A crude proxy: it splits some related models (``syn``/``rsyn``) and merges some
    unrelated ones (``ex*``).
    """
    m = re.match(r"\d*([A-Za-z]+)", name)
    return m.group(1).lower() if m else name


def arm_name(config: str, rep: int) -> str:
    return f"{config}@{rep}"


# --------------------------------------------------------------------------- #
# select
# --------------------------------------------------------------------------- #


def select_names(candidates: list[str], n: int, seed: int) -> list[str]:
    """``n`` names, spread over families: one from each before a second from any."""
    rng = random.Random(seed)
    fams: dict[str, list[str]] = collections.defaultdict(list)
    for name in sorted(candidates):
        fams[family(name)].append(name)
    order = sorted(fams)
    rng.shuffle(order)
    for f in order:
        rng.shuffle(fams[f])
    picked: list[str] = []
    depth = 0
    while len(picked) < min(n, len(candidates)):
        picked += [fams[f][depth] for f in order if len(fams[f]) > depth]
        depth += 1
    return sorted(picked[:n])


def cmd_select(a: argparse.Namespace) -> int:
    ref = panel.load_reference(Path(a.solu))
    with open(a.instancedata) as fh:
        meta = {r["name"]: r for r in csv.DictReader(fh, delimiter=";")}
    have = [p.stem for p in Path(a.corpus).glob("*.nl")]
    dropped: collections.Counter[str] = collections.Counter()
    ok = []
    for n in have:
        if n not in meta:
            dropped["no metadata"] += 1
        elif not {"opt", "best", "inf"} & set(ref.get(n, {})):
            dropped["no reference value"] += 1
        elif int(meta[n]["nvars"]) > a.max_vars:
            dropped[f"more than {a.max_vars} variables"] += 1
        else:
            ok.append(n)
    if not ok:
        raise SystemExit(f"no usable instance among {len(have)} in {a.corpus}: {dict(dropped)}")
    names = select_names(ok, a.n, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.txt").write_text("\n".join(names) + "\n")
    types = collections.Counter(meta[n]["probtype"] for n in names)
    print(f"corpus {len(have)}, usable {len(ok)}, dropped {dict(dropped)}")
    print(f"selected {len(names)} instances from {len({family(n) for n in names})} families")
    print("types: " + ", ".join(f"{k} {v}" for k, v in types.most_common()))
    print(f"-> {out / 'names.txt'}")
    return 0


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #


def cmd_run(a: argparse.Namespace) -> int:
    configs = _config_list(a.configs)
    if a.reps < 2:
        raise SystemExit("--reps must be at least 2: one repetition cannot tell a gain from noise")
    stray = sorted(k for k in os.environ if k.startswith("DISCOPT_"))
    if stray:
        raise SystemExit(f"unset {stray}: they would apply to every configuration")
    names_file = Path(a.out) / "names.txt"
    if not names_file.is_file():
        raise SystemExit(f"{names_file} not found; run `select` first")
    n = len(names_file.read_text().split())
    solves = n * len(configs) * a.reps
    print(
        f"{n} instances x {len(configs)} configurations x {a.reps} repetitions = {solves} solves; "
        f"at most about {solves * a.time_limit / a.workers / 3600:.1f} h at {a.workers} workers "
        "if every solve uses its full time limit (start-up and overruns are extra)",
        flush=True,
    )
    if a.dry_run:
        for c in configs:
            print(f"  {c:15s} {CONFIGS[c] or '(no change)'}")
        return 0
    arms = [(arm_name(c, r), CONFIGS[c]) for r in range(1, a.reps + 1) for c in configs]
    return panel.cmd_run(
        argparse.Namespace(
            corpus=a.corpus,
            names_file=str(names_file),
            arms=",".join(arm for arm, _ in arms),
            env=[f"{arm}:{k}={v}" for arm, env in arms for k, v in env.items()],
            python=[],
            out=a.out,
            max_load=a.max_load,
            workers=a.workers,
            time_limit=a.time_limit,
            rss_cap_mb=a.rss_cap_mb,
        )
    )


def _config_list(spec: str | None) -> list[str]:
    configs = spec.split(",") if spec else list(CONFIGS)
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configurations {unknown}; known: {list(CONFIGS)}")
    if DEFAULT not in configs:
        raise SystemExit(f"the {DEFAULT!r} configuration is required as the reference")
    return configs


# --------------------------------------------------------------------------- #
# analyze
# --------------------------------------------------------------------------- #


def headroom(scores: np.ndarray, fams: list[str], boot: int = 2000, seed: int = 0) -> dict:
    """Cross-fitted and naive per-instance headroom.

    ``scores[i, c, r]`` is the log-time of instance ``i``, configuration ``c`` (0 is the
    default) and repetition ``r``. Gains are fractional time reductions against the best
    single configuration.
    """
    n, k, reps = scores.shape
    if reps < 2:
        raise ValueError("cross-fitting needs at least two repetitions")
    labels = sorted(set(fams))
    if len(labels) < 2:
        raise ValueError("need at least two families")
    which = np.array([labels.index(f) for f in fams])
    mean = scores.mean(axis=2)
    rows = np.arange(n)

    fam_mean = np.array([mean[which == f].mean(axis=0) for f in range(len(labels))])
    total = fam_mean.sum(axis=0)
    # argmin takes the first of equal scores, so a tie goes to the default.
    pick = np.array([int(np.argmin(total - fam_mean[f])) for f in range(len(labels))])
    single = mean[rows, pick[which]]
    default = mean[:, 0]

    def fam_avg(v: np.ndarray) -> np.ndarray:
        return np.array([v[which == f].mean() for f in range(len(labels))])

    use_default = fam_avg(default).mean() <= fam_avg(single).mean()
    base = default if use_default else single

    fitted = np.zeros(n)
    choice = np.zeros((n, reps), dtype=int)
    for r in range(reps):
        choice[:, r] = np.argmin(np.delete(scores, r, axis=2).mean(axis=2), axis=1)
        fitted += scores[rows, choice[:, r], r] / reps
    naive = mean.min(axis=1)

    diff = fam_avg(fitted - base)
    rng = np.random.default_rng(seed)
    draws = diff[rng.integers(0, len(diff), size=(boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(1 - np.exp(draws), [2.5, 97.5])
    return {
        "gain": float(1 - math.exp(diff.mean())),
        "ci": (float(lo), float(hi)),
        "naive_gain": float(1 - math.exp(fam_avg(naive - base).mean())),
        "single_vs_default": float(1 - math.exp(fam_avg(single - default).mean())),
        "baseline": DEFAULT if use_default else "best single",
        "config_vs_default": [
            float(1 - math.exp(fam_avg(mean[:, c] - default).mean())) for c in range(k)
        ],
        "chosen": [float((choice == c).mean()) for c in range(k)],
        "families": len(labels),
    }


def verdict(ci: tuple[float, float], min_gain: float) -> str:
    if ci[0] > min_gain:
        return "GO"
    return "STOP" if ci[1] < min_gain else "INCONCLUSIVE"


def _time(row: dict, solved: bool, tl: float) -> float:
    if not solved:
        return PAR * tl
    return float(min((row.get("parse_s") or 0.0) + row["solve_wall"], PAR * tl))


def _changed(rows: list[dict], base: list[dict]) -> bool | None:
    """Did a configuration alter the search? ``None`` when the instance cannot say.

    Compares status, route, node count and the exact objective and bound, since a setting
    can move the root bound of an instance that closes at one node. Only instances where
    the default repeats itself exactly are used: elsewhere a difference is timing noise.
    """

    def sig(r: dict) -> tuple:
        return tuple(r.get(k) for k in ("status", "route", "nodes", "objective", "bound"))

    ref = {sig(r) for r in base}
    if len(ref) != 1 or base[0].get("status") not in ("optimal", "infeasible"):
        return None
    return all(sig(r) not in ref for r in rows)


def cmd_analyze(a: argparse.Namespace) -> int:
    ref = panel.load_reference(Path(a.solu))
    sense = panel.load_sense(Path(a.instancedata))
    out = Path(a.out)
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    if not rows:
        print("EXECUTED rows: 0")
        return 2
    planned = (out / "names.txt").read_text().split()
    by: dict[tuple[str, str, int], dict] = {}
    for r in rows:
        cfg, rep = r["arm"].rsplit("@", 1)
        if CONFIGS.get(cfg) != r["env"]:
            raise SystemExit(f"{r['name']} {r['arm']}: ran with {r['env']}, not today's definition")
        by[r["name"], cfg, int(rep)] = r
    seen = {k[1] for k in by}
    configs = [c for c in CONFIGS if c in seen]
    if DEFAULT not in configs:
        raise SystemExit(f"no {DEFAULT!r} rows")
    reps = sorted({k[2] for k in by})
    if len(reps) < 2:
        raise SystemExit("one repetition only: cannot tell a gain from noise")
    limits = {r["time_limit"] for r in rows}
    if len(limits) != 1:
        raise SystemExit(f"rows mix time limits {sorted(limits)}")
    tl = limits.pop()
    # Rows with no result line (killed, crashed) carry no provenance.
    code = {(r.get("solver_commit"), r.get("solver_dirty")) for r in rows if "discopt_file" in r}
    if len(code) > 1:
        raise SystemExit(f"rows mix solver versions {code}")

    def cell(n: str, c: str) -> list[dict]:
        return [by[n, c, r] for r in reps]

    names = [n for n in planned if all((n, c, r) in by for c in configs for r in reps)]
    print(f"EXECUTED rows: {len(rows)}; solver {code}; time limit {tl:g} s; reps {len(reps)}")
    print(f"instances with every configuration and repetition: {len(names)} of {len(planned)}")
    if not names:
        return 2

    crashed: collections.Counter[str] = collections.Counter()
    for n in names:
        for c in configs:
            for r in cell(n, c):
                crashed[c] += bool(r.get("error") and not r.get("killed"))
    cells = len(names) * len(reps)
    if crashed[DEFAULT] > 0.05 * cells:
        tail = next(
            (r.get("stderr_tail") or "").strip().splitlines()[-1:]
            for r in rows
            if r.get("error") and not r.get("killed")
        )
        raise SystemExit(
            f"the default crashed on {crashed[DEFAULT]} of {cells} runs, so this measures a "
            f"broken install, not settings. Last line of one: {tail}"
        )

    def bad(row: dict, n: str) -> str | None:
        if panel.classify(row, ref.get(n, {}), sense.get(n) == "max") == "wrong":
            return "wrong"
        if row.get("objective") is not None and row.get("verified") is not True:
            return "unverified incumbent"
        return None

    unsound = {(n, c): b for n in names for c in configs for r in cell(n, c) if (b := bad(r, n))}
    default_bad = {n for n, c in unsound if c == DEFAULT}
    removed = {c for n, c in unsound if n not in default_bad}
    for (n, c), why in sorted(unsound.items()):
        r = next(r for r in cell(n, c) if bad(r, n))
        print(
            f"UNSOUND {c} on {n}: {why}, status={r.get('status')} obj={r.get('objective')} "
            f"bound={r.get('bound')} ref={ref.get(n)}"
        )
    if default_bad:
        print(f"removed for every configuration (default unsound): {sorted(default_bad)}")
    if removed:
        print(f"removed configurations: {sorted(removed)}")
    incomplete = len(names) < len(planned)
    names = [n for n in names if n not in default_bad]
    kept = [c for c in configs if c not in removed]
    fams = [family(n) for n in names]
    if len(kept) < 2 or len(set(fams)) < 2:
        print("nothing left to compare")
        return 1 if unsound else 2

    solved = np.array(
        [
            [
                [
                    panel.classify(r, ref.get(n, {}), sense.get(n) == "max") == "solved"
                    for r in cell(n, c)
                ]
                for c in kept
            ]
            for n in names
        ]
    )
    scores = np.array(
        [
            [
                [
                    math.log(_time(r, bool(solved[i, j, q]), tl) + SHIFT_S)
                    for q, r in enumerate(cell(n, c))
                ]
                for j, c in enumerate(kept)
            ]
            for i, n in enumerate(names)
        ]
    )
    h = headroom(scores, fams, a.bootstrap)

    print(f"\n{len(names)} instances, {h['families']} families")
    print(
        f"{'configuration':15s} {'solved in every rep':>19s} {'vs default':>10s} "
        f"{'picked':>7s} {'changed search':>15s} {'crashed':>8s}"
    )
    inert = []
    for j, c in enumerate(kept):
        ch = [x for n in names if (x := _changed(cell(n, c), cell(n, DEFAULT))) is not None]
        if c != DEFAULT and ch and not any(ch):
            inert.append(c)
        fired = "-" if c == DEFAULT else f"{sum(ch)}/{len(ch)}"
        print(
            f"{c:15s} {int(solved[:, j].all(axis=1).sum()):19d} "
            f"{h['config_vs_default'][j]:+10.1%} {h['chosen'][j]:7.0%} {fired:>15s} "
            f"{crashed[c]:8d}"
        )
    if inert:
        print(f"NO EFFECT SEEN: {inert} never changed a search; these rows only add noise")
    every = solved.all(axis=2)
    print(
        "solved in every rep by some configuration but not the default: "
        f"{int((every.any(axis=1) & ~every[:, 0]).sum())}"
    )

    lo, hi = h["ci"]
    print(
        f"\nbest single configuration vs default (chosen on other families): "
        f"{h['single_vs_default']:+.1%}"
    )
    print(
        f"HEADROOM of per-instance choice over {h['baseline']}: {h['gain']:+.1%} "
        f"(95% CI {lo:+.1%} to {hi:+.1%})"
    )
    print(f"  naive virtual best, inflated by timing noise: {h['naive_gain']:+.1%}")
    if incomplete:
        print("VERDICT: none, the run is incomplete (rerun `run` with the same --out)")
    elif h["families"] < a.min_families:
        print(f"VERDICT: none, {h['families']} families is too few (--min-families)")
    elif len(inert) == len(kept) - 1:
        print("VERDICT: none, no configuration changed anything")
        return 2
    else:
        print(f"VERDICT: {verdict(h['ci'], a.min_gain)} at a {a.min_gain:.0%} threshold")
    return 1 if unsound else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="write a family-balanced names.txt")
    s.add_argument("--corpus", required=True, help="directory of <name>.nl files")
    s.add_argument("--instancedata", required=True)
    s.add_argument("--solu", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--max-vars", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="solve every instance with every configuration")
    r.add_argument("--corpus", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--configs", help="comma-separated subset of CONFIGS (default: all)")
    r.add_argument("--reps", type=int, default=2)
    r.add_argument("--time-limit", type=float, default=30.0)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--max-load", type=float, default=3.5)
    r.add_argument("--rss-cap-mb", type=float, default=4500.0)
    r.add_argument("--dry-run", action="store_true", help="print the plan and its cost")
    z = sub.add_parser("analyze", help="headroom, interval and verdict")
    z.add_argument("--out", required=True)
    z.add_argument("--solu", required=True)
    z.add_argument("--instancedata", required=True)
    z.add_argument("--min-gain", type=float, default=0.10)
    z.add_argument("--min-families", type=int, default=50, help="fewer give no verdict")
    z.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args(argv)
    commands: dict[str, Any] = {"select": cmd_select, "run": cmd_run, "analyze": cmd_analyze}
    return int(commands[a.cmd](a))


if __name__ == "__main__":
    sys.exit(main())
