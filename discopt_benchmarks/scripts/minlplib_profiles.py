#!/usr/bin/env python3
"""Performance and data profiles of discopt vs SCIP (and BARON) from a MINLPLib panel run.

Reads the ``results.jsonl`` of a full-corpus run of ``scip_parity_panel.py``
(docs/dev/minlplib-benchmark-runbook.md) and draws the two figures pounce draws for its
NLP benchmark (pounce ``benchmarks/scripts/perf_profile.py``):

* **performance profile** (Dolan and More, 2002): x is the ratio of a solver's time to
  the best time on that instance (log2), y the fraction of instances it solves within
  that factor. Taken over the instances at least one solver solved.
* **data profile**: x is an absolute time budget (log10), y the fraction of *all*
  instances solved within it.

"Solved" is the panel's own scoring (``scip_parity_panel.classify`` against
``minlplib.solu``): proved optimal or infeasible and agreeing with the oracle. A wrong
answer counts as unsolved. So the curves end at the counts ``analyze`` prints.

The time is ``--metric solve`` (default): each solver's own solve clock, which leaves
out interpreter start-up, the import, the ``.nl`` read and, for discopt, the harness's
incumbent re-verification. ``--metric wall`` is the child process wall, the figure the
panel's medians use; it charges the import and set-up (wall minus solve clock had a
median of 0.37 s for discopt 0.18.0 and 0.10 s for SCIP) and so dominates the ratios on
easy instances.

Usage (writes the figures the docs show; rerun at each release, RELEASE.md §4)::

    python discopt_benchmarks/scripts/minlplib_profiles.py --out <panel out> \\
        --solu $M/minlplib.solu --sense-csv $M/instancedata.csv --arm rust \\
        [--baron-from <baron out>/results.jsonl] [--cli-from <cli out>/results.jsonl]

BARON does not run in the panel (its full license is inside GAMS); its rows come from
``minlplib_baron_panel.py`` and are scored the same way. The ``discopt-solver`` command
(the Python-free Rust solver) does not either: ``minlplib_cli_panel.py`` runs it one process
per instance and ``--cli-from`` adds its rows, as a fourth curve or, with ``--arm cli``, as
the discopt curve.

It prints the per-solver counts and the number of rows scored, and exits non-zero when
no row was scored or a discopt row (Python or command) was scored ``wrong``.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("scip_parity_panel", _HERE / "scip_parity_panel.py")
panel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panel)

DEFAULT_FIGDIR = _HERE.parents[1] / "docs" / "_static" / "benchmarks"
# Blue, orange and green stay apart under the common colour-vision deficiencies (smallest
# OKLab difference 9.2 of any pair); the red and green used before did not (3.9).
COLORS = {"discopt": "#2a78d6", "scip": "#eb6834", "baron": "#1baf7a", "cli": "#9467bd"}
NAMES = {"scip": "SCIP", "baron": "BARON", "cli": "discopt-solver"}


def load_rows(
    results: Path,
    scip_from: Path | None = None,
    baron_from: Path | None = None,
    cli_from: Path | None = None,
) -> dict[str, dict[str, dict]]:
    """``{instance: {arm: row}}`` for repetition 0.

    ``scip_from`` replaces this run's SCIP rows with a prior run's; ``baron_from`` adds the
    ``baron`` rows written by ``minlplib_baron_panel.py`` and ``cli_from`` the ``cli`` rows
    of ``minlplib_cli_panel.py``.
    """
    rows = [json.loads(ln) for ln in results.read_text().splitlines() if ln.strip()]
    if scip_from is not None:
        prior = [json.loads(ln) for ln in scip_from.read_text().splitlines() if ln.strip()]
        rows = [r for r in rows if r["arm"] != "scip"] + [r for r in prior if r["arm"] == "scip"]
    if baron_from is not None:
        extra = [json.loads(ln) for ln in baron_from.read_text().splitlines() if ln.strip()]
        rows = [r for r in rows if r["arm"] != "baron"] + [r for r in extra if r["arm"] == "baron"]
    if cli_from is not None:
        extra = [json.loads(ln) for ln in cli_from.read_text().splitlines() if ln.strip()]
        rows = [r for r in rows if r["arm"] != "cli"] + [r for r in extra if r["arm"] == "cli"]
    by: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        if not r.get("rep"):
            by[r["name"]][r["arm"]] = r
    return by


def cost_matrix(
    by: dict[str, dict[str, dict]],
    arms: list[str],
    ref: dict[str, dict],
    sense: dict[str, str],
    metric: str,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, collections.Counter]]:
    """Time per (arm, instance) where the arm solved it, else ``inf``; plus the class counts."""
    names = sorted(n for n in by if all(k in by[n] for k in arms))
    cost = {k: np.full(len(names), np.inf) for k in arms}
    counts = {k: collections.Counter() for k in arms}
    for j, n in enumerate(names):
        for k in arms:
            r = by[n][k]
            c = panel.classify(r, ref.get(n, {}), sense.get(n) == "max")
            counts[k][c] += 1
            if c == "solved":
                t = r.get("solve_wall") if metric == "solve" else r.get("wall")
                if t is None:  # a row with no solve clock falls back to the process wall
                    t = r["wall"]
                # Floor at 1 ms so a ratio and a log axis stay finite.
                cost[k][j] = max(float(t), 1e-3)
    return names, cost, counts


def performance_profile(
    cost: dict[str, np.ndarray], taus: np.ndarray
) -> tuple[dict[str, np.ndarray], int]:
    """rho_s(tau) over the instances some arm solved, and how many those are."""
    best = np.vstack(list(cost.values())).min(axis=0)
    keep = np.isfinite(best)
    curves = {
        k: np.array([(c[keep] / best[keep] <= t).mean() for t in taus]) for k, c in cost.items()
    }
    return curves, int(keep.sum())


def data_profile(cost: dict[str, np.ndarray], budgets: np.ndarray) -> dict[str, np.ndarray]:
    """Fraction of all instances each arm solved within each budget."""
    return {k: np.array([(c <= b).mean() for b in budgets]) for k, c in cost.items()}


def _label(by: dict[str, dict[str, dict]], names: list[str], arm: str) -> str:
    solver = arm if arm in NAMES else "discopt"
    vs = {by[n][arm].get(f"{solver}_version") for n in names} - {None}
    if arm == "cli":
        vs = {(by[n][arm].get("solver_commit") or "")[:9] or None for n in names} - {None}
    base = NAMES.get(arm, "discopt")
    return f"{base} {vs.pop()}" if len(vs) == 1 else base


def _footnote(fig, text: str) -> None:
    """Lay the figure out, leaving room under it for ``text`` (the solver versions)."""
    if not text:
        fig.tight_layout()
        return
    lines = text.count("\n") + 1
    fig.tight_layout(rect=(0, 0.025 + 0.03 * lines, 1, 1))
    fig.text(0.01, 0.01, text, fontsize=7, color="#5c5c5c", ha="left", va="bottom")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out", required=True, help="the panel's --out directory (holds results.jsonl)"
    )
    ap.add_argument("--scip-from", help="a results.jsonl whose SCIP rows replace this run's")
    ap.add_argument("--baron-from", help="results.jsonl of minlplib_baron_panel.py: adds BARON")
    ap.add_argument(
        "--cli-from",
        help="results.jsonl of minlplib_cli_panel.py: adds the discopt-solver command "
        "(with --arm cli it is the only discopt curve)",
    )
    ap.add_argument("--solu", required=True)
    ap.add_argument("--sense-csv", required=True)
    ap.add_argument("--arm", default="discopt", help="the discopt arm to plot (default: discopt)")
    ap.add_argument("--metric", choices=("solve", "wall"), default="solve")
    ap.add_argument("--figdir", default=str(DEFAULT_FIGDIR))
    ap.add_argument("--formats", default="png", help="comma-separated, e.g. png,pdf")
    ap.add_argument(
        "--versions",
        default="",
        help="footnote naming the solver versions and machine, printed under each figure",
    )
    a = ap.parse_args(argv)

    ref = panel.load_reference(Path(a.solu))
    sense = panel.load_sense(Path(a.sense_csv))
    by = load_rows(
        Path(a.out, "results.jsonl"),
        Path(a.scip_from) if a.scip_from else None,
        Path(a.baron_from) if a.baron_from else None,
        Path(a.cli_from) if a.cli_from else None,
    )
    arms = [a.arm] + (["cli"] if a.cli_from and a.arm != "cli" else []) + ["scip"]
    arms += ["baron"] if a.baron_from else []
    names, cost, counts = cost_matrix(by, arms, ref, sense, a.metric)
    scored = sum(sum(c.values()) for c in counts.values())
    print(f"EXECUTED: {scored} rows scored over {len(names)} instances with every arm")
    if not scored:
        return 2
    for k in arms:
        solved = cost[k][np.isfinite(cost[k])]
        med = float(np.median(solved)) if solved.size else float("nan")
        print(f"  {k}: {dict(counts[k])}; median {a.metric} time over solved {med:.2f} s")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tl = {by[n][a.arm].get("time_limit") for n in names} - {None}
    limit = f", {tl.pop():g} s limit" if len(tl) == 1 else ""
    labels = {k: _label(by, names, k) for k in arms}
    # The arm under study is blue; the command is purple only beside another discopt arm.
    color = {k: COLORS["discopt"] if k == a.arm else COLORS.get(k, COLORS["discopt"]) for k in arms}
    what = "solve time" if a.metric == "solve" else "wall time"
    figdir = Path(a.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    written = []

    best = np.vstack(list(cost.values())).min(axis=0)
    ratios = np.concatenate([c[np.isfinite(c)] / best[np.isfinite(c)] for c in cost.values()])
    taus = np.geomspace(1.0, max(2.0, float(ratios.max())) * 1.05, 600)
    curves, nsolved = performance_profile(cost, taus)
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in arms:
        ax.step(taus, curves[k], where="post", lw=2, color=color[k], label=labels[k])
    ax.set_xscale("log", base=2)
    ax.set_xlim(1, taus[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(rf"performance ratio $\tau$ (× best {what})")
    ax.set_ylabel(r"fraction of instances  $\rho_s(\tau)$")
    ax.set_title(
        f"Performance profile: MINLPLib, {nsolved} instances solved by at least one{limit}",
        fontsize=10,
    )
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="lower right")
    _footnote(fig, a.versions)
    for ext in a.formats.split(","):
        p = figdir / f"minlplib_performance_profile_{a.metric}.{ext}"
        fig.savefig(p, dpi=150)
        written.append(p)
    plt.close(fig)

    tmin = min(float(c[np.isfinite(c)].min()) for c in cost.values() if np.isfinite(c).any())
    tmax = max(float(c[np.isfinite(c)].max()) for c in cost.values() if np.isfinite(c).any())
    budgets = np.geomspace(tmin * 0.9, tmax * 1.15, 600)
    dcurves = data_profile(cost, budgets)
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in arms:
        n_ok = int(np.isfinite(cost[k]).sum())
        ax.step(
            budgets,
            dcurves[k],
            where="post",
            lw=2,
            color=color[k],
            label=f"{labels[k]} ({n_ok} solved)",
        )
    ax.set_xscale("log")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(f"{what} budget (s)")
    ax.set_ylabel("fraction of instances solved")
    ax.set_title(f"Data profile: MINLPLib, all {len(names)} instances{limit}", fontsize=10)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="upper left")
    _footnote(fig, a.versions)
    for ext in a.formats.split(","):
        p = figdir / f"minlplib_data_profile_{a.metric}.{ext}"
        fig.savefig(p, dpi=150)
        written.append(p)
    plt.close(fig)

    for p in written:
        print(f"wrote {p}")
    return 1 if any(counts[k]["wrong"] for k in arms if k not in ("scip", "baron")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
