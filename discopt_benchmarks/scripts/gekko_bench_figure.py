#!/usr/bin/env python3
"""discopt, POUNCE and SCIP against the solvers of GEKKO on MINLPLib, by problem class.

Reads what ``gekko_bench_panel.py run --sets X2`` wrote and draws one row per class with one
marker per solver, in three panels: the best-known solution found within the limit, found in
one second, and found with a claim of global optimality. It prints the table it draws.

* *Found* is ``matched`` in the panel's rows (feasible to 1e-4 on a fresh copy of the model
  and at the reference objective or better), at most ``--late`` seconds past the limit.
* *Proved* is found, with ``optimal`` from discopt, SCIP or EOPT. EOPT reports its answers to
  continuous models as local ones, and CPOPT, APOPT, IPOPT and POUNCE claim no more than that
  for any model, so they are left out of that panel.
* The classes are those of ``minlplib_class_figures.py``: integer or continuous, quadratic or
  general, convex or not, from MINLPLib's ``instancedata.csv``.

Usage::

    python discopt_benchmarks/scripts/gekko_bench_figure.py --out <panel out> \\
        --instance-csv instancedata.csv \\
        --png docs/_static/benchmarks/minlplib_gekko_dots.png
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#17a572"
INK, MUTED = "#191919", "#666666"
#: arm: label, colour, marker, size, filled
ARMS = {
    "discopt": ("discopt", BLUE, "o", 10.0, True),
    "pounce": ("POUNCE", BLUE, "P", 9.2, False),
    "pounce-multistart": ("POUNCE multistart", BLUE, "p", 9.8, False),
    "SCIP": ("SCIP", ORANGE, "s", 8.5, True),
    "EOPT": ("EOPT", GREEN, "^", 9.5, True),
    "CPOPT": ("CPOPT", GREEN, "D", 7.8, True),
    "APOPT": ("APOPT", GREEN, "v", 8.6, False),
    "IPOPT": ("IPOPT", GREEN, "X", 9.2, False),
}
CONTINUOUS_ONLY = {"pounce", "pounce-multistart", "IPOPT"}
CLAIMS = ("discopt", "SCIP", "EOPT")
GENERAL = {"NLP", "BNLP", "INLP", "MBNLP", "MINLP"}
PANELS = ("found", "found in 1 s", "proved")

Class = tuple[str, ...]


def claims_optimal(row: dict) -> bool:
    said = str(row["termination"])
    if row["arm"] == "discopt":
        return ": optimal" in said
    return row["arm"] in CLAIMS and said == "optimal"


def load(out: Path) -> tuple[dict[str, dict[str, dict]], float]:
    models: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    limits = set()
    with (out / "results.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["case"].startswith("X2/") and row["arm"] in ARMS:
                models[row["case"][3:]][row["arm"]] = row
                limits.add(row["limit_s"])
    if len(limits) != 1:
        raise SystemExit(f"the rows have the time limits {sorted(limits)}, not one")
    return models, limits.pop()


def class_of(instance: dict[str, str]) -> Class:
    whole = sum(int(instance[c] or 0) for c in ("nbinvars", "nintvars"))
    return (
        "integer" if whole else "continuous",
        "general" if instance["probtype"] in GENERAL else "quadratic",
        "convex" if instance["convex"] == "True" else "nonconvex",
    )


def count(models, instances, limit: float, late: float):
    """Models per class, and the ones that each arm has in each panel."""
    size: collections.Counter = collections.Counter()
    have: collections.Counter = collections.Counter()
    for name, rows in models.items():
        cls = class_of(instances[name])
        arms = [a for a in ARMS if cls[0] == "continuous" or a not in CONTINUOUS_ONLY]
        missing = [a for a in arms if a not in rows]
        if missing:
            raise SystemExit(f"{name} has no row of {missing}: the arms would not compare")
        for key in (cls, cls[:1]):
            size[key] += 1
            for arm in arms:
                row = rows[arm]
                if row["verdict"] != "matched" or row["elapsed_s"] > limit + late:
                    continue
                have[key, arm, "found"] += 1
                have[key, arm, "found in 1 s"] += row["elapsed_s"] <= 1
                have[key, arm, "proved"] += claims_optimal(row)
    return size, have


def spread(value: dict[str, float], per_x: float, per_y: float) -> dict[str, float]:
    """How far each marker of a row moves up or down: only where it would sit on another."""
    shift: dict[str, float] = {}
    steps = [0.0] + [s * d for d in (0.12, 0.18, 0.24, 0.3, 0.36, 0.42) for s in (1, -1)]
    for arm in sorted(value, key=lambda a: (a != "discopt", -value[a])):
        room = {
            by: min(
                (
                    math.hypot((value[arm] - value[b]) * per_x, (by - shift[b]) * per_y)
                    for b in shift
                ),
                default=math.inf,
            )
            for by in steps
        }
        shift[arm] = next((by for by in steps if room[by] >= 8.3), max(steps, key=room.get))
    return shift


def draw(size, have, limit: float, versions: str, png: Path) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows: list[Class] = []
    for kind in ("integer", "continuous"):
        some = [c for c in size if len(c) == 3 and c[0] == kind]
        rows += [(kind,)] * bool(some) + sorted(some, key=lambda c: (c[2], c[1]))
    at, y = [], 0.0
    for k, cls in enumerate(rows):
        y += 0 if k == 0 else 1.7 if len(cls) == 1 else 1.0
        at.append(y)
    titles = {
        "found": f"Best-known solution found in {limit:g} s",
        "found in 1 s": "Found in 1 s",
        "proved": f"Found and proved optimal in {limit:g} s",
    }
    plt.rcParams.update({"font.size": 10.5, "text.color": INK, "xtick.color": MUTED})
    fig, axes = plt.subplots(
        1,
        len(PANELS),
        figsize=(15.5, 8),
        sharey=True,
        gridspec_kw={
            "width_ratios": [1.55, 1, 1],
            "wspace": 0.07,
            "left": 0.185,
            "right": 0.985,
            "top": 0.79,
            "bottom": 0.17,
        },
    )
    markers = 0
    per_unit_y = 8 * 0.62 * 72 / (at[-1] + 1.3)
    for ax, panel in zip(axes, PANELS, strict=True):
        per_unit_x = ax.get_position().width * 15.5 * 72 / 104
        for cls, y in zip(rows, at, strict=True):
            arms = [a for a in ARMS if cls[0] == "continuous" or a not in CONTINUOUS_ONLY]
            arms = [a for a in arms if panel != "proved" or a in CLAIMS]
            value = {a: 100 * have[cls, a, panel] / size[cls] for a in arms}
            shift = spread(value, per_unit_x, per_unit_y)
            ends = min(value.values()), max(value.values())
            ax.hlines(y, *ends, color="#c9c9c9", lw=1.5, zorder=1)
            for arm in arms:
                _, colour, marker, points, filled = ARMS[arm]
                ax.plot(
                    value[arm],
                    y + shift[arm],
                    ls="",
                    marker=marker,
                    ms=points + (len(cls) == 1),
                    color=colour if filled else "white",
                    mec="white" if filled else colour,
                    mew=1 if filled else 1.8,
                    zorder=6 if arm == "discopt" else 4,
                    clip_on=False,
                )
                markers += 1
        ax.set_title(titles[panel], loc="left", fontsize=11.5, fontweight="bold", pad=9)
        ax.set_xlim(-2, 102)
        ax.set_ylim(at[-1] + 0.65, -0.62)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("% of models in the row", color=MUTED)
        ax.grid(True, axis="x", lw=0.7, color="#e3e3e3")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9a9a9a")
        ax.tick_params(axis="y", length=0)
    names = [f"All {c[0]}" if len(c) == 1 else ", ".join(c[1:]) for c in rows]
    axes[0].set_yticks(at, [f"{n}  (n = {size[c]})" for n, c in zip(names, rows, strict=True)])
    for label, cls in zip(axes[0].get_yticklabels(), rows, strict=True):
        label.set_fontweight("bold" if len(cls) == 1 else "normal")
    total = sum(n for c, n in size.items() if len(c) == 1)
    title = f"Solvers on {total:,} MINLPLib models, {limit:g}-second limit"
    fig.text(0.012, 0.962, title, fontsize=16, fontweight="bold", va="center")
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=marker,
            ms=points,
            color=colour if filled else "white",
            mec="white" if filled else colour,
            mew=1 if filled else 1.8,
            label=label,
        )
        for label, colour, marker, points, filled in ARMS.values()
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.004, 0.895),
        ncols=len(handles),
        frameon=False,
        fontsize=11.5,
        handletextpad=0.25,
        columnspacing=1.3,
    )
    note = (
        "Found: the returned point meets every constraint to 1e-4 (scaled) and its objective is "
        "within 1e-4 (relative) of the best-known value, or better.\n"
        "Proved: the solver also claims global optimality. CPOPT, APOPT, IPOPT and POUNCE make "
        "no such claim, and EOPT reports its continuous answers as local.\n"
        f"POUNCE and IPOPT take continuous models only. {versions}"
    )
    fig.text(0.012, 0.012, note, fontsize=8.8, color=MUTED, va="bottom", linespacing=1.45)
    fig.savefig(png, dpi=110, facecolor="white")
    return markers


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True, help="the panel's directory")
    p.add_argument("--instance-csv", type=Path, required=True)
    p.add_argument("--png", type=Path, required=True)
    p.add_argument("--late", type=float, default=5.0, help="seconds an answer may be late")
    p.add_argument("--versions", default="", help="a sentence for the note under the figure")
    a = p.parse_args()
    models, limit = load(a.out)
    with a.instance_csv.open() as f:
        instances = {r["name"]: r for r in csv.DictReader(f, delimiter=";")}
    size, have = count(models, instances, limit, a.late)
    print(f"{'class':32}{'n':>6} " + "".join(f"{x[:10]:>16}" for x in ARMS))
    for cls in sorted(size, key=lambda c: (c[0] != "integer", len(c), c)):
        cells = ["/".join(str(have[cls, arm, x]) for x in PANELS) for arm in ARMS]
        print(f"{', '.join(cls):32}{size[cls]:>6} " + "".join(f"{x:>16}" for x in cells))
    markers = draw(size, have, limit, a.versions, a.png)
    print(f"{len(models)} models, {markers} markers drawn to {a.png}")
    return 0 if markers else 1


if __name__ == "__main__":
    raise SystemExit(main())
