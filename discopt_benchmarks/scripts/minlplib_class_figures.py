#!/usr/bin/env python3
"""Solved instances by problem class, discopt vs SCIP (and BARON), from a MINLPLib panel.

Reads the same rows as ``minlplib_profiles.py`` and scores them with the same code, so the
class counts add up to the counts that script prints, less any instance it names as left
out because ``instancedata.csv`` does not have it. It draws two figures of one table:

* ``minlplib_class_dots``: one row per class, one marker per solver. The figure to read
  values from, and the one for a paper.
* ``minlplib_class_radar``: one spoke per class, one outline per solver. An overview for a
  talk or a web page. The area inside an outline depends on the order of the spokes and
  has no meaning, so nothing is filled.

Every value is one quantity on one scale: the percentage of the instances of a class that
the solver solved within the time limit. Time, gap or nodes on spokes of their own would
need a scale each, and the outline would show the choice of scales.

An instance has one class, from three columns of MINLPLib's ``instancedata.csv``:

* *integer* if it has a binary or an integer variable (``nbinvars``, ``nintvars``), else
  *continuous*;
* *quadratic* if ``probtype`` says that no function is more than quadratic, else *general*;
* *convex* if ``convex`` is True. An instance on which MINLPLib has no verdict counts as
  *nonconvex*; the script prints how many there are.

Usage::

    python discopt_benchmarks/scripts/minlplib_class_figures.py --out <panel out> \\
        --solu $M/minlplib.solu --instance-csv $M/instancedata.csv --arm cli \\
        [--baron-from <baron out>/results.jsonl] [--cli-from <cli out>/results.jsonl]

It prints the table and the number of rows scored, and exits non-zero when no row was
scored or when a discopt row was scored ``wrong``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("minlplib_profiles", _HERE / "minlplib_profiles.py")
prof = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prof)

# Neighbouring spokes differ in one property, all the way round.
CLASSES = [
    ("continuous", "quadratic", "convex"),
    ("continuous", "general", "convex"),
    ("integer", "general", "convex"),
    ("integer", "quadratic", "convex"),
    ("integer", "quadratic", "nonconvex"),
    ("integer", "general", "nonconvex"),
    ("continuous", "general", "nonconvex"),
    ("continuous", "quadratic", "nonconvex"),
]
MARKERS = {"discopt": "o", "scip": "s", "baron": "^", "cli": "D"}
_GENERAL = {"NLP", "BNLP", "INLP", "MBNLP", "MINLP"}
_QUADRATIC = {
    prefix + kind for prefix in ("", "B", "I", "MB", "MI") for kind in ("QP", "QCP", "QCQP")
}


def problem_class(row: dict[str, str]) -> tuple[str, str, str]:
    """The class of one ``instancedata.csv`` row; raises on a ``probtype`` it does not know."""
    ptype = row["probtype"]
    if ptype not in _GENERAL | _QUADRATIC:
        raise ValueError(f"{row['name']}: unknown probtype {ptype!r}")
    discrete = int(row["nbinvars"] or 0) + int(row["nintvars"] or 0) > 0
    return (
        "integer" if discrete else "continuous",
        "general" if ptype in _GENERAL else "quadratic",
        "convex" if row["convex"] == "True" else "nonconvex",
    )


def load_classes(path: Path) -> tuple[dict[str, tuple[str, str, str]], set[str]]:
    """``{instance: class}``, and the instances without a convexity verdict."""
    with path.open(newline="") as fh:
        delimiter = ";" if fh.readline().count(";") else ","
        fh.seek(0)
        rows = list(csv.DictReader(fh, delimiter=delimiter))
    unknown = {r["name"] for r in rows if r["convex"] not in ("True", "False")}
    return {r["name"]: problem_class(r) for r in rows}, unknown


def solved_by_class(
    names: list[str],
    cost: dict[str, np.ndarray],
    classes: dict[str, tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], np.ndarray, dict[str, np.ndarray]]:
    """The classes that occur, their sizes, and the solved count of each arm in each.

    An instance that is not in ``classes`` is left out.
    """
    known = np.array([n in classes for n in names])
    of = np.array([CLASSES.index(classes[n]) for n in names if n in classes], dtype=int)
    size = np.bincount(of, minlength=len(CLASSES))
    keep = np.flatnonzero(size)
    solved = {
        k: np.bincount(of[np.isfinite(c[known])], minlength=len(CLASSES))[keep]
        for k, c in cost.items()
    }
    return [CLASSES[i] for i in keep], size[keep], solved


def draw_dots(plt, labels, size, share, name, color, marker, title):
    """One row per class with a marker per solver; the largest share is on the right."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(7, 0.52 * n + 1.5))
    y = np.arange(n)[::-1]
    lo = np.min(list(share.values()), axis=0)
    hi = np.max(list(share.values()), axis=0)
    ax.hlines(y, lo, hi, color="#c9c9c9", lw=1.5, zorder=1)
    for k, v in share.items():
        ax.plot(
            v, y, ls="", marker=marker[k], ms=8, color=color[k], mec="white", mew=1, label=name[k]
        )
    ax.set_yticks(y, [f"{', '.join(c)}  (n = {m})" for c, m in zip(labels, size, strict=True)])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 101)
    ax.set_xlabel("instances solved (%)")
    ax.set_title(title, fontsize=10, loc="left", x=0)
    ax.grid(True, axis="x", lw=0.6, color="#e3e3e3")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncols=len(share), frameon=False)
    return fig


def draw_radar(plt, labels, size, share, name, color, marker, title):
    """One spoke per class from 0% to 100%, outlines only."""
    n = len(labels)
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    closed = np.append(angle, angle[0])
    for k, v in share.items():
        ax.plot(
            closed,
            np.append(v, v[0]),
            lw=2,
            marker=marker[k],
            ms=7,
            mec="white",
            mew=1,
            color=color[k],
            label=name[k],
            clip_on=False,
        )
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"], fontsize=8, color="#5c5c5c")
    ax.set_rlabel_position(180 / n)
    ax.set_xticks(
        angle, [f"{a}\n{b}\n{c}\nn = {m}" for (a, b, c), m in zip(labels, size, strict=True)]
    )
    for t, th in zip(ax.get_xticklabels(), angle, strict=True):
        s = np.sin(th)
        t.set_ha("center" if abs(s) < 0.1 else "left" if s > 0 else "right")
        if abs(s) < 0.1:  # above the top spoke, below the bottom one
            t.set_va("bottom" if np.cos(th) > 0 else "top")
        t.set_fontsize(9)
    ax.grid(lw=0.6, color="#dcdcdc")
    ax.spines["polar"].set_color("#dcdcdc")
    ax.tick_params(axis="x", pad=6)
    ax.set_title(title, fontsize=10, y=1.24)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.17), ncols=len(share), frameon=False, fontsize=9
    )
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True, help="the panel's --out directory")
    ap.add_argument("--scip-from", help="a results.jsonl whose SCIP rows replace this run's")
    ap.add_argument("--baron-from", help="results.jsonl of minlplib_baron_panel.py: adds BARON")
    ap.add_argument("--cli-from", help="results.jsonl of minlplib_cli_panel.py")
    ap.add_argument("--solu", required=True)
    ap.add_argument("--instance-csv", required=True, help="MINLPLib's instancedata.csv")
    ap.add_argument("--arm", default="discopt", help="the discopt arm to plot")
    ap.add_argument("--figdir", default=str(prof.DEFAULT_FIGDIR))
    ap.add_argument("--formats", default="png", help="comma-separated, e.g. png,pdf")
    ap.add_argument("--versions", default="", help="footnote printed under each figure")
    a = ap.parse_args(argv)

    by = prof.load_rows(
        Path(a.out, "results.jsonl"),
        *(Path(p) if p else None for p in (a.scip_from, a.baron_from, a.cli_from)),
    )
    arms = [a.arm, "scip"] + (["baron"] if a.baron_from else [])
    ref = prof.panel.load_reference(Path(a.solu))
    sense = prof.panel.load_sense(Path(a.instance_csv))
    names, cost, counts = prof.cost_matrix(by, arms, ref, sense, "solve")
    scored = sum(sum(c.values()) for c in counts.values())
    print(f"EXECUTED: {scored} rows scored over {len(names)} instances with every arm")
    if not scored:
        return 2
    classes, unknown = load_classes(Path(a.instance_csv))
    missing = [n for n in names if n not in classes]
    if missing:
        print(f"  LEFT OUT, not in {Path(a.instance_csv).name}: {', '.join(missing)}")
    labels, size, solved = solved_by_class(names, cost, classes)
    if not size.sum():
        return 2
    print(f"  {len(unknown & set(names))} without a convexity verdict count as nonconvex")
    print(f"  {'class':34}{'n':>6}" + "".join(f"{k:>10}" for k in arms))
    for i, c in enumerate(labels):
        print(f"  {', '.join(c):34}{size[i]:>6}" + "".join(f"{solved[k][i]:>10}" for k in arms))
    print(f"  {'all':34}{size.sum():>6}" + "".join(f"{solved[k].sum():>10}" for k in arms))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    share = {k: 100.0 * solved[k] / size for k in arms}
    name = {k: prof._label(by, names, k) for k in arms}
    color = {k: prof.COLORS["discopt" if k == a.arm else k] for k in arms}
    marker = {k: MARKERS["discopt" if k == a.arm else k] for k in arms}
    tl = {by[n][a.arm].get("time_limit") for n in names} - {None}
    limit = f" within {tl.pop():g} s" if len(tl) == 1 else ""
    title = f"MINLPLib: instances solved{limit}, by problem class"
    figdir = Path(a.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for stem, draw in (("dots", draw_dots), ("radar", draw_radar)):
        fig = draw(plt, labels, size, share, name, color, marker, title)
        if a.versions:
            fig.text(0.01, 0.005, a.versions, fontsize=7, color="#5c5c5c", va="bottom")
        for ext in a.formats.split(","):
            p = figdir / f"minlplib_class_{stem}.{ext}"
            fig.savefig(p, dpi=150, bbox_inches="tight")
            print(f"wrote {p}")
        plt.close(fig)
    return 1 if counts[a.arm]["wrong"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
