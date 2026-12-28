#!/usr/bin/env python3
"""Which MINLPLib instances each of three solvers solves: a Venn diagram, plus what the
exclusive wins are.

"Solved" is the panel's scoring (``scip_parity_panel.classify`` against ``minlplib.solu``),
the same the profiles use (``minlplib_profiles.py``): proved optimal or infeasible and agreeing
with the oracle. The left panel counts the instances in each region of the three sets; the
right one splits each solver's exclusive wins by class (NLP or MINLP, convex or not, from
``instancedata.csv``) and names the model families with the most of them.

It also lists every row scored ``wrong``, with how far the claim is from the oracle, so a
miss at the tolerance can be told from a wrong answer (docs/dev/minlplib-benchmark-runbook.md
§10)::

    python discopt_benchmarks/scripts/minlplib_venn.py \\
        --arm discopt=<paired out>/results.jsonl:cli --arm SCIP=<paired out>/results.jsonl:scip \\
        --arm BARON=<baron out>/results.jsonl:baron \\
        --solu $M/minlplib.solu --meta $M/instancedata.csv

It prints the region counts and the number of rows read, and exits 2 when it read none.
"""

from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("scip_parity_panel", _HERE / "scip_parity_panel.py")
panel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panel)

DEFAULT_FIG = _HERE.parents[1] / "docs" / "_static" / "benchmarks" / "minlplib_venn.png"
COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, validated for CVD
INK, INK2 = "#1f1f1f", "#5c5c5c"
CLASSES = ["NLP convex", "NLP nonconvex", "MINLP convex", "MINLP nonconvex"]


def model_class(meta: dict) -> str:
    discrete = int(meta.get("nbinvars") or 0) + int(meta.get("nintvars") or 0)
    curv = "convex" if meta.get("convex") == "True" else "nonconvex"
    return ("MINLP" if discrete else "NLP") + " " + curv


def family(name: str) -> str:
    """The name up to its first number: ``gastrans582_cold13`` -> ``gastrans``."""
    return re.split(r"[_-]?\d", name)[0] or name


def miss(row: dict, ref: dict) -> str:
    """How far a ``wrong`` claim is from the oracle, as text."""
    known = ref.get("opt", ref.get("best"))
    st = row.get("status")
    if st == "infeasible" or known is None:
        return f"claims {st}; oracle {known if known is not None else 'infeasible'}"
    claim = row.get("objective") if st in ("optimal", "gaplimit") else row.get("bound")
    if claim is None:
        claim = row.get("bound")
    d = abs(claim - known)
    rel = d / max(abs(known), abs(claim), 1e-12)
    return f"{st}: {claim:.10g} vs {known:.10g}, abs {d:.2g}, rel {rel:.2g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--arm", action="append", required=True, help="LABEL=results.jsonl:ARM, three times"
    )
    ap.add_argument("--solu", required=True)
    ap.add_argument("--meta", required=True, help="MINLPLib instancedata.csv")
    ap.add_argument("--fig", default=str(DEFAULT_FIG))
    ap.add_argument(
        "--title",
        default="MINLPLib, 30 s, one thread: instances proved optimal and matching minlplib.solu",
    )
    ap.add_argument("--versions", default="", help="footnote naming the solver versions")
    a = ap.parse_args(argv)
    if len(a.arm) != 3:
        ap.error("give --arm exactly three times")

    ref = panel.load_reference(Path(a.solu))
    with open(a.meta) as f:
        meta = {r["name"]: r for r in csv.DictReader(f, delimiter=";")}
    labels: list[str] = []
    solved: dict[str, set[str]] = {}
    nrows = 0
    ran: set[str] = set()
    for spec in a.arm:
        label, rest = spec.split("=", 1)
        path, arm = rest.rsplit(":", 1)
        labels.append(label)
        got: set[str] = set()
        seen = 0
        for line in Path(path).read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("arm") != arm or r.get("rep"):
                continue
            seen += 1
            n = r["name"]
            ran.add(n)
            c = panel.classify(r, ref.get(n, {}), meta.get(n, {}).get("objsense") == "max")
            if c == "solved":
                got.add(n)
            elif c == "wrong":
                print(f"  wrong  {label:8s} {n}: {miss(r, ref.get(n, {}))}")
        print(f"{label}: {seen} rows, {len(got)} solved")
        nrows += seen
        solved[label] = got
    print(f"EXECUTED: {nrows} rows read")
    if not nrows:
        return 2

    sa, sb, sc = (solved[k] for k in labels)
    union = sa | sb | sc
    region = {
        "A": sa - sb - sc,
        "B": sb - sa - sc,
        "C": sc - sa - sb,
        "AB": (sa & sb) - sc,
        "AC": (sa & sc) - sb,
        "BC": (sb & sc) - sa,
        "ABC": sa & sb & sc,
    }
    assert sum(map(len, region.values())) == len(union)
    print("regions:", {k: len(v) for k, v in region.items()})
    only = [region["A"], region["B"], region["C"]]
    for label, s in zip(labels, only, strict=True):
        print(f"only {label} ({len(s)}): " + " ".join(sorted(s)))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig = plt.figure(figsize=(12, 6.2))
    ax = fig.add_axes((0.0, 0.02, 0.5, 0.88))
    ax.set_aspect("equal")
    ax.axis("off")
    centres = [(-0.72, 0.42), (0.72, 0.42), (0.0, -0.8)]
    for (x, y), c in zip(centres, COLORS, strict=True):
        ax.add_patch(Circle((x, y), 1.25, facecolor=c, alpha=0.18, edgecolor=c, lw=2))
    where = {
        "A": (-1.25, 0.85),
        "B": (1.25, 0.85),
        "C": (0, -1.55),
        "AB": (0, 0.95),
        "AC": (-0.78, -0.45),
        "BC": (0.78, -0.45),
        "ABC": (0, 0.05),
    }
    for k, (x, y) in where.items():
        bold = len(k) == 1 or k == "ABC"
        ax.text(
            x,
            y,
            str(len(region[k])),
            ha="center",
            va="center",
            color=INK,
            fontsize=17 if k == "ABC" else 14,
            fontweight="bold" if bold else "normal",
        )
    for label, (tx, ty, ha) in zip(
        labels, [(-1.45, 1.75, "right"), (1.45, 1.75, "left"), (1.0, -2.25, "left")], strict=True
    ):
        ax.text(
            tx,
            ty,
            f"{label}\n{len(solved[label])} solved",
            ha=ha,
            va="center",
            fontsize=12,
            color=INK,
            fontweight="bold",
        )
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-3.0, 2.3)
    total = len(ran)
    ax.text(
        0,
        -2.8,
        f"{len(union)} of {total} solved by at least one; {total - len(union)} by none",
        ha="center",
        fontsize=10,
        color=INK2,
    )

    bx = fig.add_axes((0.66, 0.36, 0.32, 0.5))
    cats = [k for k in CLASSES if any(model_class(meta.get(n, {})) == k for s in only for n in s)]
    h = 0.26
    for i, (label, s, c) in enumerate(zip(labels, only, COLORS, strict=True)):
        cnt = collections.Counter(model_class(meta.get(n, {})) for n in s)
        ys = [y + (i - 1) * (h + 0.02) for y in range(len(cats))]
        vals = [cnt[k] for k in cats]
        fams = collections.Counter(family(n) for n in s).most_common(3)
        famtxt = ", ".join(f"{f} {k}" for f, k in fams if k > 1)
        bx.barh(ys, vals, height=h, color=c, label=f"only {label} ({len(s)}): {famtxt}")
        for y, v in zip(ys, vals, strict=True):
            if v:
                bx.text(v + 0.4, y, str(v), va="center", fontsize=9, color=INK)
    bx.set_yticks(range(len(cats)))
    bx.set_yticklabels(cats, fontsize=10, color=INK)
    bx.invert_yaxis()
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        bx.spines[side].set_color("#c8c8c8")
    bx.tick_params(colors=INK2)
    bx.grid(axis="x", color="#e6e6e6", lw=0.8)
    bx.set_axisbelow(True)
    bx.set_xlabel("instances solved by that solver alone", color=INK2)
    bx.set_title("What the exclusive wins are", fontsize=12, color=INK, loc="left")
    bx.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.32, -0.13),
        fontsize=9.5,
        title="largest families among the exclusive wins",
        title_fontsize=9.5,
        alignment="left",
    )
    fig.suptitle(a.title, fontsize=13, color=INK, x=0.02, ha="left")
    if a.versions:
        fig.text(0.565, 0.02, a.versions, fontsize=8, color=INK2, ha="left", va="bottom")
    Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.fig, dpi=150, facecolor="white")
    print(f"wrote {a.fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
