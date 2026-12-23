#!/usr/bin/env python
"""Run one discopt primal heuristic standalone over a corpus (#2441 step 0).

For each instance, in its own subprocess (a crash or hang costs one row):
``discopt.heuristics.<heuristic>(model, time_limit=...)``. Every point the
heuristic reports ``found`` is then re-verified **independently**, in the parent
process, by SCIP: the ``.nl`` is read by SCIP's own AMPL reader and the point is
checked with ``SCIPcheckSol`` (bounds, integrality, every row). That shares no
code with discopt's ``verify_point``. A point discopt calls verified and SCIP
rejects is a **disagreement**; any disagreement makes the script exit 2 (layer 1
of ``docs/dev/minlp-primal-heuristics-plan.md``).

SCIP adds two kinds of auxiliary column when it reads an ``.nl``: ``objconstant``
(a fixed column carrying the objective constant), set to its fixed value; and
``nlobjvar`` (the epigraph column of the objective's nonlinear part, row
``f(x) - nlobjvar <= 0`` or ``>= 0``; the linear part stays on the columns'
objective coefficients), set to discopt's objective minus that linear part, so
the row also checks discopt's objective against SCIP's own evaluation of ``f``.

Usage::

    python -u scripts/heuristic_panel.py fractional_diving names.txt out.jsonl \\
        [--nl-dir DIR] [--time-limit 30] [--seed 0] [--deterministic] [--incumbent-solve S]
        [--option KEY=VALUE ...]

``--option`` passes a heuristic option through (``VALUE`` is read as JSON when it
parses, else as a string), e.g. ``--option only_nlps=false``.

One JSON line per instance, flushed as it finishes. The child asserts the
``discopt`` it imported is the one in this checkout (CLAUDE.md §8). Prints the
number of instances run and of points independently checked, and exits 1 when
no instance ran (CLAUDE.md §6). Output stays in the scratchpad.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
DEFAULT_NL_DIR = os.path.join(REPO, "python", "tests", "data", "minlplib_nl")


def _options(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--option wants KEY=VALUE, got {pair!r}")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def child(
    heuristic: str,
    nl_path: str,
    time_limit: float,
    seed: int,
    deterministic: bool,
    incumbent_solve: float = 0.0,
    options: dict | None = None,
) -> int:
    import discopt
    import numpy as np
    from discopt import heuristics
    from discopt.modeling import from_nl

    here = os.path.realpath(os.path.join(REPO, "python", "discopt"))
    got = os.path.realpath(os.path.dirname(discopt.__file__))
    if got != here:
        raise SystemExit(f"imported discopt from {got}, expected {here}")
    fns = heuristics.available()
    if heuristic not in fns:
        raise SystemExit(f"unknown heuristic {heuristic!r}; available: {sorted(fns)}")
    m = from_nl(nl_path)
    kw = {}
    inc_rec = {}
    if incumbent_solve > 0.0:
        # An improvement heuristic (the LNS family) needs an incumbent: take the one a
        # short default solve of a fresh copy ends with, and record its objective so a
        # reported point can be compared with it.
        # Every full-length point the solve's verification accepts is kept as the pool
        # (crossover needs three); they are re-verified on the fresh model below.
        import discopt.validation.feasibility as feas

        f = from_nl(nl_path)
        n = sum(v.size for v in f._variables)
        seen: list = []
        orig = feas.verify_point

        def spy(model, x, *a, **k):
            vr = orig(model, x, *a, **k)
            xx = np.asarray(x, dtype=float).reshape(-1)
            if vr.ok and xx.shape[0] == n:
                seen.append(xx.copy())
            return vr

        feas.verify_point = spy
        try:
            r0 = f.solve(time_limit=incumbent_solve)
        finally:
            feas.verify_point = orig
        inc_rec = {"incumbent_objective": r0.objective, "incumbent_status": r0.status}
        if r0.x is None or r0.objective is None:
            rec0 = {"status": "declined", "verified": False, "objective": None}
            rec0.update(inc_rec, reason="the incumbent solve found no point")
            print("RESULT " + json.dumps(rec0), flush=True)
            return 0
        kw["incumbent"] = np.concatenate(
            [np.ravel(np.asarray(r0.x[v.name], dtype=float)) for v in f._variables]
        )
        g = from_nl(nl_path)
        pool, keys = [], set()
        for x in seen:
            key = tuple(np.round(x, 9))
            if key not in keys and orig(g, x).ok:
                keys.add(key)
                pool.append(x)
        inc_rec["pool"] = len(pool)
        if heuristic in ("dins", "gins", "crossover", "alns"):
            kw["pool"] = pool
    t0 = time.perf_counter()
    r = fns[heuristic](
        m,
        time_limit=time_limit,
        seed=seed,
        deterministic=deterministic,
        **kw,
        **(options or {}),
    )
    rec = {
        "status": r.status,
        "verified": r.verified,
        "objective": r.objective,
        "reason": r.reason,
        "wall": time.perf_counter() - t0,
        "stats": {k: v for k, v in r.stats.items() if isinstance(v, (int, float, str))},
        "discopt_file": discopt.__file__,
        **inc_rec,
    }
    if r.x_flat is not None:
        names = [v.name for v in m._variables]
        sizes = [v.size for v in m._variables]
        assert all(sz == 1 for sz in sizes), "from_nl models are scalar-variable"
        rec["x"] = dict(zip(names, np.asarray(r.x_flat, dtype=float).tolist()))
    print("RESULT " + json.dumps(rec), flush=True)
    return 0


def scip_check(nl_path: str, x: dict, objective: float) -> tuple[bool, str]:
    """``SCIPcheckSol`` of ``x`` (discopt names ``x<i>``) on SCIP's read of ``nl_path``."""
    import pyscipopt

    s = pyscipopt.Model()
    s.hideOutput()
    s.readProblem(nl_path)
    sol = s.createSol()
    unset = []
    linear = 0.0  # the objective's part SCIP keeps on column objective coefficients
    epigraph = None
    for v in s.getVars():
        name = v.name
        mt = re.fullmatch(r"[xbi](\d+)", name)
        if mt:
            key = f"x{mt.group(1)}"
            if key not in x:
                return False, f"SCIP column {name} has no discopt value {key}"
            val = float(x[key])
        elif name == "objconstant":
            val = float(v.getLbOriginal())
        elif name == "nlobjvar":
            epigraph = v
            continue
        else:
            unset.append(name)
            continue
        s.setSolVal(sol, v, val)
        linear += float(v.getObj()) * val
    if unset:
        return False, f"unmapped SCIP columns {unset[:5]}"
    if epigraph is not None:
        # objective = linear + coef * nlobjvar; the epigraph row then checks that
        # discopt's objective matches SCIP's own evaluation of the nonlinear part.
        coef = float(epigraph.getObj())
        if coef == 0.0:
            return False, "nlobjvar has a zero objective coefficient"
        s.setSolVal(sol, epigraph, (float(objective) - linear) / coef)
    ok = s.checkSol(
        sol,
        printreason=False,
        completely=True,
        checkbounds=True,
        checkintegrality=True,
        checklprows=True,
        original=True,
    )
    return bool(ok), "" if ok else "SCIPcheckSol rejected the point"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("heuristic")
    ap.add_argument("names", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--nl-dir", default=DEFAULT_NL_DIR)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument(
        "--incumbent-solve",
        type=float,
        default=0.0,
        help="seconds of a default solve whose incumbent is passed as incumbent= "
        "(for improvement heuristics such as dins, gins, crossover, alns, integer_neighborhood)",
    )
    ap.add_argument("--option", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.child:
        return child(
            args.heuristic,
            args.child,
            args.time_limit,
            args.seed,
            args.deterministic,
            args.incumbent_solve,
            _options(args.option),
        )
    if args.names is None or args.out is None:
        ap.error("names and out are required")

    names = [ln.strip() for ln in open(args.names) if ln.strip() and not ln.startswith("#")]
    executed = checked = disagreements = found = 0
    with open(args.out, "w") as out:
        for name in names:
            nl = os.path.join(args.nl_dir, f"{name}.nl")
            if not os.path.exists(nl):
                print(f"{name}: missing {nl}", flush=True)
                continue
            cmd = [sys.executable, "-u", os.path.abspath(__file__), args.heuristic, "--child", nl]
            cmd += ["--time-limit", str(args.time_limit), "--seed", str(args.seed)]
            if args.deterministic:
                cmd.append("--deterministic")
            if args.incumbent_solve > 0.0:
                cmd += ["--incumbent-solve", str(args.incumbent_solve)]
            for pair in args.option:
                cmd += ["--option", pair]
            try:
                p = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=args.time_limit * 3 + 120 + 2 * args.incumbent_solve,
                )
                lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
                if lines:
                    rec = json.loads(lines[-1][len("RESULT ") :])
                else:
                    rec = {
                        "status": "error",
                        "error": (p.stderr or p.stdout)[-800:],
                        "returncode": p.returncode,
                    }
            except subprocess.TimeoutExpired:
                rec = {"status": "error", "error": "timeout"}
            if rec.get("status") == "found":
                found += 1
                ok, why = scip_check(nl, rec["x"], rec["objective"])
                checked += 1
                rec["oracle_ok"] = ok
                rec["oracle_reason"] = why
                if not ok:
                    disagreements += 1
            rec = {"name": name, "heuristic": args.heuristic, **rec}
            rec.pop("x", None)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            executed += 1
            print(
                f"{name}: {rec['status']} obj={rec.get('objective')} "
                f"oracle={rec.get('oracle_ok')} {rec.get('reason', '')[:60]}",
                flush=True,
            )
    print(
        f"EXECUTED {executed} FOUND {found} ORACLE_CHECKED {checked} DISAGREEMENTS {disagreements}",
        flush=True,
    )
    if executed == 0:
        return 1
    return 2 if disagreements else 0


if __name__ == "__main__":
    sys.exit(main())
