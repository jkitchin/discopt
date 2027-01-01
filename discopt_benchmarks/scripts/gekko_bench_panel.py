#!/usr/bin/env python3
"""GEKKO-bench panel: discopt and POUNCE against the solvers of GEKKO 2.0.

GEKKO-bench (https://github.com/BYU-PRISM/GEKKO-bench) is 4,197 GEKKO scripts, of which
3,890 are translations of public ``.nl``/``.mps``/``.qplib`` sets. Its authors publish one
row per model and solver (CPOPT, EOPT, APOPT, BPOPT, IPOPT, SCIP, HiGHS, ...) at
https://apmonitor.com/solvers/. This script adds discopt and POUNCE under the same rules and
re-runs a few of the published solvers on the local machine, because wall times (and every
count under a 10 s limit) depend on the hardware.

The published rules, which ``verify`` follows:

* 10 s solver limit, the worker stopped after 35 s, one logical CPU per worker;
* the timer starts with the GEKKO solve call or with the conversion to an external solver's
  input; Python start-up, model construction and verification are outside it;
* the returned point is evaluated on a *fresh* copy of the GEKKO model, whatever status the
  solver gave: row violation over ``max(1, |lhs|, |rhs|)``, bound violation over
  ``max(1, |x|)`` and distance to the nearest integer, each at most 1e-4;
* the objective meets the catalog's reference, or is better, within
  ``max(1e-5, 1e-4 |reference|)``. References include local and best-known solutions, so a
  match is no proof of global optimality.

discopt (the ``discopt-solver`` command), POUNCE (the ``pounce`` command) and SCIP all read
one ``.nl``, written here from the expressions that GEKKO itself would send to its solver.
A range row stays the ``r == f(x)`` with bounds on ``r`` that the scripts have. ``check``
reads every ``.nl`` back with GEKKO-bench's own reader and compares each row, the objective,
the bounds and the integer flags with the GEKKO model at random points.

``pounce-multistart`` is ``pounce --multistart``, which solves from several starting points. It
applies its time limit to each of those solves, not to all of them together, so it is stopped
here at the limit, and then it has no answer.

At its time limit GEKKO throws away the point that CPOPT, APOPT or IPOPT has; ``solve_gekko``
keeps it, and ``analyze`` prints a second line, "as returned", without it.

Usage::

    git clone https://github.com/BYU-PRISM/GEKKO-bench <bench>
    python -u .../gekko_bench_panel.py check --bench <bench> --suite full --workers 3
    python -u .../gekko_bench_panel.py run --bench <bench> --suite core --out <dir> \\
        --arms discopt,pounce,CPOPT,EOPT,IPOPT,APOPT,SCIP --workers 3 \\
        --discopt-solver <discopt-solver> --pounce <pounce>
    python .../gekko_bench_panel.py analyze --out <dir> --published <benchmarks.csv>

MINLPLib is the suite's set X2 (1,250 models; larger ones are left out). At 30 s::

    python -u .../gekko_bench_panel.py run --bench <bench> --suite full --sets X2 \\
        --time-limit 30 --arms discopt,CPOPT,EOPT,APOPT,IPOPT,SCIP --workers 3 --pin \\
        --out <dir> --discopt-solver <discopt-solver>

``run`` appends to ``<out>/results.jsonl`` and resumes. Models are taken in a shuffled order
and the arms of one model run back to back in an order of their own, so that a run that is
stopped early is still a random sample with every arm on the same models. ``analyze`` compares
only on models that every arm has. Every mode exits non-zero when it checked or scored nothing.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
import os
import queue
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

INF = math.inf
TOL = 1e-4
LIMIT_S = 10.0  # the suite's own; --time-limit changes it
LATE_S = 5.0  # past the limit, a GEKKO solver is stopped and an answer can be ruled out
GRACE_S = 25.0  # past the limit, the child and its solver are stopped
GEKKO_ARMS = ("CPOPT", "EOPT", "APOPT", "BPOPT", "IPOPT")
CONTINUOUS_ONLY = ("pounce", "pounce-multistart", "IPOPT")
CONTINUOUS = ("LP", "QP", "NLP")
CLASSES = ("LP", "QP", "NLP", "MILP", "MIQP", "MINLP")
ONE_THREAD = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"), "1"
)


# --------------------------------------------------------------------------- #
# The GEKKO model, and GEKKO-bench's reader of its expressions.
# --------------------------------------------------------------------------- #


def bench_tools(bench: Path) -> tuple[Any, Any]:
    """GEKKO-bench's ``tools/check_model.py`` and ``tools/read_nl.py``."""
    tools = str(bench / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import check_model
    import read_nl

    return check_model, read_nl


def build(script: Path, relax: bool) -> Any:
    spec = importlib.util.spec_from_file_location("problem", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build(relax=relax)


def scalar(v: Any) -> Any:
    while hasattr(v, "value"):
        v = v.value
    return v


class Gekko:
    """What a GEKKO model sends to its solver, with each expression in postfix order."""

    def __init__(self, m: Any, cm: Any) -> None:
        for kind in ("_objects", "_raw", "_compounds"):
            if getattr(m, kind, None):
                raise ValueError(f"the model has {kind}")
        if len(m._objectives) > 1:
            raise ValueError(f"{len(m._objectives)} objectives")

        def rpn(text: str) -> list:
            return cm.compile_rpn(cm.tokens(text))

        self.run = cm.run_rpn
        self.param = {p.name: float(scalar(p.value)) for p in m._parameters}
        self.names = [v.name for v in m._variables]
        self.lb, self.ub, self.x0, self.isint = [], [], [], []
        for v in m._variables:
            lo, hi, x = scalar(v.lower), scalar(v.upper), scalar(v.value)
            self.lb.append(-INF if lo is None else float(lo))
            self.ub.append(INF if hi is None else float(hi))
            self.x0.append(0.0 if x is None else float(x))
            self.isint.append(v.name.startswith("int_"))
        self.inter = [
            (q.name, rpn(str(e))) for q, e in zip(m._intermediates, m._inter_equations, strict=True)
        ]
        self.rows = [rpn(str(e.value)) for e in m._equations]
        self.sense, self.obj = "min", None
        if m._objectives:
            kind, _, text = str(m._objectives[0]).partition(" ")
            if kind not in ("minimize", "maximize"):
                raise ValueError(f"objective {kind!r}")
            self.sense, self.obj = kind[:3], rpn(text)

    def values(self, x: list[float]) -> dict[str, float | None]:
        env: dict[str, float | None] = dict(self.param)
        env.update(zip(self.names, x, strict=True))
        for name, p in self.inter:
            env[name] = _finite(self.run, p, env)
        return env


def _finite(run: Any, p: list, env: dict) -> float | None:
    """A value, or ``None`` where the expression is undefined."""
    try:
        v = run(p, env)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def verify_row(op: str, a: float, b: float) -> float:
    """The violation of ``a op b``, over the larger of 1 and the size of the two sides."""
    gap = abs(a - b) if op == "=" else a - b if op[0] == "<" else b - a
    return max(gap, 0.0) / max(1.0, abs(a), abs(b))


def verify(g: Gekko, x: list[float]) -> dict:
    """The published checks: worst scaled violation, integer error and objective at ``x``."""
    if len(x) != len(g.names):
        raise ValueError(f"{len(x)} values for {len(g.names)} variables")
    if not all(map(math.isfinite, x)):
        return {"scaled_error": INF, "integer_error": INF, "objective": None}
    env = g.values(x)
    worst = whole = 0.0
    for v, lo, hi, i in zip(x, g.lb, g.ub, g.isint, strict=True):
        worst = max(worst, max(lo - v, v - hi, 0.0) / max(1.0, abs(v)))
        if i:
            whole = max(whole, abs(v - round(v)))
    for p in g.rows:
        try:
            op, a, b = g.run(p, env)
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError
        except (ValueError, ZeroDivisionError, OverflowError):
            worst = INF
            break
        worst = max(worst, verify_row(op, a, b))
    f = _finite(g.run, g.obj, env) if g.obj else 0.0
    return {"scaled_error": worst, "integer_error": whole, "objective": f}


def verdict(check: dict | None, reference: float, sense: str) -> str:
    if check is None:
        return "no point"
    if check["scaled_error"] > TOL or check["integer_error"] > TOL or check["objective"] is None:
        return "infeasible point"
    worse = (check["objective"] - reference) * (-1 if sense == "max" else 1)
    return "matched" if worse <= max(1e-5, TOL * abs(reference)) else "objective miss"


# --------------------------------------------------------------------------- #
# GEKKO expressions -> .nl
# --------------------------------------------------------------------------- #

UNARY = {
    "abs": 15,
    "tanh": 37,
    "tan": 38,
    "sqrt": 39,
    "sinh": 40,
    "sin": 41,
    "log10": 42,
    "log": 43,
    "exp": 44,
    "cosh": 45,
    "cos": 46,
    "atanh": 47,
    "atan": 49,
    "asinh": 50,
    "asin": 51,
    "acosh": 52,
    "acos": 53,
}


class Sum:
    """``const + sum lin[j] x_j + sum c * node``; nodes are nested tuples."""

    __slots__ = ("const", "lin", "terms")

    def __init__(self, const: float = 0.0, lin: dict | None = None, terms: list | None = None):
        self.const, self.lin, self.terms = const, lin or {}, terms or []

    def copy(self) -> Sum:
        return Sum(self.const, dict(self.lin), list(self.terms))

    def is_const(self) -> bool:
        return not self.lin and not self.terms

    def add(self, other: Sum, sign: float) -> Sum:
        self.const += sign * other.const
        for j, c in other.lin.items():
            self.lin[j] = self.lin.get(j, 0.0) + sign * c
        self.terms.extend((sign * c, node) for c, node in other.terms)
        return self

    def map(self, f: Any) -> Sum:
        return Sum(
            f(self.const),
            {j: f(c) for j, c in self.lin.items()},
            [(f(c), node) for c, node in self.terms],
        )

    def factored(self) -> tuple[float, tuple]:
        """``(c, node)`` with the value ``c * node``: a single term gives up its factor."""
        if not self.const and len(self.lin) + len(self.terms) == 1:
            if self.terms:
                return self.terms[0]
            ((j, c),) = self.lin.items()
            return c, ("v", j)
        return 1.0, self.node()

    def node(self) -> tuple:
        parts = [_times(c, ("v", j)) for j, c in self.lin.items()]
        parts += [_times(c, node) for c, node in self.terms]
        if self.const or not parts:
            parts.append(("n", self.const))
        return parts[0] if len(parts) == 1 else ("sum", *parts)


def _times(c: float, node: tuple) -> tuple:
    return node if c == 1.0 else ("neg", node) if c == -1.0 else ("*", ("n", c), node)


def _product(a: Sum, b: Sum) -> Sum:
    if a.is_const() or b.is_const():
        k, s = (a.const, b) if a.is_const() else (b.const, a)
        return s.map(lambda c: k * c)
    (ca, na), (cb, nb) = a.factored(), b.factored()
    return Sum(terms=[(ca * cb, ("*", na, nb))])


def _apply(op: str, a: Sum, b: Sum) -> Sum:
    if op in "+-":
        return a.add(b, 1.0 if op == "+" else -1.0)
    if op == "*":
        return _product(a, b)
    if op == "/":
        if b.is_const():
            return a.map(lambda c: c / b.const)
        (ca, na), nb = a.factored(), b.node()
        return Sum(terms=[(ca, ("/", na, nb))])
    if op != "^":
        raise ValueError(f"operator {op!r}")
    if a.is_const() and b.is_const():
        return Sum(a.const**b.const)
    if b.is_const() and b.const == 1.0:
        return a
    return Sum(terms=[(1.0, ("^", a.node(), b.node()))])


def symbolic(p: list, env: dict[str, Sum], fun: dict) -> Any:
    """A postfix expression as a ``Sum``, or ``(op, Sum, Sum)`` for a relation."""
    stack: list = []
    for t in p:
        if isinstance(t, float):
            stack.append(Sum(t))
        elif t[0] != "\0":
            stack.append(env[t].copy())
        elif t[1:] == "neg":
            stack[-1] = stack[-1].map(lambda c: -c)
        elif t[1:3] == "f:":
            a = stack.pop()
            name = t[3:]
            const = a.is_const()
            stack.append(Sum(fun[name](a.const)) if const else Sum(terms=[(1.0, (name, a.node()))]))
        else:
            b, a = stack.pop(), stack.pop()
            op = t[1:]
            stack.append((op, a, b) if op[0] in "<>=" else _apply(op, a, b))
    (value,) = stack
    return value


def _walk(node: tuple) -> Any:
    stack = [node]
    while stack:
        e = stack.pop()
        yield e
        if e[0] not in ("v", "n", "d"):
            stack.extend(reversed(e[1:]))


def _num(v: float) -> str:
    return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)


OPS = {"+": 0, "-": 1, "*": 2, "/": 3, "^": 5, "neg": 16, **UNARY}


def write_nl(g: Gekko, path: Path, fun: dict) -> tuple[list[int], list[int]]:
    """Write ``g`` as a text ``.nl``; the GEKKO positions of its variables and of its rows.

    A row without variables is left out when it holds, and is an error when it does not.

    An intermediate that is linear or used once is put in place; any other becomes a defined
    variable (``V``), as AMPL does with a ``var y = ...``.
    """
    env = {name: Sum(v) for name, v in g.param.items()}
    env.update((name, Sum(lin={j: 1.0})) for j, name in enumerate(g.names))
    uses: collections.Counter = collections.Counter()
    for p in [q for _, q in g.inter] + g.rows + ([g.obj] if g.obj else []):
        uses.update(t for t in p if isinstance(t, str) and t[0] != "\0")
    defs: list[Sum] = []
    reach: list[set[int]] = []

    def variables(terms: list) -> set[int]:
        out: set[int] = set()
        for _, node in terms:
            for e in _walk(node):
                if e[0] == "v":
                    out.add(e[1])
                elif e[0] == "d":
                    out |= reach[e[1]]
        return out

    for name, p in g.inter:
        s = symbolic(p, env, fun)
        if s.terms and uses[name] > 1:
            reach.append(variables(s.terms) | set(s.lin))
            defs.append(s)
            s = Sum(terms=[(1.0, ("d", len(defs) - 1))])
        env[name] = s

    rows = []
    for i, p in enumerate(g.rows):
        op, a, b = symbolic(p, env, fun)
        body = a.add(b, -1.0)
        side, body.const = 0.0 - body.const, 0.0
        if body.is_const():
            short = abs(side) if op == "=" else -side if op[0] == "<" else side
            if short > 1e-6:
                raise ValueError(f"a constant row is violated by {side}")
            continue
        lo, hi = {"=": (side, side), "<": (-INF, side), ">": (side, INF)}[op[0]]
        rows.append((body, lo, hi, variables(body.terms), i))
    rows.sort(key=lambda r: not r[0].terms)  # nonlinear rows first; the sort is stable
    obj = symbolic(g.obj, env, fun) if g.obj else Sum()
    in_obj = variables(obj.terms)
    in_con = set().union(*(r[3] for r in rows)) if rows else set()

    # AMPL's order: nonlinear in both | in constraints | in the objective | linear, binary, integer
    def binary(j: int) -> bool:
        return g.isint[j] and g.lb[j] == 0 and g.ub[j] == 1

    def place(j: int) -> tuple[int, int]:
        block = 0 if j in in_con and j in in_obj else 1 if j in in_con else 2 if j in in_obj else 3
        return block, int(g.isint[j]) if block < 3 else 2 * g.isint[j] - binary(j)

    n = len(g.names)
    order = sorted(range(n), key=place)
    at = {j: k for k, j in enumerate(order)}
    count = collections.Counter(map(place, range(n)))
    both, con, only = (count[b, 0] + count[b, 1] for b in range(3))

    out: list[str] = []

    def emit(node: tuple) -> None:
        for e in _walk(node):
            if e[0] == "n":
                out.append("n" + _num(e[1]))
            elif e[0] == "v":
                out.append(f"v{at[e[1]]}")
            elif e[0] == "d":
                out.append(f"v{n + e[1]}")
            elif e[0] == "sum" and len(e) > 3:
                out.append(f"o54\n{len(e) - 1}")
            else:
                out.append(f"o{0 if e[0] == 'sum' else OPS[e[0]]}")

    columns = [0] * n
    jac, bounds = [], []
    for body, lo, hi, used, _ in rows:
        lin = {j: c for j, c in body.lin.items() if c or j in used}
        lin.update((j, 0.0) for j in used if j not in lin)
        entries = sorted((at[j], c) for j, c in lin.items())
        for k, _ in entries:
            columns[k] += 1
        jac.append(entries)
        bounds.append(_bound(lo, hi))
    grad = {j: c for j, c in obj.lin.items() if c or j in in_obj}
    grad.update((j, 0.0) for j in in_obj if j not in grad)
    n_eq = sum(lo == hi for _, lo, hi, *_ in rows)
    nl_rows = sum(bool(r[0].terms) for r in rows)
    out += [
        "g3 1 1 0",
        f" {n} {len(rows)} 1 0 {n_eq}",
        f" {nl_rows} {int(bool(obj.terms))}",
        " 0 0",
        f" {both + con} {both + con + only if only else both} {both}",
        " 0 0 0 1",
        f" {count[3, 1]} {count[3, 2]} {count[0, 1]} {count[1, 1]} {count[2, 1]}",
        f" {sum(map(len, jac))} {len(grad)}",
        " 0 0",
        f" {len(defs)} 0 0 0 0",
    ]
    for i, d in enumerate(defs):
        lin = sorted((at[j], c) for j, c in d.lin.items() if c)
        out.append(f"V{n + i} {len(lin)} 0")
        out.extend(f"{k} {_num(c)}" for k, c in lin)
        emit(Sum(d.const, terms=d.terms).node())
    for i, r in enumerate(rows):
        out.append(f"C{i}")
        emit(Sum(terms=r[0].terms).node())
    out.append(f"O0 {int(g.sense == 'max')}")
    emit(Sum(obj.const, terms=obj.terms).node())
    out.append(f"x{n}")
    out.extend(f"{k} {_num(g.x0[j])}" for k, j in enumerate(order))
    if rows:
        out.append("r")
        out.extend(bounds)
    out.append("b")
    out.extend(_bound(g.lb[j], g.ub[j]) for j in order)
    if rows:
        out.append(f"k{n - 1}")
        total = 0
        for c in columns[:-1]:
            total += c
            out.append(str(total))
    for i, entries in enumerate(jac):
        # AMPL writes no section for a row without variables, and SCIP's reader refuses one.
        if entries:
            out.append(f"J{i} {len(entries)}")
        out.extend(f"{k} {_num(c)}" for k, c in entries)
    if grad:
        out.append(f"G0 {len(grad)}")
        out.extend(f"{k} {_num(c)}" for k, c in sorted((at[j], c) for j, c in grad.items()))
    path.write_text("\n".join(out) + "\n")
    return order, [r[4] for r in rows]


def _bound(lo: float, hi: float) -> str:
    if lo == hi:
        return f"4 {_num(lo)}"
    if lo == -INF:
        return "3" if hi == INF else f"1 {_num(hi)}"
    return f"2 {_num(lo)}" if hi == INF else f"0 {_num(lo)} {_num(hi)}"


def read_sol(path: Path, n: int) -> tuple[list[float] | None, int]:
    """The point and AMPL's ``solve_result_num`` of a ``.sol``."""
    lines = path.read_text().splitlines()
    i = lines.index("Options") + 1
    i += 1 + int(lines[i])
    _, duals, variables, values = (int(lines[i + k]) for k in range(4))
    if variables != n:
        raise ValueError(f"{path}: {variables} variables, not {n}")
    # An options block whose second value is 3 is followed by a tolerance, on a line of its own.
    i += 4
    end = next(k for k in range(i, len(lines)) if lines[k].startswith("objno"))
    i += (end - i) - (duals + values)
    x = [float(v) for v in lines[i + duals : i + duals + values]]
    return (x if values else None), int(lines[end].split()[2])


# --------------------------------------------------------------------------- #
# One solve, in a process of its own.
# --------------------------------------------------------------------------- #


def solve_nl(job: dict, g_of: Any, fun: dict) -> dict:
    """``discopt-solver``, ``pounce`` or SCIP on the ``.nl``; the conversion is timed."""
    arm, n = job["arm"], None
    t0 = time.perf_counter()
    g = g_of()
    nl = Path("m.nl").resolve()
    order, _ = write_nl(g, nl, fun)
    t1 = time.perf_counter()
    n = len(order)
    if arm == "SCIP":
        x, status = _scip(nl, n, job["limit_s"])
    else:
        limit = job["limit_s"]
        if arm.startswith("pounce"):
            cmd = [job["pounce"], str(nl), "-AMPL", f"max_wall_time={limit}", "print_level=0"]
            cmd += ["--multistart"] * (arm == "pounce-multistart")
        else:
            cmd = [job["discopt"], str(nl), "-AMPL", "-q", f"time_limit={limit}", "threads=1"]
        stop = limit if arm == "pounce-multistart" else None
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=stop)
        except subprocess.TimeoutExpired:
            return {"elapsed_s": time.perf_counter() - t0, "termination": "stopped at the limit"}
        sol = nl.with_suffix(".sol")
        if not sol.exists():
            tail = " ".join((done.stderr or done.stdout).split())[-300:]
            return {
                "elapsed_s": time.perf_counter() - t0,
                "termination": f"exit {done.returncode}: {tail}",
            }
        x, code = read_sol(sol, n)
        status = f"{code} {sol.read_text().splitlines()[0][:80]}"
    t2 = time.perf_counter()
    if x is not None:
        point = [0.0] * n
        for k, j in enumerate(order):
            point[j] = x[k]
        x = point
    return {"x": x, "elapsed_s": t2 - t0, "solver_s": t2 - t1, "termination": status}


def _scip(nl: Path, n: int, limit: float) -> tuple[list[float] | None, str]:
    import pyscipopt

    m = pyscipopt.Model()
    m.hideOutput()
    m.readProblem(str(nl))
    m.setParam("limits/time", limit)
    m.setParam("parallel/maxnthreads", 1)
    m.optimize()
    if not m.getNSols():
        return None, m.getStatus()
    s = m.getBestSol()
    # SCIP's reader calls variable k of the file x{k}, b{k} or i{k} by its type, and adds one
    # for a nonlinear objective.
    value = {
        int(v.name[1:]): m.getSolVal(s, v)
        for v in m.getVars(transformed=False)
        if v.name[1:].isdigit()
    }
    if sorted(value) != list(range(n)):
        raise ValueError(f"SCIP has {len(value)} variables of the file's {n}")
    return [value[k] for k in range(n)], m.getStatus()


def solve_gekko(job: dict, m: Any) -> dict:
    """A solver of GEKKO itself, called as the benchmark's ``run.py`` does but for one thing.

    GEKKO kills CPOPT, APOPT and IPOPT at MAX_TIME, and calls a solve that stops itself there a
    failure, so the solution they have by then is lost. discopt and SCIP hand theirs over. With
    ``debug=2`` GEKKO does not kill: the solver stops at its own MAX_TIME and writes its point,
    which is taken from the file and marked ``disowned``. ``analyze`` counts it both ways.
    """
    import contextlib
    import io

    m.options.SOLVER = job["arm"]
    m.options.MAX_TIME = job["limit_s"]
    why, x, disowned = "", None, False
    stop = threading.Timer(
        job["limit_s"] + LATE_S, subprocess.run, [["pkill", "-KILL", "-P", str(os.getpid())]]
    )
    stop.daemon = True
    stop.start()
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m.solve(disp=False, debug=2)
        ok = m.options.APPSTATUS == 1
    except Exception as e:  # GEKKO raises for every solve without a solution; the row says why
        ok, why = False, " ".join(str(e).split())[:200]
    elapsed = time.perf_counter() - t0
    stop.cancel()
    if ok:
        x = [first(scalar(v)) for v in m._variables]
        why = str(getattr(getattr(m, "_eopt_result", None), "termination", "") or "success")
    else:
        written = Path(m._path) / "results.json"
        if written.exists():
            data = json.loads(written.read_text())
            if all(v.name in data for v in m._variables):
                x, disowned = [first(data[v.name]) for v in m._variables], True
    return {"x": x, "elapsed_s": elapsed, "termination": why, "disowned": disowned}


def first(v: Any) -> float:
    return float(v[0] if hasattr(v, "__len__") else v)


def child(job: dict) -> dict:
    sys.setrecursionlimit(100000)
    cm, _ = bench_tools(Path(job["bench"]))
    script = Path(job["bench"]) / "problems" / job["script"]
    m = build(script, job["relax"])
    if job["arm"] in GEKKO_ARMS:
        row = solve_gekko(job, m)
    else:
        row = solve_nl(job, lambda: Gekko(m, cm), cm.FUN)
    x = row.pop("x", None)
    row["check"] = None if x is None else verify(Gekko(build(script, job["relax"]), cm), x)
    return row


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def cases(bench: Path, suite: str, only: list[str]) -> list[dict]:
    want = set((bench / "suites" / f"{suite}.txt").read_text().split())
    out = []
    with open(bench / "catalog" / "problems.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = f"{r['set']}/{r['name']}"
            if key in want and r["form"] == "translated" and (not only or key in only):
                out.append(
                    {
                        "case": key,
                        "class": r["type"],
                        "script": r["script"],
                        "relax": r["relax"] == "1",
                        "sense": r["sense"],
                        "reference": float(r["reference"]) if r["reference"] else None,
                        "reference_kind": r["reference_kind"],
                    }
                )
    return out


def _size(part: Any, x: list[float]) -> float:
    """What rounding goes by in a part of a model read back: its linear terms, which may cancel."""
    return max([1.0, *(abs(c * x[k]) for k, c in part.lin.items() if k < len(x))])


def _check_one(args: tuple[str, dict]) -> tuple[str, int, list[str]]:
    """Compare one ``.nl`` with its GEKKO model; the count is of values compared."""
    bench, c = Path(args[0]), args[1]
    sys.setrecursionlimit(100000)
    cm, rn = bench_tools(bench)
    from model import evaluate

    g = Gekko(build(bench / "problems" / c["script"], c["relax"]), cm)
    with tempfile.TemporaryDirectory() as d:
        order, kept = write_nl(g, Path(d) / "m.nl", cm.FUN)
        src = rn.read_nl(str(Path(d) / "m.nl"), "m")
    bad, n_ok = [], 0
    if (src.sense if g.obj else "min") != g.sense:
        bad.append("sense")
    for k, j in enumerate(order):
        if (src.lb[k], src.ub[k], src.x0[k]) != (g.lb[j], g.ub[j], g.x0[j]):
            bad.append(f"bounds or start of {g.names[j]}")
        # The reader marks integers by position alone, so this also tests the order.
        if src.isint[k] != g.isint[j]:
            bad.append(f"integer flag of {g.names[j]}")
    rnd, seen = random.Random(1), set()
    for trial in range(12):
        w = (1.0, 0.1, 10.0)[trial % 3]
        x = []
        for lo, hi, s in zip(g.lb, g.ub, g.x0, strict=True):
            s = min(max(s, lo), hi)
            a, b = max(lo, s - w), min(hi, s + w)
            x.append(a + (b - a) * (0.05 + 0.9 * rnd.random()))
        env = g.values(x)
        y = [x[j] for j in order]
        f, act = evaluate(src, y)

        at = dict(zip(kept, zip(act, src.rows, strict=True), strict=True))
        scale = 1.0
        for i, p in enumerate(g.rows):
            try:
                op, a, b = g.run(p, env)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            if not (math.isfinite(a) and math.isfinite(b)):
                continue
            scale = max(1.0, abs(a), abs(b))
            if i not in at:  # a row without variables
                if verify_row(op, a, b) > 1e-6:
                    bad.append(f"row {i} was left out")
                n_ok += 1
                continue
            value, (part, lo, hi) = at[i]
            if value is None:
                continue  # undefined on one side only; the other points decide
            kind = "=" if lo == hi else "<" if hi < INF else ">"
            theirs = value - (lo if lo > -INF else hi)
            if op[0] != kind or abs(a - b - theirs) > 1e-9 * max(scale, _size(part, y)):
                bad.append(f"row {i}: {op}{a - b!r} against {kind}{theirs!r}")
            seen.add(i)
            n_ok += 1
        mine = _finite(g.run, g.obj, env) if g.obj else 0.0
        if mine is not None and f is not None:
            if abs(mine - f) > 1e-9 * max(_size(src.obj, y), abs(mine)):
                bad.append(f"objective {mine!r} against {f!r}")
            n_ok += 1
    if missed := set(kept) - seen:
        bad.append(f"{len(missed)} of {len(kept)} rows undefined at every point")
    return c["case"], n_ok, bad


def cmd_check(a: argparse.Namespace) -> int:
    todo = cases(a.bench, a.suite, a.cases)
    total = wrong = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for case, n, bad in pool.map(_check_one, [(str(a.bench), c) for c in todo], chunksize=8):
            total += n
            if bad:
                wrong += 1
                print(f"{case}: {'; '.join(bad[:3])}", flush=True)
    print(f"{len(todo)} models, {total} values compared, {wrong} models differ")
    return 1 if wrong or not total else 0


def run_child(job: dict, core: int | None) -> dict:
    """The child's row; it and the solver it started are stopped ``GRACE_S`` past the limit."""
    kill = job["limit_s"] + GRACE_S
    with tempfile.TemporaryDirectory(prefix="gkb_") as d:
        env = {**os.environ, **ONE_THREAD, "TMPDIR": d, "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, str(Path(__file__).resolve()), "_one"]
        if core is not None:
            cmd = ["taskset", "-c", str(core), *cmd]
        with open(Path(d) / "err", "w+") as err:
            p = subprocess.Popen(
                cmd,
                cwd=d,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                start_new_session=True,
            )
            try:
                out, _ = p.communicate(json.dumps(job), timeout=kill)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.communicate()
                return {"check": None, "elapsed_s": kill, "termination": "killed"}
            err.seek(0)
            tail = " ".join(err.read().split())[-300:]
    lines = [s for s in out.splitlines() if s.startswith("@@")]
    if p.returncode or not lines:
        return {"check": None, "termination": f"child {p.returncode}: {tail}", "broken": True}
    return json.loads(lines[-1][2:])


def cmd_run(a: argparse.Namespace) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "results.jsonl"
    done = set()
    if path.exists():
        old = [json.loads(line) for line in path.read_text().splitlines()]
        if old and limit_of(old) != a.time_limit:
            raise SystemExit(f"{path} was run with a limit of {limit_of(old)} s")
        done = {(r["case"], r["arm"]) for r in old}
    todo = [c for c in cases(a.bench, a.suite, a.cases) if c["reference"] is not None]
    if a.sets:
        todo = [c for c in todo if c["case"].split("/")[0] in a.sets.split(",")]
    arms = a.arms.split(",")
    commands = {"discopt": a.discopt_solver, "pounce": a.pounce}
    tools = {**commands, "pounce-multistart": a.pounce}
    for arm in arms:
        if arm in tools and not (tools[arm] and Path(tools[arm]).is_file()):
            raise SystemExit(f"{arm}: no such file: {tools[arm]}")
    stamp = {
        arm: subprocess.run(
            [str(tools[arm]), "--version"], capture_output=True, text=True, check=True
        ).stdout.split("\n")[0]
        + " sha256:"
        + hashlib.sha256(Path(tools[arm]).read_bytes()).hexdigest()[:12]
        for arm in arms
        if arm in tools
    }
    print(f"{len(todo)} models, arms {arms}, {stamp}", flush=True)
    random.Random(a.seed).shuffle(todo)
    cores: queue.Queue = queue.Queue()
    for k in range(a.workers):
        cores.put(k + a.first_core if a.pin else None)
    lock, count = threading.Lock(), collections.Counter()

    def one(c: dict) -> None:
        mine = [s for s in arms if c["class"] in CONTINUOUS or s not in CONTINUOUS_ONLY]
        random.Random(c["case"]).shuffle(mine)
        core = cores.get()
        try:
            for arm in mine:
                if (c["case"], arm) in done:
                    continue
                job = {**c, "arm": arm, "bench": str(a.bench.resolve()), "limit_s": a.time_limit}
                job.update((k, str(v)) for k, v in commands.items() if v)
                row = run_child(job, core)
                row.update({k: c[k] for k in ("case", "class", "reference", "sense")})
                row.update(arm=arm, version=stamp.get(arm), load=os.getloadavg()[0])
                row["limit_s"] = a.time_limit
                row["verdict"] = verdict(row["check"], c["reference"], c["sense"])
                with lock:
                    with open(path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    count[arm, row["verdict"]] += 1
        finally:
            cores.put(core)
        with lock:
            count["models"] += 1
            print(f"{count['models']}/{len(todo)} {c['case']}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    solves = sum(v for k, v in count.items() if k != "models")
    print(f"{solves} solves")
    return 0 if solves or done else 1


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


def limit_of(rows: list[dict]) -> float:
    """The one time limit of ``rows``. Rows from before ``--time-limit`` ran with the suite's."""
    limits = {r.get("limit_s", LIMIT_S) for r in rows}
    if len(limits) != 1:
        raise SystemExit(f"rows with different time limits: {sorted(limits)}")
    return limits.pop()


def load_rows(out: Path) -> dict[str, dict[str, dict]]:
    """``{arm: {case: row}}`` of a local run."""
    table: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in map(json.loads, (out / "results.jsonl").read_text().splitlines()):
        table[r["arm"]][r["case"]] = r
    return table


def load_published(path: Path) -> dict[str, dict[str, dict]]:
    """The same from the published ``benchmarks.csv``."""
    table: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["form"] == "translated" and r["reference"]:
                table[r["solver"]][r["case"]] = {
                    "class": r["problem_class"],
                    "verdict": "matched" if r["verified"] == "True" else r["status"],
                    "elapsed_s": float(r["elapsed_s"] or math.inf),
                    "reference": float(r["reference"]),
                }
    return table


def as_returned(r: dict, limit: float) -> dict:
    """The row under GEKKO's own rules: no point at its limit, or from a solve it calls failed."""
    lost = r.get("disowned") or r["elapsed_s"] > limit
    return {**r, "verdict": "no point"} if lost else r


def summary(rows: list[dict], limit: float) -> str:
    won = [r["elapsed_s"] for r in rows if r["verdict"] == "matched"]
    sgm = math.exp(
        statistics.fmean(
            math.log(1 + (min(r["elapsed_s"], limit) if r["verdict"] == "matched" else limit))
            for r in rows
        )
    )
    by = "/".join(str(sum(t <= s for t in won)) for s in (0.1, 1.0))
    median = statistics.median(won) if won else math.nan
    share = f"({100 * len(won) / len(rows):5.1f}%)"
    return f"{len(won):5d} {share} {by:>9} {median:8.3f} {sgm - 1:7.3f}"


def cmd_analyze(a: argparse.Namespace) -> int:
    local = load_rows(a.out)
    limit = limit_of([r for rows in local.values() for r in rows.values()])
    late = collections.Counter()
    for s, rows in local.items():
        for r in rows.values():
            if r["verdict"] == "matched" and r["elapsed_s"] > limit + a.late:
                r["verdict"] = "late"
                late[s] += 1
    print(f"matched, but more than {a.late:g} s past the limit, so not counted: {dict(late)}")
    if a.published and limit != LIMIT_S:
        raise SystemExit(f"the published rows have a limit of {LIMIT_S} s, these {limit} s")
    published = load_published(a.published) if a.published else {}
    arms = [s for s in a.arms.split(",") if s in local] if a.arms else sorted(local)
    scored = 0
    broken = [(s, k) for s in arms for k, r in local[s].items() if r.get("broken")]
    print(f"{len(broken)} children crashed: {broken[:5]}")
    head = f"{'':14}{'matched':>14} {'<.1/<1 s':>9} {'median':>8} {'SGM':>7}"
    for cls in CLASSES:
        mine = [s for s in arms if cls in CONTINUOUS or s not in CONTINUOUS_ONLY]
        sets = [{k for k, r in local[s].items() if r["class"] == cls} for s in mine]
        common = sorted(set.intersection(*sets)) if sets else []
        if not common:
            continue
        print(f"\n{cls}: {len(common)} models that every arm has\n{head}")
        for s in mine:
            rows = [local[s][k] for k in common]
            print(f"{s:14}{summary(rows, limit)}")
            if s in GEKKO_ARMS and any("disowned" in r for r in rows):
                print(f"  as returned {summary([as_returned(r, limit) for r in rows], limit)}")
            scored += len(common)
        for s, rows in sorted(published.items()):
            if all(k in rows for k in common):
                for k in common:
                    ref = local[mine[0]][k]["reference"]
                    if abs(rows[k]["reference"] - ref) > 1e-9 * max(1, abs(ref)):
                        raise SystemExit(f"{k}: the published reference differs")
                print(f"  pub:{s:10}{summary([rows[k] for k in common], limit)}")
    print(f"\n{scored} rows scored")
    return 0 if scored else 1


def main() -> int:
    if sys.argv[1:2] == ["_one"]:
        print("@@" + json.dumps(child(json.load(sys.stdin))))
        return 0
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "run"):
        s = sub.add_parser(name)
        s.add_argument("--bench", type=Path, required=True, help="a GEKKO-bench checkout")
        s.add_argument("--suite", default="core", choices=("smoke", "core", "full"))
        s.add_argument("--workers", type=int, default=3)
        s.add_argument("cases", nargs="*", help="SET/name; default: the whole suite")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--arms", default="discopt,pounce,CPOPT,EOPT,IPOPT,APOPT,SCIP")
    s.add_argument("--discopt-solver", type=Path)
    s.add_argument("--pounce", type=Path)
    s.add_argument("--time-limit", type=float, default=LIMIT_S, help="seconds for every arm")
    s.add_argument("--sets", help="only these sets of the suite: X2 is MINLPLib")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--pin", action="store_true", help="one core per worker (taskset)")
    s.add_argument("--first-core", type=int, default=0)
    s = sub.add_parser("analyze")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--published", type=Path, help="benchmarks.csv of apmonitor.com/solvers")
    s.add_argument("--arms")
    s.add_argument("--late", type=float, default=LATE_S, help="seconds an answer may be late")
    a = p.parse_args()
    return {"check": cmd_check, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
