#!/usr/bin/env python3
"""Solve tiny models from an *installed* wheel, with and without HiGHS.

Run by ``release.yml`` in a fresh venv: first after ``pip install dist/<wheel>``
(``--highs``), then again after ``pip uninstall highspy`` (``--no-highs``). A green build
job is not evidence that an installed wheel solves; this script is.

* ``--highs`` -- ``highspy`` is a core dependency (the 2026-11-17 engine switch), so the
  plain wheel install must pull it in; a wheel whose ``highspy`` requirement does not
  resolve on its platform must fail the release, not the first user who tries it. Two
  passes. Under the shipped default ``DISCOPT_LP_ENGINE=auto`` the LP and the MILP must
  take the in-house Rust routes even though ``highspy`` is importable (the Rust engine is
  the default since #2868; HiGHS is only its fallback). Under the ``DISCOPT_LP_ENGINE=highs``
  opt-in both must take the verified HiGHS route and report HiGHS's version, so the
  installed ``highspy`` is proved to work, not just to import.
* ``--no-highs`` -- an install without ``highspy`` (Pyodide, ``--no-deps``) must still
  solve both models on the in-house engines: the LP on the Rust LP route, the MILP on the
  in-house MILP engine. (The route used to record that ``highspy`` is not installed; #2868
  dropped that note when the Rust engine became the default, so the absence of
  ``highspy`` is checked by ``highs_available()`` below instead.)

In both, ``solver="rust"`` must solve a nonconvex model: a wheel without the Rust solver
(the ``solver`` feature in ``[tool.maturin]``) must not be released.

Exits non-zero unless every check ran and passed (the executed count is printed).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if len(sys.argv) != 2 or sys.argv[1] not in ("--highs", "--no-highs"):
    sys.exit("usage: wheel_smoke.py --highs | --no-highs")
WANT_HIGHS = sys.argv[1] == "--highs"

# The shipped defaults are under test, so nothing may pre-select a route.
for var in (
    "DISCOPT_LP_ENGINE",
    "DISCOPT_LP_MILP_BACKEND",
    "DISCOPT_LP_BACKEND",
    "DISCOPT_LP_STD_ENGINE",
    "DISCOPT_LINEAR_CRATE",
    "DISCOPT_SPATIAL_CRATE",
):
    os.environ.pop(var, None)

import discopt  # noqa: E402
from discopt import Model  # noqa: E402
from discopt._optional_highs import highs_available  # noqa: E402

# The installed wheel, not a source checkout that happens to be on sys.path.
repo = Path(__file__).resolve().parents[2]
if Path(discopt.__file__).resolve().is_relative_to(repo):
    sys.exit(f"FAIL: imported discopt from the checkout ({discopt.__file__}), not the wheel")
if highs_available() != WANT_HIGHS:
    sys.exit(f"FAIL: highspy installed={highs_available()}, expected {WANT_HIGHS}")
if WANT_HIGHS:
    import highspy

    print("discopt", discopt.__file__, "highspy", highspy.Highs().version(), flush=True)
else:
    print("discopt", discopt.__file__, "highspy not installed", flush=True)

checked = 0


def check(
    res, want: float, label: str, route_prefix: str, highs_route: bool, tol: float = 1e-6
) -> None:
    global checked
    stats = res.solver_stats or {}
    route = res.algorithm_route or ""
    problems = []
    if res.status != "optimal" or not res.gap_certified:
        problems.append(f"status {res.status!r}, gap_certified={res.gap_certified}")
    if res.objective is None or abs(res.objective - want) > tol * (1 + abs(want)):
        problems.append(f"objective {res.objective} != {want}")
    if not route.startswith(route_prefix):
        problems.append(f"route {route!r} does not start with {route_prefix!r}")
    if highs_route:
        if stats.get("route/lp_milp_backend") != 1.0:
            problems.append(f"route/lp_milp_backend={stats.get('route/lp_milp_backend')}")
        if not stats.get("highs/version"):
            problems.append("highs/version missing")
    if problems:
        sys.exit(f"FAIL {label}: " + "; ".join(problems))
    checked += 1
    print(f"ok {label}: objective {res.objective}, route {route!r}", flush=True)


def solve_lp():
    # LP: max 3x + 2y s.t. x + y <= 4, x + 3y <= 6, x, y >= 0  ->  x = 4, y = 0, obj 12.
    m = Model("wheel_smoke_lp")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.maximize(3 * x + 2 * y)
    m.subject_to(x + y <= 4)
    m.subject_to(x + 3 * y <= 6)
    return m.solve()


def solve_milp():
    # MILP: max 5a + 4b + 3c s.t. 2a + 3b + c <= 5, 4a + b + 2c <= 11, 3a + 4b + 2c <= 8,
    # a, b, c integer in [0, 5]  ->  a = 2, b = 0, c = 1, obj 13.
    m = Model("wheel_smoke_milp")
    a = m.integer("a", lb=0, ub=5)
    b = m.integer("b", lb=0, ub=5)
    c = m.integer("c", lb=0, ub=5)
    m.maximize(5 * a + 4 * b + 3 * c)
    m.subject_to(2 * a + 3 * b + c <= 5)
    m.subject_to(4 * a + b + 2 * c <= 11)
    m.subject_to(3 * a + 4 * b + 2 * c <= 8)
    return m.solve()


def solve_nonconvex(solver=None):
    # min x - x*y s.t. x + y <= 4, x, y in [0, 4]  ->  x = 1.5, y = 2.5, obj -2.25.
    m = Model("wheel_smoke_nonconvex")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.minimize(x - x * y)
    m.subject_to(x + y <= 4)
    return m.solve(solver=solver) if solver else m.solve()


# The shipped default (auto): the in-house engines, with or without highspy installed.
check(solve_lp(), 12.0, "LP", "rust-lp", highs_route=False)
check(solve_milp(), 13.0, "MILP", "rust-linear", highs_route=False)
check(solve_nonconvex(), -2.25, "nonconvex", "rust-spatial", highs_route=False, tol=2e-4)
check(solve_nonconvex("rust"), -2.25, "Rust solver", "rust:", highs_route=False, tol=2e-4)
expected = 4
if WANT_HIGHS:
    # The opt-in: the installed highspy must actually solve, on the verified HiGHS route.
    os.environ["DISCOPT_LP_ENGINE"] = "highs"
    check(solve_lp(), 12.0, "LP (highs opt-in)", "highs-lp", highs_route=True)
    check(solve_milp(), 13.0, "MILP (highs opt-in)", "highs-milp", highs_route=True)
    del os.environ["DISCOPT_LP_ENGINE"]
    expected = 6

if checked != expected:
    sys.exit(f"FAIL: {checked} of {expected} checks executed")
print(f"wheel smoke ({sys.argv[1]}): {checked} of {expected} checks passed")
