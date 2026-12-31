"""#912: the enforced inventory of wall-clock work gates.

#912's finding is that the solver reads a clock to decide *how much work to do*,
not merely *when to stop*, at scores of sites — and that this makes the search
tree a function of machine speed. The root integer local search (the mechanism
the issue names as decisive) and its three siblings in the primal-heuristic
layer are converted to deterministic operation counts; see
``test_912_work_budget.py`` and ``docs/dev/work-budget-calibration-2026-08-01.md``.

The rest of the inventory is still wall-clock, and this test is what stops that
fact from quietly drifting. It scans for the two constructions that create a
component-local wall budget —

    <clock>() + <budget>              (a locally invented deadline)
    <clock>() - <origin> > <budget>   (elapsed against a budget)

— and asserts the set is exactly the recorded one below. A new one fails the
test, and the author must either convert it to a deterministic budget or record
it here with a category. Without this, "the class is fixed" would mean "the
sites that existed on 2026-08-01 were fixed".

Both patterns above are matched a line at a time, and that had a hole: a gate
spelled across *two* lines — pass ``time.perf_counter()`` into a helper, do the
``+ <budget>`` arithmetic on the parameter inside it — matches neither, because
the call site has no ``+`` after the clock read and the body has no clock read at
all. ``solver.py``'s ``_gdp_config_deadline`` was exactly that and sat unrecorded
for its whole life, while the inline sibling gate in the same feature was caught
on the day it was written; the difference was only that one author had factored
the arithmetic into a helper. ``_scan_via_argument`` below does the one level of
dataflow that closes it, and its findings join the line-based ones. The hole was
sized before it was closed: across the package, five call sites hand a clock read
to a function defined here, and exactly one of them built a budget from it.

The third construction (#1187)
------------------------------

Both patterns above end in a *comparison* or a ``+``. A budget carved from what
is **left** ends in neither::

    _rens_budget = max(0.5, min(_RENS_BUDGET_FRAC * (time_limit - (now - t0)),
                                _RENS_BUDGET_CAP_S))

The clock read has no ``+`` after it, and the subtraction feeds arithmetic rather
than a comparison, so this matched nothing and was invisible for its whole life —
the same failure the paragraph above describes, in a different spelling. It was
not hypothetical: that exact expression, handed to a nested ``solve_model`` as its
``time_limit``, returned three incumbents 25 % apart on ``clay0303hfsg`` at an
*identical* 27 nodes with the dual bound stable to 12 significant figures, under
``deterministic=True`` — a flag whose whole promise is that this cannot happen.
``_scan_carved_slice`` closes it, and ``KNOWN_SLICES`` is its inventory.

The discriminator it uses is the one that matters: *all* of what is left is role 1
(the caller passing its own remaining ``time_limit`` down), a *fraction* or a
*constant-capped piece* of what is left is role 2. Only the latter is recorded.

Categories:

``contract``
    The value being spent is the caller's own ``time_limit`` (or a sub-solver's
    slice of it), i.e. the clock is answering "when do we stop?". Correct by
    definition — the role #912 explicitly leaves alone.
``legacy``
    The escape-hatch arm of an already-converted gate, reachable only with the
    deterministic budget disabled.
``residual``
    A genuine component-local budget that still decides *how much* work runs and
    is **not** converted. This is a **decision, not a backlog** — #912 was closed
    as not-planned for these, on the evidence below. Converting one needs a
    deterministic work metric natural to that layer, re-tuned against measured
    consumption, plus (for the bound-changing ones — OBBT, NBT, root cuts, PSD
    separation, convexity classification) its own differential-bound panel.

What #1116 changed about the residuals
--------------------------------------

#1116 measured a residual gate doing exactly what this file exists to prevent:
``kriging_peaks-full200`` at ``max_nodes=1`` returned root dual bounds spanning
14 % across three repetitions of the same binary on the same machine, because a
wall-truncated tightening stage handed the relaxation builder a different box
(first root LP: 1532 columns one run, 1469 the next). That is the "large
instance" case the paragraph below names as the trigger to revisit — and it
arrived, so the trigger fired.

The response was not a per-gate conversion to deterministic units (§9 below still
falsifies that as a blanket move) but a switch that makes the whole role-2 class
*inert on request*: ``Model.solve(deterministic=True)`` / ``DISCOPT_DETERMINISTIC``
routes each budget through ``solver._role2_budget`` / ``_role2_deadline`` /
``_role2_horizon``, which return the no-clock value (``None`` or ``math.inf``)
under the flag. Eleven of the entries below changed spelling for that reason and
for that reason only — the same gate at the same site, now wrapped. They keep the
``residual`` category because the flag is **default-off**: with it off the gate
still decides how much work runs, which is what ``residual`` means. Turning it on
is bound-changing and needs the panel in CLAUDE.md §5.

The wrapping is not a conversion, so the count below does not move. It does give
the residual class a documented escape hatch it did not have, and it puts the
role-1 gates that were deliberately *not* wrapped (the phase-entry
``_deadline_exhausted()`` checks, the POUNCE stall backstop) on record in
``solver_tuning.SolverTuning.deterministic``.

Why the residuals were left, and when to revisit
------------------------------------------------

Two measurements decided it. First, after the primal-heuristic layer was
converted the corpus-wide clock-scale panel returned **18 in-scope comparisons,
0 mismatches** at 1x vs 2x, and across the whole investigation *every* extent
gate ever observed cutting a search short was the root ILS. No residual gate was
ever caught moving a tree. Second, the cheap way to convert them all at once
does not exist (§9 of the calibration doc): per-operation cost varies 55x across
instances, so a seconds-valued budget cannot be re-denominated in deterministic
units without being re-tuned, one gate at a time.

The honest limit on that first measurement: these budgets bind mainly on *large*
models, and the in-repo corpus is 66 small ones. A `watercontamination0202`-scale
instance is where a root pass actually reaches a 30 s budget. So "no residual
gate was seen moving a tree" is bounded by corpus coverage, not proven in
general — **that is the trigger to revisit**. If a large-instance panel ever
shows one of these gates moving a tree while the solve is comfortably inside its
`time_limit`, convert that gate and lower the count below.

Why the residuals were not simply switched to one global deterministic clock:
that design was built and **falsified** — see the calibration doc §9. A work
clock instrumented over the Python-side primitives (evaluations, NLP solves, LP
relaxation solves, DAG visits) advances at 0.01-0.65x wall across the corpus
(fac2: 0.09 deterministic seconds against 15 s of real work), because the
dominant cost — Rust B&B nodes, presolve, JIT compilation — is invisible to it.
Re-denominating these budgets in that clock would have silently stopped them
firing, turning a #875-style 27 s root pass back on while reporting success.
That is a worse failure than the nondeterminism it would have fixed, so the
residuals stay wall-clock and stay listed here.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import pytest

_PKG = Path(__file__).resolve().parents[1] / "discopt"

# A clock read. ``_now()`` is ``primal_heuristics``' module-level seam over
# ``time.perf_counter`` (#950) — it is still a wall-clock read, so the scanner
# must see through it, or routing a new gate through the seam would be a way to
# leave this inventory silently.
_CLOCK = r"(?:(?:time|_time)\.(?:perf_counter|monotonic)\(\)|(?<![\w.])_now\(\))"
_MAKE = re.compile(_CLOCK + r"\s*\+")
_ELAPSED = re.compile(_CLOCK + r"\s*-\s*\w+[^<>]*[<>]=?")

_CLOCK_FUNCS = {"perf_counter", "monotonic"}


def _is_clock_read(node: ast.AST) -> bool:
    """``time.perf_counter()`` / ``time.monotonic()`` / the ``_now()`` seam."""
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Attribute) and f.attr in _CLOCK_FUNCS:
        return True
    return isinstance(f, ast.Name) and f.id == "_now"


def _defs_by_name(trees: dict[Path, ast.Module]) -> dict[str, list[tuple[Path, ast.AST]]]:
    out: dict[str, list[tuple[Path, ast.AST]]] = {}
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.setdefault(node.name, []).append((path, node))
    return out


# How many calls deep ``_scan_via_argument`` follows a clock read that a function
# forwards unchanged. One hop is the helper that does the arithmetic itself; the
# rest are wrappers between the call site and that helper. A wrapper refactor
# (#2735 put ``_solve_continuous(*args, **kwargs)`` in front of the function that
# builds ``deadline=t_start + time_limit``) must not hide the gate, and a bound
# keeps the walk finite on recursive call chains.
_FORWARD_HOPS = 4


class _Carry(NamedTuple):
    """Which of a function's own names hold a clock read on entry.

    ``names``: plain parameters. ``star``: indices into the ``*args`` tuple, keyed
    by its name. ``dstar``: keys of the ``**kwargs`` dict, keyed by its name.
    """

    names: frozenset[str]
    star: tuple[tuple[str, frozenset[int]], ...] = ()
    dstar: tuple[tuple[str, frozenset[str]], ...] = ()


def _callee_name(call: ast.Call) -> Optional[str]:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _bind(
    call: ast.Call, dnode: ast.AST, carried: Callable[[ast.AST], bool], caller: _Carry
) -> _Carry:
    """The :class:`_Carry` of ``dnode`` when ``call`` invokes it.

    ``carried(expr)`` says whether an argument expression holds a clock read. A
    ``*name`` argument expands to the indices the caller knows ``name`` carries;
    a ``**name`` argument to the keys. Positions after a ``*name`` of unknown
    length cannot be placed, so they are dropped (a miss, never a false gate).
    """
    assert isinstance(dnode, (ast.FunctionDef, ast.AsyncFunctionDef))
    star_of = dict(caller.star)
    dstar_of = dict(caller.dstar)
    formal = dnode.args.posonlyargs + dnode.args.args
    # ``obj.method(clock)`` binds argument 0 to formal 1: the receiver has
    # already consumed ``self``. Without this the mapping is off by one on
    # every method, which reads as "no budget built from it" — a silent
    # false negative exactly where a gate is easiest to hide.
    bound = 1 if isinstance(call.func, ast.Attribute) and formal else 0
    if bound and formal[0].arg not in ("self", "cls"):
        bound = 0
    positions: set[int] = set()
    pos = 0
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            v = arg.value
            if not (isinstance(v, ast.Name) and v.id in star_of):
                break
            idx = star_of[v.id]
            positions |= {pos + i for i in idx}
            if arg is not call.args[-1]:
                break
            continue
        if carried(arg):
            positions.add(pos)
        pos += 1
    names: set[str] = set()
    star: set[int] = set()
    for q in positions:
        k = q + bound
        if k < len(formal):
            names.add(formal[k].arg)
        elif dnode.args.vararg is not None:
            star.add(k - len(formal))
    keywords = {a.arg for a in formal + dnode.args.kwonlyargs}
    dstar: set[str] = set()

    def _key(key: str) -> None:
        if key in keywords:
            names.add(key)
        elif dnode.args.kwarg is not None:
            dstar.add(key)

    for kw in call.keywords:
        if kw.arg is not None:
            if carried(kw.value):
                _key(kw.arg)
        elif isinstance(kw.value, ast.Name) and kw.value.id in dstar_of:
            for key in dstar_of[kw.value.id]:
                _key(key)
    return _Carry(
        frozenset(names),
        ((dnode.args.vararg.arg, frozenset(star)),) if star and dnode.args.vararg else (),
        ((dnode.args.kwarg.arg, frozenset(dstar)),) if dstar and dnode.args.kwarg else (),
    )


def _budgets_on(dnode: ast.AST, params: frozenset[str], lines: list[str]) -> set[str]:
    """Lines of ``dnode`` that build a budget from one of ``params``."""
    out: set[str] = set()
    for inner in ast.walk(dnode):
        hit = False
        # ``param + <budget>`` — a locally invented deadline.
        if (
            isinstance(inner, ast.BinOp)
            and isinstance(inner.op, ast.Add)
            and isinstance(inner.left, ast.Name)
            and inner.left.id in params
        ):
            hit = True
        # ``<clock> - param > <budget>`` — elapsed against a budget.
        if isinstance(inner, ast.Compare) and isinstance(inner.left, ast.BinOp):
            b = inner.left
            if isinstance(b.op, ast.Sub) and isinstance(b.right, ast.Name) and b.right.id in params:
                hit = True
        if hit:
            out.add(lines[inner.lineno - 1].strip())
    return out


def _scan_via_argument(modules: Optional[dict[str, str]] = None) -> set[tuple[str, str]]:
    """Budgets built from a clock read that arrived as an ARGUMENT.

    The line-local patterns above see one line at a time, so they are blind to the
    construction that spells the same gate across two: pass ``time.perf_counter()``
    into a helper, and do the ``+ budget`` arithmetic on the *parameter* inside it.
    Neither line matches — the call site has no ``+`` after the clock read, and the
    body has no clock read at all. Measured on the tree that closed this hole, the
    package had exactly one such gate (``solver.py``'s ``_gdp_config_deadline``,
    added by #993 and invisible for its whole life), while the inline sibling in
    the same feature *was* caught — so coverage depended on nothing more than
    whether an author had refactored the arithmetic into a helper.

    This follows that dataflow: find call sites handing a clock read to a function
    defined in this package, map argument position to parameter name, and look for
    the same two budget constructions on that parameter inside the callee's body.
    A callee that forwards the parameter unchanged to another package function
    (by name, by keyword, or through ``*args`` / ``**kwargs``) is followed up to
    :data:`_FORWARD_HOPS` calls deep, so a wrapper put in front of the helper does
    not hide the gate behind it (#2745 review: ``_solve_continuous`` briefly became
    such a wrapper, and ``deadline=t_start + time_limit,`` dropped out of the scan).

    ``modules`` (path relative to the package -> source text) lets a test run the
    walk on synthetic code; the default is every module in the package.
    """
    if modules is None:
        modules = {}
        for root, dirs, files in os.walk(_PKG):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in sorted(files):
                if f.endswith(".py"):
                    path = Path(root) / f
                    modules[str(path.relative_to(_PKG))] = path.read_text()
    # Deliberately not wrapped: a file this cannot parse must fail the test
    # loudly, not be skipped into an "all clear" (rule 7).
    trees = {Path(rel): ast.parse(text, filename=rel) for rel, text in modules.items()}
    sources = {Path(rel): text.splitlines() for rel, text in modules.items()}

    defs = _defs_by_name(trees)
    found: set[tuple[str, str]] = set()
    seen: set[tuple[int, _Carry]] = set()
    work: list[tuple[Path, ast.AST, _Carry, int]] = []

    def _enqueue(
        call: ast.Call, carried: Callable[[ast.AST], bool], caller: _Carry, depth: int
    ) -> None:
        name = _callee_name(call)
        if name is None or name not in defs:
            return
        for dpath, dnode in defs[name]:
            carry = _bind(call, dnode, carried, caller)
            if not (carry.names or carry.star or carry.dstar):
                continue
            if (id(dnode), carry) in seen:
                continue
            seen.add((id(dnode), carry))
            work.append((dpath, dnode, carry, depth))

    empty = _Carry(frozenset())
    for tree in trees.values():
        for call in ast.walk(tree):
            if isinstance(call, ast.Call):
                _enqueue(call, _is_clock_read, empty, 1)

    while work:
        dpath, dnode, carry, depth = work.pop()
        for line in _budgets_on(dnode, carry.names, sources[dpath]):
            found.add((str(dpath), line))
        if depth >= _FORWARD_HOPS:
            continue
        names = carry.names

        def _forwards(expr: ast.AST, names: frozenset[str] = names) -> bool:
            return isinstance(expr, ast.Name) and expr.id in names

        for call in ast.walk(dnode):
            if isinstance(call, ast.Call):
                _enqueue(call, _forwards, carry, depth + 1)
    return found


def _carves(node: ast.AST) -> bool:
    """``min(<cap>, <elapsed-or-remaining>)`` or ``<frac> * <elapsed>`` / ``/ <n>``.

    A budget that is *all* of what is left ("pass my remaining ``time_limit`` to
    the sub-solve") answers "when do we stop?" and is role 1. A budget that is a
    *carved* piece of what is left — capped by a constant, scaled by a fraction —
    answers "how much work do we do?" and is role 2. This is the syntactic
    difference between the two.
    """
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "min":
        return len(node.args) >= 2 and any(_contains_elapsed(a) for a in node.args)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        return _contains_elapsed(node.left) or _contains_elapsed(node.right)
    return False


def _contains_elapsed(node: ast.AST) -> bool:
    """``clock() - x`` (elapsed) or ``x - clock()`` (remaining) anywhere inside."""
    for k in ast.walk(node):
        if (
            isinstance(k, ast.BinOp)
            and isinstance(k.op, ast.Sub)
            and (_is_clock_read(k.left) or _is_clock_read(k.right))
        ):
            return True
    return False


@functools.cache
def _scan_carved_slice() -> frozenset[tuple[str, str]]:
    """Budgets carved as a FRACTION or CAPPED PIECE of the wall time left (#1187).

    The third construction, and the one that let #1187 through. The two patterns
    above are ``clock() +`` (a locally invented deadline) and ``clock() - origin
    <cmp> budget`` (elapsed compared against a budget). A slice of what is *left*
    — ``_RENS_BUDGET_FRAC * (time_limit - (perf_counter() - t_start))``, capped at
    ``_RENS_BUDGET_CAP_S``, handed to a nested ``solve_model`` as its
    ``time_limit`` — matches neither: the call site has no ``+`` after the clock
    read, and the subtraction feeds *arithmetic*, never a comparison. So the gate
    that moved ``clay0303hfsg``'s incumbent by 25 % at a fixed node count was
    invisible to this file for its whole life, exactly as ``_gdp_config_deadline``
    was before ``_scan_via_argument`` was written.

    Keys are ``ast.unparse`` renderings rather than raw source lines: these
    expressions routinely span four or five formatted lines, so a line-text key
    would record ``"min("`` and match anything. Unparsing also makes the record
    immune to reformatting, which a line-text ratchet is not.

    A slice nested anywhere inside a ``_role2_*(...)`` call is exempt — that is
    what "routed through the neutralizer" looks like, and the wrapper is checked
    by ``test_1116_wrapped_gates_stay_wrapped`` and (for the #1187 site) by
    ``test_1187_deterministic_primal.py``.
    """
    found: set[tuple[str, str]] = set()
    for root, dirs, files in os.walk(_PKG):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = Path(root) / f
            # Not wrapped: an unparseable file must fail loudly, never be skipped
            # into an "all clear" (rule 7).
            tree = ast.parse(path.read_text(), filename=str(path))
            # One depth-first pass that carries "inside a ``_role2_*(...)`` call"
            # down to the children, instead of annotating parent pointers and
            # walking each candidate back up (the same exemption, about half the
            # scan's time: the fast lane's 15 s budget, #2323).
            stack: list[tuple[ast.AST, bool]] = [(tree, False)]
            while stack:
                node, exempt = stack.pop()
                exempt = exempt or (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id.startswith("_role2_")
                )
                if not exempt and _carves(node):
                    found.add((str(path.relative_to(_PKG)), ast.unparse(node)))
                stack.extend((child, exempt) for child in ast.iter_child_nodes(node))
    return frozenset(found)


# (module-relative path, ``ast.unparse`` of the carved slice, category).
#
# Categories are the module docstring's, plus one this construction needs:
# ``measurement`` — the arithmetic is a unit conversion or a report of elapsed
# time that gates nothing. (The gate it feeds, when there is one, is recorded
# separately in ``KNOWN`` under its own category.)
KNOWN_SLICES: tuple[tuple[str, str, str], ...] = (
    # The vertex-cover MILP that picks AMP's partition variables always had a limit of
    # 30 s. It is the solve's own ``time_limit`` now where less than that is left; a MILP
    # that it stops leaves the choice to the greedy cover, as the 30 s did.
    ("_relax/partition_selection.py", "min(30.0, deadline - time.monotonic())", "contract"),
    # The Lagrangian convexity certificate (``DISCOPT_SHOR_CERTIFICATE``) gets a quarter
    # of the limit. All-or-nothing: past it the certificate returns None and the spatial
    # search runs as if it had not been tried. No slice under ``deterministic``.
    (
        "_lagrangian_certificate.py",
        "min(limit, time.perf_counter() - t_start + share)",
        "contract",
    ),
    # #2595: the dive's primal-only OBBT presolve gets a quarter of the OBBT round's
    # time left. All-or-nothing: past it the presolve returns None and the round
    # probes the unreduced LP, with the same column minima and maxima, so the slice
    # decides when the presolve gives up, not what the round computes. The dive is
    # not armed under ``deterministic``.
    ("_lp_dive.py", "0.25 * max(0.0, deadline - time.perf_counter())", "contract"),
    # #2491: ``propagate_box``'s millisecond limit from a deadline -- a unit
    # conversion of the caller's own deadline.
    ("_lp_dive.py", "(deadline - time.perf_counter()) * 1000.0", "measurement"),
    # #3012: the seconds that the Rust solver was in POUNCE, for ``pounce_time``, read after
    # its solve is over. Runs on several threads add up to more than the wall that the layer
    # profile splits, so the report ends at that wall. No work depends on it.
    ("solver.py", "min(did['nlp_time_s'], time.perf_counter() - began)", "measurement"),
    # #2491: ``oa_rounding`` shares what is left of its deadline between the
    # completion NLPs of its remaining rounds (like ``linear_rounding``'s starts).
    ("_relax/primal_heuristics.py", "(float(deadline) - _now()) / rounds_left", "contract"),
    # #2469: ``linear_rounding`` shares what is left of its own ``deadline`` (the
    # caller's slice) between its two sub-NLP starts. Its only in-solve caller, the
    # heuristics-first phase, does not run under ``deterministic``.
    (
        "_relax/primal_heuristics.py",
        "(float(deadline) - _now()) / (len(starts) - k)",
        "contract",
    ),
    # ``compute_iis(total_time_limit=...)`` (#2093): each feasibility probe's
    # ``time_limit`` is the caller's own per-probe limit, cut to what is left of
    # the caller's own overall budget. Both numbers are the caller's; nothing is
    # carved as a fraction for a stage to decide how much work it does -- the
    # clock answers "when do we stop?". An IIS computed under a wall budget is
    # machine-speed dependent by the caller's choice, and says so
    # (``IISResult.complete``).
    (
        "infeasibility.py",
        "min(tl, deadline - time.perf_counter())",
        "contract",
    ),
    # The parallel post-pass (``_polish_parallel``) holds back a small margin of
    # what is left for process start-up and returning results, like the
    # portfolio's own margin. A post-pass that misses the deadline is killed and
    # discarded whole, so the clock decides whether a post-pass result exists,
    # not which elements it keeps (``_add_one`` is bounded by a probe count).
    (
        "_iis_milp.py",
        "_PORTFOLIO_MARGIN_FRACTION * max(deadline - time.perf_counter(), 0.0)",
        "contract",
    ),
    (
        "_iis_milp.py",
        "min(_PORTFOLIO_MARGIN_S, _PORTFOLIO_MARGIN_FRACTION"
        " * max(deadline - time.perf_counter(), 0.0))",
        "contract",
    ),
    # Caps one piece LP of the integer-ratio dive by what is left of the dive's
    # own deadline. That deadline is already ``_role2``-suppressed at its origin
    # (``mccormick_lp``, recorded in KNOWN), so under the flag it is ``None`` and
    # this branch is not taken; with the flag off it still decides how many piece
    # LPs converge.
    (
        "_relax/integer_ratio.py",
        "min(lp_limit, max(0.05, deadline - time.perf_counter()))",
        "residual",
    ),
    # A third of what is left, for root OBBT inside the LP spatial driver.
    (
        "_relax/lp_spatial_bb.py",
        "max(0.0, time_limit - (time.perf_counter() - t0)) / 3.0",
        "residual",
    ),
    # Both are ``elapsed -> milliseconds`` conversions in the presolve
    # orchestrator. The first stamps ``wall_time_ms`` on a pass delta (a report);
    # the second is the left operand of the budget compare already recorded as
    # ``contract`` in KNOWN. Neither carves a budget.
    (
        "_relax/presolve/orchestrator.py",
        "(time.monotonic() - pass_started) * 1000.0",
        "measurement",
    ),
    (
        "_relax/presolve/orchestrator.py",
        "(time.monotonic() - started) * 1000.0",
        "contract",
    ),
    # #1929 ``fbbt_budget_ms``: ALL of the time left before the caller's deadline,
    # converted to the Rust FBBT binding's milliseconds. Nothing is carved (no
    # fraction, no cap); it answers "when do we stop?".
    (
        "solvers/_root_presolve.py",
        "1000.0 * (deadline - time.perf_counter())",
        "contract",
    ),
    # ``_deadline_wall_cap``: a 3 s clamp on ONE heuristic sub-NLP, derived from
    # the caller's deadline. The clamp makes the sub-NLP's returned iterate a
    # function of machine speed even when the deadline is an hour away, so it is
    # ``residual`` and not ``contract``.
    #
    # It was the leading suspect for the ~1.3e-14 objective residual that survived
    # routing #1187's RENS slice, and suppressing it under ``deterministic`` was
    # tried and FALSIFIED: with it returning ``None`` under the flag,
    # ``clay0303hfsg`` alternated between the same two objectives in the same
    # wall-correlated pattern over five repetitions. The real cause was the
    # GDP-config plan wave one frame further out. This stays ``residual`` — still a
    # role-2 gate, just not that one — and converting it needs a deterministic
    # iteration budget inside the NLP backend, the layer-natural work metric the
    # module docstring says a conversion requires.
    (
        "_relax/primal_heuristics.py",
        "min(_DEADLINE_NLP_CAP_S, float(deadline) - _now())",
        "residual",
    ),
    # ``max_wall_time`` clamps on root heuristic / polish / recovery NLPs.
    # #1153 renamed this stage's deadline ``_deadline`` -> ``_fp_stage_deadline``
    # when it gave the feasibility pump its own clock; same gate, same category.
    # #2649 named the 3.0 ``_PUMP_SEED_NLP_CAP_S``; same gate. (The pre-OBBT seed's
    # backstop is routed through ``_role2_horizon``: ``_pump_pre_obbt_seed_wall``.)
    (
        "solver.py",
        "min(_PUMP_SEED_NLP_CAP_S, _fp_stage_deadline - time.perf_counter())",
        "residual",
    ),
    (
        "solver.py",
        "min(5.0, time_limit - (time.perf_counter() - t_start))",
        "residual",
    ),
    # Box / MILP-fallback slices.
    (
        "solver.py",
        "min(4.0, max(_DEADLINE_NODE_FLOOR_S, _deadline - time.perf_counter()))",
        "residual",
    ),
    # AMP's #875 root-setup NBT share, and the surrogate driver's local refine.
    (
        "solvers/amp.py",
        "min(min(max(0.15 * float(time_limit), 2.0), 30.0), "
        "max(0.0, float(time_limit) - (time.perf_counter() - t_start)))",
        "residual",
    ),
    (
        "solvers/surrogate.py",
        "min(float(local_refine_time_limit), max(0.0, deadline - time.perf_counter()))",
        "residual",
    ),
    # #2470: the LP/NLP-BB HiGHS primal phase's budget, 20% of what is left at its
    # trigger. A residual like the #2432 phase's share: HiGHS's tree and the fixed
    # NLPs have no common work metric. Off under ``deterministic`` (the phase is not
    # armed there), so routing it through ``_role2_*`` would change nothing.
    (
        "solvers/oa.py",
        "_HIGHS_PRIMAL_PHASE_SHARE * max(float(time_limit) - (time.perf_counter() - t_start), 0.0)",
        "residual",
    ),
    # #2895: 3% of the plain MILP rounds' time, held back for the last round's fixed
    # NLPs. It only moves where the role-1 budget is split inside the phase, and the
    # phase is not armed under ``deterministic``.
    (
        "solvers/oa.py",
        "_PLAIN_FINISH_NLP_RESERVE_SHARE * max(deadline - time.perf_counter(), 0.0)",
        "residual",
    ),
)

_KNOWN_SLICE_KEYS = {(p, s) for p, s, _ in KNOWN_SLICES}
_SLICE_CATEGORY = {(p, s): c for p, s, c in KNOWN_SLICES}


# (module-relative path, source line, category). See the module docstring.


def _scan() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for root, dirs, files in os.walk(_PKG):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = Path(root) / f
            rel = str(path.relative_to(_PKG))
            for line in path.read_text().splitlines():
                s = line.strip()
                if s.startswith("#"):
                    continue
                if _MAKE.search(s) or _ELAPSED.search(s):
                    found.add((rel, s))
    return found | _scan_via_argument()


# Synthetic call shapes for the argument walk (#2745 review). Each module calls a
# function with ``time.perf_counter()``; ``_helper`` builds ``deadline = t0 + budget``
# from the parameter that receives it. The gate must be found however many
# forwarding wrappers stand between the clock read and the helper.
_HELPER = """
def _helper(model, budget, t0):
    deadline = t0 + budget
    return deadline
"""
_WRAPPER_SHAPES = {
    "direct": "import time\n_helper(m, 5.0, time.perf_counter())\n",
    # The #2735 shape: ``*args`` / ``**kwargs`` in front of the helper.
    "star_args": (
        "import time\n"
        "def _wrap(*args, extra=None, **kwargs):\n"
        "    return _helper(*args, **kwargs)\n"
        "_wrap(m, 5.0, time.perf_counter())\n"
    ),
    "star_kwargs": (
        "import time\n"
        "def _wrap(*args, **kwargs):\n"
        "    return _helper(*args, **kwargs)\n"
        "_wrap(m, 5.0, t0=time.perf_counter())\n"
    ),
    "named_param": (
        "import time\n"
        "def _wrap(model, budget, start):\n"
        "    return _helper(model, budget, t0=start)\n"
        "_wrap(m, 5.0, time.perf_counter())\n"
    ),
    "two_wrappers": (
        "import time\n"
        "def _outer(model, start, budget=1.0):\n"
        "    return _wrap(model, budget, start)\n"
        "def _wrap(*args, **kwargs):\n"
        "    return _helper(*args, **kwargs)\n"
        "_outer(m, time.perf_counter())\n"
    ),
}
_GATE = ("helper.py", "deadline = t0 + budget")


@pytest.mark.unit
@pytest.mark.parametrize("shape", sorted(_WRAPPER_SHAPES))
def test_argument_walk_sees_through_forwarding_wrappers(shape):
    found = _scan_via_argument({"helper.py": _HELPER, "caller.py": _WRAPPER_SHAPES[shape]})
    assert found == {_GATE}, (shape, found)


@pytest.mark.unit
def test_argument_walk_ignores_a_parameter_not_forwarded():
    """Negative control: the wrapper hands the helper a constant, not the clock."""
    caller = (
        "import time\n"
        "def _wrap(*args, **kwargs):\n"
        "    return _helper(args[0], args[1], 0.0)\n"
        "_wrap(m, 5.0, time.perf_counter())\n"
    )
    assert _scan_via_argument({"helper.py": _HELPER, "caller.py": caller}) == set()


@pytest.mark.unit
def test_one_hop_is_blind_to_the_star_args_wrapper(monkeypatch):
    """The pre-#2745 walk stopped at the first callee, so the ``*args`` wrapper hid
    the helper's gate. Pins that the extra hops are what find it."""
    modules = {"helper.py": _HELPER, "caller.py": _WRAPPER_SHAPES["star_args"]}
    monkeypatch.setattr(sys.modules[__name__], "_FORWARD_HOPS", 1)
    assert _scan_via_argument(modules) == set()
    monkeypatch.undo()
    assert _scan_via_argument(modules) == {_GATE}


@pytest.mark.unit
def test_no_unrecorded_carved_slice():
    """A new fraction-of-what-is-left budget must be routed or justified (#1187)."""
    found = _scan_carved_slice()
    assert found, "the carved-slice scanner matched nothing — it has stopped working (rule 6)"
    new = sorted(found - _KNOWN_SLICE_KEYS)
    assert not new, (
        "unrecorded carved wall-clock slice(s) — #1187.\n"
        "A budget that is a FRACTION or a CAPPED PIECE of the time left decides\n"
        "HOW MUCH WORK a stage does, so the answer becomes a function of machine\n"
        "speed. This is the construction that moved clay0303hfsg's incumbent by\n"
        "25 % at an identical node count under deterministic=True. Either route it\n"
        "through solver._role2_slice / _role2_budget / _role2_deadline /\n"
        "_role2_horizon, or add it to KNOWN_SLICES with a category.\n\n"
        + "\n".join(f"  {p}: {s}" for p, s in new)
    )


@pytest.mark.unit
def test_recorded_slices_still_exist():
    """The carved-slice ratchet must not rot into stale bookkeeping."""
    stale = sorted(_KNOWN_SLICE_KEYS - _scan_carved_slice())
    assert not stale, (
        "KNOWN_SLICES lists slice(s) that no longer exist — remove them "
        "(or, if you routed one through _role2_*, that is the fix and the entry "
        "should go):\n" + "\n".join(f"  {p}: {s}" for p, s in stale)
    )


@pytest.mark.unit
def test_the_rens_slice_is_no_longer_in_the_carved_inventory():
    """#1187's own gate must stay routed, not merely recorded.

    ``_scan_carved_slice`` exempts anything nested inside a ``_role2_*`` call, so
    the RENS budget is absent from its findings exactly while it stays wrapped. If
    someone unwraps it, the scanner sees it again, ``test_no_unrecorded_carved_slice``
    fails, and the tempting fix is to record it — which would turn the fix into
    bookkeeping. This test says that specific entry is not allowed back.
    """
    found = _scan_carved_slice()
    offenders = sorted(s for p, s in found if "_RENS_BUDGET" in s)
    assert not offenders, (
        "the RENS sub-MINLP slice is unrouted again — route it through "
        "solver._role2_slice rather than recording it here (#1187):\n"
        + "\n".join(f"  {s}" for s in offenders)
    )


@pytest.mark.unit
def test_local_branching_slices_stay_routed():
    """#1917: the local-branching sub-MIP slices must stay inside ``_role2_slice``.

    Same shape and same reason as the RENS guard above. Each slice is handed to a
    nested ``solve_model`` as its ``time_limit``, so it decides how much of the
    Hamming-ball sub-MIP runs -- including whether that sub-solve's convexity proof
    finishes. Measured on GDPlib ``positioning`` (hull, ``deterministic=True``,
    certifying well inside ``time_limit``): 147 nodes at real clock speed, 179 /
    193 / 307 with Python's clocks scaled 3x, and 199 in one of three runs under
    real CPU load. Unwrapped, the scanner sees them again; this says they may not
    be recorded back.
    """
    found = _scan_carved_slice()
    offenders = sorted(s for p, s in found if "min(2.0, max(0.5," in s and "0.2))" in s)
    assert not offenders, (
        "a local-branching sub-MIP slice is unrouted again — route it through "
        "solver._role2_slice rather than recording it here (#1917):\n"
        + "\n".join(f"  {s}" for s in offenders)
    )


@pytest.mark.unit
def test_carved_slice_residual_count_is_visible():
    """Publish the carved-slice residual count, as ``KNOWN``'s count is published.

    10, not 12: the two ``* 1000.0`` entries are unit conversions
    (``measurement`` / ``contract``), not budgets. The count started at 13 and
    dropped to 12 when #1187's RENS slice was routed through ``_role2_slice`` —
    which is what lowering this number is supposed to mean. It did **not** drop to
    11: suppressing ``_deadline_wall_cap`` under the flag was tried and left the
    residual it was meant to remove exactly unchanged, so it was not shipped.
    12 -> 10 (#1917): the two local-branching sub-MIP slices, spatial and NLP-BB,
    routed through ``_role2_slice`` after GDPlib ``positioning`` showed them
    deciding the tree of a certifying ``deterministic`` solve.
    10 -> 9 (Python-MILP-tree retirement): the tree's 30 s node-recovery slice went
    with ``_solve_milp_bb``.
    9 -> 10 (#2470): the LP/NLP-BB HiGHS primal phase's 20% share of what is left,
    off under ``deterministic``; see its KNOWN_SLICES entry.
    10 -> 11 (#2895): the plain MILP rounds' reserve for their fixed NLPs, off under
    ``deterministic`` too; see its KNOWN_SLICES entry.
    """
    residual = sorted(k for k, c in _SLICE_CATEGORY.items() if c == "residual")
    assert len(residual) == 10, (
        f"the carved-slice residual inventory changed ({len(residual)} entries, "
        "expected 10). If you routed one through _role2_*, drop it from "
        "KNOWN_SLICES and lower this number; if you added one, route it "
        "instead.\n" + "\n".join(f"  {p}: {s}" for p, s in residual)
    )
