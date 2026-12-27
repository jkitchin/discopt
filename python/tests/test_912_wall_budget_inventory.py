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
        "min(4.0, deadline - time.perf_counter())",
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
KNOWN: tuple[tuple[str, str, str], ...] = (
    # The Lagrangian convexity certificate is not started once ``time_limit`` is spent.
    (
        "_lagrangian_certificate.py",
        "if time.perf_counter() - t_start >= float(time_limit):",
        "contract",
    ),
    # #2921: the final repair of the incumbent gets the time that was kept back from the
    # search for it (at most 5% of the limit), also when the search overran. Past it the
    # repair declines and the verified point is published as it is.
    (
        "modeling/core.py",
        "_deadline = max(_deadline, _time.perf_counter() + _repair_reserve)",
        "contract",
    ),
    # Where the caller's ``time_limit`` ends, for the method that runs after the routing.
    # Each took the limit whole and started its own clock.
    (
        "solvers/mip_nlp.py",
        "end = time.perf_counter() + float(time_limit)",
        "contract",
    ),
    # #2895: the presolve route's convexity check on large discrete models, 5% of what is
    # left. Out of time means "not proven convex" and the model gets the full pass;
    # under ``deterministic`` it has no deadline.
    (
        "modeling/_presolve_apply.py",
        "return proven_convex_quick(reduced, deadline=time.perf_counter() + budget)",
        "residual",
    ),
    # #2895: the root LP rounds' share, 15% of what is left and at most 30 s. They stop on
    # their own when the LP stops rising; under ``deterministic`` they have no deadline.
    (
        "solvers/oa.py",
        "else time.perf_counter() + min(_ROOT_LP_SHARE * root_left, _ROOT_LP_CEILING_S)",
        "residual",
    ),
    # #2492: the heuristics-first phase's start worker (``_heur_worker``) receives
    # the phase's deadline for it as ``time.time()`` (perf_counter origins differ
    # between processes) and turns it back into a ``perf_counter`` deadline: the
    # parent's slice of the caller's ``time_limit``, answering "when does the child
    # stop?" -- ``contract``. The phase does not run under ``deterministic``.
    (
        "_heur_worker.py",
        'deadline = time.perf_counter() + (float(job["wall_deadline"]) - time.time())',
        "contract",
    ),
    # #2663: a ``gauss_newton="auto"`` continuous NLP that stalled is re-solved with
    # the exact Hessian only if at least the NLP's 0.1 s ``max_wall_time`` floor of
    # the caller's ``time_limit`` is left, so the retry cannot run past the deadline.
    # The retry gets all of what is left (the recursive ``_solve_continuous`` reads
    # ``time_limit - elapsed`` itself), never a carved slice -- ``contract``.
    (
        "solver.py",
        "return time_limit - (time.perf_counter() - t_start) >= _GN_AUTO_RETRY_MIN_TIME",
        "contract",
    ),
    # The #1654 coefficient-tightening rescue returns the primary unchanged when the
    # caller's ``time_limit`` is spent; this reads it before building the tightened
    # form rather than after, so the build does not run past the deadline. The
    # caller's own limit, answering "when do we stop?" -- ``contract``.
    (
        "solvers/lp_milp_highs.py",
        'if kw["time_limit"] is not None and float(kw["time_limit"]) - '
        "(time.monotonic() - t0) <= 0.0:",
        "contract",
    ),
    # #2441 step 0: the public ``discopt.heuristics`` functions turn the caller's
    # own ``time_limit=`` into a deadline (``_deadline``); every heuristic run
    # stops when it is spent -- the ``contract`` role, like #1616. Their
    # ``deterministic=True`` publishes ``SolverTuning(deterministic=True)`` for the
    # run, so the heuristics with #912 operation-count budgets use those.
    (
        "heuristics.py",
        "return time.perf_counter() + tl",
        "contract",
    ),
    # #2471: the early primal pass before ``solve_model`` gets ``min(5 s, 10% of the
    # limit)``, at most half of what is left, and stops its candidates and polish
    # there: the clock decides how much work it does. It runs before the solve
    # publishes ``deterministic``, so instead of a role-2 wrapper the pass does not
    # run at all under ``deterministic`` (``test_2471_early_primal``).
    (
        "modeling/core.py",
        "_ep_deadline = _time.perf_counter() + _ep_budget",
        "residual",
    ),
    # #2610: the same pass, with the same budget, where the Rust crate's search asks for a
    # first point. Off with the crate under ``deterministic`` (``_crate_declines``).
    (
        "solver.py",
        "deadline=time.perf_counter() + budget,",
        "residual",
    ),
    # #2723 (PR #2782): the primary's own deadline, fixed when its limit is sized
    # from the caller's ``time_limit``, so the scopes entered before ``solve_model``
    # are charged to it. The caller's limit, answering "when does the primary
    # stop?" -- ``contract``.
    (
        "modeling/core.py",
        "_primary_deadline = _time.perf_counter() + _primary_tl",
        "contract",
    ),
    # #2493: the early pass's last-resort MILP stops HiGHS at the pass's own
    # deadline (HiGHS times ``time_limit`` from object creation, hence the run time
    # added back). Same pass, same category: it does not run under
    # ``deterministic``.
    (
        "_early_primal.py",
        'h.setOptionValue("time_limit", max(1e-3, deadline - time.perf_counter() '
        "+ h.getRunTime()))",
        "residual",
    ),
    # #2490: the heuristics-first phase's convexity proof (``DISCOPT_HEUR_FIRST_CONVEX_SKIP``)
    # stops at ``_HEUR_FIRST_CONVEX_PROOF_S``. The clock decides only whether the
    # proof finishes, and an unfinished proof runs the phase as before; the phase
    # itself does not run under ``deterministic``.
    ("solver.py", "time.perf_counter() + _HEUR_FIRST_CONVEX_PROOF_S,", "residual"),
    # #2892: the open-factor pass's convexity proof (0.5 s) and LP bounds. Constant caps;
    # an unfinished step leaves the declared (wider, valid) bound. Under ``deterministic``
    # both run to the caller's own deadline instead.
    (
        "_relax/open_factor_bounds.py",
        "return deadline if deterministic else min(deadline, time.perf_counter() + seconds)",
        "residual",
    ),
    # #2892 ``DISCOPT_KERNEL_SUBLEVEL_KEEP``: a sublevel run that used at least half of the
    # time left is reported as the result, since the tree has too little left to redo it.
    # Decides which of two valid results is reported. Off under ``deterministic``.
    (
        "solver.py",
        "and time.perf_counter() - t_run > 0.5 * (t_start + float(time_limit) - t_run)",
        "residual",
    ),
    # #2892: when the separable epigraph's LP rounds and the master rounds stop: a
    # ``saturate_role2`` share of the time left, or the solve's own deadline under
    # ``deterministic``, where their round limits end them.
    ("solvers/oa.py", "return time.perf_counter() + left", "residual"),
    # #2421 ``DISCOPT_ROOT_PROBE_KEEP_ON_TIMEOUT``: a root McCormick probe that
    # spent its whole (#1153-saturated) grant with no verdict keeps the relaxer
    # instead of dropping it. The clock decides only whether the relaxer is
    # dropped on a timeout; before the flag the same timeout dropped it, so the
    # gate makes the bound source LESS machine-dependent (demo7 under load).
    (
        "solver.py",
        "and time.perf_counter() - _probe_t0 >= float(_probe_budget)",
        "residual",
    ),
    # #1624: the convex-route probe classifies under the caller's own deadline,
    # so classification stops when the caller's time_limit is spent -- the
    # ``contract`` role. The probe's work is bounded by its own budget, not this.
    (
        "solver.py",
        "model._solve_deadline = time.perf_counter() + float(time_limit)",
        "contract",
    ),
    # #1616 A-01: ``Model.convexity(time_limit=...)`` classifies under the caller's
    # own budget and, when it is spent, reports ``is_convex=None`` (unknown) --
    # never a verdict from a half-finished walk. ``contract`` role, like #1624.
    (
        "convexity_report.py",
        "deadline = None if time_limit is None else time.perf_counter() + float(time_limit)",
        "contract",
    ),
    # #2093: ``compute_iis(total_time_limit=...)`` filters under the caller's own
    # overall budget and, when it is spent, returns the subsystem it has with
    # ``complete=False`` (still proven infeasible) -- ``contract``, like #1616.
    (
        "infeasibility.py",
        "deadline = None if total_time_limit is None else time.perf_counter() + total_time_limit",
        "contract",
    ),
    # Checkpoint 0 of the matrix IIS engine: the presolve-free confirmation of
    # the base set stops at a share of the caller's own ``total_time_limit``
    # (saturated at a constant, #1153). The clock decides only whether an
    # anytime FALLBACK exists; the filter's work and the IIS it returns when it
    # completes do not depend on it. ``contract``, like the deadline above.
    (
        "_iis_milp.py",
        "base_stop = min(deadline, time.perf_counter() + base_budget)",
        "contract",
    ),
    # The oracle ladder's (order flag ``l``) set is a candidate, confirmed under
    # both presolve routes before use: the same saturated confirmation budget as
    # checkpoint 0 above. The clock decides only whether the candidate is used.
    (
        "_iis_milp.py",
        "stop_l = min(deadline, time.perf_counter() + base_budget)",
        "contract",
    ),
    # The SAT-candidate stage's share (#1153): ``_SAT_STAGE_FRACTION`` of the
    # caller's ``total_time_limit``, capped at ``_SAT_STAGE_CAP_S`` -- a fraction
    # and a constant-capped piece, so role 2 by this file's rule, and still
    # ``residual``: whether refinement finishes inside the share picks the IIS the
    # filter starts from. Newly *visible*, not new (#2318): it was
    # ``t_start + sat_budget``, whose clock read sat on another line where the
    # scanner could not see it. #2318 QUANTIZED its influence without removing it:
    # ``_binary_core`` used to keep a PARTLY refined core when the share ran out
    # (any subset, a function of machine speed); it now abandons a cut refinement
    # for the first core, so the clock picks only among three complete results
    # (none, the first core, the refined core), each fixed by conflict counts.
    # Pinned by ``test_iis_sat_candidate``'s
    # ``test_candidate_is_a_complete_result_wherever_the_clock_cuts``.
    # Not converted: the conflict budget alone does not bound time (PHP(10,9) ran
    # > 280 s inside it), which is why the share exists.
    (
        "_iis_milp.py",
        "sat_stop = time.perf_counter() + sat_budget",
        "residual",
    ),
    # The answer's post-pass (``_polish``) runs against the caller's own
    # ``total_time_limit``. Its add-one sweep (``_add_one``) is bounded by a probe
    # count (``_ADD_ONE_MAX_PROBES``), which fixes the moves it makes; the time
    # share (``_ADD_ONE_FRACTION`` of what is left) and the deadline only stop it,
    # and a sweep or confirmation they cut short is discarded whole, so the clock
    # decides whether the post-pass result exists, not which one. ``contract``.
    # (Certificate repair under the same deadline keeps the certificates found
    # before it; they change no element, only what is shown for one.)
    (
        "_iis_milp.py",
        "deadline = None if total_time_limit is None else t_start + float(total_time_limit)",
        "contract",
    ),
    # The same deadline in the grown-subset order (flag ``g``, ``_grown_iis``): the
    # caller's ``total_time_limit`` from the run's ``t_start``, whole. It reaches
    # ``_grown_iis`` through a forwarded ``t_start``, so the one-hop argument scan
    # missed it until the walk followed forwarded parameters (#2745 review).
    # ``contract``, like the deadline above.
    (
        "_iis_milp.py",
        "deadline = None if total is None else t_start + float(total)",
        "contract",
    ),
    # A post-pass run in a portfolio child process (``_polish_parallel``): the
    # parent's deadline translated onto the child's own clock. Same deadline as
    # the entry above; nothing is carved.
    (
        "_iis_milp.py",
        "deadline=time.perf_counter() + max(0.0, deadline_wall - time.time()),",
        "contract",
    ),
    # ``collect_partials``: the sequential post-pass of one collected partial
    # answer is capped at ``_PARTIAL_POLISH_S`` (the parallel path caps it the
    # same way, on the parent's wall clock, ``time.time() + cap``). A genuine
    # component-local budget: it decides whether a partial's post-pass result
    # exists (one cut short is discarded whole and the answer it started from
    # stands), never which elements a result keeps. Not converted: the post-pass
    # is HiGHS solves with no natural work metric across them. Measured on
    # MIPcc27 (3600 s): uncapped, enlight11 spent ~800 s on a 293-element partial
    # for nothing (865 s vs 64 s); the useful dingo partials took 11.7 s.
    (
        "_iis_milp.py",
        "deadline=min(deadline, time.perf_counter() + _PARTIAL_POLISH_S),",
        "residual",
    ),
    # The exact-reduction second route (``_Engine._reduced``) runs inside a
    # confirmation and takes the confirmation's own ``stop_at``; without one it
    # gets one probe's limit, exactly as a presolve-free solve would. The clock
    # decides only whether this route concludes; an inconclusive result falls
    # through to the other routes, so which elements are kept never depends on it.
    (
        "_iis_milp.py",
        "stop = time.perf_counter() + float(self.probe_tl) if stop_at is None else stop_at",
        "contract",
    ),
    # The MIPcc27 entry's checker-settings solve (``mipcc.checker_verdict``,
    # #2225): one ``time_limit`` shared by its two tolerance passes (1e-5, then
    # 1e-9, as the checker), each guarded by a wall-clock interrupt 1 s past
    # what is left (HiGHS overruns its own limit 7-10x on some solves). The
    # caller derives ``time_limit`` from the process hard stop
    # (``mipcc._checked_answer`` / ``_repair``: ``deadline = t0 + hard_stop - 5``).
    # This clock DOES decide which elements are reported, and that is the
    # competition's contract, not a work gate: the answer is already on disk before
    # the first solve. A solve that runs out is a "timeout", which predicts nothing;
    # the entry then writes the best subsystem the same solve did find infeasible in
    # the time left (``_Race``), else the whole model if that was, else the answer.
    (
        "mipcc.py",
        "stop = time.perf_counter() + float(time_limit)",
        "contract",
    ),
    (
        "mipcc.py",
        "guard_at = time.perf_counter() + float(left) + 1.0",
        "contract",
    ),
    (
        "_daemon_core.py",
        "if self.max_lifetime > 0 and time.monotonic() - started >= self.max_lifetime:",
        "contract",
    ),
    (
        "_daemon_core.py",
        "deadline = time.monotonic() + 1.0",
        "contract",
    ),
    (
        "_daemon_core.py",
        "deadline = time.monotonic() + wait",
        "contract",
    ),
    (
        "solver.py",
        # #2091: was ``_role2_horizon(...)``, which returns a duration under
        # ``deterministic`` and so made this absolute deadline already past.
        # #2892: ``seed_s`` is ``_NATIVE_SEED_HEURISTIC_S`` (12 s), or 3 s when a verified
        # point is already held (``DISCOPT_KERNEL_HELD_SEED``).
        "deadline = _role2_deadline_inf(time.perf_counter() + float(seed_s))",
        "residual",
    ),
    (
        "solver.py",
        "if time.perf_counter() - t_start > time_limit:",
        "contract",
    ),
    (
        "solver.py",
        "deadline = _role2_deadline((time.perf_counter() + budget) if budget else None)",
        "residual",
    ),
    # #2590: the MILP-route cycle-row separation (``DISCOPT_MILP_CYCLE_ROWS``, default
    # OFF) gets a share of what is left; routed through ``_role2_deadline``, so under
    # ``deterministic`` only its round/row caps and the role-1 wall bound it.
    (
        "solver.py",
        "_cyc_deadline = _role2_deadline(time.perf_counter() + _cyc_share)",
        "residual",
    ),
    # The #138 root-relaxation fallback's rule-2 stop. This was ``residual`` and is
    # now ``contract``, because the thing it spends changed: the fallback used to
    # receive a fresh ``_ROOT_FALLBACK_FLOOR_S`` grant handed out *past* an already
    # spent deadline, so the gate genuinely decided how much EXTRA work ran beyond
    # the caller's budget. It is now ``_ROOT_FALLBACK_RESERVE_S``, withheld from the
    # search up front and spent inside ``time_limit``, so the gate answers "have I
    # used up my slice of the caller's budget?" — the ``contract`` role by the
    # definition above. The grant is materialised once as an absolute deadline, which
    # ``_fb_stop`` and the two relaxation build deadlines all read instead of each
    # recomputing it.
    (
        "solver.py",
        "_fb_deadline = time.perf_counter() + max(0.0, float(time_limit))",
        "contract",
    ),
    (
        "solver.py",
        "deadline=_role2_deadline(time.perf_counter() + _per_budget_s),",
        "residual",
    ),
    (
        "solver.py",
        "deadline=_role2_deadline(time.perf_counter() + _dcb_budget),",
        "residual",
    ),
    (
        "solver.py",
        "model, deadline=_role2_deadline(time.perf_counter() + _nbt_budget_s)",
        "residual",
    ),
    (
        "solver.py",
        "deadline=_role2_deadline(time.perf_counter() + _obbt_budget),",
        "residual",
    ),
    (
        "solver.py",
        "time.perf_counter() + max(2.0, min(15.0, 0.2 * float(time_limit)))",
        "residual",
    ),
    # The #823/#993 GDP configuration constructor's slice: 15% of what is left,
    # capped at 15 s. Same shape as the entry above it — a capped fraction of the
    # caller's remaining budget, spent by a root component that decides how many
    # fixed-integer sub-NLPs get solved — so it takes the same category. It is not
    # ``contract``: never exceeding ``outer_deadline`` makes it *sound*, but the
    # number of configuration plans it gets through is still set by machine speed.
    # Found only once this scanner learned to follow a clock read through an
    # argument (see ``_scan_via_argument``); it was invisible for its whole life.
    (
        "solver.py",
        "return now + min(remaining, share)",
        "residual",
    ),
    # #1775 G6.2, ``DISCOPT_GDP_CONFIG_DEFER`` (default ON since its §5 panel): not a
    # new budget but the entry above split in two -- 1.5 s at the root, the rest held back and
    # spent once the search has run that long. The held-back call's trigger is the
    # clock, so it takes the same category. Under ``deterministic`` the split is
    # off (``_gdp_config_defer_enabled``), so that mode is unchanged by the flag.
    (
        "solver.py",
        '"ready_at": now + rest,',
        "residual",
    ),
    # #1940, ``DISCOPT_IPX_RACE`` (default ON since its §5 panel, performance-plan
    # §82): the integer-bilinear lift race. Whether it runs at all is this check on
    # the time left, and the two 5 s slices it then spends (``_ipx_lift_race``'s
    # ``min(_IPX_RACE_SLICE_S, _remaining())``, a capped piece of what is left that
    # the carved-slice scanner cannot see through the helper) decide which exact
    # formulation gets the rest of the budget -- so the route is set by machine
    # speed, which is what ``residual`` means. Both formulations are exact, so the
    # answer cannot change, only which tree finds it. Off under ``deterministic``,
    # where the legacy rule (always lift) is kept.
    (
        "solver.py",
        "and float(time_limit) - (time.perf_counter() - _solve_t0) >= _IPX_RACE_MIN_LIMIT_S",
        "residual",
    ),
    (
        "solver.py",
        "deadline=_role2_deadline(time.perf_counter() + _pc_budget),",
        "residual",
    ),
    (
        "solver.py",
        "deadline=_role2_deadline(time.perf_counter() + _rf_budget),",
        "residual",
    ),
    (
        "solver.py",
        "if not _root_incumbent and (time.perf_counter() - t_start) < time_limit:",
        "contract",
    ),
    (
        "solver.py",
        "deadline=_role2_deadline(time.perf_counter() + budget),",
        "residual",
    ),
    (
        "decomposition/lagrangian/node_bounder.py",
        "if time.perf_counter() - t0 > time_budget:",
        "residual",
    ),
    (
        "solvers/_root_cuts.py",
        "if _time.perf_counter() - t0 > time_budget_s:",
        "residual",
    ),
    (
        "solvers/amp.py",
        "local_deadline = time.perf_counter() + time_limit if time_limit is not None else None",
        "contract",
    ),
    (
        "solvers/amp.py",
        "deadline = time.perf_counter() + total_time_limit",
        "contract",
    ),
    (
        "solvers/amp.py",
        "deadline = time.perf_counter() + total_budget",
        "residual",
    ),
    (
        "solvers/amp.py",
        "deadline=time.perf_counter() + remaining,",
        "contract",
    ),
    (
        "solvers/amp.py",
        "model, flat_lb, flat_ub, deadline=time.perf_counter() + _nbt_budget_s",
        "residual",
    ),
    (
        "solvers/milp_simplex.py",
        "_deadline = None if time_limit is None else time.perf_counter() + max(0.0, time_limit)",
        "contract",
    ),
    # #2223: the lazy master's restart loop stops restarting once the caller's own
    # ``time_limit`` is spent and reports a limit -- ``contract``. How much work each
    # tree does is decided by the restart count K and the node-cut cap, not the clock.
    (
        "solvers/milp_simplex.py",
        "out_of_time = time_limit is not None and (time.perf_counter() - t_start) >= float(",
        "contract",
    ),
    (
        "solvers/mip_nlp_rootsearch.py",
        "deadline = None if time_limit is None else time.perf_counter() + "
        "max(0.0, float(time_limit))",
        "contract",
    ),
    (
        "solvers/oa.py",
        "if time.perf_counter() - t_start >= time_limit:",
        "contract",
    ),
    (
        # #2432: the LP/NLP-BB master-point primal phase stops at the earlier of the
        # caller's wall and 40% of ``time_limit`` from its start. A new gate, recorded
        # rather than converted: each round's plain-MILP node budget doubles when it
        # finds no point (1,000, 2,000, 4,000, ... up to 12 rounds), so the round count
        # does not bound the work and no single work metric spans the rounds' MILP
        # solves and fixed NLPs. Converting it would change which rounds run, which is
        # bound-changing and needs its own section-5 panel. The trigger that arms the
        # phase is a node count (1,000), not a clock.
        "solvers/oa.py",
        "time.perf_counter() + _MASTER_PRIMAL_SHARE * float(time_limit),",
        "residual",
    ),
    (
        # #2881: the same #2432 phase run as the #2470 HiGHS phase's fallback, for up to
        # 40% of what is left after it. Recorded for the reason above: no work metric
        # spans the rounds' MILPs and the fixed NLPs. Off under ``deterministic``, with
        # the HiGHS phase it follows.
        "solvers/oa.py",
        "deadline=time.perf_counter() + share * float(time_limit),",
        "residual",
    ),
    (
        # #2470: the LP/NLP-BB HiGHS primal phase (``DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE``,
        # default ON since its section-5 panel) fires at the first check-in after 20% of
        # ``time_limit`` and runs the HiGHS lazy master for 20% of what is left. Recorded
        # rather than converted: the phase is HiGHS's tree plus the route's fixed NLPs,
        # and no work metric spans both; a node trigger would be the in-house tree's
        # nodes, which run at 150-900/s across the population it serves. Off under
        # ``deterministic``, where the #2432 phase (node-count trigger) runs instead.
        "solvers/oa.py",
        "if time.perf_counter() - t_start >= _HIGHS_PRIMAL_PHASE_TRIGGER_SHARE * float(",
        "residual",
    ),
    (
        # #2721: when that phase is not armed (no ``highspy``, or the phase opted out),
        # ``DISCOPT_LP_NLP_BB_LATE_RESTART_GATE`` stops the lazy master's #2223
        # restarts at the check-in where the armed phase would have fired, the first
        # after 20% of ``time_limit``. A residual for the same reason as the trigger it
        # mirrors: the alternative node trigger runs at 150-900 nodes/s across the
        # population. Off
        # under ``deterministic``, where restarts stay capped by count only.
        "solvers/oa.py",
        "if time.perf_counter() - t_start >= _HIGHS_PRIMAL_PHASE_TRIGGER_SHARE * gate_limit:",
        "residual",
    ),
    (
        # #2470: the same phase's stop: the HiGHS lazy master is abandoned (no #1634
        # cross-solve) once its budget is spent. Off under ``deterministic``.
        "solvers/oa.py",
        'return "abandon" if time.perf_counter() - t0 >= budget else False',
        "residual",
    ),
    (
        "solvers/oa.py",
        # The single-tree master's check-in claims the wall -- except at the
        # post-loop ``context="final"`` look, which only observes a certificate
        # the master has already reached and must not claim anything.
        "if not is_final and (time.perf_counter() - t_start) >= float(time_limit):",
        "contract",
    ),
    (
        # The single-tree driver asks whether the wall or the termination hook is
        # what stopped it, so the exit status can name the right reason. Reads the
        # caller's own ``time_limit``; decides nothing about how much work to do.
        "solvers/oa.py",
        "hook is not None and (time.perf_counter() - t_start) < float(time_limit)",
        "contract",
    ),
    (
        "_relax/deadline.py",
        "_deadline_monotonic = time.monotonic() + max(0.0, float(seconds_from_now))",
        "contract",
    ),
    (
        "_relax/lp_spatial_bb.py",
        "deadline=time.perf_counter() + _obbt_budget,",
        "residual",
    ),
    (
        "_relax/lp_spatial_bb.py",
        "if (time.perf_counter() - t0) >= time_limit:",
        "contract",
    ),
    (
        "_relax/mccormick_lp.py",
        # #1520: one line since the enclosing ``try`` was removed and the
        # conditional re-flowed; still suppressed by ``_tuning().deterministic``.
        "None if _tuning().deterministic else time.perf_counter() + _INTEGER_RATIO_DIVE_BUDGET_S",
        "residual",
    ),
    (
        "_relax/mccormick_lp.py",
        "_deadline = None if time_limit is None else time.perf_counter() + time_limit",
        "contract",
    ),
    # #1009's sibling of the line above, and the same category for the same
    # reason: it spends the caller's own ``time_limit``, answering "when do we
    # stop?", never "how much work do we do?". It exists separately only because
    # the node-wide anchor above is taken *after* the cold build, by which point
    # the incremental fast path has already returned — which is how that path
    # came to issue its LPs unbudgeted.
    (
        "_relax/mccormick_lp.py",
        "_fast_deadline = None if time_limit is None else time.perf_counter() + time_limit",
        "contract",
    ),
    (
        "_relax/mccormick_lp.py",
        "and (time.perf_counter() - _psd_t0) > _gate_budget * _base_solve_wall",
        "residual",
    ),
    (
        "_relax/obbt.py",
        "deadline = time.perf_counter() + total_time_limit "
        "if total_time_limit is not None else None",
        "contract",
    ),
    # These three read the clock through ``primal_heuristics._now()`` since #950
    # (one seam, monkeypatchable, so a deadline-edge test pins the schedule it
    # means to test instead of racing the machine). Same three gates, same
    # categories — only the spelling of the clock read changed.
    (
        "_relax/primal_heuristics.py",
        "_wall = _now() + max(0.0, time_budget)",
        "legacy",
    ),
    (
        "_relax/primal_heuristics.py",
        "slice_deadline = _now() + max(0.0, float(submip_time_limit))",
        "contract",
    ),
    (
        "_relax/primal_heuristics.py",
        "t_end = _now() + max(0.0, float(time_budget))",
        "legacy",
    ),
    # #2431: with ``bound_refutation`` (the native kernel seed's calls only),
    # ``subnlp``'s ``time_budget`` -- the caller's slice -- bounds the node-FBBT
    # refutation as well as the NLP it already capped (that pass alone ran 13 s
    # inside a 3 s slice in the seed). The clock answers "when does this stage
    # stop", over the caller's own value.
    # #2491: in the heuristics-first phase the same deadline is taken from the
    # call's entry time (``_t_entry``), a quarter of the caller's slice for the
    # refutation; the scanner sees no clock read in that expression any more.
    # Gates added by #2491's first-point work. None of them runs under
    # ``deterministic`` work budgets: the heuristics-first phase is not armed there
    # (``Model.solve`` skips it), and ``lp_dive`` runs only after it.
    # ``lp_dive``'s refuter stops at its share of what the dive has left -- the
    # caller's deadline split between steering and refutation.
    (
        "_lp_dive.py",
        "time.perf_counter() + refute_share * max(left, 0.0),",
        "contract",
    ),
    # #2595: the dive's primal-only OBBT presolve stops at a quarter of the OBBT
    # round's time left (its slice is recorded in ``KNOWN_SLICES``). It is
    # all-or-nothing: past that deadline it returns None and the round probes the
    # unreduced LP, whose column minima and maxima are the same. "When to stop", not
    # how much it reduces; the dive is not armed under ``deterministic``.
    (
        "_lp_dive.py",
        "budget = time.perf_counter() + 0.25 * max(0.0, deadline - time.perf_counter())",
        "contract",
    ),
    # #2595: the process dive's child receives the dive's deadline as ``time.time()``
    # (perf_counter origins differ between processes) and turns it back into a
    # ``perf_counter`` deadline, as the start worker does above: when the child stops.
    # Since #2770 the child is ``_heur_worker``'s ``"lp_dive"`` job.
    (
        "_heur_worker.py",
        'deadline = time.perf_counter() + max(0.0, job["wall_deadline"] - time.time())',
        "contract",
    ),
    # ``oa_rounding``: each round's MILP stops at 0.4 of the heuristic's time left,
    # the rest kept for the round's completion NLP: the caller's own deadline split
    # between its two stages, as ``linear_rounding`` splits it -- "when to stop".
    (
        "_relax/primal_heuristics.py",
        "milp_deadline = None if left is None else _now() + 0.4 * left",
        "contract",
    ),
    # #2894: the relaxation MILP inside the kernel's tree. Its hook and
    # the local solves in it end with the solve's own ``time_limit``; how much a local
    # solve does is a pivot count (``_SLP_MAX_PIVOTS``). Off under ``deterministic``.
    (
        "solver.py",
        'time.perf_counter() + float(solve_kwargs["time_limit_s"]),',
        "contract",
    ),
    (
        "solvers/piecewise_milp.py",
        "stop = time.perf_counter() + time_limit",
        "contract",
    ),
    # Each phase heuristic's own deadline: its cap, within the phase's deadline, less
    # the time kept back for verifying its point (#2723: twice one measured
    # ``verify_point``), so the call returns inside its cap.
    (
        "solver.py",
        "h_deadline = min(deadline - reserve, time.perf_counter() + cap)",
        "contract",
    ),
    # #2668: ``_heur_first_slot_end`` -- when the phase's slot (first pass plus its
    # extension, both fixed fractions of the caller's ``time_limit``) ends, so the
    # solve stops waiting for the concurrent LP dive by the slot time the phase left
    # unused. The phase's own budget, re-derived; it decides when to stop waiting,
    # not how much work any heuristic does. Neither the phase nor the dive is armed
    # under ``deterministic``.
    ("solver.py", "end = t0 + budget", "contract"),
    # The completion stop (``DISCOPT_HEUR_FIRST_COMPLETION``): an NLP may stop at a
    # feasible iterate only after ``after_s``, so a cheap solve still converges.
    # Decides when to stop, over an iterate already found.
    (
        "solvers/_nlp_feasible_stop.py",
        "self._not_before = time.perf_counter() + float(after_s)",
        "contract",
    ),
    # #2770: ``solver_tuning.phase_completion_deadline`` -- inside the heuristics-first
    # phase, each LP-pump completion sub-NLP stops at the pump's own per-completion cap
    # (``_SUBNLP_MAX_S``, at most ``_HEUR_FIRST_COMPLETION_CAP_S``), which the phase's
    # ``deterministic=True`` call had swapped for the heuristic's whole remainder
    # (#2120). It narrows ``ROLE1_DEADLINE`` and never widens it. The same contract as
    # the phase heuristic's own ``h_deadline`` above, one level down: a slice of the
    # phase's slot (a fixed fraction of the caller's ``time_limit``), and only the phase
    # sets it, which is not armed under the solve's ``deterministic``, so a
    # deterministic solve keeps #2120's contract.
    (
        "solver_tuning.py",
        "until = time.perf_counter() + max(0.0, c)",
        "contract",
    ),
    # #2441 item 3: the nonconvex pump's in-solve entry stops at the caller's slice
    # (``_fp_budget`` in the native seed, ``_role2_budget``-wrapped at its origin;
    # under ``deterministic`` that is the root's remaining time, not ``None``, and
    # the work is bounded by counts: ``MAX_ITERATIONS`` and the projection node cap).
    (
        "_relax/nonconvex_pump.py",
        "stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))",
        "contract",
    ),
    # #2441 item 4: the NLP dive's in-solve entry, the same contract as the pump's
    # (``_nd_budget`` in the native seed, ``_role2_budget``-wrapped; the work is
    # bounded by counts too: SCIP's NLP iteration budget and depth rule).
    (
        "_relax/nlp_diving.py",
        "stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))",
        "contract",
    ),
    # #2441 item 7: GINS's rolling horizon inside one in-tree LNS call stops at the
    # caller's per-call slice (``_NATIVE_LNS_CALL_MAX_S`` / ``_TREE_LNS_CALL_MAX_S``,
    # ``_role2_budget``-wrapped at the host; under ``deterministic`` the role-1
    # remainder). The work is bounded by SCIP's node budgets and the horizon's
    # coverage limit.
    (
        "_relax/lns.py",
        "t_end = time.perf_counter() + tl",
        "contract",
    ),
    # #2441 item 5: the MPEC heuristic's in-solve entry, the same contract (``_mp_budget``
    # in the native seed, ``_role2_budget``-wrapped; the work is bounded by counts too:
    # SCIP's iteration cap and NLP cost budget).
    (
        "_relax/mpec_heuristic.py",
        "stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))",
        "contract",
    ),
    # #2441 item 6: the consensus multistart's in-solve entry, the same contract
    # (``_cm_budget`` in the native seed, ``_role2_budget``-wrapped; the work is
    # bounded by counts too: SCIP's 100 points, 300 steps, gradient-cost limit 5e6
    # and at most 3 sub-NLPs).
    (
        "_relax/consensus_multistart.py",
        "stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))",
        "contract",
    ),
    (
        "_relax/root_reduce.py",
        "obbt_deadline = None if obbt_budget is None else time.perf_counter() + obbt_budget",
        "residual",
    ),
    (
        "_relax/presolve/orchestrator.py",
        "if time_limit_ms > 0 and (time.monotonic() - started) * 1000.0 >= time_limit_ms:",
        "contract",
    ),
    (
        "_relax/convexity/signomial_global.py",
        "return time_limit is not None and time.perf_counter() - t0 > time_limit",
        "contract",
    ),
    (
        # Whether a front's solve was cut short by ``total_time_limit``, which it was
        # given all that was left of.
        "mo/utils.py",
        "if not result.gap_certified and time.perf_counter() - t0 >= left:",
        "contract",
    ),
    (
        # An engine that would start with nothing left of the caller's limit does not.
        "solver.py",
        "if time_limit is not None and time.perf_counter() - t_start >= time_limit:",
        "contract",
    ),
    # #1926: the post-NLP dual refit (``_duals_against_declared_box``) may not START
    # past the solve's own deadline -- the caller's ``time_limit``, whole. It
    # decides when to stop, never how much work a refit does (that is capped by
    # operation counts, ``_dual_recovery.REFIT_LSMR_MAXITER``).
    ("solver.py", "deadline=t_start + time_limit,", "contract"),
    # The batched node NLP wave ends by the caller's remaining budget, whole: the
    # ``max_wall_time`` it is handed IS what is left of ``time_limit``. It decides
    # when to stop starting instances, never how much work one does (post-#1929
    # sweep: ``catmix800``'s wave ran 3 s past a 60 s limit).
    ("solver.py", "_batch_deadline = time.perf_counter() + caller_limit", "contract"),
    # #1775 G4.1: LOA's OA-cut convexity certification gets half of what is left.
    # Unbounded it ran > 100 s on ``kaibel``; given the caller's whole budget it
    # would leave the master nothing. Bound-changing (an unreached row gets no
    # cut), so it is wrapped in ``_role2_deadline`` like the #1116 eleven.
    (
        "gdp/algorithms/loa.py",
        "None if math.isinf(left) else time.perf_counter() + 0.5 * left",
        "residual",
    ),
)

_KNOWN_KEYS = {(p, s) for p, s, _ in KNOWN}
_CATEGORY = {(p, s): c for p, s, c in KNOWN}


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


@pytest.mark.unit
def test_no_unrecorded_wall_clock_work_gate():
    """A new component-local wall budget must be converted or justified."""
    found = _scan()
    assert found, "the scanner matched nothing — it has stopped working (rule 6)"
    new = sorted(found - _KNOWN_KEYS)
    assert not new, (
        "unrecorded wall-clock work gate(s) — #912.\n"
        "A clock may decide WHEN TO STOP (the caller's time_limit); it must not\n"
        "decide HOW MUCH WORK to do, or the search tree becomes a function of\n"
        "machine speed. Either bound this loop with a deterministic operation\n"
        "count (see discopt._work_budget.WorkBudget and integer_local_search),\n"
        "or add it to KNOWN in this file with a category.\n\n"
        + "\n".join(f"  {p}: {s}" for p, s in new)
    )


@pytest.mark.unit
def test_recorded_gates_still_exist():
    """The ratchet must not rot: an entry whose line is gone is stale bookkeeping
    that hides the fact the inventory is no longer an inventory."""
    stale = sorted(_KNOWN_KEYS - _scan())
    assert not stale, "KNOWN lists gate(s) that no longer exist — remove them:\n" + "\n".join(
        f"  {p}: {s}" for p, s in stale
    )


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
def test_the_converted_layer_stays_converted():
    """The primal-heuristic extent gates #912 converted must stay converted: the
    only wall budgets left in that module are the documented legacy arms and the
    caller's own slice."""
    offenders = sorted(
        (p, s)
        for (p, s), c in _CATEGORY.items()
        if p == "_relax/primal_heuristics.py" and c == "residual"
    )
    assert not offenders, (
        "a converted primal heuristic grew a component-local wall budget again:\n"
        + "\n".join(f"  {p}: {s}" for p, s in offenders)
    )


@pytest.mark.unit
def test_residual_count_is_visible():
    """Publish the residual count so shrinking it is a visible, reviewable act
    rather than a silent one."""
    residual = sorted(k for k, c in _CATEGORY.items() if c == "residual")
    # 20 -> 19: the #138 fallback's rule-2 stop was reclassified ``residual`` ->
    # ``contract`` when its grant became a pre-deadline reserve rather than a
    # post-deadline hand-out. Not a conversion to a deterministic budget — a change
    # in what the gate spends. See the comment on its KNOWN entry.
    # 19 -> 20: ``_gdp_config_deadline`` — not a new gate, a newly *visible* one.
    # It predates this bump; the scanner could not see it until it learned to
    # follow a clock read through a function argument (#993).
    # 20 -> 20 across #1116: eleven entries changed spelling when their gate was
    # routed through ``solver._role2_*``, but a wrap is not a conversion — the
    # flag is default-off, so with it off the gate still decides how much work
    # runs. Pinned separately by ``test_1116_wrapped_gates_stay_wrapped``.
    # 20 -> 21: LOA's convexity-certification slice (#1775 G4.1), wrapped in
    # ``_role2_deadline`` from the start; see its KNOWN entry.
    # 21 -> 22: ``DISCOPT_GDP_CONFIG_DEFER``'s held-back call (#1775 G6.2). Not a new
    # budget: the GDP-config constructor's grant split in two (default ON since its
    # §5 panel), and off under ``deterministic``; see its KNOWN entry.
    # 22 -> 23: the #1940 lift race (``DISCOPT_IPX_RACE``, default ON since its §5
    # panel). A wall-clock observation by design -- it races two exact formulations
    # because no structural predictor survived -- and off under ``deterministic``;
    # see its KNOWN entry.
    # 23 -> 24: the IIS SAT-candidate stage's share (#2318). Like
    # ``_gdp_config_deadline`` at 19 -> 20, not a new gate, a newly *visible* one:
    # it was ``t_start + sat_budget``, which the scanner could not see. #2318
    # quantized it (a cut refinement is abandoned, not kept half-built) but the
    # clock still picks which complete result the stage yields; see its KNOWN entry.
    # 24 -> 25: the cap on one collected partial's post-pass (``_PARTIAL_POLISH_S``,
    # #2385). A new gate, recorded rather than converted: the post-pass is HiGHS
    # solves with no work metric that spans them, and the cap only decides whether
    # a partial's result exists (one cut short is discarded whole). Uncapped, it
    # cost enlight11 ~800 s for nothing; see its KNOWN entry.
    # 25 -> 26: the #2421 root-probe timeout verdict (``DISCOPT_ROOT_PROBE_KEEP_ON_TIMEOUT``).
    # Not a new budget: the probe's grant already existed and a timeout already dropped
    # the relaxer; the gate now keeps it on a timeout instead. See its KNOWN entry.
    # 26 -> 27: the #2432 master-point primal phase's 40% share
    # (``DISCOPT_LP_NLP_BB_MASTER_PRIMAL``, default ON since its section-5 panel). Its
    # per-round node budget doubles, so no count bounds the phase; see its KNOWN entry.
    # 27 -> 28: the #2471 early primal pass's budget (``heuristics={"early_primal":
    # ...}``, default ON since its section-5 panel). Its candidates are count-bounded
    # but its sub-NLP polish runs to the clock, and it runs before ``deterministic``
    # is published, so it is skipped under ``deterministic``; see its KNOWN entry.
    # 28 -> 30: the #2470 HiGHS primal phase's trigger and stop
    # (``DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE``, default ON since its section-5 panel).
    # No work metric spans HiGHS's tree and the fixed NLPs; off under ``deterministic``.
    # 30 -> 31: the #2493 last-resort MILP in the early primal pass. Not a new budget:
    # the pass's 27 -> 28 grant split in two (the MILP stops at 75% of what is left,
    # the polish after it takes the rest). HiGHS has no work limit that spans its
    # tree, and the pass is skipped under ``deterministic``; see its KNOWN entry.
    # 31 -> 32: the #2490 convexity proof that lets the heuristics-first phase skip a
    # proven-convex model. The proof's syntactic walk and per-row PSD tests have no
    # shared work metric; the cap only decides whether a skip happens, and the phase
    # it gates is skipped under ``deterministic``; see its KNOWN entry.
    # 32 -> 33: the #2590 MILP-route cycle-row separation's share of what is left
    # (``DISCOPT_MILP_CYCLE_ROWS``, default OFF, a documented opt-in). Its rounds and
    # rows are count-capped; the share only stops an LP too slow to finish in time
    # (faclay), and under ``deterministic`` it gives way to the role-1 wall
    # (``_role2_deadline``); see its KNOWN entry.
    # 33 -> 34: the #2721 late-restart gate (``DISCOPT_LP_NLP_BB_LATE_RESTART_GATE``),
    # the #2470 phase's trigger without the phase: it closes the lazy master's #2223
    # restarts where the phase would have. Off under ``deterministic``; see its KNOWN
    # entry.
    # 34 -> 35: the #2432 phase as the #2470 phase's fallback (#2881), a share of what
    # is left after it. Off under ``deterministic``; see its KNOWN entry.
    # 36 -> 37: the presolve route's convexity check (#2895); a walk cut short is a "no".
    # 37 -> 40: three #2892 gates, off or on the caller's own clock under
    # ``deterministic``. The open-factor pass's convexity proof and LPs (as at 31 -> 32,
    # they have no shared work metric, and an unfinished step keeps the declared bound);
    # the stop of the separable epigraph's LP and master rounds, which are count-capped;
    # and the test that reports an uncertified kernel run which used most of the time.
    # See KNOWN.
    # 40 -> 41: the #2471 pass again (27 -> 28), asked for by the Rust crate's search
    # (#2610) in place of the call before ``solve_model``, not beside it. The crate is not
    # used under ``deterministic``; see its KNOWN entry.
    # 41 -> 40: the front solvers' ``total_time_limit`` is the caller's limit. Their clock
    # sized nothing: it was only read between solves, and now ends the running one.
    assert len(residual) == 40, (
        f"the #912 residual inventory changed ({len(residual)} entries, expected 40). "
        "If you converted one, drop it from KNOWN and lower this number; if you added "
        "one, convert it instead. This count is a deliberate resting point, not a "
        "backlog — see the module docstring for the evidence and the condition that "
        "would justify shrinking it.\n" + "\n".join(f"  {p}: {s}" for p, s in residual)
    )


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
    assert len(residual) == 11, (
        f"the carved-slice residual inventory changed ({len(residual)} entries, "
        "expected 11). If you routed one through _role2_*, drop it from "
        "KNOWN_SLICES and lower this number; if you added one, route it "
        "instead.\n" + "\n".join(f"  {p}: {s}" for p, s in residual)
    )


@pytest.mark.unit
def test_1116_wrapped_gates_stay_wrapped():
    """The gates #1116 made flag-suppressible must not quietly lose the wrapper.

    Unwrapping one is invisible to the two ratchets above — the line text would
    change, the author would re-record it, and both tests would pass while
    ``deterministic=True`` silently stopped covering that site. So the count is
    pinned here.

    Suppression is read from the *source window* around each recorded gate rather
    than from the recorded text, because two of the eleven do not show it on their
    own line: ``mccormick_lp``'s integer-ratio dive is guarded by a bare
    ``_tuning().deterministic`` conditional (the budget is a loop condition, not an
    argument), and the continuous-multistart gate carries its ``_role2_horizon(``
    on the line above after formatting. A record-text check would have scored those
    two as unwrapped and, worse, would keep scoring them by their spelling.

    Lowering the count means a gate left the role-2 class (converted to a
    deterministic budget, or reclassified ``contract``); raising it means another
    was brought in, which is the direction this is meant to encourage.
    """
    marks = ("_role2_", "_tuning().deterministic")
    wrapped = []
    checked = 0
    for path, line in sorted(_KNOWN_KEYS):
        lines = (_PKG / path).read_text().splitlines()
        hits = [i for i, raw in enumerate(lines) if raw.strip() == line]
        # A KNOWN line that matches nothing is ``test_recorded_gates_still_exist``'s
        # business, not this one — except for the multi-line records, which are
        # stored implicitly concatenated and never match a single source line.
        if not hits:
            continue
        checked += 1
        for i in hits:
            window = "\n".join(lines[max(0, i - 2) : i + 2])
            if any(m in window for m in marks):
                wrapped.append((path, line))
                break

    assert checked >= len(_KNOWN_KEYS) - 3, (
        f"only {checked} of {len(_KNOWN_KEYS)} recorded gates were located in source "
        "— this probe has stopped measuring (rule 6)"
    )
    # 11 -> 12: LOA's convexity-certification slice (#1775 G4.1).
    # 12 -> 13: the #2590 MILP-route cycle-row separation (``DISCOPT_MILP_CYCLE_ROWS``).
    # 13 -> 14: the #2892 test that keeps an uncertified kernel run's result.
    assert len(wrapped) == 14, (
        f"the #1116 role-2 suppression count changed ({len(wrapped)} gates, expected 14).\n"
        + "\n".join(f"  {p}: {s}" for p, s in sorted(wrapped))
    )
    for path, line in wrapped:
        assert _CATEGORY[(path, line)] == "residual", (
            f"{path}: a role-2-suppressed gate is by construction role 2 — {line}"
        )
