"""#1456: the enforced inventory of pre-solve passes that nothing bounds.

The defect, and why it is a third thing
---------------------------------------

A ``time_limit`` cannot reach a pass that runs *before* branch and bound starts.
``solve_model`` runs a long sequence of optional structure detection and
reformulation passes first, and a pass with no bound of its own runs to
completion however long that takes. Measured: ``johnall`` returned **44+ minutes**
after being given ``time_limit=20``, having never explored a node.

#912 established the discipline for this layer, and named two roles for a clock:

===== ============================================== ==========================
role   what decides how much work runs                status
===== ============================================== ==========================
1      the caller's ``time_limit`` — *when to stop*   correct by contract
2      a component-local **clock** — *how much work*  #912: converted, or
                                                      recorded in
                                                      ``test_912_wall_budget_inventory.py``
**3**  **nothing at all**                             **this file**
===== ============================================== ==========================

Role 3 is strictly worse than role 2: a role-2 gate at least terminates.

A work count *and* a deadline — which clock goes where
------------------------------------------------------

**Retraction (CLAUDE.md §11).** An earlier revision of this docstring said
#1456's deadline "prescription was retracted (see the issue's second revision)".
That was wrong and is withdrawn here: #1456's "what done means" asks for a
deadline in items 1–3, and the issue has no such revision. The deadline shipped
(``_relax/presolve_deadline.py``); the alternative that sentence was written to
defend — a deterministic node *allowance*, predicting pre-solve cost from DAG
size — was built and then falsified, because the pathological instances are the
*small* ones (``johnall`` 5,432 nodes / 44 min against ``glider400`` 38,087
nodes / 28.4 s), so it was deleted.

What survives is the distinction that objection was groping for, which is about
*where* a clock is read and not whether one may exist:

*A clock that truncates a traversal and keeps the half-built result* decides how
much structure that pass recognises — so the same model on a busy machine gets a
different relaxation and a different node count, from an intermediate state
nothing downstream was written against. That is #912's role 2 and it stays out of
this region. The sibling pass says so in as many words:
``dependent_vars.find_functionally_dependent_names`` carries ``_SCAN_WORK_BUDGET``,
an operation count, because *"bounding it with a clock would make the search tree
a function of machine speed, the exact defect #912 exists to prevent"*.
``discopt._work_budget.WorkBudget`` is the shared primitive #912 built for it.

*A clock that selects between the pass's own two documented outcomes* is a
different thing, and it is what #1456 ships in two places:

- ``PresolveDeadline.afford`` decides whether an optional pass may *start* — the
  gate this file's own module already applies to the later root-setup phases
  (``_deadline_exhausted``, #654).
- ``PresolveDeadline.abandon_hook`` is read once per constraint *inside* a
  running pass and, when it fires, the pass drops everything it has built and
  returns the model it was handed.

Both can only fire once the caller's entire ``time_limit`` is already spent,
which is exactly the state in which the ungated alternative does not terminate at
all; both are inert wherever the budget is ample — every instance on which §5's
bound-neutral regime can be run — and where they fire, the arm they would be
compared against has no answer to compare. Neither can produce a third state: the
outcome is "rewritten" or "unchanged", and the unchanged one is what the pass
already returns when it finds nothing.

The second was added because the first was measured to be insufficient, not for
symmetry. ``truck`` at ``time_limit=10`` was profiled consulting the entry gate
for ``factorable`` at t+0.60 s and not again until **t+81.52 s**.

Neither bounds the other and neither bounds this file: a leaf budget bounds ONE
iteration, the deadline bounds the pass and the AGGREGATE, and the inventory
below is what keeps a newly added pass from reopening the class.

What this file does
-------------------

Leaf-fixing is what #1456 itself calls whack-a-mole. #1455 and #1458 bound the
three *measured* leaves (``johnall``, ``hadamard_9``, ``glider400``) and that
still left the class open — measured, not assumed: four optional structure
passes in this region contain **zero** occurrences of ``budget``, ``BUDGET``,
``WorkCounter``, ``WorkBudget`` or ``deadline``.

So: :func:`_scan` parses ``solver.py``, finds ``solve_model``, derives the end of
the pre-solve region as the first call into a terminal solve route, and collects
every ``discopt`` function called before it. :data:`INVENTORY` must list exactly
that set, each row carrying a category. A newly added unbounded pre-solve pass
fails :func:`test_no_unrecorded_presolve_pass` — which is the whole point, because
the alternative way to discover one is a user waiting 44 minutes for a 20-second
solve.

Categories
----------

``terminal``
    This callee **is** the solve. It receives ``time_limit`` and answers "when do
    we stop" — role 1, correct by definition, deliberately not bounded here.
``bounded``
    Carries a deterministic work budget. The row names the symbol, and
    :func:`test_bounded_rows_name_a_live_budget` imports the module and asserts it
    still exists — so deleting a budget breaks this file rather than going quiet.
``wall``
    Carries a wall-clock gate. Not role 3, so not this issue's business; it is
    role 2 and belongs to the #912 inventory, which is where it is recorded.
    Listed here only so the row is accounted for.
``trivial``
    Cost is linear (or near-linear) in model size by construction — no symbolic
    expansion, no per-node eigenproblem, no unmemoized DAG re-walk. A model big
    enough to make one of these slow is a model too big to build. Cache clears,
    predicate reads, and one-pass rewrites live here.
``residual``
    A genuine role-3 pass: it does real structural work and nothing bounds it.
    **This is a backlog, not a resting point** — the opposite of #912's
    ``residual``, which records a decision. :func:`test_residual_count_is_visible`
    publishes the count so that shrinking it is a visible act.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SOLVER = Path(__file__).resolve().parents[1] / "discopt" / "solver.py"

# The first call to one of these ends the pre-solve region: they ARE the solve
# and they receive ``time_limit``. Derived rather than hardcoded as a line
# number so the region tracks edits to ``solve_model`` instead of silently
# drifting to cover the wrong code.
_TERMINAL_ENTRIES = ("_solve_continuous", "_solve_milp_simplex", "_solve_spatial_bb")


def _called_name(call: ast.Call) -> str | None:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)


# ``discopt.transformations`` entry points that name a pass INDIRECTLY, by
# registry key, and so must be resolved through the registry rather than
# recorded as passes themselves. See :func:`_resolve_registry_target`.
_DISPATCH = {
    ("discopt.transformations", "get"),
    ("discopt.transformations", "TransformationFactory"),
    ("discopt.transformations", "apply_to"),
    ("discopt.transformations", "create_using"),
    ("discopt.transformations", "check"),
}


def _resolve_registry_target(nm: str, call: ast.Call) -> tuple[str, str]:
    """Map ``get("gdp")`` to the pass it dispatches to.

    #1479 routed four of this region's reformulations through the named
    transformation registry, so the call site reads
    ``get("gdp").apply(model, ...)`` and no longer names ``reformulate_gdp``.
    Recording the *dispatcher* as the pass instead would be the wrong repair:
    one ``discopt.transformations.get`` row would stand in for an open-ended
    registry, so a newly registered unbounded reformulation called from here
    would satisfy the ratchet while nothing bounds it — exactly the class
    #1456 exists to close, reopened by the row meant to account for it.

    The registry resolves statically: every ``target`` is a ``"module:attr"``
    string (deliberately, so importing the registry imports none of the
    reformulation layers), so the dispatch can be followed without running the
    solver. The pass behind the key is what goes in ``found``, which keeps each
    underlying row live and keeps a newly registered pass unrecorded until
    someone categorises it.

    A key this cannot resolve is a hard failure, never a skip (rule 7): a
    computed transformation name in this region would silently blind the
    ratchet, and a silent blinding is indistinguishable from a clean bill.
    """
    import discopt.transformations as _T

    assert call.args, (
        f"{nm}() in the pre-solve region is called with no transformation name, "
        "so the ratchet cannot tell which pass it dispatches to. Call it with a "
        "literal registry key."
    )
    key = call.args[0]
    assert isinstance(key, ast.Constant) and isinstance(key.value, str), (
        f"{nm}(...) in the pre-solve region is called with a non-literal "
        f"transformation name ({ast.dump(key)[:60]}...). The ratchet resolves the "
        "registry statically, so a computed key would hide which pass runs here "
        "— and hiding it is the #1456 defect. Use a literal key."
    )
    name = key.value
    assert name in _T._REGISTRY, (
        f"{nm}({name!r}) in the pre-solve region names no registered "
        f"transformation; registered: {', '.join(_T.available())}"
    )
    target = _T._REGISTRY[name].target
    if callable(target):
        return target.__module__, target.__name__
    module, _, attr = target.partition(":")
    assert module and attr, (
        f"transformation {name!r} has target {target!r}, which is not "
        "'module:attr' — the ratchet cannot resolve the pass behind it."
    )
    return module, attr


# Solver-local helpers that run pre-solve passes for ``solve_model``. Their bodies
# are scanned as part of the region. ``_convexity_rewrites`` (#1616 A-01) holds the
# entropy and objective-epigraph rewrites so ``Model.convexity()`` shares them;
# ``_exact_binary_multilinear_milp`` (#2487) holds the exact-MILP reforms, cached so
# the convex route's dispatch and the solve share one. ``_shown_linear`` asks
# ``_no_nonlinear_terms`` for the classification of a reformulation, and gives up at the
# deadline; a helper may be called by one before it in this list.
_FOLLOWED_HELPERS = (
    "_convexity_rewrites",
    "_exact_binary_multilinear_milp",
    "_shown_linear",
    "_no_nonlinear_terms",
)


def _followed(tree: ast.Module, fn: ast.FunctionDef, end: int) -> list[ast.FunctionDef]:
    """The helpers that ``fn`` calls before line ``end``, or that one of them calls."""
    calls = {_called_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call) and n.lineno < end}
    out = []
    for helper in _FOLLOWED_HELPERS:
        if helper in calls:
            hfn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == helper)
            calls |= {_called_name(n) for n in ast.walk(hfn) if isinstance(n, ast.Call)}
            out.append(hfn)
    return out


def _scan() -> tuple[int, int, set[tuple[str, str]]]:
    """Return ``(start, end, {(module, callee)})`` for ``solve_model``'s pre-solve
    region.

    Resolution is via the ``from discopt.X import y`` statements inside the
    region itself — these passes are imported locally, at the point of use, so
    the import site is the authority on which module a bare name came from.

    A call through the named transformation registry is resolved to the pass it
    dispatches to, by :func:`_resolve_registry_target`.
    """
    tree = ast.parse(_SOLVER.read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "solve_model"
    )
    ends = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and _called_name(n) in _TERMINAL_ENTRIES
    ]
    assert ends, (
        "no terminal solve entry found in solve_model — the region boundary "
        "cannot be derived, so this scanner is measuring nothing (rule 6). "
        f"Looked for {_TERMINAL_ENTRIES}."
    )
    end = min(ends)

    found: set[tuple[str, str]] = set()
    # The region itself, then each solver-local helper it calls that runs passes
    # on its behalf (``_FOLLOWED_HELPERS``). A pass moved into such a helper is
    # still a pre-solve pass; not following it would read as the call being gone.
    bodies: list[tuple[ast.FunctionDef, int]] = [(fn, end)]
    # test_followed_helpers_are_called guards that the real source calls them all.
    bodies += [(hfn, hfn.end_lineno + 1) for hfn in _followed(tree, fn, end)]
    for body, stop in bodies:
        found |= _collect(body, stop)
    return fn.lineno, end, found


def _collect(fn: ast.FunctionDef, end: int) -> set[tuple[str, str]]:
    """``{(module, callee)}`` for the discopt calls in ``fn`` before line ``end``."""
    origin: dict[str, str] = {}
    # The name as *imported*, before any ``as`` alias. The registry entry points
    # are imported under an alias at every call site
    # (``import get as _get_transformation``), so matching :data:`_DISPATCH` on
    # the local alias would silently not match — and not matching means the
    # dispatcher gets recorded as the pass, which is the failure this map exists
    # to prevent.
    imported_as: dict[str, str] = {}
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.ImportFrom)
            and n.lineno < end
            and (n.module or "").startswith("discopt")
        ):
            for a in n.names:
                local = a.asname or a.name
                if local not in origin:
                    origin[local] = n.module
                    imported_as[local] = a.name

    found: set[tuple[str, str]] = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and n.lineno < end:
            nm = _called_name(n)
            if nm in origin:
                if (origin[nm], imported_as[nm]) in _DISPATCH:
                    found.add(_resolve_registry_target(nm, n))
                else:
                    found.add((origin[nm], nm))
    return found


# Deterministic work budgets a ``bounded`` row may name. Keyed by the symbol as
# written in the row; the value is the module that must still define it.
_BUDGET_HOME = {
    "_SCAN_WORK_BUDGET": "discopt._relax.dependent_vars",
    "_MAX_EXPAND_OPS": "discopt._relax.binary_multilinear_reform",
    "_MAX_MONOMIALS": "discopt._relax.binary_multilinear_reform",
    "_DISTRIBUTE_TERM_BUDGET": "discopt._relax.term_classifier",
    # The per-PASS distribution budget: what a pass that distributes every body
    # of the model may spend in total (#1456, johnall: 191 bodies x the per-call
    # budget each).
    "_MODEL_DISTRIBUTE_TERM_BUDGET": "discopt._relax.term_classifier",
    "_FBBT_MAX_ITER": "discopt._relax.disjunctive_config_bound",
    "_IMPLIED_GP_FBBT_SWEEPS": "discopt.gp",
    # Not a work count: the #1456 outer-loop deadline. A row may name it
    # ALONGSIDE a work budget (never instead of one) when the budget bounds
    # each iteration and the deadline bounds the loop — the distinction
    # ``truck`` forced (81.5 s across 10.9 M correctly-budgeted iterations).
    "PresolveDeadline": "discopt._relax.presolve_deadline",
    "_SOC_SCAN_WORK_BUDGET": "discopt._relax.soc_rewrite",
    # #2205: the Mach-O dependency walk behind the OpenMP-runtime preflight.
    "_MACHO_WALK_MAX_FILES": "discopt._openmp_guard",
    # #2487: the finite-domain tabulation and the tangent-row screen / proof.
    "_MAX_COMBOS": "discopt._relax.finite_domain_substitution",
    "_MAX_ROWS": "discopt._relax.finite_domain_substitution",
    "_SCREEN_MAX_HESSIAN_EVALS": "discopt._relax.convex_tangent_rows",
    "_EXACT_QUADRATIC_MAX_SUPPORT": "discopt._relax.convex_tangent_rows",
    "_EXACT_QUADRATIC_WORK": "discopt._relax.convex_tangent_rows",
}

_CATEGORIES = ("terminal", "bounded", "wall", "trivial", "residual")

# (module, callee, category, note). ``note`` names the budget for ``bounded``
# rows and carries the justification otherwise.
INVENTORY: tuple[tuple[str, str, str, str], ...] = (
    # --- terminal: IS the solve, receives time_limit (role 1) ----------------
    ("discopt._relax.convexity.signomial_global", "solve_signomial_global", "terminal", ""),
    ("discopt._relax.lp_spatial_bb", "solve_lp_spatial_bb", "terminal", ""),
    ("discopt.decomposition.benders", "solve_benders", "terminal", ""),
    ("discopt.decomposition.dantzig_wolfe", "solve_dantzig_wolfe", "terminal", ""),
    ("discopt.decomposition.lagrangian", "solve_lagrangian", "terminal", ""),
    ("discopt.gp", "solve_gp", "terminal", ""),
    ("discopt.gp", "solve_gp_minlp", "terminal", ""),
    ("discopt.solvers.amp", "solve_amp", "terminal", ""),
    ("discopt.solvers.direct", "solve_direct", "terminal", ""),
    ("discopt.solvers.gdpopt_loa", "solve_gdpopt_loa", "terminal", ""),
    ("discopt.solvers.mip_nlp", "solve_mip_nlp", "terminal", ""),
    ("discopt.solvers.surrogate", "solve_surrogate", "terminal", ""),
    # --- bounded: carries a deterministic work budget -------------------------
    (
        "discopt._relax.binary_multilinear_reform",
        "has_binary_multilinear_work",
        "bounded",
        "_MAX_EXPAND_OPS,_MAX_MONOMIALS",
    ),
    (
        "discopt._relax.binary_multilinear_reform",
        "reformulate_binary_multilinear",
        "bounded",
        "_MAX_EXPAND_OPS,_MAX_MONOMIALS",
    ),
    (
        "discopt._relax.dependent_vars",
        "find_functionally_dependent_names",
        "bounded",
        "_SCAN_WORK_BUDGET",
    ),
    (
        "discopt._relax.dependent_vars",
        "find_defined_variables",
        "bounded",
        "_SCAN_WORK_BUDGET",
    ),
    (
        "discopt._relax.disjunctive_config_bound",
        "compute_disjunctive_config_bound",
        "bounded",
        "_FBBT_MAX_ITER",
    ),
    # ``_DISTRIBUTE_TERM_BUDGET`` bounds ONE distribute, and the note on these
    # two rows used to stop there. ``truck`` falsified that as a bound on the
    # pass: 81.5 s inside a single ``factorable`` call at ``time_limit=10``,
    # with the term budget doing its job throughout — the cost was the loop
    # OVER constraints, which no leaf budget sees. Both entry points now also
    # take #1456's outer-loop deadline and abandon wholesale, which is what
    # bounds the pass; the term budget still bounds each iteration of it.
    (
        "discopt._relax.factorable_reform",
        "factorable_reformulate",
        "bounded",
        "_DISTRIBUTE_TERM_BUDGET, PresolveDeadline",
    ),
    # The scan is also bounded per pass: it charges each body it distributes to
    # ``_MODEL_DISTRIBUTE_TERM_BUDGET`` (``distribute_charged``) and abstains on
    # exhaustion, and its distributed-body walks are memoised, so the term charge
    # bounds them too. Before that they re-walked shared subtrees and
    # re-decomposed every sub-product: ~40 s of the #1456 blowup fixture's
    # 45 s against ``time_limit=5``, all before the deadline was first read.
    (
        "discopt._relax.factorable_reform",
        "has_factorable_work",
        "bounded",
        "_DISTRIBUTE_TERM_BUDGET,_MODEL_DISTRIBUTE_TERM_BUDGET, PresolveDeadline",
    ),
    # Bounded per call AND per pass: ``_DISTRIBUTE_TERM_BUDGET`` alone let the
    # Python route spend 191 x 1 M terms on johnall's unreformed model (the hang
    # #1456 moved to once the integer detectors were gated); it now distributes
    # through ``distribute_bodies``.
    (
        "discopt._relax.term_classifier",
        "classify_nonlinear_terms",
        "bounded",
        "_DISTRIBUTE_TERM_BUDGET,_MODEL_DISTRIBUTE_TERM_BUDGET",
    ),
    # The integer-product detectors distribute and walk every body of the model;
    # that whole-model distribution is their cost, and each entry point abstains
    # ("nothing to do", model unchanged) when it exceeds the per-pass budget
    # (johnall: ``has_nonconvex_integer_bilinear`` never returned at T=10).
    (
        "discopt._relax.integer_product_reform",
        "has_integer_multilinear_reformulation_work",
        "bounded",
        "_MODEL_DISTRIBUTE_TERM_BUDGET",
    ),
    (
        "discopt._relax.integer_product_reform",
        "has_nonconvex_integer_bilinear",
        "bounded",
        "_MODEL_DISTRIBUTE_TERM_BUDGET",
    ),
    (
        "discopt._relax.integer_product_reform",
        "reformulate_integer_bilinear",
        "bounded",
        "_MODEL_DISTRIBUTE_TERM_BUDGET",
    ),
    (
        "discopt._relax.integer_product_reform",
        "reformulate_integer_multilinear",
        "bounded",
        "_MODEL_DISTRIBUTE_TERM_BUDGET",
    ),
    # #1933: one pass over every row; stops (keeping the rows already rewritten,
    # each exact on its own) when the work allowance is spent.
    ("discopt._relax.soc_rewrite", "rewrite_squared_soc", "bounded", "_SOC_SCAN_WORK_BUDGET"),
    ("discopt._relax.soc_rewrite", "rewrite_squared_soc_rows", "bounded", "_SOC_SCAN_WORK_BUDGET"),
    # #2205: explicit nlp_solver="ipopt" preflight. A no-op off macOS; on macOS a
    # header-only Mach-O walk over the package's binaries, cached per process.
    (
        "discopt._openmp_guard",
        "check_openmp_compatible",
        "bounded",
        "_MACHO_WALK_MAX_FILES",
    ),
    (
        "discopt._relax.finite_domain_substitution",
        "substitute_finite_domain",
        "bounded",
        "_MAX_COMBOS,_MAX_ROWS",
    ),
    (
        "discopt._relax.convex_tangent_rows",
        "curvature_screen",
        "bounded",
        "_SCREEN_MAX_HESSIAN_EVALS",
    ),
    (
        "discopt._relax.convex_tangent_rows",
        "exact_quadratic_convex_rows",
        "bounded",
        "_EXACT_QUADRATIC_MAX_SUPPORT,_EXACT_QUADRATIC_WORK",
    ),
    # --- wall: role 2, recorded in the #912 inventory -------------------------
    # #2487: one NLP relaxation solve under ``max_wall_time`` (a fifth of what is
    # left), then one Jacobian evaluation and at most the screened rows' tangents.
    (
        "discopt._relax.convex_tangent_rows",
        "add_convex_tangent_rows",
        "wall",
        "relaxation NLP, max_wall_time",
    ),
    ("discopt._relax.nonlinear_bound_tightening", "tighten_nonlinear_bounds", "wall", "NBT"),
    ("discopt._relax.presolve_pipeline", "run_reverse_ad_tightening", "wall", "reverse-AD"),
    ("discopt._relax.presolve_pipeline", "run_root_presolve", "wall", "OBBT"),
    ("discopt.solvers._root_presolve", "tighten_root_bounds_with_fbbt", "wall", "root FBBT"),
    # --- trivial: linear in model size by construction ------------------------
    (
        "discopt._structure_memo",
        "structure_memo",
        "trivial",
        "one pass over the rows for the key; what it computes here is the row "
        "``classify_nonlinear_terms`` above, which also has the solve's deadline",
    ),
    (
        "discopt._relax.convex_tangent_rows",
        "convex_tangent_rows_enabled",
        "trivial",
        "env read (#2487)",
    ),
    (
        "discopt._relax.convex_tangent_rows",
        "nonlinear_inequality_rows",
        "trivial",
        "one linear-coefficient walk per inequality row (#2487)",
    ),
    (
        "discopt._relax.finite_domain_substitution",
        "has_finite_domain_work",
        "trivial",
        "one syntactic walk per body (#2487)",
    ),
    (
        "discopt._relax.binary_multilinear_reform",
        "extend_initial_point",
        "trivial",
        "one pass over x0",
    ),
    (
        "discopt._relax.binary_multilinear_reform",
        "heuristic_incumbent",
        "trivial",
        "one bit assignment",
    ),
    ("discopt._relax.convexity.eigenvalue_arith", "QuadraticForm", "trivial", "constructor"),
    ("discopt._relax.convexity.g_convex_inject", "g_convex_cuts_enabled", "trivial", "env read"),
    ("discopt.gp", "implied_gp_result", "trivial", "field copy of a SolveResult"),
    (
        "discopt._relax.binary_multilinear_reform",
        "binary_quadratic_milp_enabled",
        "trivial",
        "env read (#1619)",
    ),
    ("discopt._relax.convexity.patterns", "clear_declared_box_cache", "trivial", "cache clear"),
    # #1775 G4.2: the native GDP method's class, read for its route label.
    ("discopt.solvers.gdpopt_loa", "native_gdp_class", "trivial", "dict lookup"),
    (
        "discopt._relax.convexity.certificate",
        "set_charge_scope_abs_gap_tol",
        "trivial",
        "ContextVar read + float store (#1682)",
    ),
    ("discopt._relax.integer_product_reform", "_iml_extend", "trivial", "one pass over x0"),
    ("discopt._relax.integer_product_reform", "_ipx_extend", "trivial", "one pass over x0"),
    # The entry gate itself (#1456): one monotonic clock read per optional pass,
    # O(1), and it is the thing that bounds the aggregate rather than any leaf.
    ("discopt._relax.presolve_deadline", "PresolveDeadline", "trivial", "clock read per pass"),
    ("discopt._relax.presolve_deadline", "presolve_deadline_enabled", "trivial", "env read"),
    (
        "discopt._relax.presolve_deadline",
        "WalkDeadline",
        "trivial",
        "constructor only; the walks it stops are recorded by their own rows (#2492)",
    ),
    ("discopt._relax.model_utils", "_dcb_flat", "trivial", "flat index map"),
    ("discopt._relax.soc_rewrite", "record_squared_soc_rows", "trivial", "list append (#1933)"),
    (
        "discopt._relax.nonlinear_bound_tightening",
        "FunctionDomainBoundRule",
        "trivial",
        "constructor",
    ),
    (
        "discopt._relax.nonlinear_bound_tightening",
        "PeriodicVariableBoundRule",
        "trivial",
        "constructor",
    ),
    ("discopt._relax.problem_classifier", "extract_qp_data", "trivial", "memory-budgeted, #863"),
    ("discopt._relax.uniform_relax", "clear_analysis_cache", "trivial", "cache clear"),
    ("discopt._rust", "model_to_repr", "trivial", "marshal, linear"),
    (
        "discopt.modeling.external",
        "external_reset",
        "trivial",
        "clears <=3 memos of <=8 entries per dm.external block (#1619 B-13)",
    ),
    ("discopt.decomposition.learning", "record_outcome", "trivial", "record append"),
    ("discopt.decomposition.learning.store", "RecordStore", "trivial", "constructor"),
    ("discopt.mpec", "require_all_relations_lowered", "trivial", "predicate over rows"),
    (
        "discopt.mpec",
        "refresh_lowering_bounds",
        "trivial",
        "one interval walk per lowering-derived aux bound (#2061 review); "
        "measured linear, ~92 us/bound at 50-800 bounds",
    ),
    (
        "discopt.ro.formulations._common",
        "check_sign_assumptions",
        "trivial",
        "one interval walk per recorded RO sign assumption (#1831 review)",
    ),
    ("discopt.solvers._root_presolve", "coef_tighten_enabled", "trivial", "env read"),
    ("discopt.solvers.amp", "_apply_flat_bounds_to_model", "trivial", "one pass over bounds"),
    # #2301: names the MILP engine a caller's milp_solver= selects, for the
    # convex route's master= label: a fixed lookup plus one module import.
    ("discopt.solvers.lp_backend", "resolve_milp_backend", "trivial", "selector name lookup"),
    ("discopt.warm_start", "_prepare_warm_start", "trivial", "one pass over x0"),
    ("discopt.warm_start", "prepare_warm_start", "trivial", "one pass over x0"),
    (
        "discopt.modeling.core",
        "_is_fast_linear_quadratic_family",
        "trivial",
        "one visit per node, memoised per structure (#2479); asked for by "
        "decomposition='dantzig_wolfe' only (#2793), 0.8 s on 57,692 rows",
    ),
    # --- residual: role 3, real structural work, nothing bounds it ------------
    ("discopt._relax.convexity.eigenvalue_arith", "quadratic_form_bound", "residual", ""),
    ("discopt._relax.convexity.g_convex_inject", "inject_g_convex_cuts", "residual", ""),
    ("discopt._relax.convexity.signomial_global", "classify_signomial_global", "residual", ""),
    ("discopt._relax.factorable_reform", "canonicalize_entropy", "residual", "entry-gated #1456"),
    ("discopt._relax.gdp_reformulate", "reformulate_gdp", "residual", ""),
    ("discopt._relax.objective_epigraph", "relax_objective_defining_equality", "residual", ""),
    ("discopt._relax.presolve_pipeline", "propagate_bounds_to_model", "residual", ""),
    ("discopt._relax.problem_classifier", "classify_problem", "residual", ""),
    ("discopt.decomposition", "analyze_decomposition", "residual", ""),
    ("discopt.gp", "classify_gp", "residual", ""),
    # #2589: FBBT under its sweep budget, after the same one-pass recogniser walk
    # ``classify_gp`` makes (reached only on a GP-shaped model with some lb <= 0;
    # 5 ms at most over 239 MINLPLib/in-repo models). #2846: no deadline check on
    # either walk. It is linear in the DAG (dtoc5, 99,999 variables: 1 s), and a clock
    # would make the choice of the GP route depend on machine speed.
    ("discopt.gp", "implied_positive_gp", "bounded", "_IMPLIED_GP_FBBT_SWEEPS"),
    ("discopt.gp", "classify_gp_minlp", "residual", ""),
    ("discopt.solvers._root_presolve", "tighten_bigm_coefficients", "residual", ""),
)

_KEYS = {(m, n) for m, n, _c, _t in INVENTORY}
_CATEGORY = {(m, n): c for m, n, c, _t in INVENTORY}
_NOTE = {(m, n): t for m, n, _c, t in INVENTORY}


def test_the_scanner_still_finds_the_region():
    """Rule 6: a scanner that matches nothing reports a clean inventory. Every
    assertion below is vacuous if this one does not hold."""
    start, end, found = _scan()
    assert end > start, f"empty pre-solve region ({start}..{end})"
    assert len(found) > 40, (
        f"the scanner found only {len(found)} pre-solve callees — it has stopped "
        "working, or solve_model was restructured. It is not reporting a clean bill."
    )


def test_no_unrecorded_presolve_pass():
    """THE RATCHET. A new pass in the pre-solve region must be categorised."""
    _start, _end, found = _scan()
    new = sorted(found - _KEYS)
    assert not new, (
        "unrecorded pre-solve pass(es) — #1456.\n"
        "These run BEFORE branch and bound arms `time_limit`, so the user's time\n"
        "limit cannot reach them: an unbounded one returns when it is finished and\n"
        "not a second sooner (`johnall`: 44+ minutes against a 20 s limit).\n"
        "Either give it a deterministic work budget (see\n"
        "discopt._work_budget.WorkBudget, and _relax/dependent_vars.py for the\n"
        "worked example) and record it `bounded`, or add it to INVENTORY with a\n"
        "category and the measurement behind it. A clock that TRUNCATES a\n"
        "traversal and keeps the half-built result is not an option — that is\n"
        "#912's role 2 and it makes structure recognition a function of machine\n"
        "speed. PresolveDeadline is: `afford` decides whether an optional pass may\n"
        "start, `abandon_hook` lets a running one drop everything and return the\n"
        "model unchanged. Both pick between outcomes the pass already produces, and\n"
        "a pass behind either is still recorded here by what bounds each iteration.\n\n"
        + "\n".join(f"  {m}.{n}" for m, n in new)
    )


def test_the_ratchet_actually_fires(tmp_path, monkeypatch):
    """Rule 6 applied to the ratchet itself.

    ``test_no_unrecorded_presolve_pass`` passing means one of two things: the
    inventory is complete, or the scanner cannot see new passes. Those look
    identical from the outside, and the second is the failure mode that would let
    this whole file certify a defect it exists to catch. So inject a pass into a
    synthetic ``solve_model`` and require the scanner to report it.
    """
    fake = tmp_path / "solver.py"
    fake.write_text(
        "def solve_model(model, time_limit=None):\n"
        "    from discopt._relax.brand_new_pass import scan_everything\n"
        "    scan_everything(model)\n"
        "    return _solve_continuous(model)\n"
    )
    monkeypatch.setitem(globals(), "_SOLVER", fake)
    _start, _end, found = _scan()
    assert ("discopt._relax.brand_new_pass", "scan_everything") in found, (
        "the scanner did not see an injected pre-solve pass — it cannot detect "
        f"new ones, so every other test here is vacuous. Saw: {sorted(found)}"
    )
    assert sorted(found - _KEYS) == [("discopt._relax.brand_new_pass", "scan_everything")]


def test_the_ratchet_sees_through_the_registry(tmp_path, monkeypatch):
    """Rule 6 for the indirect call path, which is the one that nearly broke it.

    #1479 moved four of this region's reformulations behind
    ``transformations.get(...)``. If the scanner resolved only direct calls, the
    four rows would go stale and one dispatcher row would replace them — after
    which registering a new unbounded reformulation and calling it from here
    would pass the ratchet silently. So require, on a synthetic ``solve_model``,
    that dispatching by registry key is reported as the *underlying* pass and
    that a newly registered one is still reported as unrecorded.
    """
    import discopt.transformations as _T

    fake = tmp_path / "solver.py"
    fake.write_text(
        "def solve_model(model, time_limit=None):\n"
        "    from discopt.transformations import get as _g\n"
        "    model = _g('gdp').apply(model, method='big-m')\n"
        "    model = _g('test.unbounded_newcomer').apply(model)\n"
        "    return _solve_continuous(model)\n"
    )
    monkeypatch.setitem(globals(), "_SOLVER", fake)
    monkeypatch.setitem(
        _T._REGISTRY,
        "test.unbounded_newcomer",
        _T.Transformation(
            name="test.unbounded_newcomer",
            target="discopt._relax.brand_new_pass:reformulate_everything",
            style="functional",
            summary="synthetic, for this test only",
        ),
    )
    _start, _end, found = _scan()

    # The dispatcher itself is never a pass.
    assert ("discopt.transformations", "get") not in found
    assert ("discopt.transformations", "_g") not in found
    # A registered key resolves to the function the solver actually runs, so the
    # INVENTORY row for that function stays live.
    assert ("discopt._relax.gdp_reformulate", "reformulate_gdp") in found
    # ... and a newcomer behind the registry is still caught by the ratchet.
    assert sorted(found - _KEYS) == [("discopt._relax.brand_new_pass", "reformulate_everything")], (
        f"the ratchet does not fire through the registry. Saw: {sorted(found)}"
    )


def test_a_computed_transformation_key_is_refused(tmp_path, monkeypatch):
    """A key the scanner cannot resolve must fail loudly, not be skipped.

    Rule 7 applied to the ratchet: ``if not literal: continue`` would turn "this
    region dispatches a pass I cannot identify" into "this region is clean", and
    a computed key is precisely how a pass would arrive here unrecorded.
    """
    fake = tmp_path / "solver.py"
    fake.write_text(
        "def solve_model(model, time_limit=None):\n"
        "    from discopt.transformations import get as _g\n"
        "    model = _g('gdp.' + method).apply(model)\n"
        "    return _solve_continuous(model)\n"
    )
    monkeypatch.setitem(globals(), "_SOLVER", fake)
    with pytest.raises(AssertionError, match="non-literal"):
        _scan()


def test_followed_helpers_are_called():
    """A followed helper the region no longer calls would be followed for nothing,
    and a pass that moved out of it would read as still inventoried."""
    tree = ast.parse(_SOLVER.read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "solve_model"
    )
    _start, end, _found = _scan()
    calls = {hfn.name for hfn in _followed(tree, fn, end)}
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    checked = 0
    for helper in _FOLLOWED_HELPERS:
        assert helper in defined, f"{helper} is not defined in solver.py"
        assert helper in calls, f"{helper} is not called in solve_model's pre-solve region"
        checked += 1
    assert checked == len(_FOLLOWED_HELPERS) > 0


def test_recorded_passes_still_exist():
    """The ratchet must not rot: a row whose call is gone is stale bookkeeping
    that makes the inventory look more complete than it is."""
    _start, _end, found = _scan()
    stale = sorted(_KEYS - found)
    assert not stale, (
        "INVENTORY lists pre-solve pass(es) that are no longer called there — "
        "remove the rows:\n" + "\n".join(f"  {m}.{n}" for m, n in stale)
    )


def test_every_row_has_a_known_category():
    checked = 0
    for mod, name, cat, _note in INVENTORY:
        assert cat in _CATEGORIES, f"{mod}.{name}: unknown category {cat!r}"
        checked += 1
    assert checked == len(INVENTORY)


def test_bounded_rows_name_a_live_budget():
    """A ``bounded`` row is a claim about code, so verify the code.

    Without this, deleting a budget downgrades a pass to role 3 silently and the
    inventory keeps asserting it is bounded — the inventory would then be the
    thing hiding the defect it exists to expose.
    """
    checked = 0
    for mod, name, cat, note in INVENTORY:
        if cat != "bounded":
            continue
        assert note, f"{mod}.{name} is `bounded` but names no budget symbol"
        for sym in note.split(","):
            sym = sym.strip()
            home = _BUDGET_HOME.get(sym)
            assert home, f"{mod}.{name}: budget {sym!r} is not in _BUDGET_HOME"
            module = importlib.import_module(home)
            assert hasattr(module, sym), (
                f"{mod}.{name} is recorded `bounded` on {sym}, but {home} no "
                f"longer defines it. The pass is now role 3 (nothing bounds it). "
                f"Restore the budget or re-categorise the row `residual`."
            )
            checked += 1
    assert checked >= 7, f"only checked {checked} budget symbols"


def test_terminal_rows_are_really_terminal():
    """A ``terminal`` row claims the callee receives the time limit. If that is
    wrong the row excuses an unbounded pass, so spot-check the claim rather than
    trusting the name."""
    import inspect

    checked = 0
    for mod, name, cat, _note in INVENTORY:
        if cat != "terminal":
            continue
        module = importlib.import_module(mod)
        fn = getattr(module, name, None)
        assert fn is not None, f"{mod}.{name} no longer exists"
        params = inspect.signature(fn).parameters
        # A ``**solve_kwargs`` passthrough does receive the limit — it forwards
        # it to the nested solve — so it satisfies the claim just as a named
        # parameter does (``gp.solve_gp`` is spelled that way).
        takes_limit = "time_limit" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        assert takes_limit, (
            f"{mod}.{name} is recorded `terminal` — i.e. it IS the solve and "
            "answers 'when do we stop' — but it takes neither a `time_limit` "
            "parameter nor a **kwargs to forward one through. Either it is not "
            "terminal, or it is an unbounded pre-solve pass wearing a solver's "
            "name."
        )
        checked += 1
    assert checked >= 10, f"only checked {checked} terminal rows"


def test_residual_count_is_visible():
    """Publish the role-3 backlog so shrinking it is a deliberate, reviewable act.

    Unlike #912's residual count — a recorded decision not to convert — this one
    is a genuine backlog: every entry is a pass that can run for an unbounded
    time before the user's `time_limit` is armed. Lower this number by bounding a
    pass, never by reclassifying one without a measurement.
    """
    residual = sorted(k for k, c in _CATEGORY.items() if c == "residual")
    # 12 since #1965 retired the structure-cut recognizer from the solve path.
    assert len(residual) == 12, (
        f"the #1456 role-3 backlog changed ({len(residual)} entries, expected 12).\n"
        "Bounding one: drop this number and re-categorise the row `bounded` with "
        "its budget symbol.\nAdding one: bound it instead.\n"
        + "\n".join(f"  {m}.{n}" for m, n in residual)
    )


def test_the_budget_free_modules_are_all_recorded_residual():
    """The modules measured to contain no bound of any kind must not be
    sitting in the inventory under a category that excuses them.

    ``integer_product_reform`` was the fourth until #1456 gated its detectors on
    ``_MODEL_DISTRIBUTE_TERM_BUDGET``; its rows are ``bounded`` on that symbol
    now, which ``test_bounded_rows_name_a_live_budget`` verifies."""
    budget_free = {
        "discopt._relax.gdp_reformulate",
        "discopt._relax.convexity.signomial_global",
    }
    checked = 0
    for (mod, name), cat in _CATEGORY.items():
        if mod not in budget_free:
            continue
        assert cat in ("residual", "trivial", "terminal"), (
            f"{mod}.{name} is recorded {cat!r}, but {mod} contains no work budget "
            "at all. A `bounded` or `wall` row there is a false claim."
        )
        if cat == "bounded":  # pragma: no cover - guarded by the assert above
            pytest.fail("unreachable")
        checked += 1
    # 3 since #1965 took the structure-cut recognizer off the solve path.
    assert checked >= 3, f"only checked {checked} rows from the budget-free modules"


# ---------------------------------------------------------------------------
# Rust work behind a *method call* on a ``ModelRepr`` (#1686)
# ---------------------------------------------------------------------------
#
# The scanner above records calls to names imported ``from discopt.X``. A method
# called on an object one of those returned is invisible to it, and the
# ``model_to_repr`` row's "marshal, linear" note says nothing about what is then
# *called on* the repr. #1686 was exactly that blind spot: ``_check_model_scaling``
# (run from this region) calls ``repr.scaling_diagnostics()``, whose Rust
# ``compute_equilibration`` expanded every row with ``try_polynomial`` and no term
# budget — ~115 s of a ``time_limit=5`` solve on a 9 x 7 product of sums, before
# branch and bound. These rows record each such method and the Rust budget that
# bounds it; the tests keep the claim tied to the source and to the behaviour.
#
# (method, solver.py helper that calls it, Rust budget symbols, stats key the
#  binding reports when the budget fires)
RUST_METHOD_INVENTORY: tuple[tuple[str, str, str, str], ...] = (
    (
        "scaling_diagnostics",
        "_check_model_scaling",
        "ROW_EXPANSION_BUDGET,MODEL_EXPANSION_BUDGET,LINEAR_ARENA_FACTOR",
        "rows_over_budget",
    ),
)

_SCALING_RS = Path(__file__).resolve().parents[2] / ("crates/discopt-core/src/presolve/scaling.rs")


def test_rust_method_rows_are_called_from_the_region():
    """Each recorded method is still called by its helper, and the helper is
    still called from the pre-solve region — otherwise the row is stale."""
    tree = ast.parse(_SOLVER.read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "solve_model"
    )
    _start, end, _found = _scan()
    region_calls = {
        _called_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call) and n.lineno < end
    }
    checked = 0
    for method, helper, _budget, _key in RUST_METHOD_INVENTORY:
        assert helper in region_calls, f"{helper} is no longer called before the solve"
        hfn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == helper)
        called = {_called_name(n) for n in ast.walk(hfn) if isinstance(n, ast.Call)}
        assert method in called, f"{helper} no longer calls .{method}()"
        checked += 1
    assert checked == len(RUST_METHOD_INVENTORY) > 0


def test_rust_method_budgets_are_live_in_source():
    """The ``bounded`` claim is about Rust code, so read the Rust code: each
    budget symbol must still be defined and still be used by the pass."""
    # Production code only: the Rust unit tests legitimately call the
    # unbudgeted expansion to check the budgeted one against it.
    src = _SCALING_RS.read_text().split("#[cfg(test)]")[0]
    checked = 0
    for _method, _helper, budget, _key in RUST_METHOD_INVENTORY:
        for sym in budget.split(","):
            assert f"pub const {sym}: u64" in src, f"{sym} is gone from {_SCALING_RS.name}"
            assert src.count(sym) >= 2, f"{sym} is defined but never used"
            checked += 1
    assert "try_polynomial_budgeted" in src and "try_polynomial(&" not in src, (
        "compute_equilibration expands rows with the unbudgeted try_polynomial again (#1686)"
    )
    assert checked >= 3


def test_scaling_diagnostics_abstains_on_a_product_of_sums():
    """#1686 THE REGRESSION, deterministically: the 9 x 7 product-of-sums row
    (~4.0e7 monomials) is abstained on and counted, not expanded. Before the fix
    the binding had no ``rows_over_budget`` key and this call took ~115 s."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from discopt._rust import model_to_repr
    from test_distribute_products_budget import _blowup_model

    m, x, body = _blowup_model()
    m.subject_to(body <= 1e6)
    m.subject_to(1e4 * x[0] + 1e-4 * x[1] <= 3.0)
    m.minimize(x[0])
    diag = model_to_repr(m, getattr(m, "_builder", None)).scaling_diagnostics()
    assert diag["rows_over_budget"] == 1
    # The linear row beside it is still measured exactly.
    assert diag["linear_rows_sampled"] == 1
    assert diag["worst_row_dynamic_range"] == pytest.approx(1e8, rel=1e-12)
