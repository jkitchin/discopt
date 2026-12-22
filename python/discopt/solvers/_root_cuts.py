"""NLP-BB root cutting-plane stage (issue #781, ``DISCOPT_NLPBB_ROOT_CUTS``).

Generates globally valid, integrality-based cutting planes at the root of the
NLP-BB path and returns them for insertion as model constraints, together with
the final root-LP dual bound. The mechanism is the one the #781 entry
experiment validated (probe: ``discopt_benchmarks/scripts/issue781_cutmgmt_probe.py``):

  * root LP = the model's linear rows + outer-approximation tangents of the
    convex nonlinear rows, iterated to OA convergence each round;
  * separators: Gomory mixed-integer cuts from the root LP's basis/tableau --
    the in-house simplex by default, HiGHS on ``DISCOPT_NLPBB_ROOT_CUTS_ENGINE=highs``
    (see :func:`root_cuts_engine`). GMI is the load-bearing family: it closes
    75–93% of the remaining root spread on the convex synthesis panel (measured
    on HiGHS). Plus the existing c-MIR and knapsack-cover separators;
  * SCIP-style cut management: persistent pool, efficacy × orthogonality
    scoring, apply only the top-K per round (compounds on GMI: same-or-better
    bound with ~4× fewer cuts applied).

Soundness contract (CLAUDE.md §1):
  * Only runs when the model is CONVEX-certified (OA tangents of convex ≤ rows
    / concave ≥ rows are valid outer approximations) and the objective is
    verified AFFINE -- constant gradient at two sampled points AND the same
    constant term at both, with a third check against the evaluator at the LP
    optimum. "Linear" is not enough: ``c @ x`` omits ``f(0)``, and a dropped
    negative constant on a MINIMIZE model reports a bound ABOVE the true
    optimum. That was a live false bound (nvs14 after the integer-bilinear
    lift: +314.237 published against a true optimum of -40358.155, the optimum
    itself feasible for the LP); the constant is now carried in ``_RootLP.c0``.
  * Every cut is integrality-valid: satisfied by every point of the model's
    feasible set with integral integer variables. Adding them as constraints
    removes no integer-feasible point; node NLP relaxations only tighten.
  * The returned LP bound is the optimum of an outer approximation of the
    integer-feasible set, hence a valid dual bound for the MINLP.
  * The GMI derivation was validated by exact per-integer-corner LP
    enumeration on seeded random MILPs (0 unsound cuts; regression test
    ``python/tests/test_nlpbb_root_cuts_781.py``), and each cut's rhs carries a
    small relative safety relaxation against tableau roundoff.
  * Everything is failure-safe: any error returns "no cuts" and the solve
    proceeds exactly as with the flag off.

Default **ON** since 2026-08-20. The bound-changing Regime-2 panel (CLAUDE.md
§5) passed both bars on 153 in-repo corpus instances -- cert-clean (0 bounds
above a reference optimum, 0 certification regressions, proven-optimal 69 both
arms) and net-positive (dual bound tighter on 22 / looser on 9, primal shortfall
better on 6 / worse on 1, total nodes -13.3%, wall +0.5%). The record is
``docs/dev/performance-plan.md`` §21; ``DISCOPT_NLPBB_ROOT_CUTS=0`` opts out and
takes the untouched legacy path.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import numpy as np

from discopt._optional_highs import run_highs

logger = logging.getLogger(__name__)

# Round cap. This is a runaway backstop, NOT the working terminator: the stage is
# bounded by its wall budget and by STALL_ROUNDS below. It used to be 30, which
# was the *binding* limit on exactly the instances the stage helps — measured on
# rsyn0840m the loop stopped on the cap with the bound improving in 30 of 30
# rounds and 43% of its wall budget still unspent (2778.18 -> 861.77 and still
# falling). Raising it only lets a *productive* loop keep going; an unproductive
# one now exits after STALL_ROUNDS.
ROUNDS = 200
# Consecutive rounds allowed to miss the quality gate's per-unit tolerance before
# the loop gives up. Measured separation on the probe set is total: the two
# instances the stage regressed (clay0205hfsg, clay0303hfsg) improved in 0 of 16
# and 0 of 19 rounds, with the root LP bound pinned at 0.0 from the first round;
# the two it helped improved in 18 of 20 and 30 of 30. There is no instance in
# between, so 2 is well clear of both. 2 rather than 1 because a round's cuts can
# need the NEXT re-convergence to pay off.
STALL_ROUNDS = 2
# Tail-off exit (#2303, ``DISCOPT_NLPBB_ROOT_CUTS_TAILOFF``, default ON; see
# :func:`root_cuts_tailoff_enabled` for the panel). The stall exit above fires only after
# STALL_ROUNDS rounds that each gain nothing; a loop in which EVERY round gains a
# little never trips it and runs on until it finds no cut, the budget or ROUNDS.
# The tail-off exit stops once the last TAILOFF_WINDOW rounds together closed less
# than TAILOFF_FRAC of the bound movement since the OA-only baseline ``b0``.
# 20 / 2%. First chosen as 10 / 2% on the stage's bound traces (#2303 GDP, flay02m,
# syn05m, tls2, rsyn0805m, rsyn0810m, syn20m, syn40m); a 5-round window stopped the GDP
# at 85% of its bound movement, and 0.5% left the GDP at 91 of 102 rounds. A held-out
# panel at 10 (44 instance-configurations none of which were used to choose it, 856 checks,
# 0 violations) fired the exit on 10 rows and harmed 2: sssd15-04 stopped at round 40 with
# 98.7% of its bound movement closed and needed ~3100 nodes instead of ~1300 (it lost
# certification at 60 s), and syn30m, stopped with 100% closed, still needed 927 nodes
# instead of 641-691. The late rounds add cuts that help the tree without moving the root
# bound, so the window, not the fraction, is the knob: at 20 both match the exit off
# and syn05m02m keeps most of its gain (14.2 s -> 9.6 s).
TAILOFF_WINDOW = 20
TAILOFF_FRAC = 0.02
# The round budget under ``deterministic`` (passed as ``max_rounds`` by NLP-BB). The
# stage's working terminator is its wall budget, and that budget is role-2: it goes
# inert under ``deterministic`` (#1371), leaving ``ROUNDS`` -- a runaway backstop --
# and the stall exit, which never fires while each round gains a little. Measured
# on the vendored corpus (``nlp_bb=True``, 20 s): deterministic ``nvs07`` ran 169
# rounds and ``nvs15`` 103, each until the solve's own deadline, so NLP-BB returned
# ``time_limit`` with ONE node and the #844 fallback answered for it.
#
# Why rounds and not a per-operation work unit: the stage's cost splits across
# c-MIR separation, Gomory separation and the root LP in different shares per
# instance (c-MIR 11.8 of 13.1 s on nvs15; Gomory 7.4, c-MIR 3.2, LP 2.5 of 13.6 s
# on nvs12), and rows, dense row-ops and LP solves each vary 8-20x in cost per unit
# across the instances that reach the stage. A round is the stage's natural
# deterministic unit, as the node is for the tree.
#
# Why 20 (deterministic, 20 s, the 13 corpus instances that reach the stage under
# ``nlp_bb=True`` plus the 6 the default route sends here; caps 10/20/40/80 swept):
# the cap binds on flay02m, nvs07, nvs15 and tls2 only, and at 20 each ends as well
# as or better than the uncapped stage -- nvs07 time_limit/1 node -> optimal in 3
# nodes (3.4 s); nvs15 is certified by NLP-BB itself in 11 nodes (3.5 s, with the
# integral-node clip of #2276) instead of by the #844 fallback after 13.3 s;
# flay02m 5.8 -> 3.2 s; tls2 103 -> 175 nodes at the time limit. Cap 40 cost nvs11
# 65 nodes against 49; cap 10 cut flay02m and nvs15 below 90% of their root-bound
# gain. Unbound instances are bit-identical.
DETERMINISTIC_ROUNDS = 20
OA_TOL = 1e-6
OA_MAX_ITERS = 60
CUT_VIOL_TOL = 1e-6
SEL_TOP_K = 8
SEL_PARALLEL_MAX = 0.90
GMI_F0_MIN = 0.01
GMI_DYNAMISM_MAX = 1e6
GMI_RHS_SAFETY_REL = 1e-9  # relative rhs relaxation absorbing tableau roundoff
MAX_CUTS_PER_FAMILY = 24
POOL_MAX = 4000


def nlpbb_root_cuts_enabled() -> bool:
    """Whether the root cutting-plane stage runs (``DISCOPT_NLPBB_ROOT_CUTS``).

    **Default ON** since the 2026-08-20 graduation panel (issues #1061/#1062;
    ``docs/dev/performance-plan.md`` §21). Set the variable to ``0``/``off``/
    ``false``/``no`` to opt out and take the legacy no-root-cut path.

    Empty is deliberately NOT an off-value: it is what an unset variable expands
    to, and a graduated default-ON path must not be switched off by an accident
    of shell quoting (#993). Same shape as ``_gdp_config_primal_enabled``.
    """
    val = os.environ.get("DISCOPT_NLPBB_ROOT_CUTS", "").strip().lower()
    return val not in ("0", "false", "off", "no")


#: Whether an unset ``DISCOPT_ROOT_CUT_DEADLINE`` enforces the stage budget on
#: the individual LPs.
#:
#: **Default ON since the 2026-08-31 graduation panel (#1141; performance-plan
#: §25.9).** Set the variable to ``0``/``off``/``false``/``no`` to opt out and
#: take the legacy unbounded-LP path, which stays tested.
#:
#: Enforcing the budget changes which cuts the stage separates on an instance
#: whose OA prologue outruns it, hence that instance's root bound -- a
#: bound-changing knob (CLAUDE.md §5 regime 2), so it shipped default-off until
#: a panel cleared both bars. What the panel found:
#:
#: * *cert-clean*: 331 corpus checks (119 instances, interleaved, incumbents
#:   feasibility-verified) plus 40 stage-replay checks, 0 surviving violations.
#:   The single flagged row, ``clay0303hfsg``, is a time-limit boundary race --
#:   5 interleaved reps put ON ahead, ``optimal`` 4/5 against OFF's 3/5.
#: * *net-positive*: measured as CONTRACT ENFORCEMENT, which is what this flag
#:   is for. Worst-case overrun past the stage's own budget falls +0.297 s ->
#:   +0.076 s and runs overrunning by >20% fall 2/35 -> 0/35, while the root
#:   bound at the budgets ``solver.py`` actually hands the stage (2-10 s) is
#:   IDENTICAL on 3 of 4 instances and within 9.4e-6 on the fourth. Corpus wall
#:   is neutral (-0.1%), no certificate lost.
#:
#: Stated plainly, because the distinction matters: this is NOT the broad
#: corpus speed-up bar 2 normally asks for, and no such evidence exists here.
#: The class that would show it -- an instance whose prologue outruns the budget
#: at 2-10 s, measured on rsyn0830m in #1066 at 81.3 s of a 150 s solve -- is
#: not in the vendored corpus (0/119 deadline bites), so the corpus can neither
#: confirm nor falsify a speed-up. What is measured is that OFF leaves
#: ``generate_root_cuts``' docstring promise ("``time_budget_s`` bounds the
#: stage's wall time") false on a default-ON stage, and that closing it costs
#: nothing measurable. Deleting the flag -- #1141's only other permitted outcome
#: -- would delete the deadline mechanism and reopen #1066.
_ROOT_CUT_DEADLINE_DEFAULT = True


def _deadline_enabled() -> bool:
    """Is the #1066 per-LP stage deadline switched on (``DISCOPT_ROOT_CUT_DEADLINE``)?

    Default ON since #1141's graduation panel; ``0``/``false``/``off``/``no``
    opts out. With it off, ``generate_root_cuts`` behaves exactly as before: the
    initial OA convergence and every LP inside it run unbounded, and
    ``time_budget_s`` is consulted only between cut rounds. That legacy path
    stays tested.

    Empty is deliberately NOT an off-value: it is what an unset variable expands
    to, and a graduated default-ON path must not be switched off by an accident
    of shell quoting (#993) -- same shape as ``nlpbb_root_cuts_enabled``.

    Read per call, not cached at import, so a test can flip it without reloading
    the module and an A/B panel can drive both arms from one build.
    """
    raw = os.environ.get("DISCOPT_ROOT_CUT_DEADLINE")
    if raw is None or not raw.strip():
        return _ROOT_CUT_DEADLINE_DEFAULT
    return raw.strip().lower() not in ("0", "false", "off", "no")


def flat_column_terms(model) -> list:
    """One modeling term per *flat* column, in the model's own column order.

    ``generate_root_cuts`` returns each cut as a dense coefficient vector over
    flat columns. Writing that vector back as a ``Constraint`` needs an
    expression per column, and a block variable of size ``n`` occupies ``n``
    consecutive columns in C order -- the same flattening the evaluator and the
    FBBT bound vectors use (``np.concatenate([np.asarray(x[v.name]).ravel()
    for v in model._variables])``).

    Indexing ``model._variables`` directly by flat column is only correct when
    every block is scalar. The call site used to *gate on* that
    (``all(size == 1)``), which silently disabled the whole root-cut stage for
    any model built with vector variables -- a modeling style, not a problem
    class, so the restriction violated CLAUDE.md SS2. Unravelling here removes
    it: ``.nl`` and ``.gms`` imports (all-scalar blocks) are unchanged, and
    array-API models now get the same cuts.
    """
    cols: list = []
    for v in model._variables:
        size = int(getattr(v, "size", 1))
        if size == 1:
            cols.append(v)
            continue
        shape = getattr(v, "shape", None)
        if shape is None:
            shape = (size,)
        shape = tuple(int(d) for d in shape)
        if int(np.prod(shape)) != size:
            raise ValueError(
                f"variable {getattr(v, 'name', '?')!r}: shape {shape} does not "
                f"match size {size}; cannot map flat columns"
            )
        for k in range(size):
            idx = tuple(int(t) for t in np.unravel_index(k, shape))
            cols.append(v[idx[0] if len(idx) == 1 else idx])
    return cols


@dataclass
class RootCutResult:
    """Applied cuts (``alpha·x <= rhs`` each) and the final root-LP dual bound."""

    cuts: list = field(default_factory=list)  # [(alpha: np.ndarray, rhs: float)]
    lp_bound: float | None = None  # in the model's objective sense
    rounds_run: int = 0
    productive_rounds: int = 0
    #: Root LP bound after each round's OA re-convergence, in the model's sense.
    #: ``productive_rounds`` counts rounds that CHOSE cuts, which is not the same
    #: thing and is useless as a progress signal: measured on clay0205hfsg the
    #: loop chose cuts in 16 of 16 rounds and the end-of-loop quality gate then
    #: discarded every one. The trace is what says whether the bound MOVED.
    bound_trace: list = field(default_factory=list)
    #: Rounds whose bound gain cleared the quality gate's own per-unit tolerance.
    improving_rounds: int = 0
    #: Why the loop stopped: "budget" | "rounds" | "no_lp" | "no_cuts" | "stall" |
    #: "tailoff" (``DISCOPT_NLPBB_ROOT_CUTS_TAILOFF``, #2303).
    stop_reason: str = ""


def _row_senses(evaluator) -> list[str]:
    """Per evaluator-row sense (``"<="``/``">="``/``"=="``), one entry per row of
    ``evaluator.evaluate_jacobian``/``evaluate_constraints``.

    A source :class:`Constraint` with an array-valued body is ONE object but
    MANY evaluator rows (#1305): zipping ``model._constraints`` (per object)
    against Jacobian rows (per row) desynchronises on the first vector
    constraint, and every row after it reads the wrong sense — or, once the
    per-object list runs out, raises ``IndexError``. ``constraint_row_map()``
    (#908) is the authoritative row->``Constraint`` map built from the same
    ``_source_constraints``/``_constraint_flat_sizes`` the row stream itself
    comes from, so expanding through it cannot drift (same fix shape as
    #1297).
    """
    n_rows = evaluator.n_constraints
    senses: list[str | None] = [None] * n_rows
    for start, stop, con in evaluator.constraint_row_map():
        sense = con.sense if isinstance(con.sense, str) else con.sense.value
        for r in range(start, stop):
            senses[r] = sense
    unmapped = [r for r, s in enumerate(senses) if s is None]
    if unmapped:
        raise ValueError(
            f"constraint_row_map does not cover all evaluator rows: "
            f"{len(unmapped)} of {n_rows} rows unmapped (first: {unmapped[0]})"
        )
    return senses  # type: ignore[return-value]


class RootCutsNotApplicable(ValueError):
    """The root-cut stage does not apply to this model (#1514).

    Raised for the structural inapplicability ``generate_root_cuts`` documents --
    an objective the LP cannot represent (nonlinear, or affine only on samples) --
    so the solver can decline exactly this and let every other exception, the
    invariant refusals in :func:`separate_gmi` included, fail the solve. A
    ``ValueError`` subclass so a caller that caught the old ``ValueError`` still does.
    """


#: Ceiling, in bytes, on the dense working set of the root-cut stage (#2709). The
#: stage is dense over its linear rows by design (the c-MIR / cover / GMI
#: separators and the Rust LP's ``[A_le I; A_eq 0]`` all take dense arrays), so on a
#: large sparse model it is declined with :class:`RootCutsNotApplicable`, the
#: flag-off path, instead of raising ``MemoryError`` out of the solve. A size guard
#: of the same shape as ``problem_classifier._AUTODIFF_DENSE_MAX_BYTES`` (2 GiB).
#: The estimate is :func:`_dense_stage_bytes`.
ROOT_CUTS_DENSE_MAX_BYTES = 2 * 1024**3


def _dense_stage_bytes(n: int, n_lin: int, n_nl: int) -> int:
    """Estimated peak bytes of the stage's dense arrays over ``n`` columns (#2709).

    The LP holds the ``n_lin`` linear rows plus, after one OA pass, up to one
    tangent per nonlinear row: ``r = n_lin + n_nl`` rows. Counted: the linear rows
    (``A_le``/``A_eq``), the stacked ``a_all`` the separators read, and the Rust
    LP's standard form ``(r, n + r)`` with the same-size ``|a_std|`` temporary of
    its small-entry filter. Cut rows added by later rounds are not counted; the
    stage's wall budget bounds them.
    """
    r = n_lin + n_nl
    return 8 * (n_lin * n + r * n + 2 * r * (n + r))


def _linear_rows_sparse(ja, jb, g0: np.ndarray) -> np.ndarray:
    """``_RootLP``'s linear-row mask from two sparse Jacobian samples (#2709).

    The same predicate as the dense arm, ``finite & all(isclose(ja, jb,
    atol=1e-9), axis=1)``, evaluated on the union of the two sparsity patterns
    only: an entry stored in neither is ``0`` in both, which ``isclose`` calls
    close. Each compared pair is read with ``np.isclose`` itself on the stored
    values, so no entry is classified differently than on the dense arrays.
    """
    import scipy.sparse as sp

    a = sp.csr_matrix(ja)
    b = sp.csr_matrix(jb)
    a.sum_duplicates()
    b.sum_duplicates()
    m = a.shape[0]
    finite = np.isfinite(g0).copy()
    for mat in (a, b):
        bad = ~np.isfinite(mat.data)
        if bad.any():
            rows = np.repeat(np.arange(m), np.diff(mat.indptr))
            finite[rows[bad]] = False
    # Union pattern: ``|a| + |b|`` drops only positions zero in both (scipy's
    # binary ops store no zero results), which are close by definition. A
    # non-finite entry is nonzero, so it stays and is read below.
    with np.errstate(invalid="ignore"):
        union = (abs(a) + abs(b)).tocoo()
    r, c = union.row, union.col
    if r.size == 0:
        # Every slope is 0 at both points. scipy returns a SPARSE matrix for an
        # empty fancy index, which ``np.asarray`` wraps instead of converting.
        return finite
    va = np.asarray(a[r, c]).ravel()
    vb = np.asarray(b[r, c]).ravel()
    with np.errstate(invalid="ignore"):
        not_close = ~np.isclose(va, vb, atol=1e-9)
    close = np.ones(m, dtype=bool)
    close[r[not_close]] = False
    return finite & close


# ── linearised root view ─────────────────────────────────────────────────────


class _RootLP:
    """Linear rows + OA machinery over the (FBBT-tightened) root box."""

    def __init__(self, model, evaluator, lb, ub, is_int, is_bin, sense_max: bool):
        self.n = len(lb)
        self.lb = np.asarray(lb, float)
        self.ub = np.asarray(ub, float)
        self.is_int = is_int
        self.is_bin = is_bin
        self.ev = evaluator
        self.sense_max = sense_max
        self.senses = _row_senses(evaluator)

        # Objective must be LINEAR for the LP objective to represent it.
        rng = np.random.default_rng(0)
        lo = np.where(np.isfinite(self.lb), self.lb, 0.0)
        hi = np.where(np.isfinite(self.ub), self.ub, lo + 5.0)
        xa = lo + rng.random(self.n) * (hi - lo)
        xb = lo + rng.random(self.n) * (hi - lo)
        ga = np.asarray(evaluator.evaluate_gradient(xa), float)
        gb = np.asarray(evaluator.evaluate_gradient(xb), float)
        if not np.allclose(ga, gb, atol=1e-9):
            raise RootCutsNotApplicable("nonlinear objective — root-cut LP bound would be invalid")
        # NLPEvaluator compiles a minimize-internal objective: it NEGATES the
        # declared objective for MAXIMIZE models (``NLPEvaluator._negate``).
        # Recover the DECLARED objective coefficients so the LP bound is in the
        # model's sense (max → LP max c'x is a valid upper bound).
        negate = bool(getattr(evaluator, "_negate", sense_max))
        self.c = -ga if negate else ga
        # ... and the objective's CONSTANT term. ``self.c`` is only the
        # gradient, so ``c @ x`` is the objective only up to ``f(0)``, and the
        # LP optimum returned below was reported as the dual bound WITHOUT it.
        # A model whose linear objective carries a constant therefore published
        # a bound offset by that constant, which for a negative constant on a
        # MINIMIZE model is a bound ABOVE the true optimum -- a false dual bound,
        # not merely a weak one. Measured on nvs14 after the exact integer-
        # bilinear lift (the lift's binary expansion is what introduces the
        # constant): f(0) = -40792.141, published bound +314.237 against a true
        # optimum of -40358.155, with the true optimum feasible for this very LP
        # (max row violation 5.7e-14). The constant is a property of the model,
        # not of the instance -- any objective with a nonzero constant is hit.
        #
        # #2788: the constant is read at the ORIGIN, not as ``f(xa) - ga.xa``, which
        # loses it to cancellation when the sampled terms are large (the convex
        # kernel's #2697), and affinity is proved from the expression. The gradients
        # at two sampled points can coincide on a nonlinear objective, and then
        # ``c @ x + c0`` would not be the objective at all: refuse rather than
        # publish a bound we cannot stand behind (CLAUDE.md #3); the caller
        # degrades to the no-cuts path.
        from discopt._relax.tangent_rounding import exact_affine_objective, exact_affine_rows

        affine = exact_affine_objective(evaluator, model._objective_expression())
        if affine is None:
            raise RootCutsNotApplicable(
                "objective is not affine - root-cut LP bound would be invalid"
            )
        _c0a = affine[1]
        self.c0 = -_c0a if negate else _c0a
        self.c0_negate = negate

        m = int(evaluator.n_constraints)
        g0 = np.asarray(evaluator.evaluate_constraints(xa), float)
        # #2709: classify on the sparse Jacobian when the evaluator's sparse form is
        # exactly its dense one (the tape's is). The dense arm materialised two
        # (m, n) arrays plus ``np.isclose`` temporaries: 7.2 GiB on topopt-*
        # (14,323 x 33,600, 256,608 nonzeros) to read 0.05 % of their entries.
        sparse_jac = None
        if getattr(evaluator, "sparse_jacobian_is_exact", False) is True and callable(
            getattr(evaluator, "evaluate_sparse_jacobian", None)
        ):
            import scipy.sparse as sp

            ja_s = evaluator.evaluate_sparse_jacobian(xa)
            jb_s = evaluator.evaluate_sparse_jacobian(xb)
            if sp.issparse(ja_s) and sp.issparse(jb_s):
                sparse_jac = (ja_s, jb_s)
        if sparse_jac is not None:
            ja_csr = sparse_jac[0].tocsr()
            lin_rows = _linear_rows_sparse(ja_csr, sparse_jac[1], g0)
        else:
            # Refuse before allocating: two (m, n) arrays plus ``np.isclose``'s
            # temporaries (two float, a few bool) peak near 4 float arrays.
            need = 4 * 8 * m * self.n
            if need > ROOT_CUTS_DENSE_MAX_BYTES:
                raise RootCutsNotApplicable(
                    f"dense Jacobian classification needs ~{need / 2**30:.2f} GiB for "
                    f"({m}, {self.n}), over the stage's "
                    f"{ROOT_CUTS_DENSE_MAX_BYTES / 2**30:.2f} GiB budget (#2709)"
                )
            ja = np.asarray(evaluator.evaluate_jacobian(xa), float)
            jb = np.asarray(evaluator.evaluate_jacobian(xb), float)
            # #2317: a row is linear only if its value and BOTH sampled Jacobian rows
            # are finite. ``np.isclose`` calls equal infinities close, and a fixed
            # column is sampled at the same value twice, so ``sqrt(x)`` with ``x``
            # fixed at 0 (infinite slope since #1491) was classed linear with
            # ``A = [-inf, -1]``, ``b = -inf * 0 = nan``. Any other row stays in
            # ``nl_rows``, where ``oa_tangent`` already refuses a non-finite
            # linearization, so the LP only loses that row.
            finite = (
                np.isfinite(g0) & np.all(np.isfinite(ja), axis=1) & np.all(np.isfinite(jb), axis=1)
            )
            lin_rows = finite & np.all(np.isclose(ja, jb, atol=1e-9), axis=1)
            del ja, jb
        lin_idx = np.flatnonzero(lin_rows)
        self.nl_rows = [i for i in range(m) if not lin_rows[i]]
        # #2709: every later stage is dense over the linear rows (the separators,
        # the Rust LP's ``[A_le I; A_eq 0]``), so refuse here, before densifying,
        # when that working set would not fit. Declining is the flag-off path.
        need = _dense_stage_bytes(self.n, len(lin_idx), len(self.nl_rows))
        if need > ROOT_CUTS_DENSE_MAX_BYTES:
            raise RootCutsNotApplicable(
                f"dense root LP needs ~{need / 2**30:.2f} GiB ({len(lin_idx)} linear and "
                f"{len(self.nl_rows)} nonlinear rows, {self.n} columns), over the stage's "
                f"{ROOT_CUTS_DENSE_MAX_BYTES / 2**30:.2f} GiB budget (#2709)"
            )
        # #2788: the sampled test above only nominates rows. A row is written as linear
        # when its expression PROVES it affine, with the constant read at the origin.
        # ``g(xa) - a.xa`` differences two numbers of the terms' magnitude: with terms
        # of 1e10 around a side of 3, the side came back 6e-5 low and the stage
        # published a bound of 1.0000033 on a maximum of 2. A nominated row without a
        # proof stays in ``nl_rows``: tangents if it is an inequality, no row if it is
        # an equality, and the LP only grows.
        exact = exact_affine_rows(evaluator, skip=set(self.nl_rows))
        self.nl_rows = [i for i in range(m) if i not in exact]
        lin_idx = np.array(sorted(exact), dtype=np.intp)
        a_lin = np.zeros((len(lin_idx), self.n))
        const = np.zeros(m)
        for k, i in enumerate(lin_idx):
            cols, vals, const[i] = exact[int(i)]
            a_lin[k, cols] = vals

        a_le, b_le, a_eq, b_eq = [], [], [], []
        for k, i in enumerate(lin_idx):
            a = np.asarray(a_lin[k], float)
            ci = float(const[i])
            s = self.senses[i]
            if s == "<=":
                a_le.append(a)
                b_le.append(-ci)
            elif s == ">=":
                a_le.append(-a)
                b_le.append(ci)
            else:
                a_eq.append(a)
                b_eq.append(-ci)
        self.A_le = np.array(a_le) if a_le else np.zeros((0, self.n))
        self.b_le = np.array(b_le) if b_le else np.zeros(0)
        self.A_eq = np.array(a_eq) if a_eq else np.zeros((0, self.n))
        self.b_eq = np.array(b_eq) if b_eq else np.zeros(0)
        self._fbbt_separation_bounds()
        #: Row duals (``<=`` rows, ``==`` rows) and minimize-sense objective of the last
        #: LP that closed, for :func:`_safe_lp_bound`.
        self.row_dual: tuple[np.ndarray, np.ndarray] | None = None
        self.last_obj = 0.0

    def _fbbt_separation_bounds(self):
        """Interval FBBT over the linear rows for the separators' activity bounds."""
        from discopt._relax._numeric import row_roundoff_slack

        lb = self.lb.copy()
        ub = self.ub.copy()
        rows_a = list(self.A_le) + list(self.A_eq) + list(-self.A_eq)
        rows_b = list(self.b_le) + list(self.b_eq) + list(-self.b_eq)
        for _ in range(20):
            changed = False
            for a, b in zip(rows_a, rows_b, strict=True):
                # Every nonzero counts in the activity (dropping ``1e-13 y`` with
                # ``y`` in ``[-1e13, 0]`` ignores a contribution of 1); only the
                # division is refused for a noise coefficient, whose divisor turns
                # the residual's round-off into a bound (#2362 sweep; HiGHS's
                # ``small_matrix_value``, ``HighsOptions.h:787``).
                nz = np.flatnonzero(a)
                for j in nz:
                    aj = a[j]
                    if abs(aj) <= 1e-9:
                        continue
                    rest = 0.0
                    mag = abs(b)
                    ok = True
                    for k in nz:
                        if k == j:
                            continue
                        ak = a[k]
                        v = lb[k] if ak > 0 else ub[k]
                        if not np.isfinite(v):
                            ok = False
                            break
                        rest += ak * v
                        mag += abs(ak * v)
                    if not ok:
                        continue
                    # #2788: outward by the rounding of ``b - rest``. At activities of
                    # 1e10 that is ~1e-5, and dividing by 0.03 turned a residual of
                    # 0.03001 into ``z <= 0`` for a binary ``z`` that may be 1. The sum
                    # is sequential, so its error grows with the number of terms.
                    err = float(row_roundoff_slack(mag)) * max(1.0, nz.size / 16.0)
                    bound = (b - rest) / aj
                    bound += err / aj  # up for aj > 0, down for aj < 0: both outward
                    if aj > 0:
                        if bound < ub[j] - 1e-9:
                            ub[j] = bound
                            changed = True
                    elif bound > lb[j] + 1e-9:
                        lb[j] = bound
                        changed = True
            if not changed:
                break
        lb = np.maximum(lb, self.lb)
        ub = np.minimum(ub, self.ub)
        # #2262: an integer column's propagated bound is rounded inward. Interval
        # FBBT over the linear rows yields fractional bounds (``x <= 0.445`` for an
        # integer ``x``), and the separators complement against these: c-MIR's
        # ``u_j - x_j`` is an integer only for an integral ``u_j``. Rounding is
        # valid (the column is integer); the slack rounds a bound that is an
        # integer up to FBBT noise outward, which only weakens. Same constant as
        # ``separate_cmir``'s own rounding, so the two cannot drift apart.
        from discopt._relax.cmir_cuts import _INT_BOUND_TOL

        ii = np.asarray(self.is_int, bool)
        lb[ii] = np.ceil(lb[ii] - _INT_BOUND_TOL)
        ub[ii] = np.floor(ub[ii] + _INT_BOUND_TOL)
        self.lb_sep = lb
        self.ub_sep = ub

    def oa_tangent(self, row_idx, x, g_all=None, jac_row=None):
        """The OA tangent of nonlinear row ``row_idx`` at ``x`` as ``(a, rhs)``.

        ``g_all`` (the constraint values at ``x``) and ``jac_row`` (a
        :func:`~discopt._relax.cutting_planes.jacobian_row_reader` at ``x``) let a
        caller taking several tangents at one point evaluate once. Without them
        each call evaluated the constraints and the WHOLE dense ``(m, n)``
        Jacobian to read one row (#2709).
        """
        from discopt._relax.cutting_planes import (
            anchor_outside_proof_region,
            generate_oa_cut,
            jacobian_row_reader,
        )
        from discopt._relax.tangent_rounding import tangent_slack

        if anchor_outside_proof_region(self.ev, x):
            # #2388 (PR #2390 review): no tangent outside the region the row's
            # convexity was proved on.
            return None
        if g_all is None:
            g_all = self.ev.evaluate_constraints(x)
        if jac_row is None:
            jac_row = jacobian_row_reader(self.ev, x)
        g = g_all[row_idx]
        jrow = jac_row(row_idx)
        if not (np.isfinite(g) and np.all(np.isfinite(jrow))):
            # #1491: an infinite/undefined slope (sqrt at 0) has no tangent.
            return None
        s = self.senses[row_idx]
        if s not in ("<=", ">="):
            return None  # nonlinear equality: model would not be convex-certified
        # #2788: relaxed by the rounding in ``g``, ``jrow`` and the side itself.
        slack = tangent_slack(self.ev, row_idx, x, float(g), jrow, (self.lb, self.ub))
        if not np.isfinite(slack):
            return None
        return generate_oa_cut(jrow, float(g), x, sense=s, slack=slack).le_rows()[0]

    def nonlinear_violations(self, x, g_all=None):
        g = self.ev.evaluate_constraints(x) if g_all is None else g_all
        out = {}
        for i in self.nl_rows:
            s = self.senses[i]
            out[i] = g[i] if s == "<=" else (-g[i] if s == ">=" else abs(g[i]))
        return out


def root_cuts_engine() -> str:
    """``DISCOPT_NLPBB_ROOT_CUTS_ENGINE``: who solves the root LP and yields the GMI basis.

    ``rust`` (the default) or ``highs``. ``rust`` is the in-house simplex with GMI cuts
    from ``gomory_cuts_py`` at its vertex (highs-parity P1.4); ``highs`` is the HiGHS root
    LP with GMI rows read from its basis, and needs ``highspy``. Unset means ``rust``
    whether or not ``highspy`` is installed, so the stage no longer depends on HiGHS.

    Both engines feed the same checks: ``_finish_root_lp`` cross-checks the LP objective
    against the evaluator at the LP optimum, and the GMI rows from either basis go through
    the same norm, dynamism, rhs-safety and violation filters before the pool sees them.

    Default since highs-parity P6 (2026-11-08), on a re-run of P1.4's panel over the 18
    instance-configurations where the stage fires today (3 reps, 60 s,
    ``docs/dev/data/highs-parity/p6-root-cuts-default/``). The numbers are in the
    ``highs-optional-inventory.md`` row #7. P1.4 had kept ``highs`` as the default on a
    1.078x wall ratio, almost all of it ``tls2``. ``=highs`` stays as an opt-out to A/B the
    two engines; other values raise.
    """
    raw = os.environ.get("DISCOPT_NLPBB_ROOT_CUTS_ENGINE")
    if raw is None:
        return "rust"
    val = raw.strip().lower()
    if val not in ("highs", "rust"):
        raise ValueError(f"DISCOPT_NLPBB_ROOT_CUTS_ENGINE={val!r}: expected 'highs' or 'rust'")
    return val


#: Process-wide counts of which basis the Rust arm's GMI separation read (#2303):
#: ``lp_basis`` (the simplex's own) or ``recovered`` (re-derived at the vertex).
GMI_BASIS_STATS: dict[str, int] = {"lp_basis": 0, "recovered": 0}


def root_gmi_lp_basis_enabled() -> bool:
    """``DISCOPT_NLPBB_ROOT_GMI_LP_BASIS``: separate the Rust arm's GMI rows from the
    basis the in-house simplex ended on, not one recovered at its vertex (#2303).

    GMI rows are defined from the optimal tableau, and the HiGHS arm reads HiGHS's
    optimal basis. The Rust arm used to discard its simplex's basis and call
    ``recover_basis`` at the vertex, which at a degenerate vertex picks a basis by
    column order (interior columns, then rank completion in index order), not the
    dual-feasible one. Both give valid cuts; the cut STRENGTH differs.

    **This does not fix #2303's round count.** RETRACTED 2026-11-23: the stage's round
    count on #2303's GDP is set by round-off, not by this choice. Measured on one
    AVX-512 host across ``OPENBLAS_CORETYPE`` values (same build, same model): OFF
    162 / 102 / 102 / 102 / 102 / 102 rounds (SkylakeX / Haswell / Sandybridge /
    Nehalem / Core2 / Prescott), ON 38 / 113 / 125 / 74 / 125 / 125. The "162 -> 38"
    first reported was the SkylakeX kernel alone; CI's runner matches Haswell (113
    rounds, ``stall``, bound 557.6537, reproduced exactly).

    **Default OFF: a documented opt-in, not a graduation.** Panel over the P6
    population (18 instance-configurations where the stage fires, 2 interleaved reps,
    60 s, ``root_cuts_engine_panel.py`` with its arms on this flag), one AVX-512 host:
    72 solves, 320 bound/feasibility checks, **0 violations**, certification unchanged
    on every row. It is not the default because the panel shows no gain that survives
    the round-off sensitivity above, and on #2303's GDP the root bound from the
    simplex basis is looser on the SkylakeX kernel (599.05 against 551.55 recovered
    and 557.08 on HiGHS; a maximization), which the owner's review (#2307) weighed
    against the faithful-port reason. What would make it the default: a panel run on
    more than one BLAS kernel (``OPENBLAS_CORETYPE``) showing it not harmful, or the
    #2303 round-count fix landing with it as a measured prerequisite.
    ``=1`` turns it on.
    """
    return os.environ.get("DISCOPT_NLPBB_ROOT_GMI_LP_BASIS", "0") not in (
        "0",
        "",
        "false",
        "off",
        "no",
    )


def root_cuts_tailoff_enabled() -> bool:
    """``DISCOPT_NLPBB_ROOT_CUTS_TAILOFF``: stop the root-cut loop on relative tail-off (#2303).

    The loop also stops (``stop_reason == "tailoff"``) once the last ``TAILOFF_WINDOW``
    rounds together moved the root LP bound by less than ``TAILOFF_FRAC`` of its
    movement since the OA-only baseline. The stall exit (``STALL_ROUNDS``) never fires
    while each round gains a little, which is how #2303's GDP ran 102 rounds on the Rust
    root LP under OpenBLAS's SkylakeX kernel (162 in the issue's report) against 53 on
    HiGHS, the count set by BLAS round-off at a dual-degenerate root LP (#2307).

    **Default ON since the 2026-12-07 §5 panel** (CLAUDE.md §5 regime 2: stopping
    earlier applies fewer cuts, so the root bound can be looser, never invalid). The
    window was first 10; a held-out panel showed that too early (see ``TAILOFF_WINDOW``)
    and it is 20. Panel at 20, flag OFF vs ON, 2 interleaved reps, 60 s,
    ``root_cuts_engine_panel.py run --arm-var DISCOPT_NLPBB_ROOT_CUTS_TAILOFF``, over the
    48 instance-configurations (in-repo corpus, syn/rsyn/sssd from minlplib.org) whose
    stage reaches 20 rounds; 38 of them played no part in choosing 20:

    * *cert-clean*: 944 bound/feasibility checks, 0 violations, 0 errors.
    * *not harmful*: on the 11 rows where the exit fired, certified runs 16 = 16 and wall
      672 -> 608 s (sssd08-04, syn10m and syn15m, out of sample, all faster). Over all 48
      rows certified runs 36 -> 32, all four on ``sssd20-04`` and ``syn15m02m``, where the
      exit never fires: both run 55-60 s against the 60 s limit, and an A/B against a
      window that cannot fire shows the same spread. Wall 4356 -> 4332 s. Looser bounds
      at the time limit on rows where it fired (``rsyn0805m``, ``rsyn0810m``, ``syn40m``)
      sit beside tighter ones on the same rows across reps, consistent with tree-path
      spread.
    * #2303's GDP: 98 rounds (stop ``tailoff``) instead of 102 on the Rust root LP, 99.0%
      of the bound movement kept; 41 instead of 53 on ``DISCOPT_NLPBB_ROOT_CUTS_ENGINE=
      highs``. 7 nodes and the same optimum in all four. Beyond the GDP the exit is
      unmeasured on the HiGHS engine.

    ``0``/``false``/``off``/``no`` opts out and takes the loop without the exit. Empty
    is deliberately NOT an off-value (#993), as for ``nlpbb_root_cuts_enabled``.
    """
    val = os.environ.get("DISCOPT_NLPBB_ROOT_CUTS_TAILOFF", "").strip().lower()
    return val not in ("0", "false", "off", "no")


class _RustRootBasis:
    """The Rust root LP's vertex in standard form ``[A_le I; A_eq 0] z = b``, ``z = [x, s]``,
    which ``separate_gmi`` hands to ``gomory_cuts_py`` (it recovers the basis at ``z``)."""

    def __init__(
        self, a_std, b_std, c_std, lo, hi, is_int_std, z, n, a_le, b_le,
        basic_vars=None, col_status=None,
    ):  # fmt: skip
        self.a_std, self.b_std, self.c_std = a_std, b_std, c_std
        self.lo, self.hi, self.is_int_std, self.z = lo, hi, is_int_std, z
        self.n, self.a_le, self.b_le = n, a_le, b_le
        #: The simplex's own final basis (#2303), ``None`` when the engine gave none.
        self.basic_vars, self.col_status = basic_vars, col_status


def _solve_lp_rust(root: _RootLP, a_ub, b_ub, time_limit):
    """``_solve_lp`` on the in-house simplex: same returns, ``h`` a :class:`_RustRootBasis`."""
    import scipy.sparse as sp

    from discopt.solvers.lp_milp_highs import INF, StdForm
    from discopt.solvers.lp_std_engine import RustEngine

    n_le, n_eq, n = a_ub.shape[0], root.A_eq.shape[0], root.n
    a_std = np.zeros((n_le + n_eq, n + n_le))
    a_std[:n_le, :n] = a_ub
    a_std[:n_le, n:] = np.eye(n_le)
    if n_eq:
        a_std[n_le:, :n] = root.A_eq
    a_std[np.abs(a_std) <= 1e-13] = 0.0  # the HiGHS path drops the same entries
    b_std = np.concatenate([b_ub, root.b_eq]) if n_eq else np.asarray(b_ub, float)
    c_std = np.concatenate([-root.c if root.sense_max else root.c, np.zeros(n_le)])
    lo = np.concatenate([np.where(np.isfinite(root.lb), root.lb, -INF), np.zeros(n_le)])
    hi = np.concatenate([np.where(np.isfinite(root.ub), root.ub, INF), np.full(n_le, INF)])
    sf = StdForm.from_arrays(c_std, sp.csc_matrix(a_std), b_std, lo, hi)
    raw = RustEngine().solve(
        sf, time_limit=None if time_limit is None else max(1e-3, float(time_limit)),
        presolve=None, tight_tolerances=False,
    )  # fmt: skip
    if raw.status != "optimal":
        return None
    root.row_dual = (np.asarray(raw.y, float)[:n_le], np.asarray(raw.y, float)[n_le:])
    z = np.asarray(raw.x, float)
    is_int_std = np.concatenate([np.asarray(root.is_int, bool), np.zeros(n_le, bool)])
    basis = _RustRootBasis(
        a_std, b_std, c_std, lo, hi, is_int_std, z, n, a_ub, b_ub,
        basic_vars=raw.basic_vars, col_status=raw.col_status,
    )  # fmt: skip
    return z[:n].copy(), np.abs(np.asarray(raw.y, float))[:n_le], basis


def _solve_lp(root: _RootLP, cuts_a, cuts_b, time_limit: float | None = None):
    """Solve the root LP on the selected engine (``root_cuts_engine``: Rust by default,
    HiGHS on ``=highs``). Returns (obj_in_model_sense, x, duals, basis).

    ``time_limit`` (seconds) is handed to the engine so a single LP cannot outrun the
    stage budget. Measured on ``rsyn0830m`` (#1066): one unbounded call here
    burned 81.3 s of a 150 s solve against a 10 s stage budget. A run that stops
    on the limit returns a non-optimal status and is reported as a declined LP
    (all-``None``), exactly as any other non-optimal status already was.
    """
    a_ub = np.vstack([root.A_le] + ([np.array(cuts_a)] if cuts_a else []))
    b_ub = np.concatenate([root.b_le] + ([np.array(cuts_b)] if cuts_b else []))
    if root_cuts_engine() == "rust":
        # No highspy needed on this arm (an install without it runs here, P1.4).
        got = _solve_lp_rust(root, a_ub, b_ub, time_limit)
        if got is None:
            return None, None, None, None
        x, duals, h = got
        return _finish_root_lp(root, x, duals, h)
    from discopt._optional_highs import require_highspy

    highspy = require_highspy("the HiGHS NLP-BB root-cut LP")
    inf = highspy.kHighsInf
    n_le = a_ub.shape[0]
    n_eq = root.A_eq.shape[0]
    lp = highspy.HighsLp()
    lp.num_col_ = root.n
    lp.num_row_ = n_le + n_eq
    lp.sense_ = highspy.ObjSense.kMinimize
    lp.col_cost_ = -root.c if root.sense_max else root.c
    lp.col_lower_ = np.where(np.isfinite(root.lb), root.lb, -inf)
    lp.col_upper_ = np.where(np.isfinite(root.ub), root.ub, inf)
    lp.row_lower_ = np.concatenate([np.full(n_le, -inf), root.b_eq])
    lp.row_upper_ = np.concatenate([b_ub, root.b_eq])
    a_all = np.vstack([a_ub, root.A_eq]) if n_eq else a_ub
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    starts, idx, vals = [0], [], []
    for r in range(a_all.shape[0]):
        nz = np.where(np.abs(a_all[r]) > 1e-13)[0]
        idx.extend(nz.tolist())
        vals.extend(a_all[r, nz].tolist())
        starts.append(len(idx))
    lp.a_matrix_.start_ = np.array(starts, np.int32)
    lp.a_matrix_.index_ = np.array(idx, np.int32)
    lp.a_matrix_.value_ = np.array(vals, float)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    if time_limit is not None:
        # Floor at a strictly positive value: HiGHS treats <= 0 as "no limit",
        # which would restore the very overrun this bounds.
        h.setOptionValue("time_limit", max(1e-3, float(time_limit)))
    h.passModel(lp)
    run_highs(h)  # #2766: charged to the ``highs`` timing bucket
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None, None, None, None
    sol = h.getSolution()
    x = np.array(sol.col_value, float)
    row_dual = np.array(sol.row_dual, float)
    root.row_dual = (row_dual[:n_le], row_dual[n_le:])
    duals = np.abs(row_dual)[:n_le]
    return _finish_root_lp(root, x, duals, h)


def _safe_lp_bound(root: _RootLP, cuts_a, cuts_b) -> float | None:
    """The bound the stage may publish: the last LP's dual, evaluated safely (#2788).

    The LP objective is a *primal* value, met only to the engine's feasibility tolerance.
    On the issue's model (row terms of 1e8, a 0.03 coefficient on the binary) that vertex
    read 1.998 for an LP whose optimum is 2, i.e. an upper bound below a feasible point.
    The Neumaier-Shcherbina value of any row dual is a valid bound whatever its accuracy,
    so rows added after that LP simply take a zero multiplier. ``None``: nothing is proved.
    """
    import scipy.sparse as sp

    from discopt.solvers.lp_milp_highs import INF, StdForm, certify_lp_dual

    if root.row_dual is None:
        return None
    a_ub = np.vstack([root.A_le] + ([np.array(cuts_a)] if cuts_a else []))
    b_ub = np.concatenate([root.b_le] + ([np.array(cuts_b)] if cuts_b else []))
    n_le, n_eq = a_ub.shape[0], root.A_eq.shape[0]
    y_le, y_eq = root.row_dual
    k = min(len(y_le), n_le)
    y = np.zeros(n_le + n_eq)
    y[:k] = y_le[:k]
    y[n_le:] = y_eq
    a_std = sp.vstack(
        [
            sp.hstack([sp.csr_matrix(a_ub), sp.identity(n_le, format="csr")]),
            sp.hstack([sp.csr_matrix(root.A_eq), sp.csr_matrix((n_eq, n_le))]),
        ]
    ).tocsc()
    c = -root.c if root.sense_max else root.c
    c0 = -root.c0 if root.sense_max else root.c0
    sf = StdForm.from_arrays(
        np.concatenate([c, np.zeros(n_le)]),
        a_std,
        np.concatenate([b_ub, root.b_eq]),
        np.concatenate([np.where(np.isfinite(root.lb), root.lb, -INF), np.zeros(n_le)]),
        np.concatenate([np.where(np.isfinite(root.ub), root.ub, INF), np.full(n_le, INF)]),
    )
    # ``obj`` only decides when the ladder stops looking for a tighter value.
    bound, _prov, _why = certify_lp_dual(y, sf, float(root.last_obj) - c0, exact=False)
    if bound is None or not np.isfinite(bound):
        return None
    low = float(np.nextafter(bound + c0, -np.inf))
    return -low if root.sense_max else low


def _finish_root_lp(root: _RootLP, x, duals, h):
    """The root LP's objective, cross-checked against the evaluator (both engines)."""
    # ``root.c0`` is the objective's constant term (see ``_RootLP.__init__``).
    # Omitting it here is what published a bound offset by that constant.
    obj = float(root.c @ x) + root.c0
    # Independent re-check at a THIRD point -- the LP optimum, which neither
    # sample in ``__init__`` chose. ``c``/``c0`` are an affine model of the
    # objective; the evaluator is the objective. If they disagree here, the
    # affine model is wrong and its optimum is not a bound on anything, so
    # decline the LP exactly as a non-optimal status is declined.
    try:
        _f = float(root.ev.evaluate_objective(x))
    except Exception as exc:  # pragma: no cover - evaluator robustness
        # NOT "assume it agreed": an objective that cannot be evaluated at the
        # LP optimum is a reason to decline the LP, not to skip the check that
        # would have caught the disagreement (CLAUDE.md #7).
        logger.warning(
            "root-cuts: the model objective could not be evaluated at the LP optimum "
            "(%s); declining the root LP rather than reporting an unchecked bound",
            exc,
        )
        return None, None, None, None
    _f_declared = -_f if root.c0_negate else _f
    if not np.isfinite(_f_declared) or abs(_f_declared - obj) > 1e-6 * max(
        1.0, abs(_f_declared), abs(obj)
    ):
        logger.warning(
            "root-cuts: LP objective %.10g disagrees with the model objective %.10g "
            "at the LP optimum; declining the root LP rather than reporting a bound "
            "no affine model backs",
            obj,
            _f_declared,
        )
        return None, None, None, None
    root.last_obj = -obj if root.sense_max else obj
    return obj, x, duals, h


# ── GMI separator (validated: exact enumeration, 0 unsound) ──────────────────


def _basis_accessors_are_safe(h) -> bool:
    """Whether HiGHS basis accessors may be called on ``h`` (#1298).

    ``getBasicVariables`` **segfaults** — SIGSEGV, killing the user's process,
    not an exception any ``except`` could catch — when the model has rows but
    the constraint matrix has no entries at all. HiGHS reports ``kOptimal``
    after zero simplex iterations and never factorizes a basis, then the
    accessor reads a basis of ``num_row`` entries that was never built.

    Measured against highspy directly: ``nnz = 0`` with ``num_row`` of 1, 2 and
    3 all crash; ``num_row = 0`` returns an empty array, and one empty row
    beside one ordinary row is fine. So the safe condition is exactly "no rows,
    or at least one matrix entry".

    A root LP reaches that shape whenever every row it kept is constant over
    the sampled points -- ``_RootLP`` classifies such a constraint as linear
    with an all-zero coefficient row. ``max(v, c) - v <= 0`` is one way in
    (#1298's instance); any redundant or variable-free row is another.
    """
    if int(h.getNumRow()) == 0:
        return True
    return int(np.asarray(h.getLp().a_matrix_.start_)[-1]) > 0


def separate_gmi(root: _RootLP, h, x, a_all, b_all, max_cuts=MAX_CUTS_PER_FAMILY):
    """Gomory mixed-integer cuts for fractional basic integer structurals.

    HiGHS convention (verified numerically): with row-activity variables
    ``z_r = a_r·x`` the tableau identity for basic ``x_B(i)`` is
    ``x_B(i) = −Σ red_ij·x_j + Σ binv_ir·z_r`` over nonbasic j, r. Deviation
    variables (all ≥ 0): structural at lower ``p = x_j − l_j`` (t = red_ij),
    at upper ``p = u_j − x_j`` (t = −red_ij); a binding ≤ row has z at its
    UPPER bound, deviation ``q_r = b_r − a_r·x`` (t = binv_ir). Equality rows
    contribute constants only (absorbed by d0 = x[bv]). GMI over
    ``x_B + Σ t_k v_k = d0`` then substituted back to x-space.

    ``h`` may instead be a :class:`_RustRootBasis` (``DISCOPT_NLPBB_ROOT_CUTS_ENGINE=rust``):
    see :func:`_separate_gmi_rust`.
    """
    if isinstance(h, _RustRootBasis):
        return _separate_gmi_rust(h, x, a_all, b_all, max_cuts)
    from discopt._optional_highs import require_highspy
    from discopt._relax._numeric import box_magnitude, row_roundoff_slack

    highspy = require_highspy("the HiGHS NLP-BB root-cut LP")
    # ``h``'s rows are [<= rows..., == rows...] and the row loop below pairs
    # ``binv[r]`` / ``row_st[r]`` with ``a_all[r]`` POSITIONALLY. A caller whose
    # row system is wider than the LP this basis was factorized from would
    # multiply an equality row's basis entry by a cut row and emit an INVALID
    # cut. It is an invariant of the caller, not a condition to tolerate, so
    # refuse loudly (CLAUDE.md SS3) rather than separate from a stale basis.
    n_le_basis = int(h.getNumRow()) - int(root.A_eq.shape[0])
    if int(a_all.shape[0]) != n_le_basis:
        raise ValueError(
            f"separate_gmi: row system has {int(a_all.shape[0])} '<=' rows but the "
            f"basis was factorized from {n_le_basis}; refusing to separate from a "
            "mismatched basis"
        )

    if not _basis_accessors_are_safe(h):
        logger.debug(
            "root-cuts: GMI declined; the LP has %d rows but no matrix entries, "
            "so HiGHS has no factorized basis to read",
            int(h.getNumRow()),
        )
        return []

    st, basic = h.getBasicVariables()
    if st != highspy.HighsStatus.kOk:
        return []
    basic = np.asarray(basic, np.int64)
    bas = h.getBasis()
    col_st = np.array([int(s) for s in bas.col_status])
    row_st = np.array([int(s) for s in bas.row_status])
    k_lower = int(highspy.HighsBasisStatus.kLower)
    k_upper = int(highspy.HighsBasisStatus.kUpper)
    k_basic = int(highspy.HighsBasisStatus.kBasic)
    n = root.n
    a_rows = np.vstack([a_all, root.A_eq])
    b_rows = np.concatenate([np.asarray(b_all, float), root.b_eq])
    box = np.maximum(box_magnitude(root.lb, root.ub), np.abs(x))
    row_mag = np.abs(b_rows) + np.abs(a_rows) @ box
    z_rows = np.where(row_st == k_basic, 0.0, b_rows)  # activity of a nonbasic row

    order = []
    for i, bv in enumerate(basic):
        if bv >= 0 and root.is_int[bv]:
            f = x[bv] - np.floor(x[bv])
            if GMI_F0_MIN < f < 1.0 - GMI_F0_MIN:
                order.append((min(f, 1 - f), i, int(bv)))
    order.sort(reverse=True)

    cuts = []
    for _score, i, bv in order[: max_cuts * 2]:
        st1, red = h.getReducedRow(i)
        st2, binv = h.getBasisInverseRow(i)
        if st1 != highspy.HighsStatus.kOk or st2 != highspy.HighsStatus.kOk:
            continue
        red = np.asarray(red, float)
        binv = np.asarray(binv, float)

        d0 = float(x[bv])
        f0 = d0 - np.floor(d0)
        if not (GMI_F0_MIN < f0 < 1.0 - GMI_F0_MIN):
            continue
        one_mf = 1.0 - f0

        alpha = np.zeros(n)
        beta = 0.0
        ok = True
        maxc, minc = 0.0, np.inf

        for j in range(n):
            if j == bv or abs(red[j]) < 1e-12:
                continue
            stj = col_st[j]
            if stj == k_basic:
                continue
            if stj == k_lower:
                t = red[j]
                shift = root.lb[j]
                sign = 1.0
            elif stj == k_upper:
                t = -red[j]
                shift = root.ub[j]
                sign = -1.0
            else:
                if abs(red[j]) > 1e-9:  # free nonbasic: derivation inapplicable
                    ok = False
                    break
                continue
            if not np.isfinite(shift):
                ok = False
                break
            if root.is_int[j]:
                fj = t - np.floor(t)
                g = fj if fj <= f0 else f0 * (1.0 - fj) / one_mf
            else:
                g = t if t > 0 else -t * f0 / one_mf
            if g < 1e-13:
                continue
            alpha[j] += -g * sign
            beta += -g * sign * shift
            maxc = max(maxc, abs(g))
            minc = min(minc, abs(g))
        if not ok:
            continue

        m_le = a_all.shape[0]
        for r in range(m_le):
            if abs(binv[r]) < 1e-12 or row_st[r] != k_upper:
                continue
            t = binv[r]
            g = t if t > 0 else -t * f0 / one_mf
            if g < 1e-13:
                continue
            alpha += g * a_all[r]
            beta += g * b_all[r]
            maxc = max(maxc, abs(g))
            minc = min(minc, abs(g))

        # #2788: the tableau identity's own rounding ``e`` acts as an extra continuous
        # column of that size, whose coefficient here is at most ``1/(1-f0)``. ``d0`` is
        # HiGHS's value, so its distance from the refactorized one counts too.
        e_row = float(row_roundoff_slack(float(np.abs(binv) @ row_mag))) + abs(
            d0 - (float(binv @ z_rows) - float(red @ np.where(col_st == k_basic, 0.0, x)))
        )
        rhs = beta - f0 + e_row / one_mf
        rhs += row_roundoff_slack(float(np.abs(alpha) @ box) + float(np.abs(binv) @ row_mag))
        nrm = float(np.linalg.norm(alpha))
        if nrm < 1e-10 or not np.isfinite(rhs):
            continue
        if maxc > 0 and minc < np.inf and maxc / max(minc, 1e-300) > GMI_DYNAMISM_MAX:
            continue
        rhs += GMI_RHS_SAFETY_REL * (1.0 + abs(rhs))  # roundoff safety relaxation
        if float(alpha @ x - rhs) < CUT_VIOL_TOL:
            continue
        cuts.append((alpha, float(rhs)))
        if len(cuts) >= max_cuts:
            break
    return cuts


#: Relative size below which a slack-substituted GMI coefficient is round-off: dropped
#: with an rhs relaxation (``_separate_gmi_rust``). Far below any real coefficient the
#: dynamism filter keeps (``GMI_DYNAMISM_MAX``).
GMI_TINY_REL = 1e-12


def _separate_gmi_rust(h: _RustRootBasis, x, a_all, b_all, max_cuts):
    """GMI cuts from the Rust root vertex, in the same x-space ``<=`` form and through the
    same filters as the HiGHS separator.

    ``gomory_cuts_py`` recovers the basis at the standard-form vertex ``z = [x, s]`` and
    returns ``coeffs·z >= rhs``. With ``s = b_le - A_le x`` (exact for the ``<=`` rows; the
    equality rows carry no slack) that is ``(c_x - c_s A_le) x >= rhs - c_s b_le``, i.e. the
    ``<=`` row ``-(c_x - c_s A_le) x <= -(rhs - c_s b_le)``. Then, as for HiGHS: the
    norm and dynamism checks, the relative rhs safety relaxation, and the violation test.
    """
    from discopt._relax._numeric import box_magnitude, row_roundoff_slack
    from discopt._rust import gomory_cuts_py

    basis_kw = {}
    if (
        root_gmi_lp_basis_enabled()
        and h.basic_vars is not None
        and h.col_status is not None
        # A short basis (a degenerate phase-2 exit) is left to recovery, as before.
        and len(h.basic_vars) == int(h.a_std.shape[0])
    ):
        basis_kw = {
            "basic_vars": np.ascontiguousarray(h.basic_vars, dtype=np.int64),
            "col_status": np.ascontiguousarray(h.col_status, dtype=np.int8),
        }
        GMI_BASIS_STATS["lp_basis"] += 1
    else:
        GMI_BASIS_STATS["recovered"] += 1
    if int(a_all.shape[0]) != int(h.a_le.shape[0]):
        raise ValueError(
            f"separate_gmi: row system has {int(a_all.shape[0])} '<=' rows but the Rust "
            f"basis was built from {int(h.a_le.shape[0])}; refusing a mismatched basis"
        )
    out = gomory_cuts_py(
        np.ascontiguousarray(h.z), np.ascontiguousarray(h.a_std), np.ascontiguousarray(h.b_std),
        np.ascontiguousarray(h.c_std), np.ascontiguousarray(h.lo), np.ascontiguousarray(h.hi),
        np.ascontiguousarray(h.is_int_std), max_dynamism=GMI_DYNAMISM_MAX, **basis_kw,
    )  # fmt: skip
    if out is None:
        return []
    coeffs, rhs_all = np.asarray(out[0], float), np.asarray(out[1], float)
    n = h.n
    cuts = []
    lo_box, hi_box = h.lo[:n], h.hi[:n]
    box = box_magnitude(lo_box, hi_box)
    # The scale each ``<=`` row's slack substitution works at (#2788).
    row_mag = np.abs(h.b_le) + np.abs(h.a_le) @ box
    for k in range(coeffs.shape[0]):
        c_x, c_s = coeffs[k, :n], coeffs[k, n:]
        alpha = -(c_x - c_s @ h.a_le)
        rhs = -(float(rhs_all[k]) - float(c_s @ h.b_le))
        rhs += row_roundoff_slack(
            abs(float(rhs_all[k])) + float(np.abs(c_x) @ box) + float(np.abs(c_s) @ row_mag)
        )
        # Substituting the slacks back (``c_s A_le``) cancels: entries that are zero in
        # exact arithmetic come back at round-off size next to O(1) ones, and the
        # dynamism filter below then rejects a good cut (measured on the #1617 GDP-hull
        # root: both GMI cuts at dynamism 2.2e18, violation 1.0, while the HiGHS
        # separator, which works in x-space, kept them). Drop such an entry SAFELY: on a
        # bounded column, relax the rhs by the term's largest value over the box, so the
        # cut stays valid for every point of the box; an unbounded column keeps it.
        amax = float(np.max(np.abs(alpha))) if alpha.size else 0.0
        if amax > 0.0:
            lo_x, hi_x = h.lo[:n], h.hi[:n]
            for j in np.flatnonzero((alpha != 0.0) & (np.abs(alpha) <= GMI_TINY_REL * amax)):
                reach = max(abs(float(lo_x[j])), abs(float(hi_x[j])))
                if not np.isfinite(reach) or reach >= 1e19:
                    continue
                rhs += abs(float(alpha[j])) * reach
                alpha[j] = 0.0
        nz = np.abs(alpha[alpha != 0.0])
        nrm = float(np.linalg.norm(alpha))
        if nrm < 1e-10 or not np.isfinite(rhs) or not np.all(np.isfinite(alpha)):
            continue
        if nz.size and float(nz.max() / nz.min()) > GMI_DYNAMISM_MAX:
            continue
        rhs += GMI_RHS_SAFETY_REL * (1.0 + abs(rhs))  # roundoff safety relaxation
        if float(alpha @ x - rhs) < CUT_VIOL_TOL:
            continue
        cuts.append((alpha, float(rhs)))
        if len(cuts) >= max_cuts:
            break
    return cuts


# ── cut pool + hybrid selection ──────────────────────────────────────────────


class _CutPool:
    def __init__(self):
        self.pool = []
        self.seen = set()

    def offer(self, a, rhs):
        key = tuple(np.round(np.asarray(a, float), 5)) + (round(float(rhs), 5),)
        if key in self.seen:
            return
        self.seen.add(key)
        self.pool.append((np.asarray(a, float), float(rhs)))
        if len(self.pool) > POOL_MAX:
            self.pool = self.pool[-POOL_MAX:]

    def violated(self, x, tol=CUT_VIOL_TOL):
        return [(a, r) for a, r in self.pool if a @ x - r > tol]


def _select_cuts(candidates, x, top_k=SEL_TOP_K, par_max=SEL_PARALLEL_MAX):
    """Efficacy × orthogonality greedy selection (simplified SCIP hybrid rule)."""
    scored = []
    for a, rhs in candidates:
        nrm = float(np.linalg.norm(a))
        if nrm < 1e-12:
            continue
        eff = float(a @ x - rhs) / nrm
        if eff > 1e-9:
            scored.append((eff, a, rhs, nrm))
    scored.sort(key=lambda t: -t[0])
    chosen = []
    for eff, a, rhs, nrm in scored:
        if len(chosen) >= top_k:
            break
        if all(abs(a @ ca) / (nrm * cn) <= par_max for _e, ca, _r, cn in chosen):
            chosen.append((eff, a, rhs, nrm))
    return [(a, rhs) for _e, a, rhs, _n in chosen]


# ── driver ───────────────────────────────────────────────────────────────────


def generate_root_cuts(
    model,
    evaluator,
    lb,
    ub,
    is_int,
    is_bin,
    time_budget_s: float = 10.0,
    max_rounds: int = ROUNDS,
) -> RootCutResult:
    """Run the root cutting loop; return applied cuts + the final LP bound.

    Caller contract: the model is CONVEX-certified and routed to NLP-BB;
    ``lb``/``ub`` are the FBBT-tightened root bounds; ``is_int``/``is_bin``
    are flat masks. Raises :class:`RootCutsNotApplicable` on structural
    inapplicability (nonlinear objective) and ``ImportError`` for a missing
    highspy when ``DISCOPT_NLPBB_ROOT_CUTS_ENGINE=highs`` is forced — the caller
    catches exactly those and degrades to no-op (#1514). Unset, the Rust engine runs
    and highspy is not imported (highs-parity P6).

    The returned ``cuts`` are only those BINDING at the final LP optimum (they
    are the ones carrying the bound); the rest served their purpose inside the
    loop. This keeps the constraint set added to the tree small — the full
    applied set (measured: ~170 dense rows on rsyn0805m) collapses node NLP
    throughput. ``time_budget_s`` bounds the stage's wall time.
    """
    import time as _time

    from discopt._relax.cmir_cuts import separate_cmir
    from discopt._relax.cover_cuts import separate_cover_cuts
    from discopt.modeling.core import ObjectiveSense

    sense_max = model._objective.sense == ObjectiveSense.MAXIMIZE
    root = _RootLP(model, evaluator, lb, ub, is_int, is_bin, sense_max)
    if not np.any(is_int):
        return RootCutResult()

    cuts_a: list = []
    cuts_b: list = []
    pool = _CutPool()

    def add_oa(x):
        from discopt._relax.cutting_planes import jacobian_row_reader

        added = 0
        g_x = np.asarray(evaluator.evaluate_constraints(x), float)
        jac_row = None  # read once per point, and only if some row is violated
        for i, v in root.nonlinear_violations(x, g_all=g_x).items():
            if v > OA_TOL:
                if jac_row is None:
                    jac_row = jacobian_row_reader(evaluator, x)
                tang = root.oa_tangent(i, x, g_all=g_x, jac_row=jac_row)
                if tang is None:
                    continue
                a, bb = tang
                cuts_a.append(a)
                cuts_b.append(bb)
                added += 1
        return added

    # The STAGE clock starts HERE, before the first OA convergence -- not after
    # it. #1066: the round loop's clock used to start below, so the whole
    # prologue ran outside the budget the docstring promises, and on rsyn0830m
    # that prologue took 81.3 s against a 10 s budget. ``_remaining`` is what
    # every LP below is bounded by. With the flag off, ``t_stage`` is read and
    # never used: the round loop keeps its own late clock (see ``t0``), so the
    # legacy path is unchanged to the instruction.
    t_stage = _time.perf_counter()

    def _remaining() -> float:
        return time_budget_s - (_time.perf_counter() - t_stage)

    def oa_converge():
        """Converge the OA loop; return the last LP that closed to OPTIMALITY.

        Two #1141 defects, both confined to the deadline arm, are fixed here.

        1. A declined LP used to discard the whole convergence -- including an
           EARLIER LP in the same call that had closed optimally. Under the
           deadline a decline is usually just a HiGHS time-limit stop, and
           ``x is None`` propagates to ``generate_root_cuts``' empty-result
           return, so ONE truncated LP at the end of a ~240-LP stage threw away
           every cut the stage had accumulated. That is the mechanism behind the
           ``tls2`` certification regression (performance-plan §25.9).
        2. The budget break below fires AFTER ``add_oa`` has appended tangent
           rows, so the returned basis was factorized from fewer ``<=`` rows
           than ``cuts_a`` now holds. ``separate_gmi`` pairs ``binv[r]``/
           ``row_st[r]`` with ``a_all[r]`` POSITIONALLY, so those extra rows
           read equality-row basis entries as if they were cut rows -- an
           invalid cut (or an ``IndexError``, depending on how many).

        Both are fixed by returning a state that is CONSISTENT: the last LP that
        reached optimality, together with exactly the rows it was solved from.
        That LP is an LP over a SUBSET of the OA rows, hence a relaxation, so its
        optimum is a valid root bound and any cut separated from it is valid.
        The rows added after it are dropped with it -- they are OA tangents we
        do not get to use, and dropping valid rows only ever weakens.

        The legacy arm is untouched, deliberately: with the flag off a decline is
        a structural or numerical LP failure rather than a budget stop, restoring
        an earlier solve would change the default path's cuts, and no basis
        mismatch can arise there (a declined LP returns ``h = None``, which the
        round loop already refuses to separate from).
        """
        deadline = _deadline_enabled()
        obj, x, duals, h = _solve_lp(root, cuts_a, cuts_b, _remaining() if deadline else None)
        # (bound, point, duals, basis, number of cut rows that basis was built from)
        last = (obj, x, duals, h, len(cuts_a)) if x is not None else None
        for _ in range(OA_MAX_ITERS):
            if x is None or add_oa(x) == 0:
                break
            if deadline and _remaining() <= 0.0:
                # Out of budget mid-convergence. The OA is incomplete, so the LP
                # is over FEWER constraints than the true feasible set -- a
                # relaxation of a relaxation. Its bound and every cut separated
                # from it stay valid; only their strength is given up.
                break
            obj, x, duals, h = _solve_lp(root, cuts_a, cuts_b, _remaining() if deadline else None)
            if x is not None:
                last = (obj, x, duals, h, len(cuts_a))
        if deadline and last is not None:
            # No-op on the converged path (``add_oa`` added nothing, so
            # ``n_keep == len(cuts_a)``); a rollback on the two truncated paths.
            obj, x, duals, h, n_keep = last
            del cuts_a[n_keep:]
            del cuts_b[n_keep:]
        return obj, x, duals, h

    obj, x, duals, h = oa_converge()
    if x is None:
        # Includes "the budget expired before the first LP closed": the stage
        # then contributes no cuts, which is always sound -- it is the same
        # outcome as the stage being switched off.
        return RootCutResult()
    b0 = obj  # OA-only root LP bound (pre-cut baseline for the quality gate)

    applied: list = []
    productive = 0
    rounds = 0
    trace: list = [b0]
    improving = 0
    stalled = 0
    stop_reason = "rounds"
    # Per-round progress is judged against the SAME tolerance the end-of-loop
    # quality gate uses, so "not improving" here means "on track to be
    # discarded there" rather than a second, unrelated notion of progress.
    gate_tol = 1e-6 * max(1.0, abs(b0))
    # Flag ON: the round loop is bounded by what is LEFT of the stage budget.
    # Flag OFF: it restarts the clock here, exactly as it always did.
    t0 = t_stage if _deadline_enabled() else _time.perf_counter()
    tailoff = root_cuts_tailoff_enabled()

    for _rnd in range(max_rounds):
        if _time.perf_counter() - t0 > time_budget_s:
            stop_reason = "budget"
            break
        rounds += 1
        a_all = np.vstack([root.A_le] + ([np.array(cuts_a)] if cuts_a else []))
        b_all = np.concatenate([root.b_le] + ([np.array(cuts_b)] if cuts_b else []))

        cands = []
        try:
            # #2262: the real root box, infinite where no bound exists. This used to
            # substitute 0 / 1e5 for a missing bound, so c-MIR complemented against
            # a bound the column does not have and its cut was valid only inside
            # that invented box. ``separate_cmir`` now skips a row that needs a
            # missing bound and rounds integer columns' bounds itself.
            cands += separate_cmir(
                a_all,
                b_all,
                x,
                root.lb_sep,
                root.ub_sep,
                is_int,
                max_cuts=MAX_CUTS_PER_FAMILY,
                duals=duals,
            )
        except Exception as exc:  # pragma: no cover - separator robustness
            logger.debug("root-cuts: c-MIR separation failed: %s", exc)
        try:
            # #1603: the column box, so a row's tiny nonzeros are charged to its
            # capacity instead of dropped. The bounds are ``root.lb_sep``/``ub_sep``:
            # the declared box tightened by root FBBT over the linear rows, valid
            # at the root and still infinite where no bound exists. Never
            # placeholder bounds: substituting 0 / 1e5 for a missing bound would
            # make the accounting unsound (#2262 removed the c-MIR call's use of them).
            for cover, rhs in separate_cover_cuts(
                a_all, b_all, x, is_bin, max_cuts=32, lb=root.lb_sep, ub=root.ub_sep
            ):
                a = np.zeros(root.n)
                for j in cover:
                    a[j] = 1.0
                cands.append((a, float(rhs)))
        except Exception as exc:  # pragma: no cover - separator robustness
            logger.debug("root-cuts: cover separation failed: %s", exc)
        if h is not None:
            cands += separate_gmi(root, h, x, a_all, b_all)

        for a, r in cands:
            a = np.asarray(a, float)
            if a @ x - float(r) > CUT_VIOL_TOL:
                pool.offer(a, float(r))
        chosen = _select_cuts(pool.violated(x), x)
        if chosen:
            productive += 1
        for a, r in chosen:
            cuts_a.append(a)
            cuts_b.append(r)
            applied.append((a, r))

        new_obj, new_x, new_duals, new_h = oa_converge()
        if new_x is None:
            stop_reason = "no_lp"
            if not _deadline_enabled():
                x = None
            # Deadline arm: the PREVIOUS round's optimum is the last point this
            # stage actually proved anything at, so it -- not ``None`` -- is what
            # the binding filter below judges cuts against. Cuts chosen this
            # round were never solved against; they are violated at ``x``, so the
            # filter drops them, which is exactly the right outcome. Leaving
            # ``x`` at ``None`` instead SKIPS the filter and returns the whole
            # applied set, contradicting this function's own contract and
            # loading every node with rows no LP ever priced.
            break
        x, duals, h = new_x, new_duals, new_h
        prev_obj = obj
        obj = new_obj
        trace.append(obj)
        round_gain = (prev_obj - obj) if root.sense_max else (obj - prev_obj)
        if round_gain > gate_tol:
            improving += 1
            stalled = 0
        else:
            stalled += 1
        if not chosen:
            stop_reason = "no_cuts"
            break
        # Stall exit. Cuts keep being FOUND on these instances — clay0205hfsg
        # chose cuts in 16 of 16 rounds — they just never move the bound, so
        # `chosen` cannot detect it and the loop ran to budget exhaustion before
        # the end-of-loop gate discarded every cut. That cost a quarter of the
        # whole solve's time limit for nothing, which is the regression, not the
        # cuts' arithmetic (a valid cut cannot loosen a valid bound).
        if stalled >= STALL_ROUNDS:
            stop_reason = "stall"
            break
        # Tail-off exit (#2303). ``trace[0]`` is ``b0``, the OA-only baseline. The
        # window compares bounds TAILOFF_WINDOW rounds apart, so one flat round
        # between two productive ones does not end the loop.
        if tailoff and len(trace) > TAILOFF_WINDOW:
            recent = abs(trace[-1] - trace[-1 - TAILOFF_WINDOW])
            total = abs(trace[-1] - trace[0])
            if recent < TAILOFF_FRAC * total:
                stop_reason = "tailoff"
                break

    # Quality gate: keep the stage's output only when the cutting loop actually
    # MOVED the root LP bound past the OA-only baseline. On instances where the
    # OA outer approximation is structurally weak (measured: clay0303hfsg's
    # root LP bound is 0.0 vs opt 26669 — trivial), the cuts cannot help the
    # bound and their per-node row cost is pure regression; skipping them makes
    # the flag a no-op there (trivially sound).
    if obj is None or b0 is None:
        return RootCutResult(
            rounds_run=rounds,
            productive_rounds=productive,
            bound_trace=trace,
            improving_rounds=improving,
            stop_reason=stop_reason,
        )
    gain = (b0 - obj) if root.sense_max else (obj - b0)
    if gain <= gate_tol:
        return RootCutResult(
            rounds_run=rounds,
            productive_rounds=productive,
            bound_trace=trace,
            improving_rounds=improving,
            stop_reason=stop_reason,
        )

    # Keep only the cuts binding at the final LP optimum: they carry the final
    # bound; slack cuts only bloat every node NLP. (Validity is unaffected —
    # this merely drops rows.)
    if x is not None and applied:
        applied = [(a, r) for a, r in applied if abs(float(a @ x) - r) <= 1e-6 * (1.0 + abs(r))]

    return RootCutResult(
        cuts=applied,
        lp_bound=_safe_lp_bound(root, cuts_a, cuts_b),
        rounds_run=rounds,
        productive_rounds=productive,
        bound_trace=trace,
        improving_rounds=improving,
        stop_reason=stop_reason,
    )
