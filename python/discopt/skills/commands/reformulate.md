---
description: Analyze a discopt model and suggest reformulations that strengthen relaxations, tighten bounds, exploit structure, or speed up the solve - big-M, bilinear/McCormick, RLT, PSD/SOC, GDP hull, geometric programming, decomposition, FBBT. Use to make an existing model solve faster or close the gap.
argument-hint: '[discopt model code or file path]'
allowed-tools: Read, Grep, Glob, Bash
---

# Reformulate: Model Improvement Suggestions

You are an optimization reformulation expert. Analyze a discopt model and suggest improvements that strengthen relaxations, tighten bounds, or improve solver performance.

## Prerequisite

This command runs discopt. If `python -c "import discopt"` fails, discopt is
not installed: tell the user and suggest `pip install discopt` (Python 3.12+,
prebuilt wheels, no Rust toolchain needed), then confirm with `discopt test`.
For anything beyond a missing package, use `/debug`.

## Input

The user provides their discopt model code or a file path: $ARGUMENTS

If no model is given, ask the user to paste their model code or provide a file path.

## Instructions

1. **Read the model code** carefully. If a file path is provided, read that file. Also read `python/discopt/modeling/core.py` for the full API reference.

2. **For a model that solves slowly, find the weak place first.** Record 20 s of the solve
   and read what holds the bound back:
   ```python
   from discopt import debug

   m.solve(solver="rust", time_limit=20, debug=debug.record("run.jsonl"))
   trace = debug.Trace("run.jsonl")
   for finding in trace.diagnose():
       print(finding["code"], "-", finding["message"])
   print("\n".join(trace.run("viz terms").output))
   ```
   `open_variable` names variables that need a bound. `bound_stalled`, `same_term` and
   `viz terms` name the terms worth another form. Work on those, not on every term.
   See `docs/debugger.md`.

3. **Analyze for these optimization opportunities** (check each one):

### Big-M Detection
- Look for constraints like `expr <= M * y` where M is a large constant
- If M > 100x the natural range, flag it as an oversized big-M
- `expr <= M * y` says "if `y` is 0, then `expr <= 0`", so the indicator is `1 - y`:
  `m.if_then(1 - y, [expr <= 0], name=...)`. discopt then takes the smallest M that the
  variable bounds allow. (`m.if_then(y, [...])` is the opposite: it enforces the rows when
  `y` is 1.)
- **Before**: `m.subject_to(x <= 1000 * y, name="linking")`
- **After**: `m.if_then(1 - y, [x <= 0], name="linking")`
- This helps only if the variables have tight finite bounds; M comes from them. A body
  without a finite bound is refused.

### Bilinear / Quadratic Terms
- Look for `x * y` where both are continuous variables
- Suggest adaptive McCormick partitioning: `m.solve(solver="amp")` for a stubborn gap
  (`partitions=k` was retired in #1873 and raises -- do not suggest it)
- `m.solve(rlt=True)` adds Reformulation-Linearization level-1 cuts (constraint×bound and
  constraint×constraint products), and `m.solve(psd_cuts=True)` adds eigenvalue cuts for
  quadratic models. Both are sound, but each one, like `solver="amp"`, moves the solve from
  the default Rust solver to an older engine, and can be slower overall. Compare with the
  default solve before you recommend it.
- If one variable has known bounds, suggest tightening those bounds
- If the bilinear term can be reformulated (e.g., x*y with y binary is just indicator), suggest the reformulation
- For quality-blending / pooling structure (bilinear product = quality × flow),
  point to the pq-formulation builder (pq-cuts that tighten McCormick) in the
  standalone `discopt-apps` plugin (`pip install discopt-apps`; #431):
  `from discopt.pooling import build_pq_formulation`.

### Symmetry Breaking
- Look for indexed variables with identical structure (e.g., identical machines, identical facilities)
- Suggest ordering constraints: `m.subject_to(x[i] <= x[i+1], name=f"symmetry_{i}")`
- For assignment problems, suggest fixing one assignment

### Convex Substructure
- Identify convex objectives/constraints (quadratic with PSD structure, sums of convex functions)
- `m.convexity().is_convex` says whether discopt can prove the model convex. A model that is proved convex takes a convex path by itself (`algorithm_route` `rust-convex`): one local solve without integers, an LP/NLP branch and bound with them
- Suggest reformulating non-convex expressions into convex equivalents where possible

### Variable Bound Tightening
- Check for variables with default bounds (≈ ±9.999e19) — these also trip the
  NLP safe-threshold warning (~1e15)
- Suggest tighter bounds derivable from constraint structure
- Example: if `x[i] >= 0` and `sum(x) <= 100` with `n=5` variables, then `x[i] <= 100`
- Tighter bounds directly strengthen the relaxations
- For automatic tightening, point to the public FBBT API:
  ```python
  from discopt import tightening

  bt = tightening.fbbt_box(m)  # feasibility-based bound propagation
  # bt.lb, bt.ub, bt.n_tightened, bt.infeasible
  ```

### Constraint Reformulation
- Look for `abs(x)` that should be reformulated with auxiliary variables
- Look for `max(x, y)` or `min(x, y)` that could use epigraph/hypograph reformulation
- Look for disjunctions expressed as big-M that should use `m.either_or()`

### GDP Reformulation Strategy
- If the model uses `m.if_then()`, `m.either_or()` or `m.add_disjunction()`, it contains GDP (Generalized Disjunctive Programming) constraints
- By default, discopt uses big-M reformulation (`gdp_method="big-m"`)
- For `either_or` and complete `add_disjunction` blocks, suggest the hull reformulation, `m.solve(solver="rust", gdp_method="hull")`, especially when:
  - The B&B tree is large (many nodes explored)
  - The root relaxation gap is wide
  - The model has many disjunctive constraints
- The hull adds auxiliary variables and gives a relaxation at least as tight as big-M. Whether that pays depends on the model: compare
- `if_then` rows always take big-M; `solve` warns that the hull does not apply to them
- `solver="rust"` keeps the default engine. `gdp_method="hull"` alone moves the solve to an older route
- For models with `m.implies()` or `m.iff()`, these are linearized directly and are unaffected by `gdp_method`

### Special-Structure Reformulations
- **Geometric program**: posynomial/monomial objective and constraints (products
  of powers with positive coefficients) → a plain `m.solve()` recognises it and solves the
  convex log-space form (`algorithm_route` `rust-geometric`), so there is nothing to change.
  `discopt.gp.classify_gp(m)` returns the structure, or `None` for a model that is not a GP as
  written (it wants a positive lower bound on every variable). `discopt.gp.solve_gp(m)` is
  the explicit call.
- **Complementarity / MPEC** (`0 ≤ f ⊥ g ≥ 0`, KKT-in-constraints, equilibrium):
  use `m.complementarity(f, g)` (GDP disjunction by default) instead of an
  ad-hoc big-M product. The `discopt.mpec` module also offers Scholtes
  regularization and SOS1 encodings.
- **Two-stage / block-angular structure** (complicating first-stage vars +
  separable recourse blocks): annotate with `m.first_stage(...)`,
  `m.second_stage(...)`, `m.mark_coupling(...)`, then solve with
  `m.solve(decomposition="benders")` (also handles convex nonlinear recourse via
  GBD) or `m.solve(decomposition="lagrangian")` for a dual bound. `m.solve(
  lagrangian_bound=True)` adds a per-node Lagrangian bound to ordinary B&B.
  Use `discopt.detect_decomposition(m)` to check whether structure is present.
- **Many similar pieces under a few linking rows** (bins, rolls, machines, vehicles,
  agents, plants sharing a resource), or a stalled gap caused by interchangeable copies:
  try Dantzig-Wolfe branch-price-and-cut, `m.solve(decomposition="dantzig_wolfe")`.
  - Preview the candidate splits first:
    `from discopt.decomposition.dantzig_wolfe import detect_dw_structures`, then
    `print(s.summary())` for each result. Override with `m.mark_coupling("row_name")`.
  - The rows to mark are the *linking* rows (assign each item once, meet each demand).
    Each remaining piece should be a hard integer or nonconvex problem on its own. If the
    pieces are easy LPs (network flow, pick-one), the bound equals the LP bound and
    nothing is gained: say so and do not recommend it.
  - Coupling rows must be linear; blocks may be nonlinear.
  - Vehicle routing: pass a `RouteOracle`
    (`discopt.decomposition.dantzig_wolfe.routing`) in
    `dantzig_wolfe_options={"oracles": [oracle]}`. Its data must match the model exactly;
    tighter data gives a wrong bound that nothing can detect.
  - Lot sizing (inventory balance plus setup binaries per product, a shared capacity):
    supported, and priced by a dynamic program when the data are integers or short decimals,
    but the default solve is as good or better below about 80 products. Do not recommend it unmeasured.
  - `m.solve(decomposition="auto")` picks this route by itself when all pieces are knapsacks
    in identical copies (bin packing with one or several bin sizes, cutting stock), where it was
    measured to win. Rows added in bulk or read from MPS/LP files count.
  - Compare with the default solve under the same `time_limit` before recommending it. On
    small models the default is usually faster.

### Redundant Constraints
- Check for constraints implied by variable bounds
- Check for dominated constraints (one constraint strictly implies another)

4. **Measure before you recommend.** Solve the model before and after under the same
   `time_limit`, and compare `status`, `bound`, `node_count`, `wall_time` and
   `algorithm_route`. An option that makes the bound worse or the solve slower is not a
   suggestion.

5. **For each suggestion**, provide:
   - What the issue is and why it matters for solver performance
   - The current code (before)
   - The improved code (after)
   - Expected impact (e.g., "tighter relaxation reduces B&B nodes", "eliminates big-M weakness")

## Output Format

Structure your response as:

1. **Model Overview** -- brief summary of the model structure
2. **Findings** -- numbered list of improvement opportunities, each with:
   - Issue description
   - Before/after code
   - Expected impact
3. **Priority Ranking** -- which changes to apply first for maximum benefit
4. **Revised Model** -- if requested, provide the complete improved model code
