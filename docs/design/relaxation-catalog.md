# Relaxation Catalog — Coverage for Global Optimality Certification

**Status:** living document · **Last audited:** 2026-06-16 (post #139/#148/#149 + the
relaxation-coverage work on this branch: full-function-set IR, prod/norm, rigorous α-BB,
FBBT extensions, convexity-lattice closure, and the exact bilinear→multilinear RLT hull) ·
**Scope:** convex/concave relaxations, interval/FBBT bound propagation, convexity detection,
and the dual-bound soundness rules used to certify global optima in spatial branch-and-bound.
**Bottom line:** relaxation *tightness* is now at SOTA parity for the factorable/polynomial
core; the remaining distance to BARON/SCIP is bound-tightening orchestration (§7).

This document catalogs every relaxation, operator, and function for which discopt can
produce a rigorous convex relaxation (and hence a valid bound for global optimality
certification), and records the gaps relative to SOTA global solvers (BARON, Couenne,
SCIP, ANTIGONE).

A function is **fully certifiable** only if all three hold along the global path:
1. the modeling API can build the node (`dm.*` / operator),
2. the node round-trips into the Rust IR (`MathFunc`) for FBBT + B&B, and
3. the default relaxation engine bounds it — the numpy factorable engine
   (`uniform_relax.py`) and the LP-form McCormick relaxation (`milp_relaxation.py`,
   `mccormick_lp.py`) built on it.

> **Re-audited 2026-10-22 (#1873).** Criterion 3 used to read "the JAX relaxation
> compiler has a rule", and this document's coverage claim was audited against that
> compiler. The compiler, and the McCormick-NLP route it served, were retired in #1873
> (`docs/dev/nlp-mccormick-route-retirement.md`): its bound never changed a result on the
> corpus. The claim was re-measured against the default engine by solving, for each of
> the 24 univariate functions the API exposes, `min f(x) - x*y` on a box inside `f`'s
> domain with a default `solve()`: **23 of 24 return a certified dual bound; `sign` does
> not** (status `feasible`, `bound=None`) — the default engine has no `sign` envelope.
> Its only one, `relax_sign`, lived in the retired compiler. §1–§3 below still give the
> envelope *rules*; a "Source:" naming a retired file is historical.
>
> **`sign` closed (#1873 follow-up).** `canonical_expr` used to refuse `sign`, so a model
> containing one was opaque to the relaxation. It is now a `call` node relaxed by
> `uniform_relax._build_sign`: the closed convex hull of its three-piece graph over the
> argument box, i.e. the enclosure `[sign(lo), sign(hi)]` (`interval_eval`) plus the two
> slanted sides through `(0, ∓1)`/`(hi, 1)` and `(lo, -1)`. Measured on seven `sign` models
> (`test_sign_envelope.py`), including a `sign(x) == 0` constraint and an unattained
> infimum: all seven certify, every bound at or below the true optimum, where before three
> of four had `bound=None` and the fourth ran to its limit. **24 of 24 now certify.**

So every function the modeling API exposes satisfies (1), (2) and (3). What remains are *tightness* gaps (§5) and the curvature/FBBT coverage
notes.

---

## 1. Operator relaxations (arithmetic core)

Source (historical): `python/discopt/_relax/mccormick.py`, retired in #1873. The default
engine applies the same rules in `milp_relaxation.py` (lifted products and quotients) and
`uniform_relax.py`. Convention: each rule gives `(cv, cc)` with `cv ≤ f ≤ cc`; convex parts
are exact, concave parts use secant lines.

| Operator | Node | Function | Underestimator | Overestimator | Notes |
|---|---|---|---|---|---|
| `x + y` | `BinaryOp("+")` | `relax_add` | exact | exact | additive, tight |
| `x - y` | `BinaryOp("-")` | `relax_sub` | exact | exact | tight |
| `-x` | `UnaryOp("neg")` | `relax_neg` | exact | exact | tight |
| `x * y` | `BinaryOp("*")` | `relax_bilinear` | max of 2 affine | min of 2 affine | **McCormick envelope = convex hull** of bilinear term |
| `x / y` | `BinaryOp("/")` | `relax_div` | via `x·(1/y)` | same | requires `0 ∉ [y_lb, y_ub]`; reciprocal convex/concave by sign |
| `1/y` | (internal) | `_relax_reciprocal` | `1/y` or secant | secant or `1/y` | sign-split |
| `x ** n` (int) | `BinaryOp("**")` | `relax_pow` / `relax_power_int` | even: `x^n`; odd: tangent/piecewise | secant / piecewise secants | odd powers: 3-regime split at the inflection |
| `x ** α` (frac) | `BinaryOp("**")` | inline + `relax_signomial` | `0<α<1` concave, `α>1` convex | secant | requires `x_lb > 0`; general `x^y → exp(y·log x)` |
| `abs(x)` | `UnaryOp("abs")` | `relax_abs` | `|x|` | secant if `0 ∈ int`, else exact | convex; exact when interval excludes 0 |

The bilinear and reciprocal envelopes are the exact convex hulls — the same factorable
foundation BARON/Couenne use. Trilinear and higher products are **not** exact hulls (§3, §5.D).

---

## 2. Univariate function relaxations

Source (historical): `mccormick.py` + `envelopes.py`, dispatched by `relaxation_compiler.py`
— all retired in #1873. The default engine's univariate envelopes are the
`_UNIVARIATE_FN` table in `uniform_relax.py` (plus `_build_abs` and `_build_sign`). Every
row below certifies on the default path (re-audit above); the "Relaxation" column names the
retired function, except `sign`, whose entry is the default engine's.

| Function | Relaxation | Curvature handling |
|---|---|---|
| `exp` | `relax_exp` | convex: cv exact, cc secant |
| `log`, `log2`, `log10` | `relax_log[2/10]` | concave: cc exact, cv secant |
| `sqrt` | `relax_sqrt` | concave |
| `x²` (`x**2`) | `relax_square` | convex |
| `sin`, `cos` | `relax_sin` / `relax_cos` | regime-based; `[-1,1]` if width ≥ 2π |
| `tan` | `relax_tan` | inflection at k·π, 3-regime |
| `atan` | `relax_atan` | convex/concave by sign |
| `asin`, `acos` | `relax_asin` / `relax_acos` | 3-regime |
| `sinh` | `relax_sinh` | convex/concave by sign |
| `cosh` | `relax_cosh` | convex |
| `tanh` | `relax_tanh` | concave/convex by sign |
| `sigmoid` | `relax_sigmoid` | 3-regime logistic |
| `softplus` | `relax_softplus` | convex |
| `sign` | `_build_sign` (`uniform_relax.py`) | closed convex hull of the 3-piece graph: `[sign(lo), sign(hi)]` plus the slanted sides; exact, but a box with `0` inside keeps both slanted sides until branching separates the regimes |
| `asinh` | `relax_asinh` (envelopes) | sign-split |
| `acosh` | `relax_acosh` (envelopes) | concave |
| `atanh` | `relax_atanh` (envelopes) | sign-split |
| `erf` | `relax_erf` (envelopes) | inflection at 0 |
| `log1p` | `relax_log1p` (envelopes) | concave |
| `expm1` | `uniform_relax._UNIVARIATE_FN` | convex |

**IR/builder status (now complete).** The Rust `MathFunc` enum
(`crates/discopt-core/src/expr.rs`) carries the full set — including `Asinh, Acosh,
Atanh, Erf, Log1p, Sigmoid, Softplus` (added to close gap A) and `Norm1, Norm2, NormInf`.
The modeling API exposes builders for all of them, including `atan/asin/acos`
(`modeling/core.py`) and `sinh/cosh` (added to close gap C).

### Bivariate / n-ary

| Function | Builder | Relaxation | Notes |
|---|---|---|---|
| `min(x,y)` | `dm.minimum` | `relax_min` | concavity-preserving (issue #27a); not naive pointwise min |
| `max(x,y)` | `dm.maximum` | `relax_max` | convexity-preserving |
| `min`/`max` over n terms | `xs.min()` / `xs.max()`, `dm.minimum(*terms)` | **balanced** fold of the binary nodes above | #1238. The relaxation stays binary *by measurement*: `uniform_relax._build_multivar` already emits the exact convex-hull facets `w ≥ a_i` / `w ≤ a_i` for `len(args) ≥ 2`, and a fold's intermediate auxes project straight out of that system — 300/300 fixed-box comparisons give the fold and an n-ary node the **same** bound (performance-plan §64). An n-ary *node* is not emitted: the value/interval consumers read `args[0], args[1]` and would drop the rest, which in FBBT is a wrong bound, not a loose one — the same reason `nl_parser.rs` folds `o11`/`o12` to binary (C-8). The balanced shape is for depth: `ceil(log2 n)` rather than `n-1`. |
| `if_else` | `dm.if_else` | lowers to max/min + aux var | GDP/big-M |
| `norm(X, 2)`, 2-D `X` | `dm.norm` | `_build_spectral_norm` (#1903): `w >= u^T X v` for every singular pair of the box centre and `w >= +-x_ij` (valid for any unit pair, since `sigma_1 = max u^T X v`); aux bounds `[centre-cut minimum over the box, min(sigma_1(max|X|), sigma_1(C) + sigma_1(R))]` | sound for any box; exact at the centre, converges as branching shrinks the box; routed to the spatial B&B (non-differentiable at tied singular values) |
| `prod(x)` | `dm.prod` | recursive McCormick fold (corner-product interval tracking) | valid for any factor sign; not the exact hull |
| `norm(x, ord)` | `dm.norm` | norm-equivalence envelopes `max_i|x_i| ≤ ‖x‖_p ≤ Σ_i|x_i|` | L1/L2/L∞ in the IR (certified); other orders are evaluated on the POUNCE tape but have no envelope, so they get no certified bound |
| `entropy(x) = x·log x` | `FunctionCall("entropy", x)` | convex tangent-cut underestimator + secant over (univariate path) | convex on `x ≥ 0`; recovered from raw `x·log x` by `canonicalize_entropy` |
| `centropy(x, y) = x·log(x/y)` | `FunctionCall("centropy", x, y)` | jointly-convex **supporting-hyperplane (gradient) cuts** on the composite-multivariate lift, with LP-point separation | jointly convex on `x ≥ 0, y > 0` (Boyd & Vandenberghe §3.2.6); claimed only when both args are affine and the domain is provable (RELAX-1) — unlocks the MINLPLib `ex6_2_*` entropy family |

---

## 3. Composite / multivariate relaxations

Source: `factorable_reform.py`, `milp_relaxation.py`, `multivariate_mccormick.py`
(the latter now consumed by the reduced-space `mcbox` engine). The NLP-path envelopes in
`envelopes.py` / `relaxation_compiler.py` (trilinear, `relax_signomial_multi`,
`relax_fractional`, `relax_log_sum`, `relax_exp_bilinear`) were retired in #1873 with the
McCormick-NLP route; their bullets below are kept as the record of the rule.

The **LP** relaxation (`milp_relaxation.py`) carries explicit lifted product variables and
produces the **exact multilinear hull** (§6.D); the retired NLP-path envelopes were the
compositional (looser) counterparts.

- **Trilinear / multilinear `∏ xᵢ` (NLP path)** — `relax_trilinear` (single ordering) and
  `relax_trilinear_exact` (permutation-symmetric nested McCormick), auto-detected via
  `_try_extract_trilinear_chain`, and the recursive `prod` fold. These are sound but **not**
  the convex hull (at the box-midpoint linearization point recursive McCormick is
  order-invariant). The exact hull lives on the **LP path** — see §6.D.
- **Signomial / multilinear `∏ xᵢ^{aᵢ}`** — `relax_signomial_multi` via
  `exp(Σ aᵢ·log xᵢ)`; requires all `lb > 0`. Auto-detected via
  `_try_extract_signomial_factors`.
- **Repeated-factor lifting (PR #148)** — `factorable_reform.py` lifts mixed
  repeated-factor monomials (e.g. `x²·y → w·y`, `w == x²`) to bilinear form so the pipeline
  relaxes them; `milp_relaxation.py` (`_collect_lifted_bilinear_products`,
  `_collect_lifted_higher_products`, `_choose_trilinear_pair`) collects the lifted products
  into the LP relaxation, where the RLT cuts (§6.D) then make the **distinct-factor** product
  exact. (Repeated factors x², x³, … are themselves relaxed by the monomial-secant path.)
- **Distributed affine products (#1944, `DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS`, default
  on since #2896)** — `canonical_expr._Canonicalizer._distribute_affine_pair` rewrites
  `(c + a'x)·(d + b'y)` over disjoint variables as `cd + c b'y + d a'x + Σ aᵢbⱼ xᵢyⱼ`
  before the build. The per-pair McCormick envelopes imply the affine-form envelope (sum
  the scaled pair inequalities), so the result is never looser at equal form intervals. The
  Rust spatial search may clip a whole form by a fixed row (#2472), which the
  pairs do not see; the inequality RLT rows below usually recover it. The pairs hash-cons onto
  the columns of the same products written elsewhere. A product is distributed only if
  one of its pairs already exists elsewhere (no sharing, no gain: tanksize's tree doubled).
  Overlapping supports are refused, because a shared variable would turn its pair into a
  square.
- **Principal-minor cuts in the Rust spatial search (#2896, default on)** —
  for a product `x_i x_j` whose factors both have a lifted square, `v'Mv >= 0` on `M = [[1, x_i, x_j],
  [x_i, s_i, w], [x_j, w, s_j]]`, root only (`bnb/minor_cuts.rs`). Valid for any `v`, box-independent.
- **Flows through a pool in the Rust spatial search (#3013, `DISCOPT_POOL_FLOWS`, default on)** — where columns
  `y_j >= 0` have a common factor `p`, a homogeneous row that reads them and the `p y_j` by their sums is written for each
  part, over new columns `v_ij` that split its other columns as the `y_j` are (`bnb/flows.rs`). Linear, box-independent
  but for the ends of `v_ij`, added with the root relaxation. Gives the `p` form of a pooling model what the `q` form has.
- **c-MIR cuts in the Rust spatial search (#2904, default on)** — the MILP engine's path and
  tableau separators on the main tree's root LP (`bnb/kernel_mip_cuts.rs`). Box-local: they read envelope rows.
- **Constraint-factor RLT rows in the numpy relaxation (#1944, default on)** — two families over
  **existing products only**, the policy of SCIP's RLT separator: *linear equality ×
  variable* (`_emit_linear_equality_rlt`, `DISCOPT_RLT_LINEQ`, existing products
  only by default (`DISCOPT_RLT_LINEQ_MAX=0`); box-independent) and *linear inequality × bound factor*
  (`_emit_linear_inequality_rlt`, `DISCOPT_RLT_INEQ`). The latter carry the box they were
  built at, so the relaxation takes them from the **real** root-box build
  (`UniformRelaxation.root_box_rows`). They are valid in every sub-box and are never
  rebuilt per node. Both families are tagged `nonenvelope_rows`, so the producer never
  claims them as a term's McCormick rows.
- **Fractional `x/y`** — `relax_fractional`; sign-definite denominator clearing in
  `factorable_reform.py` (issue #130).
- **Joint `log(x+y)`, `exp`-bilinear** — `relax_log_sum`, `relax_exp_bilinear`.
- **Tsoukalas–Mitsos (2014) multivariate McCormick** — `multivariate_mccormick.py`,
  `_COMPOSITION_RULES` for `exp, log, log2, log10, sqrt, softplus, abs, tanh, atan,
  sigmoid, sinh`. Tighter univariate composition; sigmoidal spanning-zero case sound but
  loose (issue #51).

---

## 4. Relaxation strategies / backends

| Backend | File | What it does | Notes |
|---|---|---|---|
| ~~McCormick (NLP)~~ | ~~`mccormick.py`, `envelopes.py`, `relaxation_compiler.py`~~ | compositional cv/cc envelopes | **retired in #1873**: fired only for convex models with an explicit option, and its bound changed nothing in 36/36 measured pairs (`docs/dev/nlp-mccormick-route-retirement.md`); `mccormick_bounds="nlp"` is refused |
| **McCormick LP** | `mccormick_lp.py`, `milp_relaxation.py` | polyhedral **outer** approximation with **lifted bilinear aux columns**, solved as an LP | rigorous valid dual bound; tighter than the midpoint evaluator; default (`mccormick_bounds="auto"`) for a nonconvex model with relaxable nonlinearity |
| **α-BB (rigorous)** | `_alphabb_rigorous.py` (`rigorous_alpha`) | `f ∓ Σαᵢ(xᵢ−lb)(ub−xᵢ)`, α from a **sound interval Hessian + interval-Gershgorin** bound | auto-dispatched as the node-bound fallback (`solver._compute_alphabb_bound`); the rigorous α replaced the sampling estimator (C-17). The JAX `alphabb.py` and `relaxation_arithmetic="alphabb"` were retired in #1873 |
| **TM2014 multivariate** | `multivariate_mccormick.py` | tighter univariate composition | 11 ops; used by the reduced-space `mcbox` engine (`dm.custom` models) |
| **Partitioned McCormick (AMP)** | `solvers/amp.py`, `discretization.py` | adaptive domain partitioning | `solver="amp"`. The uniform `piecewise_mccormick.py` / `partitions>0` was retired in #1873 |
| ~~Outer approx / Chebyshev / Taylor / ellipsoidal~~ | ~~`oa_relax.py`, `polyhedral_oa.py`, `chebyshev_model.py`, `taylor_model.py`, `ellipsoidal_arith.py`~~ | affine OA cuts on a reference box | **retired in #1873** (`relaxation_arithmetic=` is refused) |
| ~~Learned (ICNN)~~ | ~~`learned_relaxations.py`, `icnn.py`~~ | input-convex NN relaxations | **retired in #1873**: no pretrained models ever shipped, so `use_learned_relaxations=True` always fell back |

**Bound tightening & cuts** (part of the global story, complementary to relaxations):
`obbt.py` (optimality-based bound tightening via per-variable LPs),
`nonlinear_bound_tightening.py` (pattern rules: `x**p` ranges, reciprocal bounds, plus the
convex-quadratic *ellipsoid* rule behind `DISCOPT_ELLIPSOID_BOUNDS`, default off: for a row
`x'Qx + c'x + d <= 0` with `Q` positive definite it returns the **exact** coordinate ranges
`x*_i +- sqrt(r^2 (Q^-1)_ii)`, recovering the cross-term coupling interval FBBT discards when
it evaluates `x_i x_j` as a product of independent intervals -- see issue #1193),
`crates/discopt-core/src/presolve/fbbt.rs` (forward/backward interval FBBT),
`cutting_planes.py` (RLT / OA / lift-and-project cuts), `cover_cuts.py` (knapsack cover
cuts), `monotonicity.py` (per-expression monotonicity for DCP composition; its interval-AD
`derivative_enclosure` also supplies the mean-value error bands of `dm.nonlinear_to_pwl`'s
outer mode, #1482, which made it production code).

---

## 5. Soundness of the dual bound (certification rules)

Certifying a global optimum requires the reported lower bound to be a **rigorous valid
dual bound**, not merely a feasible value. Two guards enforce this:

- **A local NLP value is not a bound for a nonconvex model (issue #120).** The
  since-retired McCormick-`nlp` bound evaluated the compiled relaxation at
  `x_cv == x_cc`, where every McCormick rule is *tight*, so it effectively minimized the
  original objective *locally*; for a nonconvex model that local optimum can lie
  **above** the true optimum. The guard that demoted it is now the direct fallback: when
  the LP relaxer is discarded for a nonconvex model, the node bound falls back to the
  rigorous α-BB underestimator (`solver.py`, `_lp_downgraded`). The **LP** path
  (`mccormick_lp.py`) is a polyhedral *outer* approximation and is therefore always a
  valid bound (and an infeasible LP is a rigorous fathom).
- **`gap_certified` guard (PR #139).** `SolveResult.__post_init__`
  (`modeling/core.py` ~line 1143) downgrades `gap_certified → False` and clears
  `bound`/`gap` whenever a result claims certification but `bound` is `None` or non-finite
  (e.g. a time-limit termination with a `−∞` lower bound). `status="infeasible"` is
  exempt (it certifies infeasibility, not a gap).
- **A convex node's NLP objective is not a bound either (issue #2067).** On a
  certified-convex model the node NLP's *optimum* bounds the node, but the solver returns
  the objective of an *approximate* minimiser, above that optimum by the interior-point
  method's terminal residuals. NLP-B&B imported it as the node bound, and QPLIB_8153's
  root sat 1.49e-7 past a reference point feasible to 2.7e-15 (the certified tree bound
  crossed it by 1.57e-7 on macOS). Both convex-mode node loops (`_solve_nlp_bb` and the
  spatial loop in `solve_model`) now import
  `solvers/convex_node_bound.convex_node_safe_bound` instead: every row and the objective
  are linearised at the node's point -- an outer approximation at *any* point of the box,
  because each is a convex function on the correct side (that is what the certificate
  proves) -- and the bound is the Neumaier-Shcherbina bound on that LP. The NLP objective
  is kept only as the incumbent value of an integral node; such a node's proved bound
  floors the tree bound (`TreeStats::safe_fathom_floor`), since the subtree it closes was
  proved only down to it. A node with no proved bound abstains (inherited parent bound).
  Measured cost: 2.7 ms/node median on QPLIB_8153; on a 48-instance convex panel, 0
  certificate changes and +0.3% to +5.8% nodes where it fired. The opt-out
  `DISCOPT_CONVEX_NODE_SAFE_BOUND=0` restores the unsound import, for A/B only.
- **Cut and FBBT rounding charges are not all enclosures (issue #2788).** Outer
  approximation, the root cuts and the Rust GMI separator relax a cut by its own rounding.
  Four of those charges are a fixed constant times eps and the row's magnitude, not directed
  rounding: `ROUNDOFF_OPS = 16` in GMI, `ROW_ROUNDOFF_OPS = 16` with its `nz/16` growth in
  FBBT, the few-ulp fallback of `tangent_rounding.py`, and the unit distance it assumes on an
  open box side. The Rust GMI separator also skips a charge below 1e-9
  (`ROUNDOFF_CHARGE_MIN`) and leaves it to the LP feasibility tolerance. Do not cite these as
  a rigorous enclosure.
- **GBD cuts (issue #2798).** `decomposition/benders/_lagrangian_bound.py` forms the
  Lagrangian cut and the objective floor in rational arithmetic, uses affine rows as written,
  and charges the evaluator's error in the nonlinear ones through `tangent_rounding.py`, so it
  inherits that module's two limits above. A master slope is rounded towards the finite side
  of its column; a column open on both sides with an inexact slope withholds the bound.
- **Open sides in tangents.** `tangent_rounding.close_open_sides` replaces an open side by
  the FBBT bound, so the unit distance above applies only where the rows imply none. On the
  in-repo `.nl` corpus (181 instances classified) 19 have a convex nonlinear part on an open
  side, and FBBT closes every such side on 17. The exceptions are `portfol_roundlot` (1 of 9
  left) and `cvxnonsep_psig40r` (42 of 83). FBBT is skipped above 20,000 columns plus rows.
  The longer distance makes the running error bound of a long polynomial row exceed what may
  be used directly; `_Monomials` then bounds each slope by the terms its own column is in,
  before the interval enclosure is tried (#2838).
- **Block symmetry before the LP/NLP master (`_relax/block_symmetry.py`, #2838).** Not a
  relaxation: it removes feasible points, whole relabelled copies of others, and keeps the
  optimal value. It needs a packing or assignment row over binaries and column permutations
  verified exactly on the expanded polynomial rows; columns of any other row are pinned. It
  fixes the entries above the diagonal of the partitioning orbitope (Kaibel and Pfetsch 2008,
  `kaibel2008packing`) and may first raise continuous bounds that no optimum needs. A point it
  removes is still a point of the model, so do not test it with "no valid point cut": test
  that every orbit keeps a member (`test_block_symmetry.py`). Rows written with arrays
  (`dm.sum(x, axis=1)`, `W @ x`) are written out first (`scalarize.expand_array_node`).

**Practical rule:** the rigorous dual-bound paths are **LP** (default for relaxable
nonlinearity), **α-BB**, and the **spatial B&B** that branches on them; the convex-NLP
bound is rigorous only when the model is convex, and then only through a proved bound
on the NLP's point (above), never through the NLP objective itself.

---

## 6. Gaps and deficiencies vs SOTA

### A. Native functions unreachable by the B&B core — RESOLVED

`asinh, acosh, atanh, erf, log1p, sigmoid, softplus` are now in the Rust `MathFunc`
enum with stable evaluation, FBBT forward intervals, and PyO3 conversion both ways, so
they round-trip into FBBT + B&B and are fully certifiable. (Also fixed: the `.nl` parser
previously approximated `atanh→atan`, `asinh→asin`, `acosh→acos`.)

### B. Hard error for prod / norm — RESOLVED

`dm.prod` and `dm.norm` are relaxed (prod via recursive McCormick; norm via
norm-equivalence envelopes). The Rust IR carries `Norm1/Norm2/NormInf`, so **L1, L2, L∞
are globally certified**; other integer orders are evaluated on the POUNCE tape (no JAX)
but have no envelope, so they get no certified bound. A latent bug was fixed:
the Rust evaluator for vector `norm2`/`prod` was a scalar stub returning **NaN** for array
arguments — it now reduces over the components.

### C. API/IR builder asymmetry — RESOLVED

`atan/asin/acos` (PR-side) and `sinh/cosh` (this branch) now have `dm.*` builders, so the
functions that already had relaxations + IR support are writable from native Python.

### D. Relaxation tightness gaps vs BARON — multilinear hull now exact (n ≤ cap)

- **Multilinear `∏ xᵢ` (n distinct factors): exact convex/concave hull implemented (this
  branch).** The LP path (`milp_relaxation.py`) materializes a lifted column `w_T` for every
  sub-product `T` and emits the RLT bound-factor product cuts: for every factor-subset `S`
  with `|S| ≥ 2`, the `2^{|S|}` degree-`|S|` products `∏_{i∈S}(sᵢxᵢ+cᵢ) ≥ 0`
  (`(x−xL)→(+1,−xL)`, `(xU−x)→(−1,xU)`). The `|S|=2` cuts are the McCormick envelopes; the
  `|S|≥3` cuts tie the higher products together. The full family is the exact hull (Rikun
  1997 / Meyer & Floudas 2004) — verified to match the box-vertex convex envelope to ~1e-14
  for n=3 and n=4. Each cut is a product of nonnegative bound factors, so it is individually
  valid (tightens, never invalidates). Capped at `DISCOPT_MULTILINEAR_RLT_MAX` factors
  (default 4) to bound the `2^n` growth; larger products keep the loose recursive chain.
  Gated by `DISCOPT_TRILINEAR_RLT` (default on).
- **Remaining multilinear gaps:** products with more than `DISCOPT_MULTILINEAR_RLT_MAX`
  factors fall back to recursive McCormick; `edge-concave` underestimators (Tardella; an
  alternative tighter family for some structures) are not generated; and the cuts are added
  densely rather than separated on demand (a cut-on-violation loop would scale to higher n).
- **Integer-multilinear exact envelope (issue #707, `DISCOPT_INTEGER_MULTILINEAR_REFORM`,
  default off).** The continuous multilinear hull above is still loose when the factors are
  *integer/binary-valued* (declared or implied): the exact continuous hull over the box
  `[0,3]²×[0,1]` need not be tight at the integer lattice. For a product of ≥3 factors where
  every factor but at most one is integer/binary, `integer_product_reform.py` binary-expands
  each integer factor and lifts the resulting binary monomials to their exact hull (n-ary
  AND + one big-M product for the lone continuous factor) — the per-integer-level envelope,
  a value-preserving algebraic identity. This generalizes the integer-*bilinear* pass to the
  trilinear/multilinear case (ex1252's `(c+1800·x15)·x0·x3·x18` objective, lifting its dual
  bound off the 5134 floor). Unlike the bilinear pass it is retained on the spatial path when
  residual *continuous* nonlinearity remains. Bound-changing → default-off pending the §5
  differential panel.
- **α-BB now wired in (resolved sub-item):** auto-dispatched as a fallback and selectable
  via `arithmetic="alphabb"`, with a rigorous interval-Hessian α.
- **No automatic relaxation tightening loop:** `obbt.py` and nonlinear bound tightening
  exist but there is no range-reduction / probing / duality-based loop coordinated with
  the relaxation the way BARON does. (Components present; orchestration is the gap.)
- **`sign`** gets the closed hull of its graph (`_build_sign`); it is tight on a box but
  converges only by branching across `0`, with no SOS / indicator reformulation.

### E. Bound propagation (FBBT) coverage — IMPROVED

Source: `crates/discopt-core/src/presolve/fbbt.rs`.

- **Forward** now includes an analytic branch-aware **`Tan`** (finite within a single
  branch, `entire()` only when an asymptote is crossed) in addition to the arithmetic ops
  and Exp/Log/Log2/Log10/Sqrt/Sin/Cos/Atan/Sinh/Cosh/Asin/Acos/Tanh/Abs and the new
  Asinh/Acosh/Atanh/Erf/Log1p/Sigmoid/Softplus. Norms → `[0,∞)` (sound; the array collapses
  to one node interval, so tightening comes from the relaxation, not FBBT). `MatMul → entire()`.
- **Backward** now inverts, besides `Add/Sub/Mul/Div/Pow`, `Neg/Abs`, the monotone set
  `Exp, Log, Log2, Log10, Log1p, Sqrt, Sinh, Asinh, Tanh, Atanh, Atan, Asin, Acos, Acosh,
  Cosh, Sigmoid, Softplus, Tan` (Tan within the forward input's branch). Remaining no-ops:
  periodic `Sin/Cos`, `Erf` (no std `erfinv`), and `Sign/Min/Max/Prod/Norm`.

### F. Convexity detection coverage — RESOLVED (for smooth unary atoms)

`convexity/lattice.py:unary_atom_profile` now assigns curvature to **19 atoms**:
`exp, log, log2, log10, sqrt, abs, cosh, sinh, tanh, asin, atanh, atan, asinh, erf, acos,
acosh, log1p` (PR #149) plus `softplus` (globally convex) and `sigmoid` (sign-split, joins
the `atan/asinh/erf` group) added on this branch, with matching sound interval enclosures
in `convexity/interval.py` / `interval_eval.py`. **Every smooth unary atom that has a
definable global or sign-conditioned curvature is now covered.** The remaining
`unary_atom_profile` returns `None` only for atoms where that is *correct*: `sin, cos, tan`
(periodic — no sign-based curvature; the interval-Hessian certificate handles them
region-wise) and `sign` (discontinuous). `min, max, prod, norm` are n-ary, not unary atoms;
`norm` is convex and could be added to the DCP *composition* rules (`rules.py`) as a future
enhancement.

**Termwise blocks (#2388, default ON, `DISCOPT_TERMWISE_CONVEXITY=0` opts out).**
`convexity/termwise.py` proves two block classes the composition rules cannot, exactly
(rational arithmetic on the dyadic coefficients, no interval Hessian):
`log((alpha(x) + beta(x) t)/(d0 + d1 x))` with `alpha`, `beta` affine (jointly concave iff
`N >= 0` at both `t` endpoints, a quadratic minimum in `x`; the arki0019-21 saturation
terms) and entropy blocks `p (c + sum rho_j log(kappa_j p / q_j))` over affine `p, q_j > 0`
(`chem`), with no finite upper bound needed (the `centropy` matcher above needs one). The
proof box is the declared box tightened by exact FBBT over the *linear* rows only, widened
by 1e-6, so it contains every LP relaxation point: the verdict flows into the DCP tangent
separation of `uniform_relax` as well as into `classify_model`. Two further exact rules share the flag: `log` of a product of concave
positives, and CES aggregators `(sum_i a_i prod_j b_j^{e_j})^{-q}` (`q > 0`), concave
when `q * sum_j(-e_j) <= 1` for every term, decided on the dyadic exponents. Once a
termwise proof is used, the convex-NLP certificate anchors its tangents only inside
the proof box and refuses a point outside it (`solver._termwise_certificate_region`).

**Convexity of the Lagrangian (`DISCOPT_SHOR_CERTIFICATE`, default ON).** A nonconvex
continuous model can still have a KKT point that proves its own global optimality: if
`L = f + sum lam_i c_i` is convex at that point's multipliers, the tangent of `L` is a global
bound. `convexity/lagrangian.py` proves it for a model that is quadratic throughout
(`Q_f + sum lam_i Q_i >= -delta I`, with `delta` charged against the bound). Any multipliers
give a valid bound; poor ones give a loose one. They come from Shor's semidefinite relaxation
(`convexity/shor.py`), tried before the heuristics by `_lagrangian_certificate.py`: they are
the best there are, the relaxation also suggests a start for the one local NLP that has to
meet the bound, and when it is infeasible its multipliers can prove that the model is. The step
ends as soon as the relaxation shows it cannot help. A second step, at the multipliers of a
local solution and row by row, was retired (`DISCOPT_LAGRANGIAN_CONVEX`, performance-plan
section 266)
({cite:t}`Shor1987`; clique by clique as in {cite:t}`Grone1984` and {cite:t}`Fukuda2001`,
and for power flow {cite:t}`Jabr2012`). The idea comes from Zhang's MINLPLib certificates
{cite:p}`Zhang2026Agentic`; the results behind it are in {cite:t}`Falk1969`, {cite:t}`More1993`, {cite:t}`Jeyakumar2007`, and, for
optimal power flow, {cite:t}`Lavaei2012` and {cite:t}`Molzahn2014`. Measurements:
`docs/dev/performance-plan.md` sections 239, 240, 242 and 266.

---

## 7. Distance to SOTA — status

The **relaxation layer** is now broadly SOTA-competitive: exact bilinear/trilinear/
multilinear hulls (RLT), factorable McCormick over the full function set, a rigorous
interval-Hessian α-BB fallback, the OA/Chebyshev/Taylor/ellipsoidal cut family, two
convexity-detection tracks (x-space + GP, §9), and FBBT in both directions.

**Done (this branch):**

1. **OBBT / range-reduction loop — DONE.** `obbt_tighten_root` runs a looped OBBT over the
   McCormick *relaxation* (not just linear rows) with rounds, an incumbent cutoff, and
   soundness guarantees; the periodic Phase-C tightening now routes through it.
2. **Duality-based bound tightening (DBBT) — DONE.** `dbbt_on_relaxation` reads the relaxation
   LP's reduced costs to bound how far each variable moves from its pressed bound — one LP
   tightens all variables, interleaved into the OBBT loop. Needs an exact dual-exposing oracle
   (HiGHS); no-ops soundly otherwise.
6. **Convexity-detection completeness — DONE.** `norm(affine)` is now a CONVEX DCP atom
   (`rules.py`); `sin/cos/tan` are region-aware in the interval-Hessian certificate
   (`interval_ad.py`) — convex/concave on constant-curvature boxes, sound abstention when
   indefinite.
7. **FBBT backward for `Erf` + periodic `Sin/Cos` — DONE.** `erfinv` (Winitzki + Newton) and
   single-monotone-piece inversion for sin/cos, validated sound on a 1196-case sweep.
8. **General `norm{p}` (`p ∉ {1,2,∞}`) — DONE.** `MathFunc::NormP(u32)` closes the IR
   round-trip; arbitrary integer orders certify end to end.

**Done (this branch), continued:**

3. **Uncapped multilinear via on-demand separation — DONE.** The hull of a product
   `w = ∏ xᵢ` is a polytope in `(x, w)` space alone (Rikun 1997), so it separates on demand
   without intermediate columns: the `2^n`-vertex envelope LP's dual is a supporting
   hyperplane `w ≥ a·x + b` (`multilinear_separation.py`). `MccormickLPRelaxer` runs a bounded
   cut-on-violation loop for products beyond `DISCOPT_MULTILINEAR_RLT_MAX`
   (`DISCOPT_MULTILINEAR_SEPARATE`, default on), scaling the *exact* hull past the dense cap.
   Validated sound (0/600 cut violations; a 60-model n=5/6 sweep never exceeds the true min;
   5-linear root −16→−10.375).

**Done (this branch), continued:**

4. **Edge-concave / vertex-polyhedral underestimators — DONE (quadratic blocks).** The
   ANTIGONE edge-concave family for the non-multilinear case: quadratic blocks
   `q = Σaᵢxᵢ² + Σbᵢⱼxᵢxⱼ + …` with sign-definite square coefficients are detected
   (`edge_concave.py`; exact for a quadratic) and their vertex-polyhedral envelope (Tardella)
   is separated as a cut **directly on the existing `xᵢ²`/`xᵢxⱼ` auxes** — no lifting. Sound
   (detection mandatory: a non-edge-concave block's vertex cut is invalid — verified 300/300);
   tightens coupled quadratics markedly (3-var −19.5→−10.5, 4-var −28→−14.5); 80-model
   soundness sweep never exceeds the true min. *Open extension:* general (non-quadratic)
   edge-concave blocks via the interval-Hessian-diagonal detector + epigraph lifting (the
   separation core already generalizes to arbitrary vertex values).

**Remaining (low value):**

5. **Discrete / `sign` / indicator handling.** *(Superseded: the default engine now emits the
   hull in `_build_sign`. The "finding" below was also wrong: over a zero-spanning box the hull
   is a polygon with two slanted sides, not the constant `±1` box.)* *Finding: sign's continuous convex/concave hull
   over a zero-spanning box is already exact* (constant `±1`, since sign equals `−1` across all
   of `[lb, 0)`), so `relax_sign` is not loose in the continuous sense. Tightening genuinely
   requires a *discrete* binary-indicator (SOS1/big-M) reformulation — niche (sign is rarely
   modeled) and ill-posed at `x=0` (`sign(0)=0` vs a `±1` indicator). Deferred as low value.

## 8. Implementation status (this branch)

Implemented and verified here: gaps **A**, **B**, **C** closed; **D** — α-BB wired in
(rigorous, auto-dispatched) **and the exact convex/concave hull for bilinear → multilinear
(n ≤ cap) products** via RLT bound-factor cuts (§6.D), validated to match the box-vertex
envelope to ~1e-14; **E** forward Tan + backward monotone-function set; **F** closed for smooth
unary atoms — `softplus`/`sigmoid` curvature profiles + sound interval enclosures on top of
#149 (verified sound: a zero-spanning `sigmoid` and a concave `-softplus` are *not*
misclassified convex). The `prod` path uses the proper recursive-McCormick fold; L1/L2/L∞ norms
are certified and a NaN vector-eval bug in the Rust IR was fixed.

Also delivered (the §7 SOTA items): **1–2** OBBT-on-relaxation loop + duality-based bound
tightening; **3** uncapped multilinear hull via on-demand separation; **4** edge-concave
quadratic vertex-hull separation; **6** norm-DCP atom + region-aware trig certificate; **7**
FBBT backward for erf/sin/cos; **8** general `norm{p}` via `NormP(u32)`. The only remaining §7
item is **5** (discrete `sign`/indicator — low value; sign's continuous hull is already exact,
so it would need a niche discrete reformulation). The relaxation layer is now at SOTA parity
for the polynomial/factorable core: exact bilinear/trilinear/multilinear hulls at any factor
count, the edge-concave family for coupled quadratics, factorable McCormick over the full
function set, rigorous α-BB, two convexity tracks, FBBT both directions, and OBBT/DBBT
range reduction.

---

## 9. Complementary track: log-space / geometric programming (not cataloged above)

This catalog covers **x-space** relaxations and convexity detection. discopt has a second,
deliberately separate **log-space (`y = log x`) / geometric-programming** track that a reader
should know exists; it is not part of the mechanisms above:

- **`discopt.gp`** — `is_log_convex(model)` / `classify_gp` (shipped in #113, follow-up to the
  closed #111): a whole-model GP recognizer that auto-routes a posynomial/monomial program
  through the exact log-space convex NLP and maps the optimum/bound/gap back to `x`.
- **Open GP follow-ups:** #114 (mixed-sign **signomial** global solver — the log-space
  counterpart to the x-space `relax_signomial_multi` in §3), #115 (**per-expression
  log-curvature lattice** — the log-space analogue of the x-space curvature lattice in §6.F,
  required by the issue to stay *strictly separate* from it), and #116 (**y-space
  branching/bound-tightening** for GP-structured MINLPs — a GP-specific bounding backend
  alongside §4).

These give discopt two convexity-detection lattices (x-space and log-space) and two relaxation
regimes; only the x-space side is cataloged here.

---

## 10. Module status rule — production, public, tooling, incubating (#1347)

`_relax/` holds modules that nothing in the package imports. Some are optional user-facing
features, some are design-time tooling, and some are finished capabilities not yet wired to a
call site. Until #1347 that status was implicit, which made *"does this module have a
consumer?"* unanswerable: the import graph said no, the test suite said yes, and the docs said
it was a feature.

**The rule.** A `_relax/` module may exist with no production importer **only if it is
declared**. Every module under `discopt._relax` must satisfy exactly one of:

1. it is imported (directly or transitively) by another package module, or
2. it has an entry in `python/discopt/_relax/module_status.py`
   (`MODULE_STATUS`) giving its status and a one-line reason.

`python/tests/test_relax_module_status.py` enforces both directions from the AST import graph —
it fails on an undeclared module *and* on an entry for a module production has since started
importing — so a module's status never has to be re-derived from a `grep`.

| status | meaning | requires |
|---|---|---|
| `public` | optional user-facing entry point; the user imports it, the solver never does | a documented entry point + ≥1 test importer |
| `tooling` | design-time / offline / CI instrumentation, deliberately off the solve path | a reason naming its consumer, or stating it has no automated one |
| `incubating` | implemented and tested, no production call site yet | a reason naming what would wire it in, + ≥1 test importer |

### Declared `public` entry points

These are optional, user-facing features rather than internal machinery — the user imports
them, the solver never does. Both are JAX-optional and outside the default solve path, which
imports zero `jax` modules.

| entry point | what it is |
|---|---|
| `discopt._relax.differentiable_solve.differentiable_solve` | unified differentiable LP/QP/MILP/MIQP solve, dispatching by problem class. Not to be confused with the *function* of the same name in the production `_relax/differentiable.py` — #1231 conflated the two. |
| `discopt._relax.pounce_layer.make_nlp_layer` | a POUNCE solve as a differentiable JAX layer, composable inside `jax.grad`/`jit`/`vmap` (`docs/notebooks/differentiable_pounce_layer.ipynb`). |

`incubating` is a declaration, not a parking space: it asserts the module is finished enough to
be wired in. When that stops being true the module is retired — deleted with its tests and doc
references — rather than left declared.

**Why an AST graph and not a search.** Issue #1231 inventoried this by `grep` and got it wrong
in both directions: it called `chebyshev_model.py`, `taylor_model.py` and `ellipsoidal_arith.py`
dead when all three are reachable from `polyhedral_oa.py` (1,239 of 2,199 lines were live), and
it credited `differentiable_solve.py` with 8 documentation references and `embedding.py` with
17 — those belong to a same-named *function* in the production `_relax/differentiable.py` and
to the unrelated `discopt.ml` embedding docs. Re-measured over the AST graph, the module
`differentiable_solve.py` has one doc reference and `embedding.py` has none. (Since #1482 `embedding.py` and `monotonicity.py` are production code — imported by `Model.piecewise`'s `"log"` method and by `dm.nonlinear_to_pwl` respectively — and their `incubating` entries are gone.) Resolving relative
imports per PEP 328 matters for the same reason: mis-anchoring `from .foo import bar` turns it
into a self-edge and makes dead modules look live, which is how `monotonicity.py` was missed by
both passes.
