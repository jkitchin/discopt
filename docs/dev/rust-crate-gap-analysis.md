# What Python has that the Rust crate does not

State of 2026-12-25, for the crate `discopt-solver` (#2610). It answers one question: what
would `Model.solve()` lose if it called the crate, and what does each part cost to close.

Method: the Python solve path was read by area (`solver.py`; `_relax/`; everything else) and each claim about Rust was checked by
searching the code that the crate calls. Python line counts are whole modules with their docstrings, so a port is smaller. Gains are those
measured for the Python route, with the section of `performance-plan.md` that holds them; none of them is measured in the crate unless it
says so. "In core" means that the code is in `discopt-core` but the crate does not call it.

## The short version

`Model.solve()` and the crate run the same Rust search, the spatial kernel, on most nonconvex models, and the same MILP engine on linear
ones. The gap is what Python does around them, in five groups:

1. **Models the crate cannot express**: closed (section 2).
2. **Work before the search**: mostly closed (section 3).
3. **Feasible points**: Python has more than 25 heuristics, the crate about fifteen (section 4).
4. **Results and hooks**: closed (section 6).
5. **Things on top** (DAE, ML, estimation, LLM, Pyomo, GAMS): these build models and stay in Python.

**Measured before sections 2 and 3 were worked on**, on the 74 in-repo MINLPLib models at 10 s, one after the other on the same model, against `minlplib.solu` (`4fee3dfc2`, two models at a time):

| | proved | with a point | refused |
|---|---|---|---|
| crate | 51 | 57 | 14 |
| `Model.solve()` | 56 | 68 | 0 |

No proved value was off its reference (107 comparisons). Six models are proved by Python alone, and the crate refuses all six: five for an open box
(ex4_1_5, ex7_3_1, ex8_5_3, haverly, launch) and one for a wide product (nvs09). The crate alone proves st_e36. Of the 11 models with a point from Python alone, ten are refusals
and one is hda. So on this set the crate loses nothing on a model that it accepts, hda's point aside. On the 50 that both prove the median time is 0.03 s
against 0.40 s; Python's includes no import. With the refusals gone the crate proves 56 of the 74 at 5 s, and each of the 51 from before. The set is small and mostly easy, and the full MINLPLib comes with section 9.

## 1. Closed while writing this

Four kernel options were on in `Model.solve()` and off in the crate, though they need no Python: the principal-minor cuts (§230), the inference
score (§218), warm strong branching (§218) and more than 30 rounds of tangent cuts (§231). `default_tree_config` sets them now. On the 74 in-repo models at 3 s no status and no optimum changed; nvs13
went from 17 to 15 nodes and tspn08 from 87 to 101. The classes that these options were made for (power flow, sfacloc, gilbert) are not among the 74.

## 2. Models the crate refuses

Hardly any now (performance-plan §259). Of 1,546 MINLPLib files the crate refuses one, a hand-written file whose complementarity flag contradicts its
bounds, and Python refuses that one too. The 212 that were refused before are accepted: open boxes, open objectives, products of any width, `min`, `max`
and the missing functions, a variable exponent of a nonnegative base, complementarity and SOS sets in a `.nl` file.

What is still refused by name: a variable exponent of a base that may be negative, integer exponents past 64, division by the constant 0.

What Python has and the crate does not:

| | Python | Size |
|---|---|---|
| Vectors, matrix products, norms as expressions | done, `arrays.rs` | `Array` of variables, numbers or expressions with broadcasting, `matmul`, `dot`, sums and norms; written out entry by entry, as a model of arrays that Python built is |
| Boolean logic, piecewise and table functions | `gdp_reformulate.py`, `gdp/`, `modeling/` | about 12,000 lines; the crate has indicators and disjunctions over any expression, nested and with named cases (`Case::named`), logic over 0/1 variables (`Formula`, `Model::add_logic`) (not Python's reified disjunction, where a 0/1 variable says that exactly one case holds), piecewise linear functions in the four encodings of Python (`Model::add_piecewise`), semi-continuous variables, SOS1 and SOS2 |

Accepted is not solved: of the 212, 36 were proved in 6 s and 42 ended without a finite bound.

## 3. Before the search

| What | Rust | Python size | Measured in Python |
|---|---|---|---|
| Root bound tightening by LPs (OBBT) with a known point as cutoff | done, `root_tighten.rs` (§259) | 3,000 | st_m2 from 94 s and 32,789 nodes to 0.9 s and 1 node; some open models end with a looser bound |
| Presolve: probing, aggregation, elimination, coefficient strengthening | in core (`presolve/orchestrator.rs` and passes), measured and left out: no more models proved, 12% more time (§259) | 535 of driver | not measured for a whole solve |
| Hull rows for big-M blocks (`bigm_hull.py`) | done for the convex method, as cuts, `hull_cuts.rs` (§261) | 1,496 | 76 to 90 proved of 115 (§158) |
| Boolean polynomials solved exactly (`_boolean_elimination.py`) | done, `boolean.rs`: 7 to 32 proved of 32 (§261) | 910 | 17 to 54 proved of 95 |
| Binary products as an exact MILP | done, `products.rs`: 11 to 20 proved of 71 (§261) | about 4,300 with the next row | fires on 188 models (§140) |
| Finite domains and integer products as an exact MILP | done, `products.rs` and `tables.rs`, raced with the model as it is: 49 to 58 proved of 107 with the cones (§262) | | integer products do not always pay (§70, §82) |
| Affine products distributed, logs collected, logistic to tanh | done, `rewrite.rs`: 14 to 22 proved of 86 (§261) | about 500 | ex5_2_5 from open to 1 node; ex6_2_9 to _14 to 1-2 s; 30 to 32 of 64 on the logistic class |
| `min z, z = g(x)` read as an inequality | done, `rewrite.rs` | about 800 | more models reach the convex method |
| Squared cones and norm slices (`soc_rewrite.py`, `soc_outer.py`) | cones become norms, `rewrite.rs` and `cones.rs`; slices measured and left out (§262) | 2,100 | emfl 2 to 4 proved of 4 (§231) |
| Perspective cuts, shared-service rows | done: a perspective that is written out, one for a term that a binary switches off (`convex_model.rs`), and since 2026-12-26 the cut over all the modes that share a column (`mode_cuts.rs`). Until then this line had the shared rows as done because each was taken as a cone; the cut that adds them up was missing, and 5 sssd models with it | 1,450 | squfl and sssd |
| Geometric programs in log space | done, `geometric.rs` (§262) | 1,335 | the class |
| Column elimination and sign symmetry of the kernel's input | done, `eliminate.rs` for copies and constants, `symmetry.rs` (§262) | 1,800 | orth_d3m6 node LPs in half the time (§127) |
| FBBT rules for patterns | done for what the general rules do not reach, `pattern_bounds.rs`, option `pattern_bounds` (section 5a) | 5,335 | not measured beside the Rust rules |

## 4. Feasible points

The crate has the search's own LP points, a POUNCE start with integer fixing and propagation, and rationed POUNCE calls at nodes. New (§261): a search
without a point looks further after a quarter of its time (feasibility jump and the nonlinear dive, or local solves from spread points), which gives a point on
121 instead of 111 of 214 models; and one with a point searches near it with part of the integers fixed (RINS, or at random), which improves 24 points of 41
at 30 s. A point also feeds the sublevel box and the cutoff of section 3.

- **New (§262):** RENS, crossover, a distance box, undercover, and a descent of the violation over the integers.
- **New:** the LP pump (`pump.rs`, Fischetti, Glover and Lodi 2005), between the nonlinear dive and the descent, and all assignments of the integers where there are at
  most 64 of them: before anything else in a search without a point, and before the other searches near a point. Both only give points; the tree proves. On 34 generated
  models that have no point neither names one, on 26 that have one the assignments always contain the tree's optimum and the pump finds a point of 15. No time was measured.
- **New (2026-12-26):** the nonconvex pump (`nonconvex_pump.rs`, after `_relax/nonconvex_pump.py`; D'Ambrosio, Frangioni, Liberti and Lodi 2010), whose projection is a MILP
  over the relaxation. This file said that nothing was missing here, and it was.
- **New (#2925):** a node's point that nearly keeps the rows is offered as it is and is solved from with a small barrier (`near_points`, #2894). Undercover tries other values of its cover where the first are refuted. A point is moved onto its rows before its value counts.
  One child of a node searched next while the gap is wide (`plunge`, #2892) is an option and off: it gives better points and worse bounds.
- **New (#2953):** a dive through the relaxation's linear programs (`lp_dive.rs`, after `_lp_dive.py`), where the first look for a point finds none (`lp_dive`). A nonlinear model is searched
- **New (#2953):** the relaxation with its integers is solved as a MILP beside the tree (`relaxation_milp.rs`, after `solvers/piecewise_milp.py`, #2894), for a bound under the tree's and for points, by successive linear programs with the integers fixed (`slp.rs`). Not here: the pieces, which tighten the products.
  without the columns and rows that follow from others (`shrink`, `presolve/shrink.rs`, which `Model.solve()` had for itself). The probes of the root box share one factorization.
- **Python only:** nothing that is known.

## 5. Convex and linear models

- **Convexity** is not a gap. The crate proves more models convex (355 files against 268), and proved 99 against 92 on 222 common ones (§255). Three were
  proved by Python alone. portfol_roundlot (0.6 s) and rsyn0830m (2.3 s) are proved by now. cvxnonsep_psig20 took 30 s and 4,281 nodes for a general reason: one convex
  function of 20 variables gets one tangent per point. A function of a sum, `g(sum h_i)`, is now cut in parts, `t_i >= h_i` and `g(sum t_i)`, wherever that
  is convex too (`split_terms`, on by default; Tawarmalani and Sahinidis 2005, Hijazi et al. 2014).
  Measured at 20 s on the 24 `cvxnonsep` models: 13 to 24 proved, the 13 in 5.6 s instead of 19.3 s; psig20 in 0.1 s and 1 node. On 80 models drawn from the
  convex families and 46 drawn from all, at 10 s: 38 to 38 and 21 to 21 proved, node counts within 3%. No value off its reference.
- **Convex as a set or by its Hessian** (`convexity/g_*.py`, `eigenvalue.py`): option `curvature`, section 5a.
- **Linear models** use one engine and now the same rules: at most 10 s of root cuts and half of that without a point, a cap on the memory of open nodes, up to 4 threads,
  slacks in the order the cuts expect, and a second method (POUNCE and the spatial search) when the engine cannot decide. A log callback no longer costs the presolve and the threads.

## 5a. Bounds, convexity and cuts of `_relax/`, module by module

Each option is a switch of `Model::set_option` and, for `nl_spatial`, of `--with` and `--without`. `split_terms`, `open_sides`, `near_points`, `shrink`, `lp_dive` and `relaxation_milp` are on by default (the second and third since #2925, performance-plan section 274, the last three since #2953, sections 287 and 288). The others are off.

Measured briefly (one run per arm, interleaved, 10 s, 2 at a time on a loaded machine, so only counts and large changes mean something): 46 models drawn from
MINLPLib and, for `curvature` and `root_cuts`, 80 of its convex families. No proved value was off its reference in 371 comparisons.

| Option | Models proved, off to on | What changed |
|---|---|---|
| `pattern_bounds` | 21 to 21 of 46 | ball_mk4_05, _10 and _15 proven infeasible at once, open at 10 s without (without the option too since 2026-12-30, performance-plan section 300) |
| `curvature` | 21 to 21 of 46, 38 to 37 of 80 | nothing: no model of these needs it, and smallinvDAXr4b050-055 went from 8 s over the limit |
| `root_cuts` | 21 to 21 of 46, 38 to 39 of 80 | hybriddynamic_varcc 859 to 651 nodes; on graph partitioning one model won, one lost, as in Python (§167) |
| `log_space` | 21 to 22 of 46 | tln6 |

None of that is a clear gain for all models, so they stay off.

| Python | Rust |
|---|---|
| `nonlinear_bound_tightening.py` | Rules on a term that occurs once (sums of squares, monotone functions, reciprocals, powers, squares, domains, defined variables) are what `fbbt.rs` does by walking the expression. The others are in `pattern_bounds.rs`: a quadratic row as an ellipsoid or, over integers, as a list of points; one variable as a polynomial; an angle in one period; the sign of a factor from an LP |
| `open_factor_bounds.py` | `pattern_bounds.rs`: a row that is linear in the open variable, and an open side that never pays. Since #2925 by default where a model has an open side (`open_sides`) |
| `sublevel_box.py`, `clamp_slabs.py`, `root_reduce.py`, `node_reduce.py`, `obbt.py` | `root_tighten.rs` and the kernel's reduction at nodes |
| `separable_poly_bound.py` | `obj_floor.rs` |
| `convexity/rules.py`, `lattice.py`, `patterns.py`, `termwise.py`, `log_lattice.py`, `interval*.py`, `certificate.py`, `quadratic_cone.py`, `monotonicity.py`, `linear_context.py` | the proof in `convex_model.rs`, `cones.rs`; means of any order and log-convex products and sums with `curvature` |
| `convexity/eigenvalue*.py` | `curvature.rs`: the Hessian in intervals over boxes that are split until each is decided, for up to 8 variables a term; quadratics as before, by an exact Cholesky test |
| `convexity/g_convexity.py`, `g_transform.py`, `g_products_ratios.py`, `g_convex_cut.py`, `g_convex_inject.py` | `curvature`: a row `f <= c` becomes `exp(r f) <= exp(r c)` if that is convex, `f <= c g` for a ratio, or loses a rising outer function. The rows that are proved so in a model that is not convex give cuts with `root_cuts` |
| `convexity/g_prop9.py` | none: it is a test of when the group is worth trying, with no bound of its own |
| `convexity/signomial.py`, `signomial_global.py`, `posynomial.py`, `symbolic/signed_signomial.py`, `symbolic/log_curvature.py` | `geometric.rs`; terms of both signs with `log_space`: the model in the logarithms goes to the spatial search, which has the exact envelope of `exp` |
| `convexity/lagrangian.py`, `shor.py`, `shor_sdp.py`, `rlt.py` | ported beside this, see `certificate.rs` |
| `convex_tangent_rows.py` | `root_cuts`: tangents of the convex model at the optimum of its relaxation, in the MILP of its products |
| `edge_concave.py`, `multilinear_separation.py`, `cycle_cuts.py` | `vertex_cuts.rs` with `root_cuts`: one rule for all three, for up to 8 variables. Python measured the cycles as harmful in the kernel (§166) and mixed in the MILP (§167) |
| `psd_cuts.py`, `soc_cuts.py`, `soc_outer.py` | `minor_cuts.rs`; tangents of norms; slices measured and left out (§262) |
| `rlt_cuts.py`, `cmir_cuts.py`, `cover_cuts.py` | `kernel_mip_cuts.rs` and the MILP engine for the last two. Products of a row with a variable or a bound are rows of `spatial_build.rs`, and since #2925 those of an equality with a variable that meets a whole sum (`equality_form_rlt`) |
| `symbolic/cut_recognizer.py`, `constraint_cuts.py` | `root_cuts`, in general form: the range of a variable in 16 slices, each propagated, and the hull of the boxes. Python knows the chain of a gas pipe by its shape and derives one cut with SymPy |
| `symbolic/envelope_deriver.py`, `codegen.py`, `runtime.py`, `verification.py` | none: they derive the envelope of a function once, offline, and write Python code. The crate's envelopes are in `elementary.rs` and need no model at hand |
| `integer_ratio.py` | none needed: gear to gear4 are proved in under 1 s by the search (4,559 nodes for gear4) |
| `disjunctive_config_bound.py` | none needed: it branches on the integers first, which the search does by itself; ex1252 and ex1252a, its cases, are proved in 9 and 5 s |
| `separable_epigraph.py`, `separable_rows.py`, `perspective.py` | a column per term of a separable row in `convex_model.rs`, now also inside a function; a perspective that is written out (section 3) |
| `objective_epigraph.py`, `factorable_reform.py`, `nonsmooth_lift.py`, `multilinear_split.py`, `finite_domain_substitution.py`, `integer_product_reform.py`, `binary_multilinear_reform.py` | `rewrite.rs`, `kinks.rs`, `spatial_build.rs`, `tables.rs`, `products.rs` |
| `implied_integer.py`, `dependent_vars.py`, `bigm_hull.py`, `block_symmetry.py`, `spatial_symmetry.py` | `milp_presolve.rs`, `eliminate.rs`, `hull_cuts.rs`, `interchange.rs` (clusters that are all alike, for the convex method; until 2026-12-26 this line named `symmetry.rs`, which has the changes of sign only), `symmetry.rs` |
| `implicit_enclosure.py`, `mcbox.py`, `mccormick_subgradient.py`, `multivariate_mccormick.py`, `differentiable*.py`, `pounce_layer.py`, `parametric.py` | functions given in Python, or derivatives of a solve for JAX: `Operator` takes the caller's range and estimators, `Model::sensitivity` the rates |
| `partition_selection.py`, `discretization.py`, `embedding.py`, `operator_relaxations.py` | AMP only |

## 6. Results, hooks and files

| What | Rust |
|---|---|
| Duals and reduced costs of LPs; multipliers of NLPs | `Model::multipliers` |
| Lazy constraints | `Model::solve_with`: a round per batch of broken constraints, each a new solve |
| Cut and node callbacks inside the tree | `Model::solve_separated` with a `Separator`: one tree for a linear model, rounds for any other. `cut_at_nodes` asks for rows at the nodes of every kind of tree and checks them against the points found. `set_log` reports the nodes |
| Solution pool | `Model::solve_pool`: one solve per solution, for models with integers |
| Infeasible subsystem (IIS) | `Model::infeasible_subsystem`, by deletion |
| MPS, LP and `.nl` files | `ModelFile` |
| A local solve with its own status | `Model::solve_local` |
| Sensitivity | `Model::sensitivity`: the rate of the solution by a side or a bound; a parameter is a variable that its bounds fix |
| Warm start from an earlier solve | More than in Python, for one `Model` solved again. The basis of the first linear root LP, by variable and constraint, after any edit. The open regions of the spatial tree with their bounds, and the answer, as long as the new model lies within the old one: this is checked on the two models that are searched (`Shape::within`), not on the edits. At most 1,000 regions are kept; the others are merged with the one they were split from. Not kept: the tree of a linear or a convex model, whose rows and columns come from presolve and cuts, so only their answer, bound and point go on; and the basis of the root LPs of the other two methods. `keep_search` 0 turns it off, `Model::forget` drops it |
| Disjunctions inside disjunctions | `Model::add_disjunction` with `Case`, and the methods of the next table |
| Vector expressions | done, `arrays.rs` |
| Models as matrices, as in the C interface of HiGHS (#3020) | `matrix.rs` (`Model::from_arrays`, `add_rows`, `set_quadratic_objective`), `presolved.rs` (`Model::presolve`), `lp_answer.rs`, `tableau.rs` and `ranging.rs` (`Model::solve_lp`, `set_basis`), `objectives.rs` (`Model::solve_objectives`). Written from the definitions; the ranges agree with those of HiGHS 1.16.1 on 712 random programs with the same basis (22,138 numbers) |
| Decomposition | `Model::solve_benders`, `solve_dantzig_wolfe` (branch and price), `solve_lagrangian`, for any blocks; `solve_dantzig_wolfe_with` and `solve_lagrangian_with` take `DantzigWolfeOptions`, all of which are off by default |
| Blocks that are all alike (`dantzig_wolfe/`) | done in `columns.rs`: one pricing problem and one row of the master for blocks that are the same when written out, nonlinear ones too; splits on the sum of a variable over them and on pairs of rows (Ryan and Foster 1981); smoothing that adapts (Pessoa et al. 2018); subset-row cuts at the root (Jepsen et al. 2008). On 6 generated bin packing models with 2 x 3 equal bins and 9 items: all proved with 26 to 100 pricing problems, against 3 proved at 40 s, two of the others after more than 500, when each bin is priced alone |
| Dynamic programs of the pricing problems | `lots.rs` (one item's lot sizing) and `knapsack.rs` (0/1 or integer, with a switch, forced items, excluded pairs and subset-row cuts) recognise the block from its rows and call `lot_sizing.rs` and `knapsack_cuts.rs` of discopt-core; the bound is lowered for rounding, the point is checked. Anything else is solved as a model. On the 6 models above the time goes from 0.9 to 5 s per model to 0.03 to 4 s (debug build, shared machine). A caller's own method goes in as a `PricingOracle`: each point it gives is checked, a bound above the cost of any known point ends the solve with a refusal, and `audit` solves each block a second time to test the oracle. A wrong bound without `audit`, and a list that is not whole, can go unseen; the docs say so. `RouteOracle` puts `routing.rs` and `routing_ng.rs` there. The caller names the arcs; times, windows, loads and the proof that a block is a tour come from its rows, where Python trusts the caller. 6 generated models with 1 or 3 vehicles and 6 customers, infeasible ones among them, agree with every order of the customers |
| Options from there | `cuts` (c-MIR, cover and clique cuts from the coupling rows at the root), `probing`, `diving`, `bound_sets` (Vanderbeck 2011), `enumerate` (end a node by listing all points that still matter), `hand_over` (the whole model after the root), and `Stabilization` (smoothing, none, in-out, box step, level bundle, subgradient). Each gives the answer of the plain solve on 7 generated models. Off by default, as none was measured on a benchmark; one of the lot-sizing models there took 271 nodes with diving and 13 with the hand-over, against 175 or 176 with cuts, probing or sets of bounds |
| Not ported from there | Rounded capacity cuts and limited memory for routes, rank-1 cuts of 4 and 5 rows: speed on larger routing models. Strong branching and pseudocosts. Rounding and neighbourhood heuristics: the crate solves the master over the known columns as a MILP. Pricing in parallel (`parallel`). Farkas prices: the crate prices the violations instead. KaHyPar: an outside program. In-out points and dropping of old cuts in `benders/solver.py`: speed only |
| Lagrangian decomposition (`decomposition/lagrangian`) | `Model::solve_lagrangian`. Subgradient, bundle and Kelley in Python are three ways to the same number, the best `L(u)`; the crate gets there with the smoothed duals of the master, or with a level bundle, Kelley's or subgradient steps as an option, and every `L(u)` it reports is made of proven block bounds. Equal to the master over all listed points of the blocks on 15 generated models, infeasible ones among them. The bound per node of a tree (`node_bounder.py`) is what `solve_dantzig_wolfe` does at each of its nodes, with new multipliers |
| Blocks and graphs (`decomposition/graph`, `ir`) | `blocks.rs` finds the blocks once the coupling rows or first variables are named, from the terms of the model. `ir` holds Python's records of a master, its blocks and why a bound is valid; the Rust methods build their own and return an outcome, so a caller gains nothing. `Model::find_coupling` and `find_first_stage` (`structure.rs`) search for the coupling rows or first variables, `ModelFile::find_coupling` with the names too, and `to_dec` and `from_dec` write and read `.dec` files. The advisor's ranking (`advisor`), its records and learned policies (`learning`), and the exports for drawing a graph solve nothing and stay in Python |
| DIRECT | `Model::solve_direct` |
| The surrogate search | `Model::solve_surrogate` |
| Multi-tree outer approximation | `Model::solve_outer_approximation`, for models proven convex: outer approximation, extended cutting planes, extended supporting hyperplanes, a regularised step (L1, L2, largest distance, slope of the Lagrangian, that slope with squared distances, and with the Hessian of the Lagrangian as `hess_lag` and `hess_only_lag`), a feasibility pump, several points a round, masters solved to a gap or to their first points, exclusion of settled choices of integers, reduction cuts, a limit on the cuts a round, cuts at the relaxation's solution each round, the starts `initial_binary` and `max_binary`, and the stops for stalling and repeats. `OaOptions::shot()` is the SHOT profile. The bound of a master with an exclusion or a reduction cut is kept apart from the bound of the model |
| Its callbacks | `Model::solve_outer_approximation_with`: one hook after the master of each round reads bounds and points and gives points, linear rows, a bound or a stop. A bound or row that a point contradicts is an error |
| Its handling of nonconvex models | `Model::solve_outer_point`: slacks at a price, equations cut on the side of their multiplier, exclusion of tried choices, repair of a master without a point. It returns a point and never a bound |
| Its options without a counterpart | `nonlinear_partitioning`, `quadratic_partitioning`, `absolute_value_auxiliaries`, `monomial_extraction`, `signomial_extraction`, `quadratic_extraction` and `integer_bilinear_max_bits` are checked and documented in Python but no algorithm reads them; the crate splits every sum into its convex terms anyway. `rootsearch_strategy`: the crate bisects. `single_tree` and `direct_quadratic_routing` are `solve`. `convex_bounding`: `solve` has the bound of a nonconvex model. `objective_epigraph`, `anti_epigraph`: always done, by the terms and `rewrite.rs`. `feasibility_norm`: the cuts are taken at the last point of the NLP, feasible or not. `fixed_nlp_strategy` by iteration or time: Python never passes a frequency, so they are "always". Of the pump's options the norm (`step`) and its cuts (`exclude`) are there; its gap is fixed at 5 percent, it ends with `max_rounds`, and its distance is over the integers only. Python itself refuses `fp_cutoffdecr`, `fp_transfercuts` and `fp_norm_constraint`. `goa` is AMP |
| AMP | not to be ported for now: it stays in Python (plan of 2026-12-23 in #2610) |

Disjunctive programming: every method of `gdp/` has its counterpart. None of them was timed yet; each is tested against a solve per way to choose the cases.

| Python | Rust |
|---|---|
| `algorithms/lbb.py`, `enumerate.py` | `Model::solve_cases`, branch and bound over the cases without any big-M |
| `algorithms/loa.py`, `gloa.py`, `ric.py`, `master.py` | `Model::solve_logic_oa`, one global method: a MILP over the cases and a global solve per proposal. The master's planes have a constant from a proven solve, so they are valid for functions that are not convex too |
| `algorithms/ldsda.py` | `Model::solve_case_search` over the cases, `Model::solve_choice_search` over named lists of 0/1 variables; both a point without a bound. A start is the choice nearest to a point that propagation does not refute |
| `algorithms/init.py` | not ported: it only chooses the cases the master gets its first cuts from. `solve_logic_oa` starts from the model without the disjunctions, and proves the same whatever comes first |
| big-M, `mbigm`, `bound_pretransform.py` | option `disjunctions`: `big_m`, or `multiple_big_m` with a number per other case from an LP each. For rows on one variable these are the rows of the pretransformation |
| hull | `disjunctions = hull`: linear rows, and the perspective of convex ones if the whole model stays convex with them; others stay big-M. `whole_hull` writes these too, homogenized or lifted as Python does by default, with the box of each case for its copies. Not there: the conic form of separable convex quadratics (`_conic_hull_body`), another way to write the same perspective |
| `partition.py` | `disjunctions = split`: one part per group of terms with no variable in common, at most `split_parts` of them, or the parts of `Model::set_split_parts` |
| `basic_step.py` | `Model::combine_disjunctions`, nested ones too |
| `propagate.py` | in `cases.rs`: cases that propagation refutes are dropped, and a disjunction with one case left has it. Formulas (`formula.rs`) are evaluated with what is known so far and fix what follows from it, in turn with the bounds |
| `simplex`, `binary_multiplication` (`_relax/`) | `disjunctions = weights` and `products`, neither needs a bound. `weights` is slow here too: 68 s for one small nested model that `products` solves in 0.8 s (debug build) |
| `user_big_m.py` | not needed: Python takes a given number only if its own interval or LP proves it, and no such number is below the one that `multiple_big_m` computes with the same two |
| `cuttingplane.py` | not needed: `hull_cuts.rs` separates the same rows inside the convex method, and `hull` has all of them at once |
| `bilinear.py` | not needed: the hull of `v = b x` for a 0/1 `b` is its four McCormick rows, which `products.rs` and the spatial kernel write |
| `state.py`, `tree.py` | the inside of `cases.rs`. A case is chosen for good by fixing its name (`set_bounds`) |

Beside `gdp/`: `solvers/piecewise_milp.py` and `mode="outer"` of `nonlinear_to_pwl` are `Model::solve_by_pieces`, a method of its own. On 34 small models of the in-repo MINLPLib set at 10 s (debug build, one run) it proved 24, `solve` 33, with no bound past the other's point; it is the faster one on five. As a step inside the tree it failed its panel in Python (performance-plan §237) and is not ported. `mode="approximate"` claims nothing about the model and is not ported.

Bounds from a relaxation of the products, all through `Model::solve_relaxation(&RelaxationOptions)` and, before the search, the option `relaxation` (`shor`, `linear`, `cycles`; off by
default). The solver of the relaxation is not trusted: `certificate.rs` proves each bound from the multipliers, in fractions.

| Python | Rust |
|---|---|
| `_lagrangian_certificate.py`, `convexity/lagrangian.py`, `convexity/shor.py` (§239, §240) | `certificate.rs`, `moments.rs`, `relaxation.rs`, with the semidefinite cones of POUNCE. At 60 s it proves powerflow0009r, 0014r, 0030r, 0039r and 0118r optimal, 0057r and 0300r infeasible, and torsion25 to 100 optimal, as Python does; nine of these eleven take under 3 s. Rows that are not quadratic count with their tangents. The polar power flow models (`powerflow*p`) stay open |
| `rlt.py` | `valid.rs`, `products` in the options. The linear program is solved without factorizations when it is large (`first_order.rs`). qap: 352,888 proved in 6 s, where Python had 352,891 from HiGHS without a proof; best known 388,214, published bound 149,106 |
| `rlt_cuts.py` | the kernel has these rows (`equality_rlt`, `inequality_rlt`) for products that have a column; the relaxation adds them for any |
| `cycle_cuts.py` | `cycles` in the options. The search keeps the tight rows: on four `graphpart` models the nodes go from 16, 18, 62, 456 to 6, 4, 20, 55 and the time from 11.4 s to 8.9 s in all; two of `edgecross` stay as they were, or a little slower |
| `psd_cuts.py` | `squares` in the options, for up to 12 variables; the kernel's principal-minor cuts have three |
| `shor_sdp.py` | the same relaxation, with `products`, for cliques of up to 40 variables. Not for one dense matrix of 226 as in qap (377,098 in 86 s in Python, from SCS): that needs a first-order method for cones |

Alone, at 4 s, `shor` proves 59 of the 1,192 smaller MINLPLib models optimal and `linear` 73 of the 1,055 smallest; each calls one infeasible, which it is. None of the
1,034 bounds that have a known value beside them is on the wrong side of it. An earlier version had one that was (maxmineig2, 118 for 0.3955): its equalities only just fit together, so
multipliers of 1e10 prove a bound that points within the tolerance contradict. A bound is now lowered by what those tolerances are worth.

## 7. What stays in Python

The modelling layer with arrays and sets, `dae`, `ml`, `estimate`, `ro`, `stochastic`, `mo`, `bilevel`, `llm`, the Pyomo, GAMS, CUTEst and SymPy links, the backends for other
solvers, methods driven by Python functions, and `validation/`, which is worth more as a second implementation.

The Python tree that answers when the kernel declines (about 16,000 lines in `_relax/` and 5,800 in `solver.py`) is a second search, not a method: what it
has beyond the kernel is in sections 3 and 4 and is to be ported from there. It stays until that is done.

Of the methods that no default solve uses, the G-convexity group, `cycle_cuts` and the cuts of `symbolic/` have a counterpart (section 5a). The derivation tools of `symbolic/` stay in Python.
Methods that no default solve uses today (the G-convexity group, `symbolic/`) stay in Python and come last.

## 8. What the crate has and Python does not

Functions of the caller with range and estimators inside the global search, `erf`, the wider convexity proof, fixing of integers in batches with backtracking, an interrupt in the root,
an edited model solved again from its working copy, its last basis and its open tree, a WASI build, and less overhead: 0.09 s against 0.76 s at the median on the models both prove (§254).

## 9. Order

Done in the PR that added this file: the refused models, OBBT with a cutoff, the heuristics, hull rows, Boolean polynomials, binary products as a MILP, the
algebraic rewrites, the rules of the linear route, and the API of section 6 with multi-tree outer approximation. Open, by expected effect for its cost:

1. `Model.solve()` on the crate, class by class. All three classes are there by default: linear and nonconvex models (§265), and convex ones since
   2026-12-26, 282 proved against 281 of 371 (§267). No method that only
   Python has is given up (owner, 2026-12-25): the Python of a class goes only when its switch has held for a release and the crate has every method the
   class uses there, measured at least as good.
