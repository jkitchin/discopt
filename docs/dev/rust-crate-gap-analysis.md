# What Python has that the Rust crate does not

State of 2026-12-25, for the crate `discopt-solver` (#2610) at `52b830204` plus the options of section 1. It answers one question: what
would `Model.solve()` lose if it called the crate, and what does each part cost to close.

Method: the Python solve path was read by area (`solver.py`; `_relax/`; everything else) and each claim about Rust was checked by
searching the code that the crate calls. Python line counts are whole modules with their docstrings, so a port is smaller. Gains are those
measured for the Python route, with the section of `performance-plan.md` that holds them; none of them is measured in the crate unless it
says so. "In core" means that the code is in `discopt-core` but the crate does not call it.

## The short version

`Model.solve()` and the crate run the same Rust search, the spatial kernel, on most nonconvex models, and the same MILP engine on linear
ones. The gap is what Python does around them, in five groups:

1. **Models the crate refuses** and Python answers: open boxes, products of four or more variables, some functions, disjunctions, complementarity.
2. **Work before the search**: bound tightening with a known point, presolve, exact reformulation to a MILP.
3. **Feasible points**: Python has more than 25 heuristics, the crate three.
4. **Results and hooks**: duals, callbacks, a solution pool, an infeasible subsystem.
5. **Things on top** (DAE, ML, estimation, LLM, Pyomo, GAMS): these build models and stay in Python.

**Measured** on the 74 in-repo MINLPLib models at 10 s, one after the other on the same model, against `minlplib.solu` (`4fee3dfc2`, two models at a time):

| | proved | with a point | refused |
|---|---|---|---|
| crate | 51 | 57 | 14 |
| `Model.solve()` | 56 | 68 | 0 |

No proved value was off its reference (107 comparisons). Six models are proved by Python alone, and the crate refuses all six: five for an open box
(ex4_1_5, ex7_3_1, ex8_5_3, haverly, launch) and one for a wide product (nvs09). The crate alone proves st_e36. Of the 11 models with a point from Python alone, ten are refusals
and one is hda. So on this set the crate loses nothing on a model that it accepts, hda's point aside. On the 50 that both prove the median time is 0.03 s
against 0.40 s; Python's includes no import. The set is small and mostly easy, and the full MINLPLib comes with the first step of section 9, item 8.

## 1. Closed while writing this

Four kernel options were on in `Model.solve()` and off in the crate, though they need no Python: the principal-minor cuts (§230), the inference
score (§218), warm strong branching (§218) and more than 30 rounds of tangent cuts (§231). `default_tree_config` sets them now. On the 74 in-repo models at 3 s no status and no optimum changed; nvs13
went from 17 to 15 nodes and tspn08 from 87 to 101. The classes that these options were made for (power flow, sfacloc, gilbert) are not among the 74.

## 2. Models the crate refuses

§234: of 1,546 MINLPLib files the builder refused 267, and most of those Python answers.

| Refused | Files | Python's answer | Size |
|---|---|---|---|
| A nonlinear term over an open box | 168 | the box where the objective beats a known point (`sublevel_box.py`), a clamp with the rest covered (`clamp_slabs.py`), then its own tree | 370 lines, less the tree |
| An objective open along a variable | 32 | the same | |
| A product of four or more variables | 54 | a split (`multilinear_split.py`) | 256 lines. `fold` already chains the factors before it refuses; the RLT bookkeeping and the column growth need a look |
| Complementarity | 5 | `mpec.py`; the `.nl` reader in core already parses it | 3,100 lines |
| Functions: `min`, `max`, `sign`, `tan`, `atan`, `sinh`, `cosh` and inverses, `log1p`, `sigmoid`, `softplus` | 1 | envelopes in `uniform_relax.py` | small each; many are identities over functions the crate has |
| Variable exponents | 1 | in part | small |
| Vectors, matrix products, norms as expressions | 0 | scalarised | the crate's API has scalars only |
| Disjunctions, Boolean logic, piecewise and table functions | - | `gdp_reformulate.py`, `gdp/`, `modeling/` | about 12,000 lines; the crate has linear indicators, SOS1 and SOS2 |

The sublevel box needs a feasible point first, and helps some of these models only: 19 to 24 proved of 97 (§227).

## 3. Before the search

| What | Rust | Python size | Measured in Python |
|---|---|---|---|
| Root bound tightening by LPs (OBBT), again with a known point as cutoff | per-node sweep in core (`obbt_sweep.rs`), no root driver | 3,000 | st_m2 from 94 s and 32,789 nodes to 0.9 s and 1 node; some open models end with a looser bound |
| Presolve: probing, aggregation, elimination, coefficient strengthening | in core (`presolve/orchestrator.rs` and passes) | 535 of driver | not measured for a whole solve. Needs a way back to the original variables |
| Hull rows for big-M blocks (`bigm_hull.py`) | none | 1,496 | 76 to 90 proved of 115 (§158) |
| Boolean polynomials solved exactly (`_boolean_elimination.py`) | none | 910 | 17 to 54 proved of 95 |
| Binary products, finite domains and integer products as an exact MILP | none | about 4,300 | fires on 188 models (§140); integer products do not always pay (§70, §82) |
| Affine products distributed, logs collected, logistic to tanh | none | about 500 | ex5_2_5 from open to 1 node; ex6_2_9 to _14 to 1-2 s; 30 to 32 of 64 on the logistic class |
| `min z, z = g(x)` read as an inequality | none | about 800 | more models reach the convex method |
| Squared cones and norm slices (`soc_rewrite.py`, `soc_outer.py`) | norms only | 2,100 | emfl 2 to 4 proved of 4 (§231) |
| Perspective cuts, shared-service rows | a perspective that is written out | 1,450 | squfl and sssd |
| Geometric programs in log space | inside one product only | 1,335 | the class |
| Column elimination and sign symmetry of the kernel's input | none | 1,800 | orth_d3m6 node LPs in half the time (§127) |
| FBBT rules for patterns | the general rules | 5,335 | not measured beside the Rust rules |

## 4. Feasible points

The crate has the search's own LP points, one POUNCE start with integer fixing and propagation, and rationed POUNCE calls at nodes. On 507 models at
5 s (§234) Python alone had a point on 51, the crate alone on 18. A point also feeds the sublevel box and the cutoff of section 3.

- **In core, not called:** feasibility jump (`feas_jump.rs`), the nonlinear dive (`presolve/nl_dive.rs`; 72 to 78 points alone), fix and propagate, the
  linear shift, and the kernel's hook for a neighbourhood search.
- **Python only:** multistart for continuous models, integer local and box search, RINS, RENS, crossover, undercover, the LP pump, enumeration of few integers. About
  13,000 lines, of which a multistart and one neighbourhood search should come first.

## 5. Convex and linear models

- **Convexity** is not a gap. The crate proves more models convex (355 files against 268), and proved 99 against 92 on 222 common ones (§235). Python alone proves
  cvxnonsep_psig20, portfol_roundlot and rsyn0830m.
- **Linear models** use one engine with nearly the same options. What differs:
  - the crate gives root cuts half of the time limit, Python at most 10 s, so an hour's limit allows 30 minutes of root cuts;
  - Python caps the memory of open nodes, the crate does not;
  - Python uses up to 4 threads by itself, the crate 1 unless told;
  - when the engine cannot decide, Python tries POUNCE and HiGHS, and the crate reports `Unresolved`.

## 6. Results, hooks and files

| What | Rust |
|---|---|
| Duals and reduced costs of LPs; multipliers of NLPs | computed by the simplex and by POUNCE, not returned |
| Lazy constraints, cut and node callbacks | hooks in core (`milp_driver.rs`), used inside the convex method, not public |
| Solution pool | an option in core, passed as 0 |
| Infeasible subsystem (IIS) | parts in core; the search is 8,800 lines of Python |
| MPS and LP files | readers in core (`mps.rs`, `lp_file.rs`), not called |
| A local solve with its own status; sensitivity; warm start from an earlier solve | none |
| Decomposition (Benders, Dantzig-Wolfe, Lagrangian), AMP, DIRECT, multi-tree outer approximation | none; opt-in alternatives in Python too |

## 7. What stays in Python

The modelling layer with arrays and sets, `dae`, `ml`, `estimate`, `ro`, `stochastic`, `mo`, `bilevel`, `llm`, the Pyomo, GAMS, CUTEst and SymPy links, the backends for other
solvers, methods driven by Python functions, and `validation/`, which is worth more as a second implementation.

The Python tree that answers when the kernel declines (about 16,000 lines in `_relax/` and 5,800 in `solver.py`) should not be ported. Section 2 removes most reasons to enter it.

Dormant code needs no port: the G-convexity group, `cycle_cuts`, the Shor SDP, `rlt.py` root bounds, `symbolic/` at run time.

## 8. What the crate has and Python does not

Functions of the caller with range and estimators inside the global search, `erf`, the wider convexity proof, fixing of integers in batches with backtracking, an interrupt in the root,
an edited model solved again from its working copy, a WASI build, and less overhead: 0.09 s against 0.76 s at the median on the models both prove (§234).

## 9. Order

By measured effect for its cost:

1. The models that are refused: open boxes, products of four or more variables, the missing functions.
2. OBBT with a cutoff.
3. The heuristics that are in core, then multistart and one neighbourhood search.
4. Big-M hull rows, Boolean polynomials, binary products as a MILP.
5. The small algebraic rewrites.
6. The rules of the MILP route, which need a MIPLIB panel.
7. Duals, callbacks and files.
8. Then `Model.solve()` on the crate, class by class, behind an option, with a full MINLPLib panel each time. The Python of a class goes after its switch has held for a release.
