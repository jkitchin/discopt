# Changelog

All notable changes to discopt are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The release procedure that produces these entries is documented in
[`RELEASE.md`](RELEASE.md). New entries are files in [`changelog.d/`](changelog.d/README.md) until then.

## [Unreleased]

### Added

- **The Rust library speaks matrices (#3020).** `Model::from_arrays` takes a whole LP, MILP or QP as sparse arrays, nine times
  as fast as an expression per row on 200,000 rows with 2 million entries (49 against 453 ms), and `Model::add_rows` a block of
  rows. `Model::presolve` gives the model that presolve leaves in the same form, with the names of what is left and the way back
  for a point. `Model::solve_lp` gives, beside the solution of a linear program, its basis (`Model::set_basis` starts from one),
  the rays that prove it unbounded or infeasible, the rows and columns of its tableau, and the range over which the basis stays
  optimal for every cost, bound and side. `Model::solve_objectives` takes several objectives by priority and weight. The page
  of `discopt-solver` lists the HiGHS call that each one stands for.
- **The Rust solver has the normal distribution function and the signed power.** `norm_cdf` and its logarithm `log_norm_cdf` keep
  all their digits in the lower tail, where `(1 + erf) / 2` has none, and `signed_pow(p)` is `sign(t) |t|^p`, with `cbrt` for the
  cube root. They have envelopes, curvature and bound tightening of their own. The oximo backend (`oximo-discopt`) made them from custom
  operators before, and now passes `normcdf`, `signpow` and `cbrt` on as they are.
- **The Rust solver has `atan2`, `exp2`, `entropy` and rotated cones.** `y.atan2(x)` is solved where the bounds and rows keep it off
  its jump at `y = 0, x < 0`, and refused by name where they do not; `add_rotated_norm` adds `|w|^2 <= 2 u v`. `Model::refusal`
  tells without a solve whether such an angle, or a variable exponent of what can be negative, is in the way. The oximo backend
  rewrote all of these itself, by the variables' bounds alone. As the solver counts the rows too, it now takes some models with
  `atan2` or a variable exponent that it refused before.

- **The Rust solver reads the logic of a `.nl` file (#2610).** Logical constraints (`and`, `or`, `not`, `==>`, `<==>`, `count`,
  `atleast` and its relatives, `numberof`, `alldiff`), which is also how indicator constraints are written there, `if`, and the
  remainder are read in text and binary files, by the command `discopt-solver` and by `solve_nl` and `ModelFile`. A strict
  inequality holds strictly in the answer; where the best value is only approached, the status is `unresolved`. A function that a
  file imports can be given by a Rust program (`ModelFile::read_with`), with one argument. Without it the file is refused by the
  name of the function, as before. `discopt.modeling.from_nl` in Python still refuses files with conditions.

### Changed

- **Polynomials over 0/1 variables are solved exactly at larger sizes.** Where no constraint holds the variables, the Rust solver
  eliminates one variable after the other. Its tables now hold the smallest integers that fit, several threads fill one, and the
  choices are kept for a part of the order at a time, so it takes models with up to 30 times the work it refused before. MINLPLib's
  `sporttournament40` to `50`, which no solver listed there has closed, are proved in 2 s to 2 minutes. Of the 112 MINLPLib
  models of this kind 71 are proved in 10 s on one thread, 65 before, and none is lost.

- **Dense polynomials over 0/1 variables are solved exactly too.** Where nearly all of up to 64 variables meet in products and none
  is held by a constraint, elimination is hopeless and the general search has weak bounds. The Rust solver now writes such a model
  in variables of -1 and 1 and fixes them one by one, with the sum of the remaining coefficients as the bound. It estimates the
  work first and takes the cheaper of the two methods, or neither. Of 24 random dense models of degree 2 to 4 with 25 to 60
  variables, 17 are proved in 10 s on one thread, 6 before. Of MINLPLib's `autocorr_bern*`, `35-35fix` and `40-40`, which no solver
  listed there has closed, take 1.4 s on one thread and 4 s on four.
- **Much better points for 0/1 polynomials without constraints that stay open** (QUBO, max-cut, spin glasses). The Rust solver
  first searches for a point for a twentieth of the time, at most 5 s: by flips on dense ones, and on sparse ones by optimizing most
  variables at once by elimination while a few are fixed. On the 40 such models of MINLPLib that are open after 10 s, the median
  distance to the best known value goes from 20.9 % to 0.21 %, 11 reach it and 0 did, and no proof is lost.
- **Phase equilibrium by the tangent plane criterion.** The Rust solver recognizes functions that grow with a power of a factor on
  all their variables, as the Gibbs energy of a phase does. It searches only the far faces of their box, and where linear balances
  hold several of them together it takes these into the objective at the multipliers of the best point. Of 150
  random mixtures 135 are proved in 10 s on one thread, 101 before, and none is lost.
  MINLPLib's `ex6_2_5`, `ex6_2_7` and `ex6_2_13`, which no solver listed there has closed, are proved in under 1 s each. The option
  `faces = 0` of the Rust solver switches it off.
- **Power flow in polar coordinates and with switched lines.** The Rust solver rewrites products `v w cos(s - t)` as polynomials
  and gives a quadratic function that a 0/1 variable switches on one copy of its variables for each side of the switch. The
  semidefinite relaxation of that is exact or nearly so for networks, each bound is proved, and a tree over the switches closes
  the rest. Eleven more of MINLPLib's 33 such models are proved in 30 s on one thread, and one is proved to have no point. With
  `transswitch0030r` and `0030p`, which need more threads or time, eleven of them are models that no solver listed there has
  closed. The option `semidefinite = 0` of the Rust solver switches it off.
- **Models of growth and control are proved by the multipliers of their best point.** Where every equation of a continuous model
  has a convex side and the objective is convex, the Rust solver leaves the other sides out. If the best point of the rest
  satisfies the model, its multipliers and the tangents there are the proof, without a search, for 100,000 variables as well.
  `etamac`, `arki0009`, `arki0010` and `dtoc5` of MINLPLib, which no solver listed there has closed, take 0.02 to 20 s with four
  threads. The option `one_sided = 0` of the Rust solver switches it off.
- **A budget over many things is solved by its prices.** If each variable stands alone once all rows are priced, it goes to its
  global minimum by itself, also where the rows are not linear. This proves `pricing050`, 15 % open until now, in 0.3 s. It
  belongs to the option `faces`.

- **Indicators, either-or constraints and SOS sets need no finite bounds (#2610).** In the Rust solver a part without a bound for
  its big-M row was refused, and is now searched case by case.

- **Fewer local searches in a nonconvex search (#2610).** In the Rust solver a local solve that ends at the value of the best point
  again now halves the free work of the next one, down to 1/32, and its iteration limit no longer doubles once there is a point.

### Fixed

- **A search that goes on after its point is moved keeps its tree (#2610).** When the point of a nonconvex model is moved onto its
  rows and the proof no longer closes, the Rust solver searched the model a second time from the start. It goes on from the tree
  it has first, and begins anew only where that does not do.
- **A point near a pole is not accepted for a bound that it misses by a rounding.** With `z + w <= t` and `z / t >= 2`, which
  exclude each other for `w >= 0`, the point `z = 2e-12, t = 1e-12, w = -1e-12` passed: each row held, one of them by the miss
  of the bound alone. A solve of such a model with a `dm.external` function could return a point, with the status `time_limit`.
  The rows near a pole are now judged inside the bounds as well.
- **`SolverFactory("discopt").solve(m, warmstart=True)` solves (#3028).** The start was given to the solver by the names of the
  variables and not by the variables, so every such solve ended with the status `error`. A variable without a value is left out
  of the start, as before.
- **`threads=1` keeps a solve on one thread (#3029).** The linear solver under POUNCE started a thread per CPU for each local
  solve, even of two variables, and `threads=1`, which was also the default, was read as no choice. On Linux each thread
  reserves memory: a model of two variables took 2.7 GB of address space on 36 cores. With `threads=1` nothing is now spread
  over threads in `Model.solve()`, in the `discopt-solver` command and in GAMS; HiGHS and Gurobi, where you ask for them, and
  the BLAS of NumPy keep their own settings. The default is now `threads=None`, which leaves the number to the solver as
  before, and a local solve too small to use a second thread starts none for any value. The answers are the same. **If you pass
  `threads=1` for a linear model, its search now has one thread and not up to four;** leave it out to have them back.
- **The bound of a large optimum is the optimum (#3030).** The dual bound of an LP had an allowance for rounding of 1e-12 of
  the size of its terms, 2e-4 for the model of the issue, and at `gap_tolerance=0.0` the certificate was withdrawn.
  The bound of a final LP is now computed with the rounding errors themselves, and is as valid. An objective that floating-point
  numbers cannot tell to within the gap that was asked for, such as this one with `abs_gap_tolerance=0.0` too, is still `feasible`.
- **An AMPL external function in a `.nl` file is refused by name (#3031).** `from_nl` and the Pyomo plugin said
  `unexpected expression line: 'f0 2'`. The message now says that external functions are not supported and which one is called.
- **A MILP is no longer certified at a wrong optimum after coefficient strengthening.** Presolve could leave a coefficient of
  1.4e-16 where the exact one is 0, and a later rule read it as a real one and fixed an integer variable at the wrong bound. The
  point was feasible, so no check objected: -9.04 for an optimum of -9.875 on seven variables. Such a rest is now removed.
- **A linear model whose costs tie with its rows but for rounding no longer runs until the time limit.** Where the cost nearly
  cancels along an open direction, the last digit of the data decides whether there is an optimum, and arithmetic in floating
  point can prove neither that nor "unbounded". An LP was solved again node after node, 381,805 of them in 3 s on two variables,
  and a MILP split an integer for ever, each point better than the last by 1e-15: 510,000 nodes in 30 s on five variables, now 1.
  Presolve made some of these itself, from a model with a clear optimum. An LP without a bound after its first node and a MILP
  after 1,000 nodes are now decided in exact arithmetic, by a direction or by a bound for each node. Of 1,000 LPs made to tie, 27
  had no answer and all have one now; of 6,000 MILPs, 2 had none, for two other reasons: the first search ended by itself with
  nodes it had left open, and no cut closed a gap between integers without bounds. Both are mended: cuts of whole numbers no
  longer ask an integer for a bound, and are tried beside continuous variables where an integer has none.
- **A linear model that has no optimum by rounding only is `unbounded`, and never `optimal`.** `min 0.1 x + 0.2 y + (0.1 + 0.2) z`
  over `x + 2 y + 3 z >= 5` goes down for ever, by 2.8e-17 a step, as `0.1 + 0.2` is more than three times `0.1`. Which of
  the two was said of such a model depended on the steps of the simplex method: `optimal` of about half. Each answer `optimal`
  of a linear model with an open side is now checked for such a direction, in exact arithmetic where costs tie. The command and
  the Rust library give the point as before; `Model.solve()` in Python gives none with `unbounded`. HiGHS and other solvers take
  the cost for 0 and say `optimal`. A bound on the variables, or costs that do not tie by accident, make the model one with an
  optimum. Where thousands of rows tie, that can be too much work, and the answer stays `optimal` with a warning (see below).
- **An `optimal` that was not checked to the last digit says so.** Where the costs of a linear model tie with its rows in too
  many places to decide in exact arithmetic whether the objective has an end, the answer is right up to rounding only, and
  nothing told you. Now `Model.solve()` warns, `discopt-solver` prints a line `warning:` and writes it to the `.sol` file, and
  the Rust library has it in `Outcome::warning`. Ties are also looked for before the check gives up because of the size: of
  4,771 models, 6 get the warning, and those are the ones with thousands of ties. Statuses and values are the same.
- **`solve_logic_oa` no longer calls a model unbounded that its disjunctions bound.** It first solves the model without them, and
  took the verdict "unbounded" over if the point it got was in a case of each, though the direction may leave these cases. On `x + y`
  with `-1 <= x - y <= 1`, `x <= 10`, and `x >= -5` or `-3 <= x <= 7`, that gave `unbounded` for an optimum of -11.
- **A free variable of an LP is not put at 1e20.** Presolve can take a free column without a cost for the slack of its equation,
  and gave it the upper bound that it does not have when the solution was mapped back.
- **A start basis for an LP without rows no longer panics.**
- **The MILP engine's path and tableau cuts keep the time limit.** They did not look at the clock, and a single node
  of MINLPLib's `hadamard_7` ran 15 s past a limit of 10 s.
- **A stop request is obeyed inside a local NLP solve.** The Rust solver asked its interrupt flag only between NLP solves, so a
  flag raised during a long one waited for its end; on a convex model of 4000 variables that one solve is most of the run, and
  the answer was `optimal` up to 1.8 s later. POUNCE now asks the flag at every iteration. Solves that are not stopped are the same.
- **A proof is not lost when the point is moved onto its rows (#2999).** Next to a row without a slope on its boundary, such as
  `x**2 <= 0` or `complementarity(x**2, y)`, a point can use the tolerance of the row for more than the gap. The search closed on
  the value of that point, `solve()` then moved the point onto the row, and the certificate was withdrawn. The search now goes on
  from the moved point for at most 100 nodes and twice those it took. On 300 such models at the default gap, 11 of the 12 that
  need it are proved and all others are unchanged; no model of the test corpus needs it.
- **A MILP at the edge of feasibility no longer runs to the time limit (#3021).** Where the rows of a model miss each other by
  about the size of their tolerances, no node of the search could be closed, and a 300-variable model that HiGHS calls infeasible
  at the root took all the time it was given. Such a model is now settled at the root: `infeasible`, or `optimal` with a point
  within the tolerances. A start that is feasible only by the size of its row was dropped by the MILP engine and came back at the
  time limit as `optimal`, below the bound of the search; its value now limits the search from the beginning.
- **The `.nl` reader takes an `if` whose condition is a number (#3021).** It is the operand that the number names. In
  Python any other condition is refused as before.
- **`solver="direct"` and `solver="surrogate"` on a `dm.external` block without `hess` print no errors (#3000).** The local solve
  that refines their point asked for second derivatives and failed, up to 33 `ERROR` lines. It approximates them now, so the
  point is refined as well. The warning about the missing bound says that a sampling search has none, and `algorithm_route`
  names the search.
- **The refusal of an opaque function with integers comes first and fits the function (#3001).** A model with a `dm.external`
  block and integer variables printed the failures of five heuristics and then advice for `dm.custom`. It is now refused with
  nothing printed before, and the message names the block and the solvers that take it; `dm.implicit` has its own advice. A
  continuous model with a block without `hess` is refused as quietly. Where such a function leaves a model without a bound, the
  warning names it and no longer suggests an epigraph form.
- **`dm.nonlinear_to_pwl` writes rows on one scale (#3002).** The rows that hold the error of a segment had coefficients up to
  1e15 apart, and `Badly scaled model` was printed in every round. A coefficient below 1e-8 of its row now becomes part of the
  row's constant, on the side that loosens the row.
- **`oil2` and `routingdelay_bigm` are proved in a few seconds again (#3006).** Three things went wrong when a model was
  made smaller. A row in one variable such as `x <= c` becomes a bound, and it was stored a billionth looser, so a term
  `1/(c - x)` had its pole inside the box and lost its relaxation; the bound is now stored as stated. A variable was
  taken out although its own bound kept the objective from going below; it now stays in a nonconvex model. And an LP of
  the root tightening that broke down was solved again from the start, which took the rest of that step's time. Both
  models take 3 to 8 s in every order tried. `blend531` still does not end in 60 s: its search stalls on nodes whose
  point is integral.
- **A tight gap on a MILP no longer costs the certificate (#3016).** With `gap_tolerance=1e-9` the Rust MILP engine could end with
  a point that misses its big-M rows by 5e-8, which is within the tolerances and worth more than the gap; `Model.solve` moves the
  point onto its rows and then withdrew the proof. The engine now solves for the other variables once more with the integers at
  whole numbers, and its own test of the gap has no allowance of 1e-9 beside what was asked for.
- **`max_nodes` is a limit for the whole solve (#3017).** The Rust solver may search a model in more than one form, and each search
  had the full `max_nodes`: up to three times the nodes. They now share it.
- **`obbt_at_root=True` is the default again (#3015).** Written out, it moved a solve from the Rust solver to the Python tree, and
  `False` did nothing. Now `True` changes nothing, and `False` runs on the Python tree, which has the pass that it leaves out.
  `"auto"` for an option of another solver (`milp_solver="auto"`) no longer moves a solve either.
- **An option that moves a solve off the Rust solver says so (#3019).** `rlt=True`, `presolve=False`, `tuning=...`,
  `pounce_options=...` and others need the Python routes, with other node counts, bounds and times, and only `algorithm_route`
  showed it. A `UserWarning` now names the option and the route, once for a call. It replaces the warning about `pounce_options` on
  a convex MINLP, which named two routes that did not run.
- **A debugger that writes to a buffer writes no colour codes in a notebook (#3011).** `ReplFrontend.color` decides, and
  `CLICOLOR_FORCE`, which every notebook kernel sets, no longer overrides it. It also says no to `TERM=dumb`.
- **A program can rebuild the tree of the Rust solver from the debugger (#3010).** A child in `ctx.created` has no number yet, and
  nothing said which node it became: `NodeLineage.birth(k)`, its parent and side, is the same for both. A split can be at a column
  that stands for a term of the model: `ctx.column_names` names every column, and the `batch` and `created` fields of the JSON
  protocol have the text of the split in `branch`.
- **The statistics of a solve count what the Rust solver did (#3012).** `mip_count`, `subnlp_calls` and `pounce_time` read 0 on
  the default routes although MILPs and NLPs were solved; they now have the counts and the time of the Rust solver, with
  `rust/nlp_solves`, `rust/nlp_iterations` and, for a MILP, `lp/iters` and `lp/driver_nodes` in `solver_stats`. What it does not
  count is `None` or has no key: `subnlp_feasible`, and the pivots of a nonconvex search. `rust_time` of `solver="rust"` was 0 as
  well. `solver="mip-nlp"` names its route in `algorithm_route`, and the documentation of `root_bound` says what it is on each route.
- **`gdp_method="hull"` on a convex GDP is solved as a convex model (#3014).** The hull of a nonlinear disjunct divides by
  `z + 1e-8`, and a decimal factor beside that quotient, as in `log(1 + F/10)`, was taken to be rounded by up to 6e-8. The solver
  allowed for that with an extra variable, with which it could not prove the row convex, and searched the model as a nonconvex
  one. It now reads from the rows `F <= 100*z` that the quotient is at most 100. A process network of 10 units takes 5 nodes and
  1.3 s where it took 443 nodes and 8.6 s. A quotient without such a row is treated as before.
- **More pooling models are closed at the root (#3013).** The first local solve of such a model can end at a poor local optimum,
  and the box is tightened with its value. The search for a point by linear programs, until now only for a model without any
  point, runs there as well, and it begins at the ends of the range of a quality too. Of 450 random pooling models 17 take more
  than one node, where 36 did. `DISCOPT_SIDES_BESIDE_POINT=0` opts out.
- **Pooling models with the quality of a pool as a variable have a stronger relaxation (#3013).** All that a pool sends out is one
  mixture of what came in, and the relaxation did not know: each product could get a mixture of its own. It now has the flow from
  each source to each product, with linear rows. Of 300 random models 295 are proved within 300 nodes, where 258 were, and 7 take
  more than one node, where 53 did. `pooling_digabel16`, `18` and `19` of MINLPLib are proved at the root in about 3 s.
  `DISCOPT_POOL_FLOWS=0` opts out.
- **Nonconvex models with products take fewer nodes where the first splits decide (#3013).** The Rust solver split the column with
  the largest gap, which in a pooling model is a flow, where a split of the proportions closes the gap. It now solves both child
  problems of a column before it splits it for the first time, within a quarter of the pivots of the search. 36 pooling models that
  need more than one node take 294 for 2,133. `DISCOPT_SPATIAL_STRONG_BRANCH=0` turns it off.

## [0.19.0] - 2026-12-30

### Added

- **Complementarity needs no bounds on its sides.** `Model.complementarity`, `Model.mcp` and models from `from_nl` used to be
  refused by `solve()` where a side had no finite bound, which is so for the multipliers of most KKT systems: all of 127 MacMPEC
  models. The search now branches on which side is 0. At 10 s, `Model.solve()` with no options proves 81 of them and has a point
  for 126; SCIP proves 85 with products. `gdp` and `scholtes` of `discopt.mpec` take unbounded functions too, `sos1` still asks for a
  bound. `DISCOPT_PAIR_BRANCHING=0` turns the branching off.
- **Good points for large complementarity models.** The default solve now looks for a point as `solve_mpec(method="scholtes")` does,
  with room in each pair that shrinks, and ends exactly on one side of each. Of the 20 largest models
  of the MacMPEC set, 17 have a point after 60 s where 2 had one; of 40 large ones, 19 after 10 s where 13 had one, and none is
  worse. On two of the largest, `pack-comp2p-32` and `pack-comp1c-32`, `solve_mpec` still finds a better one.
- **Bounds for quotients over a sum that can be 0, and for small objectives.** A term such as `x1/(x1 + x2 + x3)` or a demand
  curve `a*Q**-e`, with variables that can all be 0, used to leave a model without a bound. It is now written over shares of the sum.
  Cuts are now as fine as the gap asks for, where an objective of 1e-5 used to be lost in their tolerance. Of the 127 smaller
  MacMPEC models 105 are proved in 10 s where 81 were, all 20 `gnash` models among the new ones; SCIP proves 85.
  `DISCOPT_SHARE_COLUMNS=0` and `DISCOPT_CUT_UNIT=0` turn them off.
- **discopt as a solver of the Rust modeling library [oximo](https://crates.io/crates/oximo) (#2948).** The crate
  `crates/oximo-discopt` has oximo's `Solver`, `PersistentSolver` and `InfeasibilityDiagnosis` over the Rust
  solver, with nonlinear rows, SOS, cones, indicators, GDP, multipliers and solution pools. No Python is
  involved. `docs/oximo.md` goes through six examples.
- **A debugger for the Rust solver, for people, programs and agents (#2933).** `discopt-solver model.nl
  --debug`, `m.solve(debug=True)` and `debug.attach()` pause its searches (nonconvex, convex and
  mixed-integer linear) at each stage of a node, with breakpoints, conditions and `goto` a node. The
  solve is the one without a debugger: same route, nodes, value and bound. `debug=` used to send such a
  model to a slower search in Python, and `attach()` was passed over in silence.
  - *`diagnose`* says what holds a solve back: the term without a bound, the variable that is always
    split, the constraints no point meets, linear programs that fail. Each finding has its evidence.
  - *Pictures.* `viz` draws the tree, the bounds, the branching and the relaxations in the terminal,
    and `--view run.html` writes them as one page with nothing to install. `debug.Trace` shows them in
    a notebook.
  - *Traces.* `--trace run.jsonl` or `debug.record("run.jsonl")` keeps a solve without pausing it, and
    `--replay` answers every command that looks.
  - *Agents.* `discopt mcp` has seven tools for debug sessions, and `--debug-json` is the same for any
    program. They only look, unless a person starts them with `--allow-steer`. Steering can cost time
    and the proof of optimality, so it comes with a warning and the result says that it was used.
- **A global solver in Rust with no Python: the `discopt-solver` crate (#2610).** It covers products of any
  width, quotients, powers and roots, `min`, `max`, `abs`, exponentials, logarithms, the trigonometric
  and hyperbolic functions and their inverses, nested to any depth and with or without bounds on the
  variables. In a `.nl` file it also reads complementarity constraints and SOS sets. Anything else is
  refused with a named reason. Every point it reports passed a check against the model itself. It accepts
  1,545 of the 1,546 MINLPLib models tried. Of the first 1,285 it could read it proved 546 in 5 to 10 s,
  and 36 of 212 further ones in 6 s, none wrong. It needs Rust 1.89. The Python package has it and uses it for most models
    by default, or for any with `solver="rust"` (below).
  - *Three methods.* A linear model goes to the MILP engine. A model proven convex becomes a MILP that
    is refined with tangent cuts, as `Model.solve()` does. Any other goes to spatial branch and bound,
    with POUNCE, called directly from Rust, finding feasible points.
  - *Root tightening.* Once a point is known, linear programs bound each variable over the points that
    are at least as good, and open boxes are closed the same way. On 200 models this takes a quarter
    of the nodes away. `DISCOPT_SPATIAL_ROOT_TIGHTEN=0` turns it off.
  - *A model API.* `Model`, `Var`, `Constr` and `Expr` build a model in memory: two-sided linear and
    nonlinear constraints, indicators, SOS1 and SOS2, edits between solves by stable handles, start
    points, options by name (those of the NLP solver as `nlp.NAME`), a random seed, an interrupt flag
    and a log callback. An unbounded linear model is reported only with an exactly verified ray.
    A second solve rewrites only what was edited.
  - *Functions of the caller's own.* `Operator` gives a function's value, two derivatives, its range over
    an interval and, where there are any, linear estimators. The solver treats it as one it has built in,
    and `check_operator` tests the answers against each other.
  - *Exact reformulations.* Polynomials over 0/1 variables are solved by elimination (7 to 32 proved of
    32 models at 10 s), products with 0/1 variables as a MILP (11 to 20 of 71), and affine products, entropies,
    logistic quotients and squared cones are rewritten (14 to 22 of 86). Big-M blocks that pick one
    alternative give hull cuts (32 to 36 of 123). None wrong.
  - *Feasible points.* A search without a point looks further after a quarter of its time, and one with a
    point searches near it. At 30 s, 24 points of 41 are better and 2 worse. A feasibility pump on the relaxation
    and, where they are at most 64, all assignments of the integers are among the ways to look.
  - *More of an API.* Multipliers and reduced costs, constraints written on demand, the best few solutions, a
    local solve, an infeasible subsystem, either-or constraints, semi-continuous variables,
    second-order cones, and MPS, LP and `.nl` files as models to edit.
  - *More reformulations.* Second-order cones in disguise, products and tables of integers as a MILP (49 to 58 proved
    of 107 models at 10 s), continuous geometric programs in logarithms, half of the box for each change of sign that maps the model onto
    itself, and variables that are a copy of another one left out.
  - *Decomposition.* `solve_benders`, `solve_dantzig_wolfe` and `solve_lagrangian`, whose bounds are valid
    for blocks that are not convex. `solve_dantzig_wolfe` prices blocks that are the same once, splits on what
    they do together, adds subset-row cuts, and uses dynamic programs for lot sizing and
    knapsacks.
  - *Outer approximation over several trees.* `solve_outer_approximation` solves a model proven convex by MILPs and NLPs in turn,
    with cutting planes, supporting hyperplanes, a regularised step or a feasibility pump by choice.
  - *Functions known by values only.* `solve_direct`, and `solve_surrogate` for expensive ones. Neither
    claims a bound.
  - *Disjunctions without big-M.* `solve_cases` branches on the cases, each node with the rows of the chosen ones only, so no row
    needs a bound. The option `disjunctions = hull` writes linear rows by copies of their variables, which is tighter than big-M.
  - *The other methods for disjunctions.* `solve_logic_oa` (a MILP over the cases and a global solve per proposal),
    `solve_case_search` (steps between neighbouring cases, a point without a bound), `combine_disjunctions` (a basic step), and
    more ways to write the rows: `disjunctions = hull` now takes convex rows as perspectives, `multiple_big_m` has a number per
    other case, and `split` a variable per part of a nonlinear row.
  - *Callbacks inside the tree, nested disjunctions, sensitivities.* `solve_separated` asks for violated rows while a linear model
    is searched, `add_disjunction` takes cases within cases, and `sensitivity` gives the rate of the solution by a side or a bound.
  - *Arrays.* `Array` holds variables, numbers or expressions with a shape: entrywise operators with broadcasting, `matmul`, `dot`,
    sums and norms, `Model::add_vars`, `Model::add_constraints` and `Outcome::values`.
  - *Convex models with integers.* A tree that branching holds up hands its MILP to plain solves of the engine, which presolve it and
    branch several times faster, and a term whose variables a binary holds at 0 is cut by the tangents of its perspective (#2914).
    Blocks of variables that may be exchanged are put in one order first, modes of which at most one runs get a cut on what they
    ask of a column they share, and a convex model whose functions all have few values is solved as an exact MILP (#2914).
    Terms of one variable are cut inside the MILP's own tree, and a convex row that a binary relaxes gets its tangents at the
    ends of its set (#2914).
  - *Threads.* The `threads` option also reaches the MILPs that a convex model is solved by (#2914).
  - *A second look for a first point.* A search without a point at half of its time asks two pumps, a dive and a search over
    assignments again with more time. One of the pumps is new: its projection is a MILP over the relaxation (#2914).
  - *A command line.* `discopt-solver model.nl time_limit=60` solves a `.nl`, `.mps` or `.lp` file with no Python in the process.
    Its flags are those of `scip` where there is one (`-f`, `-s`, `-l`, `-q`, `-r`), every option of the model API is a
    `NAME=VALUE`, and `-AMPL` speaks AMPL's solver protocol, for Pyomo among others. Install it with `cargo install --path crates/discopt-solver`.
    On four small models the whole process takes 0.02 to 0.06 s, and `discopt solve` 0.42 to 0.47 s, or 0.32 to 0.37 s with its daemon.
    `ModelFile::read` takes `.nl` files in the binary encoding too, which it refused.
    `run_benchmarks.py --solvers discopt-solver,scip` runs it as it runs SCIP, one process per instance, and builds it first.
    The runner now also holds an external solver's linear algebra to its `threads` option, without which SCIP was several times slower.
  - *A `wasm32-wasip1` build.* The whole crate compiles for the target and its tests run there in CI,
    under Node. It takes about twice the native time. A model nested more than 500 levels
    deep is refused, where it could overflow the stack on any platform.
- **`Model.solve(solver="rust")` hands the whole model to the Rust crate (#2610).** Every wheel has it, so building
  discopt from source now needs Rust 1.89; `maturin develop --release --features
  pyo3/extension-module` builds without that solver. The point is checked again on the declared model.
  `THIRD_PARTY_NOTICES.md` now lists the Rust crates in the extension with their licenses.
- **Integer models that the Rust solver proves convex go to its LP/NLP branch and bound by default (#2610, #2914).** Over 371 convex
  MINLPLib models at 30 s it proves 282 where the earlier route proves 281, in 0.72 of the time. Three models that the earlier route
  proves in 14 to 30 s mostly stay open at that limit (`p_ball_30b_5p_2d_m`, `rsyn0820m04m`, `rsyn0840m03m`). Fixed on the way, for every solve: the warm dual simplex could cycle on nearly empty columns, bound propagation took time
  quadratic in the length of a sum, and `rust_time + python_time` was not `wall_time` where presolve reduced the model.
- **Models with products of 0/1 variables go to the Rust crate by default (#2914).** On all 214 MINLPLib models
  with such products at 10 s it proves 85 where the earlier routes prove 84, in 0.71 of the time where both do.
- **Continuous convex models go to the Rust crate by default (#2914).** It is one local solve whose multipliers prove the bound, with the same
  multipliers, KKT residuals, solve report and warm start as before. Of the 14 such MINLPLib models at 20 s it proves all, where the earlier route
  proves 12, in 0.67 of the time (`torsion75` 2.5 s, over 20 s before).
- **Models with declared logic or complementarity go to the Rust solver by default (#2914).** Indicators,
  either-or, SOS sets, formulas and complementarity pairs. On 63 models at 20 s it proves all, where the
  earlier routes prove 61 in two to three times the time; on 20 larger ones at 10 s, 14 against 7.
- **Pure LPs and geometric programs go to the Rust crate by default (#2914).** LPs use the same simplex as before and give the same
  values, in about the same time. Of 50 generated geometric programs at 10 s it proves 49 where the earlier route proves 42, about
  20 times faster, and infeasible ones are proven in 0.03 s.
- **`time_to_first_feasible` is told for a solve by the Rust crate (#2914).** `result.solver_stats["heuristics"]` had `None` for it.
- **`Model.solve()` solves MILPs and nonconvex models with the Rust crate by default (#2610).** On 138 models at 30 s
  (38 of MIPLIB, 100 of MINLPLib) it proves 88 where the earlier routes prove 86, in 0.96 of the time on the linear ones and 0.65 on the others, and
  no value or bound was wrong. A call with an option that the crate does not have
  keeps the earlier routes; `deterministic` is one the crate has (#2972).
- **Some nonconvex quadratic models are settled without a search.** A continuous model whose objective and
  rows are at most quadratic first gets its semidefinite (Shor) relaxation solved. Its multipliers give a
  rigorous global bound, and one local solve from its point often meets it; when the relaxation is
  infeasible they can prove that the model is. Six MINLPLib `powerflow` models that were open at 30 s now
  finish, five optimal and one infeasible, in 0.3 to 7 s. On by default; `DISCOPT_SHOR_CERTIFICATE=0` opts
  out. The idea is from Zhang's MINLPLib certificates.
- **A nonlinear term whose argument has one infinite end now has a range (#2610).** The Rust spatial
  kernel, which `Model.solve()` uses too, kept `1/d <= 1/d_min` on a box with `d >= 1e6`. ex8_1_6 went
  from no proof to 3 nodes in the Rust solver. On 570 models
  `Model.solve()` loses no certificate and none is wrong. `DISCOPT_KERNEL_HALF_OPEN_RANGE=0` turns it off.
- **`min` and `max` of three or more arguments in the Rust expression layer (#2610).** Its evaluator and
  bound propagation read only the first two. Nothing in the package wrote more than two.
- **A PR that changes only `python/discopt` is now tested in the browser (#2889).** The new
  `Browser Python` workflow puts the PR's Python into the committed browser wheel and solves
  the page's seven examples under real Pyodide. A failure caused by the wheel's older compiled
  extension is reported as `STALE EXTENSION`, and fails only a PR that changes the Rust or the
  wheel. v0.18.0 was held up by a change that broke five
  examples on wasm32 and had passed every check.
- **Principal-minor cuts at the root of the Rust spatial search (#2896).** Where the model has a product
  `x*y` and both squares, the root LP is cut with the condition that the 3x3 moment matrix is positive
  semidefinite. On by default.
- **How to use a heuristic of your own (#2910).** `docs/notebooks/primal_heuristics.ipynb` shows how to run
  it first, for part of the time limit, and pass its best point as `initial_solution`. There is no heuristic
  callback: calling the same heuristics during the search was measured on 57 models and was no better. The
  `heuristics-expert` agent no longer says that `node_callback` can return a solution; it was always ignored.
- **The default LP/MILP route says how it proved a model infeasible (#2900).**
  `algorithm_route` and `solver_stats` carry `milp/infeasible_provenance` (`presolve`, `root`
  or `tree-exhausted`) and `lp/infeasible_provenance`, as the HiGHS route's already did. A
  MILP search whose certificate was withdrawn now names the reason in
  `milp/certificate_withdrawn_*` (#2897).

### Changed

- **Retired heuristic keys raise.** `heuristics={"linear_shift_repair" | "nlp_diving" |
  "mpec" | "objective_diving": ...}` and their `DISCOPT_HEUR_*` env flags were accepted
  and did nothing: the first three switched heuristics of the native kernel's seed
  stage, which went with the deleted automatic Python routes (cc69dab7c), and no solve
  ever read `objective_diving`. Under the CLAUDE.md §5 "Retired" state the keys, their
  `SolverTuning.heur_*` fields and the seed entry points (`linear_shift_candidate`,
  `nlp_diving_candidates`, `mpec_candidates`, `undercover_candidates`,
  `nonconvex_pump_candidates`, `startpoint_scope`) are deleted. Passing a retired key
  (any value), or setting its env flag to anything but the opt-out, raises `ValueError`
  naming the key and why (`solver_tuning.RETIRED_HEURISTIC_KEYS`). The env opt-out
  (`0`/`off`/`false`) asks for what is now always so; it emits a `FutureWarning`
  and the solve goes on. The standalone `discopt.heuristics`
  functions of the same names are unchanged, and the `undercover` and
  `nonconvex_pump` keys stay live (the heuristics-first phase runs them).

- **Behaviour change: with a `cut_callback`, `optimal` can now come back as `feasible`, and `infeasible` as `unknown`.
  Pass the new `trust_cuts=True` to `Model.solve` to keep the old status (#2610).** A wrong cut can remove the optimum,
  and no check against known points rules that out, yet the result claimed a proof. Now a solve certifies nothing that
  rests on cuts that were not proven valid: the solution is the same, `gap_certified` and `bound_valid` are `False`,
  `root_bound` is `None`, and a warning says why. With `trust_cuts=True`, your word that the cuts hold, nothing changes;
  a cut that excludes a verified point still raises. Without it a solve keeps its certificate only where every cut it
  used was proven. **`solver="bb"` proves none**, so every solve there that takes a cut is affected. The Rust solver
  proves as many as it can in a quarter of its time, or half a second if that is more, which depends on the machine;
  with `deterministic=True` it counts work instead, so the same cuts are proven on every machine. The ReLU cuts of
  `NNFormulation(..., ideal_cuts=True)` are discopt's own and need nothing.
- **`cut_callback` no longer takes a model away from the Rust solver, and its cuts now raise the bound of a nonconvex
  model (#2610).** It sent every model to the search in Python, where on a nonconvex one the cuts helped the local
  solves and not the bound. Now the Rust solver asks for cuts at each open node, for linear models, convex ones with
  integers, declared logic and nonconvex models, and puts them into the relaxation there. `solver="rust"` takes the
  callback too; it refused it. Where a cut moved the relaxation solution the callback is asked again at the same node.
  **Cuts are checked in both directions**: each against the feasible points known so far, and each new point against
  the cuts so far. **After the search it looks for a better solution that breaks a cut**, for at most a quarter of the
  solve's time, or half a second if that is more. A wrong cut that no point had shown until then ends the solve with the same
  `CutValidationError`, and `solver_stats["cut_validation/proven"]` and `["cut_validation/unproven"]` count the cuts
  that the answer is proven not to rest on and the others. A valid cut is no longer refused because a point within the tolerances of a model
  without interior, such as `(x - y)**2 <= 0`, breaks it. A solve that ends without calling it, or `node_callback`,
  says so in a `UserWarning`, also for a geometric program or a convex model without integers. The ReLU separator of
  `discopt.ml` keeps its own route on the same engine. `solver="bb"` still runs the older engines.
- **`incumbent_callback` and `lazy_constraints` no longer take a model away from the Rust solver (#2610).** They sent
  every nonlinear model, and with `incumbent_callback` every linear one, to the search in Python. Now the Rust solver
  asks them about each point that would be the best one, for linear models, convex ones with integers, declared logic
  and nonconvex models, and also with `solver="rust"`, which refused them. A callback that keeps every point leaves
  that search as it is, but as with `node_callback` a few steps before it are left out. **With only integer variables
  the best point that is kept is now proven optimal**; the search in Python often ended as `feasible`. With continuous
  variables a refusal is about one point, so the result is still `feasible` unless a point as good is kept. **For a
  maximum, `incumbent_obj` and `node_bound` now have the sign of the objective in these two callbacks as well, on every
  engine**, like `best_bound`. They had the opposite sign in the Python search, so a callback that turned the sign back
  has to stop doing so. Either callback still sends an LP or a continuous convex model to the older engines. `lazy_constraints` alone on a linear model keeps its route, which is on the same
  engine.
- **`node_callback` no longer takes a model away from the Rust solver (#2610).** It sent the model to the older
  engines: a nonconvex one to the search in Python, a linear one to the MILP engine without its presolve. Now it
  watches the Rust solver's own search, for linear models, convex ones with integers, declared logic and
  nonconvex models, and also with `solver="rust"`, which refused it. That search is the same with the callback as
  without. A few steps before it, such as taking out columns, are still left out with a callback. It is called after each
  node instead of each batch, and what it gets is for the model as declared, whatever form of it is searched. **For a
  maximum, `node_callback` now gets `incumbent_obj` and `node_bound` with the sign of the objective on every engine**, like
  `best_bound`; the searches in Python gave them with the opposite sign. A `UserWarning` says so if a solve ends without a node to report. `solver="bb"`
  still runs the older engines.
- **`threads` and `gdp_method` no longer take a model away from the Rust solver (#2610).** `solve(threads=2)`,
  and `gdp_method="hull"`, `"mbigm"` or `"auto"`, sent the model to the older engines, which do not read
  `threads` at all. Now the Rust solver takes both: `threads` above 1 is the number of threads of its search of
  a linear model and of the linear problems under a convex one, and `gdp_method` writes the rows of declared
  logic. Without them nothing changes. A `threads` that is not a whole number of at least 0 is a `ValueError`;
  it was ignored. `solver="bb"` still runs the older engines.
- **More models with an "objective constraint" are solved as convex (#2921).** `min z` with `z == g(x)` and
  `g` convex was already read as `z >= g(x)`. That now also works when the objective uses several such
  variables, and when presolve has given them bounds the equality implies anyway. MINLPLib
  `torsion25/50/75/100`, open at 30 s before, are certified in 5 to 15 s.
  `DISCOPT_WIDE_OBJECTIVE_EPIGRAPH=0` goes back to the old rule.
- **Products of two affine forms are distributed before they are relaxed when a pair is a product
  the model already has (#2896).** On by default; `DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS=0` opts out. On 150
  instances at 30 s ex5_2_5 now certifies at the root, the ex8_3 and waterund bounds are tighter, and
  nodes on the instances solved either way fall from 22,035 to 15,242.
- **Linear-equality RLT rows are found by lookup instead of trying every pair (#2896).** The rows are the
  same; pinene50 spent 13 s of a 30 s solve on it.
- **Known loss: the #2399 lyophilization GDP has no point at its 30 s limit again.** Since the Python routes the Rust
  solver duplicates were removed (#2968), the default route (`rust-logic`) does not run the pre-root configuration wave and
  ends `time_limit` with no incumbent; the Python spatial route still runs it and finds the 24537.24 schedule, but its
  exit gate refuses that point (a row near a pole) and withdraws it. `test_issue_2399_reproducer_recovers_an_incumbent`
  is skipped with this measurement until a route recovers it.
- **Convex mixed-integer models that stall in the single-tree search now finish with plain MILP
  solves (#2895).** After 1,000 nodes, a tree that is closing its gap slowly is handed to the Rust
  MILP engine's main search, alternated with the usual tangent cuts. On 28 facility-layout models at
  60 s it proves 4 optimal instead of 2 and ends with a smaller gap on 19 (larger on 7). At
  short limits the bound of a model that stays open can be looser.
  `DISCOPT_LP_NLP_BB_PLAIN_FINISH=0` turns it off.
- **Convex mixed-integer models with separable nonlinear terms are solved faster (#2895).** Each term
  gets its own tangents before the search starts. On 280 MINLPLib models at 30 s with one thread,
  209 are proved optimal instead of 189 and the ones solved before take 27% less time. The MILP
  solves of this route now use `DISCOPT_MILP_THREADS` too (up to four threads by default).
  `DISCOPT_OA_SEPARABLE_EPIGRAPH=0`, `DISCOPT_OA_ROOT_LP_ROUNDS=0` and
  `DISCOPT_HIGHS_NODE_SEPA_BACKOFF=0` turn the parts off.
- **The same models no longer need several searches (#2895).** The MILP engine adds the missing
  tangents while its search runs, where it used to finish a search and start another. On
  the 164 MINLPLib models this reaches, at 30 s with one thread, 115 and 117 are proved optimal in
  two runs instead of 109 and 112, and the ones solved before take 25% less time. A model that
  stays open can end with a looser bound, and `rsyn0840m03m` stays at the 30 s limit.
  `DISCOPT_OA_IN_TREE_TERMS=0` turns it off.
- **Large convex mixed-integer models with linear definitions are reduced before the solve (#2895).**
  From 1,000 variables on, when at least 10% of them go, linear definitions are substituted out.
  `watercontamination0202` goes from 106,711 variables to 1,021 and is proved optimal in about 10 s.
  `DISCOPT_PRESOLVE_APPLY=0` turns it off. Other nonlinear models get the full presolve (#2892, below).
- **Products of integer variables that appear several times share one column (#2895).** The linear
  relaxation is tighter: `lop97icx` is proved optimal in 31 s, where it was open at 60 s.
  `DISCOPT_INTEGER_PRODUCT_SHARED=0` turns it off.
- **Nonlinear models are shrunk before they are solved (#2892).** Bound propagation, removal of redundant
  and parallel rows, probing of the integer variables and substitution run in one loop until nothing
  changes; the smaller model is solved and its point is mapped back and checked on yours. It applies when at
  least 10% of the variables go, and not to LPs, MILPs or models that use whole arrays. A `gastrans582` model
  goes from 2186 variables to about 706 in 0.3 s, and the feasible ones solve in 7 to 21 s where several
  timed out. Over 183 models at 20 s, about 15% less time and 2 to 8 more certified. `algorithm_route` then starts
  with `[presolve-apply N->M cols]`. `DISCOPT_PRESOLVE_APPLY=0` opts out.
- **The Rust spatial search can dive while it searches (#2892).** After branching it solves the
  child on the narrower side of the split next, as long as the gap is wide, instead of always the
  node with the lowest bound. Off by default; the option `plunge` turns it on (#2925).
- **Convex rows that sum many one-variable terms are cut term by term (#2892).** Where a binary
  switches each term on, or the term's variable is integer, the outer-approximation master gets a
  column per term. `ibs2`, which had no point at 30 s, is proved optimal in 10 s.
  `DISCOPT_OA_SEPARABLE_ROWS=0` turns it off. Models without such a switch use the #2895 columns.
- **Variables without a bound get one when the model implies it (#2892).** In mixed-integer nonconvex
  models, a factor of a nonlinear term with an infinite bound is closed when the rows imply a bound or
  when growing past it can never help. `wager`, which had no point, gets one within 2% of the optimum
  in 30 s and is sometimes solved. The declared bounds are restored after the solve. `DISCOPT_OPEN_FACTOR_BOUNDS=0` opts out.
- **The LP-guided dive uses the Rust simplex also when `highspy` is installed (#2892).** On the 20
  gastrans582 instances, 12 are solved in 30 s instead of 7. `DISCOPT_LP_DIVE_ENGINE=highs` restores HiGHS.
- **A constraint like `x**2 - x <= 5` no longer keeps the LP-guided dive off the Rust kernel's relaxation (#2892).** A row over a
  power and its own variable was mistaken for part of the power's relaxation. `DISCOPT_KERNEL_POWER_ROWS=0` restores
  the old behaviour.
- **A point or proof the solve already has is used at once (#2892).** The dive's point ends the first
  heuristics phase, and a model handed to the
  convex route skips the phase.
- **`deterministic=True` no longer takes a model away from the Rust solver (#2972, #2610).** It sent the model to
  the search in Python. The Rust solver now takes the option: each share of time that decides how much work a step
  does becomes a count, the search runs on one thread, and `time_limit` still stops it on the real clock. On the 62
  in-repo models that the Rust solver certifies within 60 s, five solves of each beside two busy processes gave the
  same status, nodes, objective and bound bits for all 62; without the option, 2 differed (`nvs13`, `tspn12`). At a
  10 s limit over 162 models it certifies 114 with the option and 114 without, and none of 228 optimal values is
  wrong. Under the option the relaxation MILP beside the tree and the dive of the relaxation are left out, because
  only a share of time ends them.
- **The Rust spatial search cuts its root LP with the MILP engine's c-MIR cuts (#2908, #2904).** Where the model
  has integer variables, the root LP of the tree is cut by the MILP engine's c-MIR separators, and the cuts are kept
  only when they close 20% of the root gap. On 223 MINLPLib models that reach the spatial search with integers, at
  30 s, 91 are certified instead of 89, none lost and no bound past a reference; cuts are kept on 16 of them, and
  `eniplac` goes from open to 13 s. Known cost: `cecil_13` ends with a looser, still valid, bound (-118,400 against
  -116,700; the optimum is -115,656), narrowed by #2918 below. Measured on the native spatial kernel, before #2968
  removed its Python entry; the Rust solver's default search runs the same cuts.
- **Node LPs of the spatial search start warm more often, and strong branching starts earlier (#2918, #2911).** A
  child LP whose parent's basis is singular now completes that basis with logical columns instead of starting cold
  (`cecil_13`: 160 cold starts become 5). An optimum that misses the 1e-6 check only through unscaling is finished on
  the original LP in about 0.4 ms instead of a cold primal solve of 2 to 7 s (`waterno2_03`). Strong branching runs
  while 128 more nodes fit in the time left, not 512. On 223 MINLPLib models at 30 s, 93 are certified where 94 were,
  no bound is past a reference, and the 92 certified by both take 664 s instead of 678 s. The certificate lost is
  `crudeoil_lee1_07`, from the basis completion (certified at 30 s in 6 of 6 runs before, 6 of 11 after);
  `graphpart_clique-50` at 120 s ends with a looser bound. `DISCOPT_KERNEL_NODE_LP_BASIS_COMPLETION=0` and
  `DISCOPT_KERNEL_NODE_LP_UNSCALED_CLEANUP=0` opt out. Measured before #2968.
- **More of the models SCIP proves get a closed bound (#2905, #2893).** Quotients with a constant numerator and
  logistic terms are relaxed as atoms of their own, and bounds on them are carried back to their argument; log terms
  with the same argument are collected, in exact rational arithmetic; RLT rows are formed through a product with a
  sum; root tangent rounds run while they progress; the charge of the convexity check is measured against the gap
  tolerance in force; and a convex NLP that stops at a kink gets a tangent-plane bound. Of 35 MINLPLib models that
  SCIP proves and discopt left open, 7 now certify at 30 s through this change (`ann_compressor_exp`,
  `ann_peaks_exp`, `emfl050_3_3`, `ex6_2_14`, `forest`, `gilbert`, `watercontamination0202r`). Over all 1,609
  MINLPLib models at 10 s, 676 are certified instead of 672, nodes on the 662 certified by both fall from 212,632 to
  180,378, and no value is wrong. The one bound past a MINLPLib reference, `emfl050_5_5` (18.91363 against 18.91165),
  is past a reference that is itself too low: the reference point misses the cones by 1e-8. Known cost: `hda` ends
  at 30 s with a looser bound (-141,697 against -52,890), level at 120 s. A Python tree that exits without a bound now
  evaluates the interval bound of the root box once (`oil`: -3.0879 instead of none). `DISCOPT_RECIPROCAL_ATOMS=0`,
  `DISCOPT_KERNEL_UNI_REVERSE=0`, `DISCOPT_COLLECT_LOG_TERMS=0`, `DISCOPT_RLT_LINEQ_FORMS=0`,
  `DISCOPT_CONVEX_CHARGE_REL=0` and `DISCOPT_CONVEX_NORM_SLICES=0` opt out. Measured before #2968.
- **Rust dependencies: feral 0.29.0 and the POUNCE crates 0.25.0 (#2963).** The two move together: POUNCE 0.25.0
  needs feral 0.29, and two copies of feral cannot be linked. The upstream changes are on feral's multifrontal side,
  not in the LU that the simplex uses. On 11 corpus models solved with `deterministic=True`, status, objective, bound
  and node count are unchanged. The `pounce-solver` Python wheel stays at 0.24.1.

### Removed

- **The Python solve routes that the Rust solver duplicates (#2968).** The Rust solver now answers a model first, and
  its answer is final. Deleted: the native spatial kernel's entry (with its clamped run on a box around a known
  point, its own sublevel-box tightening and its hand-over of a rewritten model's start point), the convex
  kernel and its early return (with its reuse of a parent node's work, #2894, and its node-bound fix,
  #2952; the Rust code of that kernel stays in the tree but nothing calls it), the
  geometric-programming fast path, and the automatic choice of NLP branch and bound for convex models, together with
  63 `DISCOPT_*` flags. Among them are every `DISCOPT_*_CRATE` switch, so `DISCOPT_CONVEX_CRATE=0`,
  `DISCOPT_SPATIAL_CRATE=0` and the like no longer bring an earlier route back, `DISCOPT_NATIVE_SPATIAL_KERNEL` and
  `DISCOPT_LP_SPATIAL_FALLBACK`. The Python fallbacks the Rust solver still leans on stay: its rule for a model it
  leaves open, the convexity check, the convex MINLP route of #1059 and its fallback, the convex NLP fast path and
  the tangent-plane solve. Over all 1,610 MINLPLib models at 30 s, 922 are certified against 921 before, every
  certified value matches `minlplib.solu`, and every certified point verifies. **What is lost** is on routes you
  name, and on one class of model. `solver="bb"` and `lp_spatial=True` ran the native kernel and now run the search
  in Python: `min 1e6*(t + z)` with `z/t >= 0.5` and `t >= 1e-7` was `optimal` and certified at 0.15 under
  `solver="bb"`, and now ends `feasible`, uncertified, with bound 0.135, because the point found sits next to the pole
  and is rightly refused; a row over a log past its domain ends `feasible` after 9 nodes on both routes. The default
  route still certifies the pole model. A sum of `|.|` over an array, as in a lasso, is no longer certified on the
  default route. The keys `linear_shift_repair`, `nlp_diving` and `mpec` of `heuristics={...}` lost their only reader
  here and now raise (see "Retired heuristic keys raise" above). The PR also records a fault it did not
  change: a MILP with a nearly inconsistent integer row can be certified `infeasible` by the default route although
  `verify_point` accepts a point of it.

### Fixed

- **Convex models solve in the browser page again.** With the Rust solver in the browser wheel, a default solve of a
  convex QP or NLP panicked ("tried to drop a ref to Id(0)") or stopped Pyodide. Rust's `libc::rusage` is 64 bytes
  shorter than emscripten's, so each reading of POUNCE's CPU clock zeroed part of the caller's stack. The extension now
  has its own `getrusage` on that platform; other platforms are unchanged. The page's test also checks for it.
- **The convex route of the Rust solver reports the optimum of its integers, not a point of its MILP.** A point of the
  outer-approximation master that kept every term to the tolerance could end the search as it was: within the gap, so
  the certificate held, but where the tangents meet. `min sum (x_i - i)^2 + sum z_i` with `x_i <= 5 z_i` and
  `sum z <= 2` (the POUNCE tutorial) was `optimal` at 3.0000028 with `x = (0, 1.9985, 2.9993)`; it is now 3 at
  `x = (0, 2, 3)`. Before the answer, the NLP with the best point's integers fixed is solved once, if that choice had
  none. Of 30 random models of that class, 16 were more than 1e-7 from the optimum (up to 4.2e-6) and none is now.
  Bounds and node counts are unchanged. The solve runs on the time that is left, and why a search stopped
  (`time_limit`, `node_limit`) is decided before it, so only a closed gap turns into `optimal`. A checked point below
  the convex route's bound by more than the tolerances now withdraws the bound and the certificate (#1296), as the
  spatial route does.
- **The missing-bound warning no longer calls a nonlinear disjunctive model linear.** `gdp_method="ldsda"` on a model whose
  disjuncts hold `exp`, squares and quotients returned `feasible` with no bound and warned "The model is linear, so no relaxation
  envelope is involved". The test for a linear model read only the ordinary rows, not those inside a disjunction or an indicator
  constraint, and the warning ignored the reason the method had recorded. It now gives that reason ("LD-SDA is a local search; it
  proves no bound") and the route, and the linear-model test reads disjuncts and indicator rows.
- **No numpy 2.6 `FutureWarning` from `np.append` on int32 data.** The separable
  epigraph's pooled tangent rows (`A.indices`, CSR int32) and the MILP relaxation's
  integrality flags, when an objective-tangent column is added, appended a Python int to
  an int32 array. numpy 2.6 warns that the result, int64 today, will become int32,
  which would overflow past 2**31 columns. Both now concatenate with an explicit int64
  dtype, the dtype they had, so results are unchanged. It showed as 126 warnings in one
  `solve(nlp_bb=True)` (the nlp_bb and tutorial_solver_selection notebooks).

- **`nlp_solver="ipm"` and `"sparse_ipm"` now do exactly what `"pounce"` does, and warn.** The two names were rewritten to
  `"pounce"` only deep in `solve_model`, after the check that sends a model to the Rust solver had read them as a non-default
  option. A mixed-integer model under `"ipm"` therefore ran the Python tree, and the LP/QP routes' choice of engine differed. The
  names now become `"pounce"` where `Model.solve` and `solve_model` are entered, with a `FutureWarning`: the JAX interior-point
  method they named is retired. Route, status and objective are now those of `"pounce"`; on a small MINLP the objective moved in its
  last digit (`-6.2434535465051875` to `-6.243453546505186`) because the Rust solver now runs it. `solver="pounce"` now accepts them.
- **More large nonconvex models have a solution at the time limit (#2981).** On a blending model with 792 variables the default solve
  had a good bound and no solution after 180 s. Each local solve was stopped by its budget at 61 iterations, where it needs 400 to
  500, and the next one began somewhere else. One that is stopped now goes on where it stood, before the search and in turns with
  it, until it ends. That model has a solution within 2.2% of the bound at time limits of 45 s and up. Of 85 continuous nonconvex models,
  78 of them MINLPLib's without a solution after 12 s, 24 have one after 30 s where 14 had. Where a local solve does not end in
  the time limit, the bound at the limit is up to 0.4% looser. Models with integers are solved as before.
- **Large pooling models have a solution within seconds (#2981).** With the proportions of the pools held, what is left of such a model
  is a linear program. The default solve now begins there where no local solve has a solution, and improves it by a series of linear
  programs, in a fifth of the time and 10 s at most. All 27 `pooling_spp*` models of MINLPLib have a solution after 30 s where 2 had,
  4 of them within 1% of the best known and 9 within 10%. The largest and most of the kind `stp` are still 20 to 90% away. No bound
  is looser. It applies to any continuous model in which the variables that are multiplied fall into two such groups.
- **What the comparison of this version with 0.18.0 on MINLPLib found.**
  - The default solve again gives a point where the search ends without one. 0.18.0 looked for a point first; since the Rust solver is
    the default, the look came last, and on large models never. It now goes before the search once the set-up took more than 5% of the limit.
  - A start that you set was lost where the presolve took variables out of the model, and where the Rust solver narrowed the box
    (`camcns`, `korcns`, `case_1scv2`).
  - A model whose best point has the least value that the variables' bounds allow is `optimal` at once. That is any point under a
    constant objective. `DISCOPT_BOX_FLOOR=0` turns it off.
  - The time limit holds in more of the set-up: the look for a proof of convexity (up to 68 s with a limit of 10), the check of a point
    near a pole (35 s on `elec200`), two rules of the presolve (`arki0021`, 58 s), and the clean-up of the final point, which took 115 s
    on `parabol_p`.
  - Models that only 0.18.0 proved in 10 s are proved again: `ex7_2_1`, `ex6_2_6`, `ball_mk4_05`, `_10` and `_15`, and
    `min z**3 - 4*z**2 - y` with `0 <= y <= z`. The search now splits the variable of a sum that the gap comes from
    (`DISCOPT_UNI_WIDTH_SHARE=0` gives the old choice), bounds a polynomial of one variable as a whole (`DISCOPT_POLY_CUTS=0`),
    tightens the root as long as that pays, and asks first whether a row can hold on integers. `alkylation`, `parallel` and
    `pooling_bental5stp` are still not proved within 10 s, where 0.18.0 proves them.
- **Objectives over variables without bounds.** Since the Rust solver is the default, `min x*exp(x) + cos(y) + z**3 - z**2`
  over free `x` and `y` ran to its limit without a bound, and so did many objectives that add an exponential, a sine or a logarithm to a
  polynomial. `x**k * exp(a*x + b)` now has its exact range, and the polynomial's least value counts beside the other terms. Of 24
  small models of the kind 22 are proved, where 0.18.0 proved 18. `DISCOPT_OPEN_SIDE_TERMS=0` gives the old bounds. The best point's
  value of an open variable is also tried with the rest of a relaxation's point, which finds the optimum above at the first node.
- **Sums of thousands of terms written with `+` could end the process** in a segmentation fault where the stack is small, as in a thread, or cost
  a convex model its fast route. The Rust code went one call deeper for each term. 5,000 terms now work on a stack of 1 MB, and
  50,000 on the usual 8 MB.
- **The first linear program of a search is solved again at a looser tolerance when the dual simplex breaks down on it**, as the later
  ones were. The root of `hda` took 17 s and gave no bound; it has one after 8 s, of -6969 at 25 s where 0.18.0 had -50542.
- **A multiplier on a bound that you did not declare is 0.** Convex models solved by the Rust solver reported some 1e-10 for a variable
  without bounds, which fails a check of complementary slackness against the solver's own infinity of 1e20.
- **A model without a solution could be certified optimal next to a pole.** With `t == x + y + z` and `z / t >= 2`, a point with
  `t = 1e-15` kept each row within its tolerance, and `z / t` was 2 only by what the first row was missed by. The same went for
  logarithms and negative powers. Rows near a pole are now judged together, in the Rust solver, in `verify_point` and so on every
  route, also inside a disjunction or an indicator constraint and in a model with a Python function (`dm.custom`, `dm.external`).
  A small `t` that keeps its rows is accepted as before. The default route now proves such a model `infeasible`, where linear
  rows say so, and proves `max z/t` with `z <= t` to be 1.
- **`bound_valid` is `True` for the bound of a solve that a limit ended (#1244).** The Rust solver, the default for most
  models, gives a bound only where it proved one, but the result said so at `optimal` only: at `time_limit`, `node_limit` and
  `feasible` it had the bound with `bound_valid=False`, against its documentation. The bound itself was right. What reads the
  flag passed such a bound over: the results of the Pyomo interface had none. With cuts of a `cut_callback` that are not
  proved the flag stays `False`.
- **A debug session that died says why.** `stderr_tail` of `debug_start` now and then had the exit code without the last
  lines the process wrote, which another thread was still reading.
- **The 18 feasible `gastrans582` models are solved (#2953).** The Rust solver found no point for them in 60 s. It now dives
  through the linear programs of the relaxation where its first look finds none (`lp_dive=0` leaves it out), and the root
  bounds are tightened with one factorization for all probes, some hundred of them in the time that three took. The
  `discopt-solver` command, `solver="rust"` and oximo also remove implied columns and rows first, as `Model.solve()` did
  (`shrink=0`). On 395 MINLPLib models at 30 s the command proves 222 where it proved 203. The dive follows the order of the
  variables: with four other orders of four of the `gastrans582` models, 5 of 16 runs find a point in 60 s.
- **13 to 14 of the 24 `crudeoil_lee` models are proved in 60 s, where 3 were (#2953).** The Rust solver now solves the relaxation of a
  nonconvex model with integers and an objective as a MILP once, beside its search: for a bound, and for points near those of
  the MILP (`relaxation_milp=0` leaves it out).
- **A primal simplex that cycled ran to its iteration limit.** On linear programs whose reduced costs are rounding noise, one
  loop took 50,000 pivots over 14 vertices; it now stops when it keeps coming back to one of them. Two such programs take 0.8 s
  and 1.3 s where they took 7.9 s and 38 s, with the same optimum. `DISCOPT_LP_PRIMAL_CYCLE_STOP=0` gives the old behaviour.
- **Linear programs in which every column left has a tiny pivot.** The primal simplex factorized the basis again, and looked at all
  of these columns again, for each pivot. One factorization serves three of them now. The disjunctive bound of `ex1252` takes
  69,000 where it took 171,000, and about 25% less time.
- **A badly scaled integer QP ended `Model.solve()` with a `RuntimeError`.** The search in Python took a point that is integral only
  within the tolerance for the end of a node, and found no true one beside it, as under `x <= 1e7*z`. It now splits such a node, and
  one that it cannot split leaves the result without a proof. Of 600 random models 6 crashed, and none does now.
- **HiGHS 1.16.1 can crash the Python process.** Its MIP solver scales a row with a wide range of coefficients to entries of 1e15 and
  more, and then ends in a segmentation fault or in a false `infeasible`. discopt checks the scaled matrix first and ends such a solve
  with an error that names the cause. This concerns HiGHS where it is chosen, and the masters that run on
  it, not the default engine, and not an LP relaxation, which nothing scales so. A master whose second solve, without presolve, is the
  one refused gets it from discopt's own engine,
  and keeps its proof. Of 5,600 random models 31 crashed; all are caught, and 50 others are refused too.
- **A solve no longer depends on a pause of the machine at its start.** Two of the steps that look for a first point ended after half
  a second by the clock, so a machine that stood still for that long found another point, or none. They now end after a fixed
  amount of work.
- **A node bound of the Python tree is never below what the box of the node proves.** The bound of an LP is rounded to the safe
  side, by more the worse its duals are, and was reported also where the box alone gives a higher one (`DISCOPT_NODE_BOX_FLOOR=0`
  opts out).
- **A constant of 2**53 and more in a constraint.** With `x = y = 1`, `2**53*x + 3*y + z <= 2**53` became `z <= -4` in the presolve of
  the Rust solver, for `2**53 + 3` was rounded before the right-hand side was taken off. It is `z <= -3`.
- **Large like terms that cancel no longer take a small one with them.** Terms that become alike only when a column is
  substituted were added up in floating point: `-2*x*y + 2**60*x - 2*z - 2**60*x <= -3.5` with `y` fixed at 1, or
  `(3e12 - 2)*x - 3e12*y - 2*z <= -3.5` with `y == x`, lost `-2*x`, and the default solve and `solver="rust"` certified an
  optimum of 1.0 where it is 0.5. They are added up exactly now, and a model whose sum has no floating-point value is left as it
  is. The `.nl` writers lost such a term too, also where the sum is written in one row.
- **A feasible model with terms of 1e10 and more was certified `infeasible`.** HiGHS holds the rows of a mixed-integer model to an
  absolute 1e-6, less than the rounding of such terms, so it refuses each point and answers that there is none. Its answer
  now counts only where no term can be that large, or where discopt's own engine proves it too, which can take 10 s, or three
  times what HiGHS took, within `time_limit`. The Rust engine took a slack past 1e20 for a contradiction.
  Of 3,600 random models with such terms 11 were wrong with HiGHS, 8 of them on the default route too; none is now, nor of 5,000 others.
- **MPS, LP and GAMS files had 15 digits of each number**, so `0.1 + 0.2` came back as `0.3`, and an MPS file fixed a
  variable whose bounds are close for their size: `[1000000, 1000005]` became `1000000`. They have all digits now, and the
  bounds as they are.
- **A sum of coefficients that no floating-point number is, such as `2**60*x + x`,** was rounded in every file format, and the file
  was another model. `to_nl`, `to_mps`, `to_lp` and `to_gams` refuse it and name the variable.
- **LP files that SCIP could not read**: a square is written `x ^2` (SCIP refuses `x ^ 2`), a quadratic part of zeros is left
  out, a row without a variable is written as `0 x <= -1`, and a binary that nothing uses has its bounds.
- **`incumbent_callback` was asked about points that are no solutions.** For a nonconvex model solved with callbacks, the Python
  tree passed it points of the relaxation that violate the constraints, and gave up a node when it accepted one. It is asked
  about feasible points only.
- **The default solve ignored the options of other solvers in silence.** `m.solve(rel_gap=0.01)` ran to the default gap:
  `rel_gap` is the name that `solver="amp"` has for `gap_tolerance`. Such options of AMP, MIP-NLP and the wrapped solvers
  now give a warning that names them, and `gap_tolerance` or `abs_gap_tolerance` where that is what was meant.
- **`y[0]` of a scalar `y`, and `A @ x` of shapes that do not fit,** ended in an error deep in an evaluation, as a `MissingJaxError`
  where JAX is not installed. The product is refused where it is written, the index when the model is validated, both with the
  shapes in the message.
- **`discopt --version` and `discopt-dev --version`** exist, and `discopt-solver --help` names six settings that it left out.
- **`DISCOPT_INTEGER_MULTILINEAR_REFORM`** (off by default) read a declared binary in `c*n*s*y` as a continuous factor, so it left the
  product with `y` as it was, and it was adopted in solves too short for it. It treats declared and implied binaries alike now.
- **An infeasible model over free variables could run to its time limit.** The second check of the proof was in floating point, where a
  variable without a bound needs an exact zero. Three contradictory equations under a convex objective take 3 nodes now.
- **Models with declared logic and a shifted term, such as `(x - 1004)**2`, went to the slower earlier routes** instead of the Rust
  solver, because recentring declines them.
- **A linear model with more than 1,000 integer columns in one row could end without a point (#2610).** `min sum(x)` over
  `sum(x) >= 1` with 1,001 binaries used up any time limit, and with 5,000 it ran for 36 s at a limit of 15 s: presolve
  scanned the row for every pair of columns to see that a domination tightens nothing. It reads that off the sums of the
  row now, with the same reductions, and takes 0.1 s for 5,000 columns. The pass also keeps to the time limit.
- **A long row inside a disjunct, or a long logical formula, crashed a default solve** with a `RecursionError`:
  the lowering for the Rust solver ran ahead of the guard for deep expressions (#1808, #2610).
- **Convex models over variables without bounds lost their proof.** With `log`, `sqrt`, a power, `exp` or an entropy of a sum of
  such variables the optimum was found and reported as `feasible`, or the solve ran to the limit. Of 300 random models of
  this kind `Model.solve()` proves 299 in 1 s each, 189 before. A row such as `log(E) <= c` or `sqrt(E) <= c`, which is proved
  as a row for `E`, now keeps its multiplier too.
- **An optimum at the end of a function's domain**, as at `u = 0` for `u*log(u)` or `u**1.5`, took a local solve of 3,000
  iterations and about 2 s. It takes under 100 now. The multipliers are left out there, with a warning: they belong to the
  domain and to no constraint of the model.
- **An entropy with a factor before it**, `1.2*x*log(x)`, `x*log(x/3)` or `2*x*log10(x)`, had no lower bound where `x` can be 0, and
  neither had `x*log(x/s)` where `s` can be 0. The equilibrium of a reformer written with `n*log(n/sum(n))` is now proved as it
  stands, without a variable for the sum that is kept above 0. `DISCOPT_ENTROPY_FORMS=0` gives the older reading.
- **`OverflowError` out of `Model.solve()`** for the reciprocal of a variable with a range of about 1e-300, and a `ValueError` with
  `solver="rust"` where an intermediate value or a propagated bound went past 1e20.
- **Wrong certificates beside a pole**, on every route. With `x0/u <= 0.7`, `x1/u >= 0.1` and `u = x0 + x1 - 2`, `solver="bb"`
  certified 2.0999998 where the optimum is 4.185714, at a point with `x1/u` near -7e5. `verify_point` gives a row a tolerance
  relative to its slope, and beside a pole that is any number. A row is now held to the values that it takes near
  the point on the same side of the pole. The check of the Rust solver has the same rule, and the one for the edge of a
  domain (#2942), which it lacked.
- **A wrong certificate for rows with large coefficients.** `syn05hfsg` with its constraints multiplied by 1e6 was certified
  at 698.777 with `solver="rust"` and at 837.445 by default; the maximum is 837.732. Propagation in the MILP engine moved a
  bound that came within 1e-9 of the opposite one on to it, and a coefficient of 1e6 made that a violated row, so the
  branch with the optimum was dropped as infeasible. A bound no longer goes past what its row proves.
- **Several quotients over one divisor**, as in `x0/u` and `1/u`, ran to the limit without a proof where the divisor can
  change sign. They share one column for `1/u` now, and the search splits the range of `u` at the pole. Of 230 random models of this kind 229 are proved, 185 before. `DISCOPT_SHARED_POLES=0`
  opts out. The Rust searches also took the open side of a variable for the number 1e20 when they chose where to split.
- **Memory of dense linear programs.** With 1,200 rows and 2,500 columns POUNCE took more than 10 GB, and takes 1.2 to 1.4 GB
  now, with the same result. `import discopt` sets `POUNCE_FERAL_EARLY_ASSEMBLY=wide_parents` unless it is set.
- **A proof of optimality is no longer withdrawn at the end of a solve because its point had to be moved a little.** The
  Rust solver priced some points before they were moved exactly onto their constraints, and the last check then found the
  gap open: `optimal` became `feasible` with most of the time limit left (`cstr_nt5_hull_0008` at a gap of 1e-5).
- **What random models through oximo found in the solvers (#2948).** Checked against SCIP, HiGHS and sampled points:
  - *Wrong answers.* A row off by 2.6 passed the check of a point next to the end of a root's domain, in Rust and in
    Python, where a model was certified at 2.2345 and its best value is 1.0599. The presolve of a MILP could list a row
    twice for a column and give a reduced cost the wrong sign: 8.398 for 7.804. Cuts and integer rows were rounded on
    columns with bounds around 1e9: 452 for 430.
  - A whole power over an interval with 0 inside has its own range, `[0, 81]` for `x^4` over `[-2, 3]`, and no longer that
    of the product, `[-54, 81]`. `DISCOPT_POWER_RANGE=0` gives the older range.
  - Multipliers were wrong at a kink such as that of `|x|`, and where the active constraints depend on each other.
  - `solve_pool` keeps its time limit for all of its solves together, and presolve no longer looks at each pair of
    columns of a long row (8,000 columns: over 10 s, now 0.05 s).
- **An option that the algorithm you name does not read is reported (#2949).** With `solver=`, `decomposition=` or
  `gdp_method=` many options were dropped in silence: about 30 with `solver="rust"`, 40 with `"scip"`, and as many with
  `"direct"`, `"surrogate"`, `"amp"`, `"gp"`, `"gp-minlp"` and `"sgo"`. A warning now names each one that was set.
  `solver="gurobi"` with `nlp_bb=True` or `decomposition=` names two algorithms and is an error.
- **`nlp_solver="simplex"` on a nonlinear model asked for `cyipopt`.** The simplex method solves only the linear programs, so
  POUNCE solves the nonlinear ones, as by default. `nlp_solver="cyipopt"` in branch and bound was read as POUNCE.
- **`SolveResult.root_time` is there for models that the Rust solver takes**, and with `solver="rust"` `root_bound` and
  `root_gap` are too. In Rust it is `Solution::root_time`.
- **Wide models with a few quadratic terms on a busy machine.** A look at the curvature of the objective took the eigenvalues of
  the matrix of all variables, also of those without a quadratic term. With several processes on the same cores, a model with
  1,200 linear columns took 34 s of an 8 s limit; it takes 0.9 s now.
- **Variables without bounds in the Rust solver.** Found with the debugger and by comparing 2,200 random models:
  - *Wrong answers.* `min x` with `0.2 x^4 >= 1` was certified at -1e14 by `discopt-solver`: the marker of an open side,
    1e20, was multiplied like a number. A convex mixed-integer model without a least value was certified at its first point.
    A small linear model was certified at -19.922 where the optimum is -19.963: the presolve of a MILP rounded
    `coefficient * bound` when it summed up a row, and not when the bound moved. That could happen with bounds from 1e12 on,
    also explicit ones. The bound of a node from its objective and the learned conflicts had the same rounding.
  - A variable declared without bounds in Python has 9.999e19 as its bound, and the solver took that for a side of its
    box. The rules for open boxes did not apply, so `Model.solve()` was weaker than `discopt-solver` on the same model as a file.
  - Such a box was split in its middle, at 5e19, where no relaxation says anything. The split now moves out from the
    relaxation's point.
  - A reduced cost of 1e-19 where rows cancel took the bound away from the root's linear programs. The dual is now rounded
    first, at no cost.
  - A convex model with a free variable often had no cuts, and so no bound. The points as good as the first one now get a box.
  - A search whose best point is past every bound it could prove ends as `unresolved`, not at the time limit.
  - `DISCOPT_OPEN_DEFAULT_BOUNDS=0` and `DISCOPT_LEVEL_BOX=0` turn the second and the fifth of these off.

  Of 400 MINLPLib models with an open side, `Model.solve()` proves 252 in 3 s where it proved 209, and none of the values or bounds was wrong.
- **What an adversarial round found in the debugger.** Names with control characters in a model reached the terminal
  as they were. In the Python debugger, malformed JSON lines could end the solve. The MCP sessions took lines of any length,
  and `diagnose` could give an average distance of `nan`. All are fixed, with a test each.
- **`cut_callback` on a convex mixed-integer model was never called**, nor was `node_callback` on one with a quadratic objective
  and linear rows. Such a model took an engine without these callbacks and passed them over in silence. It now goes to
  one that calls them.
- **`solver="rust"` with `dm.custom` or `dm.external`** says that these are Python functions, which it cannot take, and no
  longer ends with a `TypeError`.
- **Defects found by adversarial testing of the whole package.**
  - *Robust optimisation.* A singular `Sigma` got a tiny direction of risk that it does not have, about 1e-8 of
    its size, and a robust row that is tight without risk was then certified infeasible. The factor now has the rank of
    `Sigma`. A `Sigma` that is not symmetric, not positive semi-definite or not finite was used in part
    without a word, and is refused.
  - *Integer rows.* A row over integer variables that no integers can meet, such as `x - 3y + 4z = 1/2`, is
    found infeasible by its divisors. It took 765 to 3,565 nodes with bounds of 1000 and never ended without bounds.
  - *`.nl` export.* The Rust and the Python writer put nonlinear binaries and integers in different orders, so
    `nl_column_order` refused 3,343 of 30,147 random models. They agree on all of 18,595 now.
  - *Disjunctions* (wrong answers). The hull took an element of an array function, such as `exp(x)[0]` or
    `abs(x)[1]`, for a linear term and imposed its row on every disjunct. The big-M of `x ** [1, 3]` was computed
    from the smaller exponent alone.
  - *Disjunctions* (refusals). `m.if_else(c, dm.sum(x), 0)` was refused by default, as was every sum over an array and
    every `A @ x` in a hull. The hull writes them out now. An array exponent in either and a big-M for `norm` or `prod` work too.
  - *Vector rows* (wrong answers). Outside the default route, and in every model with a disjunction, one scalar
    column stood for a nonlinear part such as `x*y` of a row with a vector `x`, so the entries of `x` had to
    agree. A model with `exp(0.3*x*y) <= 37` was certified at 13 instead of 16. Such a row is now lifted
    entry by entry.
  - *Functions of constants.* `cos(t)` with an array `t`, `exp(p)` or `2**p` with a parameter `p`
    made a linear row nonlinear and a convex one unproven, and the model went to the spatial search. They are read as the
    numbers they are.
  - *Array exponents.* `x ** [2, 3]` raised a `TypeError` with `nlp_solver="ipopt"`, with
    `solver="amp"` and in some default solves.
  - *`discopt.np.linalg.norm`* of a matrix of expressions gave the norm of its entries as a vector for the orders 1, 2
    and infinity. It is refused.
  - *Arrays.* `dm.norm` of a number, such as `dm.norm(x[0])`, raised in the solve; it is the absolute value.
    `dm.stack([dm.sum(x), x @ x])`, `(A @ x).mean()` and `np.max(A @ x)` were refused.
  - *Rows of a matrix* (wrong certified answers, wrong files). `m.constraint(I, lambda i: M[i] >= 1)` constrained the
    first entries of the matrix `M` instead of its rows. The Python `.nl` writer, which `block_structure_file=` uses,
    wrote the row `M[0] >= 1` for its first entry only, and `to_gams` wrote a file that GAMS refuses. A cut term
    `M[1]` in a callback meant one entry; it is refused.
  - *Sums that broadcast* (wrong certified answers in disjunctions and outside the default route). The linear and quadratic
    readers counted a scalar or a row in `dm.sum(X + y)` or `dm.sum(X + x)` once instead of once for each entry
    of `X`. With `dm.sum(X + y) >= 3` in a disjunct the answer was -4.5 instead of -9.5.
  - *Sums of arrays.* `dm.sum([x, X])` had no known shape, so most disjunctions, `dm.maximum` and
    `dm.stack` refused it or raised in the solve.
  - *Index arrays.* `x[[0, 2]]`, a mask or a `range` kept a model away from the Rust solver, and
    `solver="rust"` refused it. An index that numpy refuses, such as `x[np.array([0, 3])]` of three entries, was read as
    another entry; it raises `IndexError`.
  - *GAMS bounds* (wrong files). `to_gams` wrote the bounds of a square matrix as `X.lo(s1, s1)`, which sets the
    diagonal only.
  - *MPS files* (wrong certified answers). The right-hand side of a second `N` row was subtracted from the objective.
  - *Pyomo.* `from_pyomo_gdp` left a `BooleanVar` free when its associated binary was fixed.
  - *Saved results.* `last_iterate`, `incumbent_verification_failed`, `root_bound`, `solver_stats` and six more fields were
    missing from result files and from `discopt solve` through the daemon.
  - *Decomposition.* `solve_benders`, `solve_gbd` and `solve_lagrangian` ignored a misspelt option such as
    `time_limt=5`. `mark_coupling` of a list or of a name that no row has marked nothing, without a word. All raise now.
  - *`abs`, `max` and `min`.* Local solves do not converge at a kink, so a convex model with such terms ended in
    a spatial search: 6 to 12 s for a lasso of five variables, or no certificate. Such terms are now written as linear rows
    where that is exact. Of 160 random models 159 instead of 137 are certified within 10 s, in 31 instead of 670 s.
    This is an exact form and no smoothing. `DISCOPT_KINK_EPIGRAPH=0` gives the older one.
  - *Multipliers.* A solve lost all of them when `add_linear_constraints` rows stood beside other rows, or when a
    kink lay at the solution.
  - *What `dm.stack` returns* was refused by `dm.sum`, `dm.prod`, `dm.norm`, `dm.maximum`, `dm.minimum` and all functions of
    one argument.
  - *Rows of `add_linear_constraints`.* `solver="amp"` and `solver="sgo"` ended with no point, or with one that they could not
    certify, on models that they solve when the same rows are written as expressions. The proof of infeasibility that precedes
    every solver, `differentiable_solve` and the NLP-based heuristics did not count these rows either.
  - *Sensitivities.* `result.gradient(p)` raised, or was wrong, on a model with such rows.
  - *Registered functions.* A model with a term of `dm.register_function` was kept from the Rust solver. On the family the
    feature was made for that took 6 to 80 times as long as the same terms unnamed, and a model of five variables lost its
    certificate at 20 s. The Rust solver now gets it, and naming a term costs nothing.
  - *Reading GAMS* (wrong models). `a**b**c` was read as `a**(b**c)`. GAMS evaluates it from left to right.
  - *SymPy.* It was not told that `softplus`, `sigmoid`, `log1p` and four more functions are real, so `abs(exp(softplus(x)))` came back
    with a `re()` that discopt refuses.
  - *Differential equations.* `extract_solution`, `state_at` and `least_squares` raised for algebraic variables and controls, or
    paired their values with the times of the states. The time that a right-hand side receives can now be used in `np.sin(t)` and
    `np.interp`. `set_second_order_ode` with further first-order states raised a `KeyError`.
  - *Implicit blocks* (wrong optimum). `implicit_full_space` took an input `A @ x` for one number, so its row held
    for every entry of the product, and the solve certified a point of that smaller set.
  - *QPLIB* (wrong models). An integer variable that a file fixes at 0 or 1 was built as a free binary variable.
  - *`fit_trajectories`.* Weights per observation ignored `interpolate=False`. A misspelt state in a `Trajectory` was
    dropped without a word, which left its initial condition free. `warm_start` refused vector states and paired
    measurements that were not in order of time with the wrong values.
  - *`add_linear_objective` and `add_quadratic_objective`* on a scalar variable raised in `solver="rust"`.
  - *LaTeX.* `(y**2)**3` was printed as `y^{2}^{3}`, which LaTeX refuses, and `x[-1]` as `x_{-1}`.
  - *Reading models.* `dm.loads` refused every model with a `dm.norm`. `from_nl`, `from_lp` and `from_mps` refused a `Path`.
  - *IIS.* `compute_iis(include_integrality=True)` refused a model for its nonlinear objective, on which the
    answer does not depend.
  - *Declared blocks.* `set_block` was passed over in silence for a continuous model whose rows are all scalar:
    the Rust solver answered it, whose local solve takes no blocks. Such a model keeps the route that uses them.
  - *Points at the edge of a function's domain* (wrong certified answers). A point where `log(u)` or `sqrt(u)` has `u`
    near 0 could miss its row by any amount and pass: the row was held to the steep slope there. One that misses
    `sqrt(u)*x + 0.3*y >= 2.26` by 2.6 was certified. Such a row is now also checked over the points near by.
- **Solves whose bound stood still on small models (#2942, #2943).**
  - *Functions that leave their domain.* With `log(x + y + 4)` and `x`, `y` in `[-3, 3]` some box always reaches past the
    edge of the logarithm, where the relaxation said nothing, so the bound never moved. A function is now relaxed over the part of its argument
    where it has a value, on every route. Of 260 random models the default certifies 254 instead of 243 in 2 s, and
    `lp_spatial=True` 60 of 60 instead of 47. `DISCOPT_DOMAIN_CLIP=0` gives the older behaviour.
  - *Products of shifted variables.* `lp_spatial=True` stopped after four nodes with `feasible` on `(z0 - 10)*(z1 - 10)`,
    because it found no variable to branch on. It now branches until a node is settled, and says which limit stopped it.
  - *`solver="amp"`* had no refinement for such products, and none for rows that are convex only where they have a value. It now certifies
    32 instead of 25 of the 74 models in the repository in 8 s, and 21 instead of 3 of 48 random ones in 6 s.
    `DISCOPT_AFFINE_PRODUCT_PARTITION=0` turns the refinement of products off.
- **Every way of solving a model keeps `time_limit`.** Of 195 runs of 43 methods on models that take longer than their
  limit, 17 returned more than 1.6 s after a limit of 1 s, the latest after 41 s. Of 2,360 runs at eight
  limits from 0.1 to 12 s one still did, by 0.03 s, and its cause is fixed as well. The presolve of the Rust MILP engine
  took 1.7 s for 300 dense rows of 3,000 columns, so that `milp_backend="native"` was late from the second solve of a process on.
  It takes 0.02 s now.
  - Dense models (`exp(A @ x)`, `x @ Q @ x` with hundreds of columns) kept every method busy with their derivatives or their
    matrices. Several are now solved where they only ended late: a convex QP with 2,500 columns in 19 s, two matrices of
    600 rows in 4 s.
  - `solver="amp"`, `"direct"`, `"sgo"`, `"mip-nlp"`, `gdp_method="enumerate"` and the multi-objective methods looked at the clock
    between steps that could take many times the limit. An engine that starts late gets the time that is left, not the whole limit.
  - A solve whose time ends in the set-up returns `time_limit` without a point.
  - `solver="amp"`, `solver="mip-nlp"` and `presolve=False` ended in `RecursionError` on a nonconvex model with a row
    `A @ x <= b` of about 1,000 columns or more. They solve it now.
- **Nonconvex models that the Rust crate left open and the earlier route proved (#2925).** Of 24 such MINLPLib models
  20 are certified again at 30 s, and 1 was before. Models with a variable that has no bound got no lower bound at all, proofs were
  withdrawn because a point used up the row tolerance, and a constant objective, which asks for a point only, was searched
  as a nonconvex model. On 288 nonconvex models at 10 s it proves 143 where it proved 138, none was lost, and no value was wrong.
  The options `open_sides` and `near_points` turn their parts off, and `plunge` (off by default) searches a child next.
- **The bound of `gdp_method="lbb"` could be above the optimum.** A leaf or node closed to within the gap counted as solved exactly,
  so the bound became the incumbent. It is now the least bound of those regions (#2914).
- **A point that meets a constraint only because of a rounding is no longer certified (#2927).** For
  `min x, 3*x >= 1e6, x <= 1e6/3`, `Model.solve()` reported `optimal`, though the largest `x` as a double
  leaves the row 6e-11 short and no other column can make up for it. Such rows are now judged in exact
  arithmetic. A miss that the rounding of a decimal in the model explains is still allowed:
  `0.4*x >= 240000, x <= 600000` stays `optimal`. No model of MINLPLib is affected. The LP route
  reports `unknown` or `feasible` for a point that is refused, no longer `error`.
- **Integer QPs far from the origin are certified again with a newer POUNCE.** Rows such as
  `y - c <= 0.1*(z - d)` with `c` and `d` near 1e5 were moved to the origin with the rounding of their
  constants, about 1e-12. That left nothing of a node where the row holds with equality. A POUNCE from its
  `main` branch says so, and the search ended without a proof (`meanvarx`, moved by 1e5). The rows are now
  read off the model at the new origin, as its objective was.
- **A longer `time_limit` no longer leads `heatexch_gen2` to a worse point (#2928).** The spatial search in
  Rust gave its local solves and its searches near the best point a share of the time left, so another
  limit, or a slower machine, was another search. Their budgets are now counted in work.
- **An LP solve no longer ends with a basis that is short of columns (#2914).** Artificial variables left at a rounding error
  stayed in the basis, so the next solve could not start from it and began from nothing. MILPs and convex models with integers
  solve such LPs at every node: `batchs151208m` goes from open at 30 s to 8 s. No result was wrong.
- **`time_limit` holds on very large models (#2921).** The solve reads the whole model many times before
  its search, and none of that work knew the limit. At 30 s, `acopf_caseactivsg70k_qcqp` (900,000
  variables) now returns after 31 s instead of 168, `acopf_caseactivsg25k_qcqp` after 30 s instead of 63,
  and `junkturn` after 32 s instead of 48.
- **Returned points meet their constraints more closely (#2921).** An NLP solution can sit 1e-8 outside a
  variable's bound. Moving it inside left rows with large coefficients off by up to 1e-4 (`popdynm*`,
  `waterund*`), within the tolerance but easy to avoid. The solve now restores those rows, to 1e-10 or
  better, and keeps up to 5% of the time limit for it. The tolerance is described in "How feasible is
  the reported point?" in the global optimization guide.
- **Duals are no longer refitted, or withheld, over rounding (#2921).** A multiplier of 1e-12 on a bound that
  only presolve had added caused a full refit: 14 s on `torsion100`, and then no duals.
- **A function value past 1e20 no longer empties a region of the spatial search (#2610).** This was a
  wrong answer in `Model.solve()`: with `1e-22*exp(1/y) >= x*z` in the model, it could certify -9.161
  where the optimum is -9.4. The LP layer reads 1e20 as "no bound", so a function that must be above it
  had a lower end that crossed or met an open upper end, and the region looked empty or the column fixed.
- **Boxes of products and the objective floor are rounded outward in the Python relaxation builder
  (#2610).** They could be one or two units in the last place too tight. No wrong result is known from it.
  On 570 models no certificate is lost.
- **A time-limited MILP says what it did (#2903).** When `time_limit` ends before any engine runs,
  `algorithm_route` now names the phase and any pre-solve pass the clock cut, instead of being `None`.
  `root_bound` is reported from the search's own root when there is no time left for the separate
  root LP. An exit with no incumbent marks its bound `bound_valid=True`, and says so when the
  root gave no bound.
- **A solve whose best point closes the gap is reported `optimal` (#2896).** A point found before the
  tree and adopted after it was never compared with the final bound, so tricp could end `feasible`
  with objective and bound both 0.
- **Loose big-M MILPs get right answers from the default Rust engine.** With M far larger than
  needed, a solve could report `optimal` at a wrong value, or return a point that breaks a
  constraint and beats the true optimum. Two changes: a row's own rounding error in `b + M` is
  no longer read as part of the constraint (`DISCOPT_MILP_WIDEN_CANCELLING=0` restores the old
  reading); and a returned point is checked with M cancelled out, replaced by the exact answer for
  its integers, or dropped if there is none, and the search continued. On 2,382 ReLU-net solves with a
  known optimum, wrong certificates go from 13 to 0, points past the optimum from 6 to 0, and
  certified solves from 2,005 to 2,379.
- **Big-M MILPs with some tiny coefficients are certified by default again (#2897).** The
  Rust engine finished the search, then reported `feasible` with no bound, because a weight
  near 1e-9 beside M = 100 looked able to matter over a variable range that only M made wide.
  It now works out the real range by probing the binaries and tightens M first. Only solves
  that would have ended without a bound are affected; `DISCOPT_MILP_NOISE_PROBE=0` turns it off.
- **`lp/iters` counts the simplex iterations of a presolved LP (#2898).** It reported only the
  clean-up after presolve, usually 0.
- **No "`DISCOPT_RECENTRE` is set" warning when it is not (#2899).** A model recentring cannot
  handle now logs an INFO message unless the variable was set explicitly.
- **Docs, docstrings and the root-presolve log line no longer name HiGHS as the default LP/MILP
  engine (#2900).**
- **Undercover's local NLP runs on models with redundant equality rows (#2894).** Ipopt's method
  refuses a problem with more equality rows than columns. A refused solve is repeated with each
  equality as a slab of half-width 5e-7, with room for 1,000 iterations. `pooling_foulds3stp`,
  `pooling_foulds4stp` and `pooling_foulds5stp` now certify in under 10 s. `DISCOPT_NLP_DOF_SLAB=0` turns it off.
- **Node LPs no longer carry negligible coefficients (#2894).** A relaxation over a very narrow box
  could put coefficients as small as 1e-31 into the spatial kernel's node LPs, and the simplex broke
  down on them. They now move to the right-hand side, which cannot cut off a feasible point. Node LP
  time falls by a factor of 3 to 4 on `waterno2_03` and `csched2a`.
  `DISCOPT_KERNEL_DROP_TINY_COEFFS=0` turns it off.
- **One hard node LP no longer takes most of a spatial solve (#2894).** The primal simplex that is
  tried last on a node LP had no limit, and could run for over 30 s without an answer. Below the root
  it now stops at a multiple of the work already spent, and the node is branched instead
  (`DISCOPT_KERNEL_LP_FALLBACK_BUDGET=0` restores the unlimited one).
- **The Rust spatial search finishes off points that are nearly solutions (#2894).** When a node's
  LP point beats the best known point and almost satisfies the model, a short local solve now starts
  from it, set up to stay close. A point that already satisfies the model is taken as
  it is. On by default; the option `near_points` turns it off (#2925).
- **The primal simplex no longer pivots on a negligible entry while another column can enter
  (#2894).** One such pivot could ruin the basis, and the LP then ran for seconds without an answer.
  Of 35 hard node LPs from `crudeoil_lee2_07`, none now ends that way (before: 20), and
  `crudeoil_lee4_06` certifies within 60 s. `DISCOPT_LP_PRIMAL_PIVOT_REFUSAL=0` restores the old rule.
- **A second-order cone is recognized when a linear row, not a variable bound, fixes its sign (#2894).**
  `nd_netgen-3000-1-1-b-b-ns_7` now takes the convex route, with a better point and bound at 200 s; it
  stays open. `DISCOPT_SOC_ROW_SIGN=0` turns it off. Tangent cuts on models with many variables no
  longer build an interval for every variable per cut.
- **The big-M hull pass no longer solves a nonlinear relaxation it has no use for (#2894).** The
  point only chooses among the rows the blocks offer, so with none on offer it is skipped. On the
  `crudeoil_lee*` models that solve took 11 to 30 s and added nothing; four of them now reach
  the tree within 30 s and report a bound. The added rows are unchanged on every model tested.
- **Convexity recognition no longer expands a high-degree product to refuse it (#2894).** A row over
  4,096 terms is first tested for a degree above 2 with an exact modular check, and the
  entropy rule looks for its `log` before expanding. MINLPLib `johnall` spent its whole 30 s there;
  it now finds the optimal point and reports a bound.
- **Models that become linear by tabulating a function of one-hot variables are solved as MILPs
  (#2895).** The linear form was built and then dropped. `stockcycle` is solved in under a second.
- **Large sparse convex models no longer spend minutes setting up their affine rows (#2895).** On
  `watercontamination0202` (107,000 variables) that step drops from 74 to 9 s.
- **`tuning=` is kept when a solve hands a rewritten model to a nested solve (#2892).** The nested solve
  took the forwarded object for an absent one and went to the native kernel, which does not read it.
- **An integer power above 2147483647 no longer reaches the Rust spatial search (#2892).** The
  kernel keeps the exponent in 32 bits: `x**1e19` in a constraint raised `OverflowError`, and
  `x**(2**32 + 2)` was read as `x**2`. Such a model is solved on the Python route.
- **The spatial kernel no longer panics on a node box with a bound past 1e20 (#2892).** It read
  the "no bound" marker on the other side as a real bound and saw a crossed box (`ex8_4_6`).
- **The convexity check no longer runs out of recursion depth on very long expressions (#2892).**
- **A wrong bound in the Rust solver's spatial search is caught when a point lies below it (#2980, #1296).** The
  Python trees withdraw their certificate when a feasible point comes in below a bound proved for a region that holds
  it; the Rust spatial tree, the default for nonconvex models, had no such check. With the root bound raised by a test
  hook to 1e-3 above the optimum, `dispatch` was certified `optimal` at 3155.6281 with a bound above its true optimum
  3155.5582. Now a point is compared with its node's bound when it is accepted, the incumbent with the bound of each
  closed node whose box holds it, and every incumbent with the reported bound at each exit. A contradiction ends the
  solve `feasible`, with no bound, no certificate, `solver_stats["tree/bound_contradicted"]` and a warning. **Known
  limit:** the check sees a wrong bound only when some point the search found lies below it. On `dispatch` with the
  raised root, the best point found lies above the wrong bound, so that solve still certifies it. On the 74 in-repo
  models the check fired 0 times, and nodes and objectives are unchanged.
- **A warm solver daemon solves with the caller's `DISCOPT_*` settings (#2944).** The daemons of `discopt solve` and
  of the GAMS link solved with the settings of the client that started them, so the second arm of a flag comparison
  run through either measured nothing. The daemon's version now includes a digest of every `DISCOPT_*`, `POUNCE_*` and
  `RAYON_NUM_THREADS` variable, apart from the daemons' own `DISCOPT_SOLVE_*` and `DISCOPT_GAMS_*`; a client with other
  settings gets a new daemon, and a daemon refuses a request from such a client instead of serving it. **A stuck GAMS
  daemon no longer holds up its job, and every job queued behind it, for ever:** it is stopped at `reslim` plus
  120 s, and the client then solves in its own process. A client queued behind a daemon that exits now also solves in
  its own process, without the warm start.
- **A POUNCE node wave no longer starts after the solve's deadline (#2962, #2956).** The Python branch and bound read
  the time left before preparing a batch of nodes and passed that allowance on, so the wave's deadline moved later by
  however long the preparation took, and a wave could start after `time_limit` had passed with seconds still to run.
  The wave's deadline is now capped at the solve's, and so are the serial fallback's and the convex polish re-solve's.
  A node the fallback skips keeps its start point and stays open; it is never counted infeasible. When time does not
  run out nothing changes: nodes, objective and status are identical on five models.
- **`round_and_fix` does not solve the same projection twice (#2961, #2958).** When a round's random perturbation
  missed every integer, it posed the start and fixing of an earlier round and solved the NLP again: in the issue's
  example, 4 of 5 projections repeated round 0's infeasible solve. A projection that gave no verified point is now
  remembered for the call. `stats["posed"]` counts the solves that ran and `stats["memo_skipped"]` the others. On the
  44 in-repo models tried, the status and point returned are bit-identical, and on 6 of them fewer NLPs are solved
  (`nvs05` 5 to 1). A solve with a time cap, a solve that raised and a user-supplied NLP backend are never
  remembered, so inside `Model.solve` nothing changes. `DISCOPT_HEUR_FIXING_SCREEN=0` restores the old behaviour.
- **`round_and_fix` keeps a verified point at which the NLP stopped on its iteration limit (#2967, #2957).** It
  accepted only an optimal or time-limited NLP, so a point left at `ITERATION_LIMIT` was thrown away even when it met
  the fixing, the bounds and every row, and the helper returned `None` when its repair failed too. Such a point is now
  kept in reserve once `verify_point` and the pump's own row check pass on it, and it is returned only where the call
  would otherwise return `None` (`stats["reserve"]`). On the issue's model it returns a point of objective 0.1600166
  where it returned `None`. Over the 74 in-repo models, `Model.solve` used the reserve 0 times.
- **A correct bound is no longer withdrawn because a point could not be moved onto its rows (#2965, #2959).** When a
  point found during the solve lies below the proved bound, the solver moves it onto its rows to decide which of the
  two is wrong. The move takes first-order steps, and where a row's derivative vanishes (`x == 1e-4`, `x*x <= d*d`,
  minimize `d`, at `d = 0`) it stalled, the question stayed open, and the correct bound 1e-4 was withdrawn. The move
  now also steps along negative curvature of the rows, and keeps a result only on its usual test. The rules for keeping
  a bound are unchanged; against a false bound of 0.5 the same point now refutes it. The default route did not show the
  fault on this model, because presolve removes `x` first; over the 74 in-repo models the check is reached 0 times.
- **`deterministic=True` gives the same answer on a slow machine for convex models with integers (#2976, #2610).** Two
  dives of the Rust MILP engine still ended after a share of the time, so `clay0303hfsg` on a clock slowed 10,000 and
  30,000 times gave a different objective and bound in the last digits, with the same 307 nodes. Under the option they
  now end on their own counts: `nvs13`, `tspn08`, `clay0303hfsg` and `tspn10` read the clock in the same order and give
  the same bits at 1x and 1,000,000x. Without the option nothing changes.

### Known issues

- **Three MINLPLib models are slower in `discopt-solver` than on 27 December (#3006).** `oil2` takes 56 s where it took 2 s,
  and `routingdelay_bigm` (10 s before) and `blend531` (38 s before) do not end in 60 s. No answer is wrong. Taking implied
  variables and constraints out first is what holds them back in this release: with `shrink=0` they are proved in 8 s, 7 s and
  19 s. Over the whole library the release proves 912 models in 30 s where 876 were proved before.

## [0.18.0] - 2026-12-24

### Added

- **Implicit functions can stay a single node in the model: `Model.implicit(...,
  formulation="reduced")` (#2869).** A state `y(u)` defined by `F(u, y) = 0` inside a required
  box `bounds=` is relaxed at each node from a certified enclosure, so the model carries only
  the inputs `u`. A Krawczyk test proves that exactly one root lies in the box for every input
  in the node's box and encloses it and `dy/du`; a node it cannot certify falls back to the
  whole box, which is still sound. Ported from Roberto X. Jiménez J.'s jax-go PR 99 (MIT; see
  `THIRD_PARTY_NOTICES.md`). On four new examples (a recycle reactor, the Colebrook equation,
  two CSTR models) it certifies the same optima as `full_space` with more nodes: 53 against 11
  on the reactor, 1467 against 321 on the Arrhenius CSTR. The default and `full_space`
  formulations are unchanged.
- **The Rust MILP engine searches its tree on several threads (#2868).** After a short serial
  start the open nodes are split over up to four workers. The tree is the same on every run at a
  given number of threads. `DISCOPT_MILP_THREADS=1` goes back to one thread, which suits many
  solves run at once. Solves with `deterministic=True`, or with a node callback, stay serial.
- **New standalone improvement heuristic, `integer_neighborhood`.** It searches integer
  assignments near the best known point and never tries one twice. It alternates a linearized
  MILP inside a growing distance ball with one-step and swap moves, and solves the continuous
  variables for each. Call `discopt.heuristics.integer_neighborhood(model, incumbent=result)`
  on a solve that ran out of time; `Model.solve` does not run it. Tutorial:
  `docs/notebooks/integer_neighborhood.ipynb`.
- **Dantzig-Wolfe reformulation and branch-price-and-cut (#2793).**
  `solve(decomposition="dantzig_wolfe", dantzig_wolfe_options=...)` splits a model at its
  linking rows, prices the pieces and branches. Pieces may be linear or nonlinear; custom
  pricing algorithms plug in, and a route-pricing one ships for vehicle routing. Every bound
  is a safe Lagrangian bound. New tutorial `docs/notebooks/dantzig_wolfe.ipynb`, design note
  `docs/design/dantzig-wolfe.md`. `decomposition="auto"` picks it when all pieces
  are knapsacks in identical copies, as in bin packing (one or several bin sizes) and cutting
  stock, where it was measured to win, also when the rows were added in bulk or read from a file; `DISCOPT_DW_AUTO=0` turns that off.
- **Dantzig-Wolfe solves larger routing and lot-sizing models.** `RouteOracle` prices over
  a dynamic ng-route relaxation from both ends and adds rounded capacity cuts: CVRPLIB
  A-n32-k5 and B-n31-k5, open after 30 s before, now solve in 11 s and 5 s. Lot-sizing
  blocks are priced by a dynamic program instead of a MILP. Custom oracles may add cuts
  through an optional `separate` method.
- **Dantzig-Wolfe proves optimality for routing with 40 to 60 customers.** Once the gap is
  small, every route that can still matter is listed and one MILP finishes the node (option
  `enumeration`), and rank-1 cuts are on by default for routing (`rank1_cuts="auto"`,
  `max_rank1_rounds`). X-n101-k25 cut to 40 customers, open after 45 s before, is proven optimal in
  22 s, and cut to 60 customers in 29 s; Solomon instances with 50 customers finish at the
  root. Models with several bin sizes, open after 300 nodes before, solve in under a second. Lot
  sizing visits about twice the nodes per second and fixes setups by their bound (`probing`), and
  small models are finished on the MILP engine (`handover`), which makes the route about as fast as
  the default solve there.
- **Large linear models start faster.** Two passes meant for nonlinear rows no longer scan
  linear ones; on a model with 57,692 linear rows that saves about 11 s per solve.
- **`LpHandle` re-solves one LP many times with edited bounds (#2713, #2712).**
  `discopt.solvers.lp_handle.LpHandle` is a matrix-level LP on the Rust simplex: build it once,
  change row or column bounds, and re-solve from the previous optimal basis. Every answer is
  certified the way `Model.solve`'s native LP route certifies one. On a 39x50 transport LP with
  30 demand variants it takes 1.43 ms per solve, against 10.53 ms for `Model.solve` and 2.38 ms
  for a cold highspy `passModel` + `run`.
- **The IIS portfolio has a seventh member, `CIB-g` (#2682).** It is meant for infeasible MILPs
  too large for the deletion filters to start from the whole model: it grows an infeasible row
  subset from none, shrinks it, then runs the `CIB` filter on what is left. In the MIPcc27
  entry at 600 s, public models 15 and 16, where six members returned the whole model, now give
  549 and 239695 (1682 with model 16 run alone); on the 50-model smallset misc05inf goes from
  127 to 124. It costs one more process; pass `portfolio=` to `compute_iis` to choose the
  members.

### Changed

- **Relaxations with very narrow variable ranges no longer stall the simplex (#2858).** The
  in-house dual simplex ignored a variable whose range was narrower than its tolerance even
  when moving it was the only way to satisfy a row, and then restarted from scratch. It now
  uses such a variable, and the native global solver tries a presolved dual solve before that
  restart. `crudeoil_pooling_ct2` is certified in about 65 s, where it took 73 s or longer
  and sometimes missed 120 s. `DISCOPT_LP_DUAL_SLIVER_COLUMNS=0` and
  `DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES=0` opt out.
- **Integer branching no longer depends on how variables are numbered when the bound is flat
  (#2847).** While the relaxation bound does not move, the native global solver now ranks
  integer variables by what fixing them lets it deduce, and its trial relaxations start from
  the current basis. `sfacloc2_4_95`, open after 120 s before, is certified in about 30 s.
  `DISCOPT_KERNEL_INFERENCE_BRANCHING=0` and `DISCOPT_KERNEL_STRONG_BRANCH_WARM=0` opt out.
- **Less time spent on primal heuristics that find nothing new (#2827).** The multistart on
  continuous models stops once its starts have probably seen every local optimum, and the
  local NLP inside the native tree is called less often while it finds nothing. Same node
  counts and optima on the issue's instances, in 16% less time.
  `DISCOPT_MULTISTART_EXHAUSTED_STOP=0` and `DISCOPT_NATIVE_HOOK_YIELD=0` restore the old
  behaviour.
- **The Rust MILP engine picks its tableau cuts as HiGHS does (#2814).** When an LP has more
  fractional basic variables than the separator may try, it now ranks them by the simplex's
  steepest-edge weights instead of taking a random sample. On 20 MILPs in 4 orderings (30 s,
  one core) it certifies 74 of 80 solves, 70 before; edgecross10-050 goes from 1 to 4 of 4.
  `DISCOPT_HIGHS_SEPA_TABLEAU_WEIGHTS=0` restores the old choice. HiGHS, the default engine
  for pure MILPs, is unaffected.
- **Spatial branching in the native kernel weighs the violation above the pseudocost
  (#2826).** At equal weight a column 1e-3 wide could win the split again and again while
  the most violated column stayed wide, which stalled the bound on circle-packing models.
  `DISCOPT_KERNEL_SPATIAL_PSCOST_WEIGHT` sets the weight (0.9; 1 is the old rule).
- **A parameter whose value is infinite or NaN is refused at `solve()`.** Setting a parameter
  to `inf` to switch off a row such as `x <= p` now raises a `ValueError` naming the parameter
  and the row; it used to crash, run out the time limit or return an uncertified point. Write
  `x <= float("inf")` directly, or leave the row out.
- **More feasibility problems solved without `highspy` (#2676).** The LP dive searches its tree
  with several threads on the Rust engine (`deterministic=True` and HiGHS keep one), and on a
  model with a constant objective it may run until 95% of the time limit instead of 85%
  (`DISCOPT_LP_DIVE_FEASIBILITY_WINDOW=0` restores the old end). Setting up the native spatial
  kernel is also faster, with the same result.
- **Breaking for Pyomo users who read `dual` or `rc`: some signs change.** The Suffixes now
  follow Pyomo's own convention. Values flip for `<=` and `==` rows of a minimize, and for
  `>=` rows and reduced costs of a maximize. Remove any sign correction made for discopt.
- **`pounce-solver>=0.24.1` (core dependency and the `pounce` extra; was `>=0.23`).**
  POUNCE 0.24.0 fixes wrong verdicts on its LP and QP routes:
  - infeasible models were reported unbounded (pounce#1410) or optimal, when presolve
    dropped a violated row;
  - a `primal_infeasible` verdict could carry a Farkas ray that did not verify
    (pounce#1411).

  It also stops ending mixed-scale objectives at a saddle (pounce#1405), through a new
  `hessian_diagonal_scaling` (default `auto`), and factors wide LPs and separable QPs
  on the rows alone (pounce#1407). Its convexity test now judges each variable at its
  own scale, so `solve_qp` refuses a Hessian with a tiny negative diagonal entry.
  discopt already maps that refusal to `IndefiniteQPError`, and the QP then goes to
  the NLP route. FERAL stays at 0.27.0. The breaking changes are in Rust APIs
  (`QpOptions.kkt_col_elim`, an `FnMut` closure for `solve_with_presolve`) that
  discopt does not use.

  POUNCE 0.24.1 fixes more wrong verdicts:
  - infeasible problems with an improving ray were reported `dual_infeasible` on the
    active-set QP path and on warm-started convex solves (pounce#1425, pounce#1427);
  - a solve stopped early at a loose `tol` could be reported optimal on an infeasible
    problem (pounce#1428; nothing changes at the default `tol`);
  - exp/power cone solves were labelled `optimal` with an inaccurate objective or point
    (pounce#1430, pounce#1434);
  - the direct QP driver gave up on large ill-conditioned Hessians (pounce#1429).

  It also repairs `find_minima`'s flooding and deflation escapes (pounce#1421 to pounce#1423
  and pounce#1426).

  The staged Pyodide wheel is POUNCE's own 0.24.1 build, from the `v0.24.1` tag. The
  MIPcc27 image pins `pounce-solver==0.24.1`.
- **The Rust MILP engine runs more of HiGHS's stack by default (#2674).** Twelve
  default-OFF ports graduated on one section 5 panel (performance-plan section 193):
  `DISCOPT_HIGHS_LP_OBJ_BOUND`, `DISCOPT_MILP_SYM_IMPLIED_INT`, `DISCOPT_MILP_ORBITOPE`,
  `DISCOPT_LP_DUAL_DSE_CARRY`, `DISCOPT_HIGHS_SUBMIP_ROOT_CUTOFF`,
  `DISCOPT_HIGHS_SEARCH_SEPA`, `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT`,
  `DISCOPT_HIGHS_NODE_BASIS`, `DISCOPT_HIGHS_SYM_SB_CHILDREN`,
  `DISCOPT_MILP_SYM_ORBITAL_CLOSURE`, `DISCOPT_HIGHS_RENS_INTEGRAL_RATE`,
  `DISCOPT_HIGHS_DIVE_OBJ_LIMIT`; each keeps its `=0` opt-out. With the orbitope on, the
  default orbital and orbitopal fixing stand aside for it. `DISCOPT_HIGHS_ROOT_RENS_ONE_ROUND`
  (one separation round after root RENS, as HiGHS) is new and default ON. The root
  separation round cap (`DISCOPT_MILP_ROOT_SEPA_CAP`) stays an opt-in: inside the bundle it
  still costs MIPLIB `enlight_hard` its certification (section 198). On the 12 #2674
  MINLPLib MILP-route instances at 30 s the Rust engine certifies 4 by default (8 of 24
  runs with the cap on) against the HiGHS route's 3 per run (6 of 24), and the
  graphpart_clique-40/50/60 dual bounds moved from 47 / 34 / 0 at filing to 268 / 134 / 82
  (262-346 / 216-232 / 74-382 with the cap). Faster dual simplex pivots (HiGHS's CHUZR,
  DSE weights carried on the warm-start basis, slices hoisted out of the `HFactor` solves).

- **`pounce-solver>=0.23` (core dependency and the `pounce` extra; was `>=0.22`).**
  POUNCE 0.23.0 fixes two false verdicts: contradictory constraints certified optimal
  when the iterate diverged (pounce#1394), and feasible models far from their start
  reported infeasible (pounce#1397). It also stops certifying mixed-scale objectives
  that are still moving (pounce#1404), and moves its linear solver to FERAL 0.27.0,
  where a factorization that overflows fails instead of reporting success. Its breaking
  changes are in Rust structs (`FeralConfig`, `ConvCheckOptions`, `OptErrorConvCheck`)
  that discopt does not use. The staged Pyodide wheel
  (`crates/discopt-wasm/web/wheels/`) is POUNCE's own 0.23.0 build, copied from the
  `v0.23.0` tag. The MIPcc27 image pins `pounce-solver==0.23.0`.
- **The native spatial kernel accepts a 1-D atom over a pinned base (#2679).**
  `DISCOPT_KERNEL_PINNED_BASE` (default ON) claims the 4 empty slots the relaxation holds
  for an atom whose base columns are all fixed, as #2423 did for monomials. GDPlib `cstr`
  under the eps-perspective hull reaches the kernel again instead of declining to the
  Python tree; its bound is unchanged at 300 s and 2,000 nodes take 440 s instead of
  1,933 s. `=0` restores the decline.
- **`test_2142_exact_hull`'s cstr 2,000-node test checks validity instead of a pinned
  bound (#2679).** The bound it pinned (0.386) moved to 0.155 with
  `DISCOPT_LP_PRIMAL_SKIP_FIXED` (#1953), a different path through the tree: neither arm
  certifies, and at 20,000 nodes the default reaches 2.73 vs 2.93 in 43% of the wall.
- **The hull GDP lowering homogenizes convex polynomial disjunct rows by default (#2614).**
  `DISCOPT_HULL_HOMOGENIZE_CONVEX` is now default ON. When a `gdp_method="hull"` lowering
  is not certified convex, a convex polynomial disjunct row gets the division-free
  homogenized perspective instead of the `eps = 1e-8` perspective. With the
  eps-perspective, the spatial kernel's node LPs carried coefficients near 1e16 and were
  left undecided. On every corpus item where the flag fires (78 #1858 battery seeds and
  GDPlib `hda`; 60 s, 2 reps, each incumbent verified), certified hull solves went from
  142 to 154 of 158, with none lost, no wrong optima and no bound past the big-M reference.
  Wall time SGM went from 6.06 to 3.02 s. `DISCOPT_HULL_HOMOGENIZE_CONVEX=0` restores the
  previous lowering. `DISCOPT_HULL_LIFT_NONCONVEX` stays default OFF.
- **Many small LPs solve faster (#2670, #2713).** Two passes before routing built one
  expression per scalar column, which a pure LP never uses, and the set-up around a small LP
  (extraction, dual naming, bound tightening, the scaling diagnostic, the feasibility gate) was
  trimmed with results unchanged (#2706). A 97,500-column LP went from 3.23 to 1.78 s and 100
  one-scenario LPs from 6.02 to 2.95 s (#2670); a 39x50 transport LP went from about 25 ms to
  9.5-9.9 ms per solve on the Rust engine and about 13.1 ms on HiGHS (#2713).
- **Wide LPs solve faster and keep `time_limit` (#2704, #2710, #2684).** Exact duplicate
  columns, on which HiGHS's presolve stalls without looking at the clock, are fixed before
  HiGHS runs and priced back afterwards; the answer is still verified on the full LP
  (`DISCOPT_LP_DUPLICATE_COLUMNS=0` opts out). HiGHS's dependent-equations presolve rule, which
  also ignores the clock, is off on presolved runs (`DISCOPT_LP_HIGHS_SKIP_DEPENDENT_EQ=0`
  restores it), and handing the model to HiGHS now counts against the limit. On the OR-Library
  set-partitioning LPs nw05 went from 82.2 to 3.4 s, and us01 (145 x 1,053,137) from
  `time_limit` at 130.6 s to optimal in 17.5-18.3 s; asked for 5 s it returned at 9.2 s and now
  returns at most 0.86 s late. Also fixed: the scaling diagnostic pooled every element of a
  vector variable into one column, so a well-scaled model could be warned "Badly scaled model".
- **The Rust LP engine is faster on long equality rows and unbounded LPs (#2762, #2761).** Its
  presolve found a coefficient by scanning the whole row, which is quadratic on long rows: with
  `DISCOPT_LP_ENGINE=rust`, OR-Library sppnw05 went from 55.96 to 2.38 s, and sppus01 (145 x
  1,053,137), which gave no result in 60 s, solves in 25.5 s (#2762). A valid unbounded ray was
  refused over roundoff and the LP re-run several times; gas11 went from 0.179 to 0.099 s,
  level with HiGHS's 0.100 s (#2761, #2747).
- **The Rust simplex refactorizes on HiGHS's clock (#2737, #2705).** Instead of after a fixed
  48 updates, it refactorizes once the synthetic cost of the solves since the last
  factorization reaches that factorization's own, as HiGHS does
  (`DISCOPT_LP_REFAC_SYNTHETIC_CLOCK=0` restores the fixed interval). A basis-guided retry now
  rescues the exact node-bound projection, which failed `Singular` on every call on MIPLIB
  swath1 (`DISCOPT_NS_PROJECT_BASIS=0` opts out). On 57 MIPLIB LP relaxations refactorizations
  went from 15,965 to 2,220 (wall geomean 0.883); on 112 MIPLIB instances at 20 s on the Rust
  engine, certified went from 21 to 22, none lost.
- **feral's Suhl LU pivoting is the default (#2738, #2708).** feral moves to 0.27.0 and factors
  with the `MarkowitzSuhl` rule that HiGHS's `HFactor` uses (`DISCOPT_LU_PIVOTING=markowitz`
  restores the old rule). It applies where discopt factors on feral: 19 of the 74 corpus
  instances on the default engine, all of them under `DISCOPT_LU_ENGINE=feral`. On 47 MIPLIB LP
  relaxations factorization time went from 24.9 to 15.3 s with every status and objective
  equal; whole-solve wall is unchanged (geomean 0.97x).
- **The Rust MILP engine reuses an LP factorization between node solves (#2801, #2700).** When
  the next LP starts from a basis whose matrix matches exactly, it keeps that basis's
  factorization, as HiGHS keeps its factor across bound changes (`DISCOPT_HIGHS_LP_LU_CARRY=0`
  opts out), and a node keeps its own basis when it is re-evaluated. On MIPLIB-38 in 3 row
  orders at 20 s it is neutral (wall geomean 1.022, 95% CI 0.991-1.056; 100 certified of 114
  with it, 101 without) and cert-clean in every panel. This is what shipped of the reverted
  #2714.
- **The Rust MILP engine is level with one-core HiGHS on MINLPLib's pure MILPs (#2815,
  #2795).** Root separation rounds have an adaptive cap, noise-level rows are left out
  together, RENS counts branching columns in its fixing rate, steepest-edge weights survive row
  changes, exact pure MILPs get the whole time budget, and orbitopes are found in any column
  order. Each has a `=0` opt-out: `DISCOPT_MILP_ROOT_SEPA_CAP`, `DISCOPT_LP_NOISE_ROW_RUN`,
  `DISCOPT_MILP_RENS_BOTH_RATES`, `DISCOPT_LP_DUAL_DSE_CARRY_ROWS`,
  `DISCOPT_EXACT_MILP_FULL_BUDGET`, `DISCOPT_MILP_ORBITOPE_ANY_ORDER`. With one core each on 22
  instances in 4 orderings at 30 s, the Rust engine certifies 73 of 88 solves and HiGHS 70
  (wall geomean 0.82); with HiGHS on its default threads it is 36 against 43 (34 against 42
  before).
- **The Rust IIS engine is level with HiGHS on the MIPcc27 smallset (#2742, #2823, #2720).**
  Per-probe overhead was cut: an exact Farkas check without a gcd per operation
  (`DISCOPT_FARKAS_FRACTION_FREE`), sub-MIPs that take the LP's float infeasible verdict as
  HiGHS's do (`DISCOPT_SUBMIP_TRUST_LP_INFEASIBLE`), no re-solve of an uncertifiable LP under
  other LU policies, warm completion LPs and reused probe points, each with a `=0` opt-out. On
  the 50 instances at 120 s with 4 threads, the Rust engine completes and certifies 41 in
  2,956.6 s, against 38 in 3,376.5 s before and HiGHS's 40 in 3,015.3 s; misc05inf now
  completes (127, was 151 and incomplete). With `DISCOPT_MILP_ORBITOPE` unset, the MILP engine
  now uses the static orbitope only when the model has an objective and an orbitope forms,
  which also affects ordinary MILP solves on the Rust engine.
- **The MIPcc27 entry keeps a confirmed answer when its final check runs out of time (#2716).**
  The re-solve of the answer under the official checker's settings had 10 s of a 600 s limit,
  and a timeout discarded the answer for the whole model. It now has 40 s (115 s of 3600 s),
  and an answer that only timed out stays unless a fallback is proved infeasible. Public models
  13 and 22 went from the whole model (213,672 and 38,335) to 5,592 and 31,013. On the smallset
  neos859080 goes from 260 to 262, because the search ends 30 s earlier.
- **The big-M hull pass proves its rows on the Rust simplex when the LP engine is not HiGHS
  (#2685).** Without `highspy` it used `scipy.optimize.linprog`, which reports no basis, so
  many rows lost their proof, and `DISCOPT_LP_ENGINE=rust` still ran HiGHS there. On 42
  MINLPLib models at 30 s with `highspy` blocked, 32 certify in both of 2 reps against 21,
  total median wall 616 s against 838 s; rsyn0810m02m goes from 2,356 nodes in 21.8 s to 56
  nodes in 4.1 s. The default HiGHS path is unchanged.
- **The lazy-constraint route calls the separator less often (#2673, #2669).** The one-tree
  Benders route (`native-milp-lazy`) no longer separates integral nodes the cutoff already
  prunes or heuristic points that do not improve the incumbent, adopts an accepted point at
  once, and gives repair sub-MIPs the objective cutoff. On the issue's Benders model separator
  calls went from 174 to 70-71 and wall from 52 s to 20.0 s, with the same certified objective.
  `DISCOPT_MILP_LAZY_BOUND_PRUNE=0` restores the old route.
- **The concurrent LP dive gives back time the heuristics-first phase did not use, and
  `tuning=` controls it (#2673, #2668).** The dive held the solve until 85% of `time_limit`
  even when the phase gave up early. `SolverTuning(heur_lp_dive="off")` was ignored and moved
  the solve off the native kernel; a `tuning=` that differs only in heuristic switches is now
  honoured and keeps the kernel. On the issue's model an 8 s solve finds 1946.56 (nothing
  before), and a 30 s solve certifies 1945.96 at 20.7 s (time limit at bound 1420 before).
- **The heuristics-first phase finds first points on more hard models (#2719, #2743, #2492).**
  The concurrent LP dive's thread slowed the phase's NLPs, which take the GIL back on every
  evaluation; while it runs, the interpreter's switch interval is now 1e-4 s
  (`DISCOPT_LP_DIVE_GIL_HANDOFF=0` keeps the interpreter's). On deb8 the phase's start NLP took
  8.26-8.79 s beside the dive and 2.92-2.93 s alone. The start NLP is also solved in a worker
  process beside the first heuristics (`DISCOPT_HEUR_START_WORKER=0` keeps it in-process; it is
  not started on fewer than 3 cores), and with it deb8 and nuclear14a find a point in 3 of 3
  runs, against 0 of 3. On 113 instances at 30 s, certified went from 58 to 60 with the handoff
  and stayed at 59 with the worker, none lost. The LP dive that runs after the phase on very
  deep models no longer raises `RecursionError` (pedigree_ex1058).
- **The LP dive runs in its own process and presolves its OBBT (#2771, #2595).** In a child
  process the dive no longer shares the solve's interpreter, and every point it returns is
  re-verified on the declared model (it stays a thread on Windows, frozen interpreters and
  models that do not pickle). Its OBBT probes a primal-only presolve of its LP, and each
  assignment box gets one OBBT round before branching. Opt-outs: `DISCOPT_LP_DIVE_PROCESS=0`,
  `DISCOPT_LP_DIVE_OBBT_PRESOLVE=0`, `DISCOPT_LP_DIVE_ASSIGNMENT_OBBT=0`. On 91 instances x 2
  reps at 30 s, certified went from 126 to 128, 127 to 129 and 128 to 132 for the three, with
  no error; on the 10 gastrans582 instances the presolve found points in 36 of 60 runs against
  26.
- **Undercover and the LP pump find more first points (#2777, #2783, #2770).** Undercover
  reported `declined` when its cover MIP ran out of time, so the second pass never re-ran it;
  it now reports `time_limit` and is re-run first (`DISCOPT_HEUR_FIRST_UC_LP_RERUN`), and its
  cover MIP is smaller (sjup2: 129,960 x 87,368 to 43,320 x 728) with proved covers reused
  (`DISCOPT_UNDERCOVER_FAST_COVER`). Inside the phase each LP-pump completion NLP stops at 1 s,
  and a pump that ran out of time resumes in the second pass
  (`DISCOPT_HEUR_FIRST_COMPLETION_CAP`). Each `=0` restores the old behaviour. On 107 instances
  x 2 reps at 30 s the undercover pair took points from 173 to 179 and certified from 119 to
  122; with the pump cap, nuclear25a, nuclear14b and crudeoil_li05 find a point in 3 of 3 runs
  (0, 0 and 1 of 3 before). #2777 also added an opt-in incumbent pool to the Rust MILP
  (`solve_milp(..., incumbent_pool=k)`, off by default); the rounding heuristics' use of it was
  retired as harmful by #2804.
- **Timing fields say where the time went (#2767, #2759, #2707).** HiGHS time was reported as
  `python_time` with `rust_time = 0`. It now counts in `rust_time`, documented as all native
  time (Rust, POUNCE and HiGHS), and the new `SolveResult.highs_time` gives the HiGHS part: on
  a 400 x 10,000 LP the split went from rust 0.000 / python 3.980 s to rust 1.690 (all HiGHS) /
  python 2.762 s (#2767). Time on the deep-recursion worker thread and `solver="pounce"` LP/QP
  time are no longer lost, and a linear model stopped by a limit before it has a bound is told
  the limit is the cause rather than a nonlinear term with no envelope (#2759). The native
  kernel's exit log no longer labels non-JAX phases as `jax`; it reads `rust tree Xs, around
  the tree Ys, of Zs wall`, and benchmark layer fractions no longer count `jax_time` twice
  (#2707).

### Fixed

- **The browser page solves LP, MILP, QP, MIQP and IIS again.** On wasm32 (Pyodide)
  `np.intp` is int32, and `np.repeat` refuses int64 counts under the `safe` cast rule.
  The #2706 vectorized row extraction (`_lp_row_coo_bulk`) and `_diag_rows_matmul` passed
  int64 counts, so five of the page's seven examples raised `TypeError: Cannot cast array
  data from dtype('int64') to dtype('int32')`; the same class as #2295. The counts are now
  cast to `np.intp` there and at four other sites with int64 counts (no-ops on 64-bit, so
  bound-neutral). `test_wasm_examples.py` now emulates wasm32's `np.repeat` and `np.intp`,
  so a desktop run catches this; before the fix it failed all seven examples, and with
  only the first site fixed it failed exactly the two that real Pyodide still failed.
  `build-wheel.sh` staged a stale same-version wheel from `target/wheels/` (pyodide-build
  0.30 leaves only its repacked wheel, in `dist/`); it now stages that wheel, retags it to
  the emscripten tag micropip accepts, and refuses to stage a wheel whose `discopt/*.py`
  differ from `python/`.
- **Ten false certificates (#2703).** Each returned a wrong optimum or bound: an OA tangent
  whose right-hand side lost digits to cancellation (2 certified on a maximum of 3, #2687);
  quadratic bound tightening that turned `x <= 1` into `x <= 0` (#2689); absolute tolerances in
  the convex kernel's inputs (#2690) and its perspective separability gate (#2692); implied
  bounds placed on the wrong variable block (#2691); a kernel re-check that skipped a zero
  incumbent and ignored `abs_gap_tolerance` (#2693); perspective terms kept across solves after
  a bound change (#2694); repeated CSC row indices summed in one place and overwritten in
  another, giving `Optimal` 0 on a minimum of -1 (#2695); and objective and linear-row
  constants lost when read off samples near 1e19 (#2697, #2698). The fixes can only loosen a
  cut or route a model away from the convex kernel; no MINLPLib panel was run.
- **Dual proofs no longer use cuts that hold only at one node (#2688, #2686).** When a node LP
  was infeasible, the native spatial tree built a dual-proof row from every cut at that node
  and used it everywhere, though univariate tangents hold only on their own box. On the issue's
  model (minimum 30.6775) it returned `infeasible`, or with a seed of 82 certified 82. Cuts now
  carry a local or global mark, and proofs use only global ones. The effect on node counts was
  not measured.
- **A noise-relaxed MILP search no longer reports a bound that holds only below the seed
  (#2760, #2764, #2749).** With `DISCOPT_MILP_NOISE_RELAX_CUTOFF` (default ON) the relaxed
  search covers only points at or below a seeded incumbent's value, but debug and terminate
  check-ins reported its bound before an incumbent confirmed that cutoff: on the issue's
  witness a check-in gave 524288 against a true minimum of 262144, and a caller's gap test
  stopped the search. Check-ins now hide the bound until the cutoff is confirmed (#2760), and a
  search that ends without confirming it, for instance because a lazy hook rejected the seed,
  searches once more over the rest of the problem with the remaining budget (#2764).
- **The dual simplex no longer certifies `Optimal` from a factor it flagged (#2738).** When the
  working factor signalled digit loss and the fresh factorization of the final basis was
  refused as singular, the exit certified anyway, and its reduced costs and duals still came
  from the flagged factor. On a nous1 node LP it returned `Optimal` at 1.21010 against HiGHS's
  1.20608. Such an LP now goes to the cold solve, and the duals come from the fresh factor.
- **Reading a model's affine rows no longer runs a `dm.external` function at the origin.** Since
  #2788 the OA and root-cut routes read each affine row's constant at `x = 0`, and on a model with
  an external function that also called the function there, outside every variable's box. The
  grey-box pipeline notebook's `solver="mip-nlp"` cell raised `ZeroDivisionError`. The probe now
  runs with every external output left unset, so no user code runs.
- **Convex layout models get a feasible point again (#2881).** On Linux `fo7` and similar big-M
  models ran out of time with no point at all when the HiGHS search for a first point came back
  empty, because nothing else then looked for one. The solver now also tries points of its own
  linear master problem.
- **The Rust MILP engine proves models infeasible that miss by a small real margin (#2868).** It
  answered `unknown` when row tolerances added up to more than the margin, for example a tree
  ensemble whose input is fixed at a split point.
- **LPs solved by the Rust simplex are certified despite rounding noise in the dual (#2868).** With
  column bounds near 1e9 the noise could leave a correct optimum uncertified.
- **Complex data is refused instead of losing its imaginary part.** `np.array([1+2j, 1]) @ x`
  was solved as `x[0] + x[1]` and certified, with only NumPy's `ComplexWarning`. Coefficients,
  right-hand sides, parameters, `fix`, the bulk `add_linear_*` / `add_quadratic_objective` data,
  bounds, `initial_solution` and heuristic starts now raise `TypeError`. A complex array whose imaginary
  parts are all zero still works. `datetime64` and `timedelta64` arrays, which were read as
  counts of days or hours, are refused in the same places.
- **`verify_point` rejects masked and complex points.** It used to check the number under the
  mask, or the real part, and accept the point.
- **Small infeasible models with `abs`, `max` or `sqrt` are proved faster.** A local solve that
  circles an infeasible kink is stopped after 300 iterations without progress
  (`DISCOPT_NLP_STALL_STOP`), and the continuous multistart waits for two rounds of tree nodes
  when no feasible point is known (`DISCOPT_MULTISTART_DEFER`). Both are on by default; `=0`
  turns them off.
- **Standalone heuristics check names and real options.** A start that names a variable the
  model does not have is refused, and so are NaN, negative or non-numeric values of `minimprove`,
  `lower_bound` and `feastol`, and NaN in the other options.
- **The Rust MILP engine keeps its root bound across a restart.** After a root restart it ran one
  round of cuts, which on assignment-type models left the bound at the plain LP value. It now goes
  on until the earlier bound is back when that round did nothing, and runs its root heuristic on
  restarted roots again. MIPLIB's neos-911970 solves in 14 to 29 s on 7 of 8 row orders (4 of 8 in
  40 s before). `DISCOPT_HIGHS_RESTART_ROUND_EXTEND=0` turns it off.
- **Small infeasible integer models with `abs`, `max` or `min` no longer end in `time_limit`.**
  When the integers appear only inside such functions, the solver dropped its linear
  relaxation, and with it the infeasibility proof. `DISCOPT_INTRINSIC_INT_LP=0` restores the
  old behaviour.
- **Interchangeable clusters are detected in array form too.** `dm.sum(x, axis=1) == 1`,
  `load >= W @ x` and `dm.sum(load**2)` now get the same reduction as the written-out sums.
- **Standalone heuristics check their inputs.** Counts such as `max_work` and `max_nodes` must
  be positive integers, and a start or incumbent with masked entries is refused.
- **The Rust MILP engine no longer certifies a wrong optimum on some symmetric models.** After
  strong branching fixed a variable at a node, later probes there applied orbital fixing as if
  it had not been branched on, and could close the branch that held the optimum. It affected
  models with interchangeable parts, such as identical bins, solved on the Rust engine since
  2026-12-21. The default HiGHS route for MILPs does not use this code.
- **`dm.if_else` and hull disjunctions over array variables are fast.** A condition such as
  `x[0] * x[1] <= 1` was relaxed with a division by about 1e-8 that the same condition on
  scalar variables did not need, so small models ran into the time limit. Array elements now
  take the division-free forms, also in nested disjunctions, and so do nonconvex conditions
  with `exp`, `log` or `sin` (`DISCOPT_HULL_LIFT_NONCONVEX`, on by default; `=0` turns it off).
- **`time_limit` is kept when nodes tighten bounds.** Each node could take up to 3 s for it
  whatever time was left, so a 12 s limit could return after 15 s.
- **NumPy masked arrays with masked entries are refused.** The mask was dropped and the number
  stored under it used, in coefficients, bounds, parameters, `fix`, indices, bulk rows and
  `initial_solution`. Fill them first, e.g. with `.filled(value)`. A masked array with nothing
  masked still works.
- **A pandas object on the left works.** `series * x` and `series >= x` build the same
  expression as with `x` first. `df @ x` cannot be supported from discopt's side; its error now
  says to use `df.to_numpy()`.
- **The Rust MILP engine no longer restarts without end (#2853).** A restarted search counted
  the same pairs of equal or complementary binaries as progress each time and restarted at the
  root again. MIPLIB's fiber made 45 restarts and stayed open at 20 s; it certifies in about 2 s.
- **Outer-approximation cuts on dense quadratic rows with open-sided variables are cheap
  again (#2838).** Since the slope error is charged over the bounds the rows imply, the quick
  rounding bound of a long row was just too large, and every cut paid for an interval
  enclosure (135 ms on `smallinvDAX`). A tighter bound for polynomial rows now sits between
  the two; the 30 `smallinvDAX` instances certify within 30 s again.
  `DISCOPT_TANGENT_MONOMIAL_SLACK=0` turns it off.
- **Convex models that assign items to interchangeable clusters solve faster (#2838).** The
  outer-approximation route searched every relabelling of the clusters. It now finds clusters
  that can be swapped without changing the model, checks each swap exactly, and removes the
  copies. `netmod_kar1` certifies within 30 s again. `DISCOPT_OA_BLOCK_SYMMETRY=0`
  turns it off.
- **Large models no longer run past `time_limit` in the geometric-programming check (#2846).**
  The check searched the whole variable list once per variable use. `dtoc5` (99,999 variables),
  still running 60 s past a 30 s limit before, now returns in 31 s. Also fixed: declaring new
  variables on a model after a solve could make later solves look a variable up at the wrong
  position.
- **`incumbent_callback` rejects a point on any false value.** Only Python's own `False` did, so
  a callback returning a numpy comparison (`numpy.False_`) accepted every point and `solve()`
  certified a wrong optimum. `None` still accepts. A callback that returned `0` to accept a
  point must now return `True` or `None`.
- **Repeated terms in a `CutResult` add up.** The last one replaced the others, so a valid lazy
  constraint could cut off the optimum.
- **Callbacks get the model you wrote.** When `solve()` rewrote the model (integer products,
  disjunctions, SOS sets), `ctx.x_relaxation`, the node box, `model` and the incumbent were those
  of the rewritten one, with extra columns; a check over the whole vector could then accept a
  point it meant to cut off. All are now the declared model's, as copies the callback may change;
  the `solution` given to `incumbent_callback` no longer has internal variables such as `_ipx_e0`.
- **A model no longer shares the arrays and lists it was given.** Reusing one array for several
  parameters or indices, or changing a list passed to `sos1`, `sos2` or `either_or`, silently
  changed the model.
- **`dm.external` functions may modify their input,** which ended the solve in `error`, and
  `no_good_cut` takes numpy booleans.
- **`decomposition="dantzig_wolfe"` accepts models written with arrays.** It refused any
  nonlinear row or objective term with an array operation in it, such as `dm.sum(x**2)`,
  `y @ y` or `dm.norm(y)`. It also took some linear pieces for nonlinear and refused them
  too: `c @ y` next to a nonlinear objective term, `dm.sum(x) - x <= 3`, and `@` over a
  one-element array. Linear pieces are now read as linear, and the rest is expanded exactly
  into scalars, so one `dm.sum(X**2)` over all blocks no longer ties them together.
- **An infeasible convex MINLP no longer ends `unknown` when a linear row empties an
  integer column.** Decomposing the model for the outer-approximation routes can leave a
  column with `lb > ub`, which proves the model infeasible. Code that runs before the master
  assumed a non-empty box, SciPy raised, and the route fell back. `solve_oa`,
  `solve_lp_nlp_bb`, `solve_goa` and `solve_feasibility_pump` now return `infeasible` there.
- **NLP branch and bound proves small infeasible convex models infeasible.** It counted a
  node's failed NLP as a stall even when the node's box was already proved empty, and counted
  a node refused by the row check even when it was branched and every child was proved empty.
  Either one turned the verdict into `unknown`. Such nodes no longer count, and a convex node
  whose NLP fails is now tried with a verified LP infeasibility proof
  (`convex_node_proved_empty`). A node closed without a proof still blocks `infeasible`.
- **`from_gams` reads `label = value` in parameter data** as well as `label value`.
- **`add_predictor(..., input_bounds=...)` now overrides the box of a linear tree in the
  `"hull"` encoding.** Each leaf kept the rows of the box the definition was built on, so
  the solve certified an optimum over the old box. `LinearTreeDefinition.with_input_bounds`
  replaces both copies.
- **A tree input fixed exactly on a split threshold is no longer infeasible.** An input with
  equal bounds has one value, and it goes to the leaf `predict` gives it.
- **An integer input on the threshold of a split with decimal coefficients keeps its leaf.**
  `0.1 x <= 0.3` at `x == 3` fell in the band meant for continuous inputs and was cut off. A
  split of a linear tree that takes few values on the box is now settled by listing them.
- **A linear-tree spec that stores no bounds takes the declared box of `inputs`**, as
  `add_predictor` documents, instead of being refused. `input_bounds` may also be lists for a
  network or a tree ensemble.
- **`argmin_kkt` certified a wrong follower when it was written over whole arrays.** An
  objective such as `dm.sum(q * y * y)` lost its gradient, so the leader was solved against
  a point that is not the follower's optimum and reported `optimal`. Convex followers could
  also be refused as nonconvex. Array objectives are now lowered entry by entry, and array
  constraints emit one row per entry.
- **`discopt.bilevel.diff` was wrong for a scalar broadcast against data under a sum, an
  index or a matrix product.** The derivative of `dm.sum(y*y - data)` over 3 entries came
  out as `2y` instead of `6y`, which also reached the KKT conditions of a `BilevelProblem`.
- **`solve_mpec` no longer calls a point of a loose relaxation `local_optimal`.** When only
  a stage at a large `t` converged, its point was reported as a local optimum although the
  pairs were not complementary, sometimes with an objective better than the true optimum.
  It is now `local_limit` unless the pairs hold to the accuracy `t_min` admits.
- **Several unnamed complementarity pairs lower to SOS1 together.** `reformulate_sos1` on
  pairs of expressions raised `Name 'compl0_f_aux' already used in model`.
- **A start for a two-sided box relation works.** `solve_mpec(x0=...)` and
  `solve_mpec_multistart` raised a shape error, because the relation adds columns after the
  start is read; the start is now extended to them. A start of the wrong length is refused
  with a clear message before the model changes.
- **The differentiable layers report a maximize model in its own sense.**
  `make_nlp_layer`, `_make_jax_differentiable_solve` and the unified
  `differentiable_solve` (LP and QP) returned `-f*`, and the layers its negated
  gradient, for every maximize model. The multipliers `make_nlp_layer` returns are
  unchanged.
- **`UnifiedDiffResult.gradient` works.** It raised "Gradient not available" for every
  model. It now returns the envelope-theorem derivative, with integer variables held at
  their optimal values. `relaxation_objective()` also gained the model's sense and the
  objective's constant term, which it dropped.
- **A solve without an optimum no longer yields a zero gradient.**
  `differentiable_solve` on an infeasible or unfinished integer model answered
  `gradient()` with zeros, and `make_milp_objective_layer` returned objective 0 with
  gradient 0. The first now raises `ValueError`; the layer returns NaN, as
  `make_nlp_layer` does. The finite-difference fallback of `differentiable_solve_l3`
  is NaN, not 0, where a perturbed solve fails.
- **`probe_box(incumbent=...)` keeps the optimum when given the optimal value.** The
  cutoff had no rounding margin, so round-off could cut the optimum out of the box or
  report a feasible model as infeasible.
- **An element of a composite array no longer lets `solve()` certify a wrong optimum.** In a
  convex row such as `0.5 - (2 * a)[1] - x + y**2 <= 0`, the relaxation did not see that
  `(2 * a)[1]` contains `a` and held it at one value, so it cut off feasible points: a robust
  model with optimum 0.0607 was reported `optimal` at 0.6 with a matching bound. Such an
  element is now read as the scalar it is, and a convex cut counts every variable of its
  function.
- **`AffineDecisionRule` no longer restricts its own coefficients.** They were bounded by the
  range of the recourse variable, which is wrong when the parameter moves by less than one
  unit or the set leaves out the nominal point, so the answer was too conservative or
  `infeasible`. Matrix-shaped parameters and models with `add_linear_constraints` rows now
  work. An integer or binary recourse variable, which silently became fractional, and one
  passed to `dm.custom` / `dm.external`, which silently stayed out of the rule, are refused.
- **`ml.trainable.train` refuses a model it would only solve in part.** It ignored
  integrality and indicator, disjunctive and SOS constraints and still reported `optimal`.
  The objective of a `maximize` model now has the model's sign.
- **`examine()` passes correct solutions whose multipliers are not unique.** With duplicate
  or dependent active rows it compared one valid set of multipliers with another, or read a
  multiplier the solver had left out as zero.
- **A zero-size variable no longer makes `solve()` certify a wrong optimum.** With a
  `shape=(0,)` variable in a nonlinear model, the per-node presolve called every node
  infeasible, so the search stopped at its first point and reported it `optimal` with a
  matching bound. `to_mps()` also wrote later columns' coefficients under the wrong variable
  and `to_lp()` failed; nonlinear, geometric and disjunctive models could crash. All now
  behave as if the variable were not there.
- **Presolve no longer drops a needed equation that reads one element of an array.** The pass
  that removes `s == g(...)` when `s`'s bounds are implied checked element 0's bounds for
  every element, so `s == z[1]` could go when only `z[0]` was tightly bounded.
- **Rows with an infinite side are handled, and NaN is refused.** `x <= inf` crashed MILPs and
  left LPs uncertified; `add_linear_constraints` with one infinite entry could return a point
  violating the other rows. Such rows are now free, or make the model infeasible when nothing
  can satisfy them. NaN, and infinite coefficients, constants or parameter values, raise a
  `ValueError` naming the row, parameter or argument.
- **Linear MILPs with parameters are no longer refused at random.** Models built from many
  products of parameters and sums could fail with "the Rust MILP engine declined a model",
  depending on memory reuse, and `x / p + q * (x + y)` failed every time.
- **`DISCOPT_ANALYTIC_SEPGRAD=1` no longer crashes on models with array variables.** Its test
  point had one entry per variable instead of one per element, so a scalar declared after an
  array raised `IndexError`. The flag is off by default; results without it do not change,
  but with it node counts on array models can.

- **Convex models with unbounded variables are certified.** Least squares, convex QPs,
  mixed-integer convex QPs and quadratics plus `exp` in free variables reached the optimum but
  came back `feasible` or `iteration_limit` with no bound, because a rounding-size slope over an
  infinite range has no finite minimum. The bound is now taken over a small box proved to
  hold the minimizer.
- **Regularized logistic regression is recognized as convex.** `log` of a sum of exponentials of
  convex terms, as in `log(1 + exp(u))`, now has a convexity rule, so these fits solve as one
  convex NLP rather than by spatial branch and bound.
- **A norm that is zero at the optimum is certified.** `norm(M @ x + b)` has no gradient where its
  argument vanishes, and the NLP stopped there with `iteration_limit`. Such models are finished
  by tangent planes, whose bound is checked independently of the LP solver. Robust
  counterparts over ellipsoids benefit too, including one with a zero covariance.
- **Two crashes.** `solve` raised `ValueError` on many unconstrained convex MIQPs with free
  variables, and `compute_iis` could raise "HiGHS rejected the master model".
- **The native spatial kernel certified a false optimum when bound propagation discarded
  a feasible point (#2826).** Propagation deduced from the exact rows, and from learned
  dual-proof rows built on exact right-hand sides, while the solver accepts points that
  hold a row to about 1e-8. A cut of that size grew over later steps until a box was
  called empty, and its node was closed at the incumbent's value. MINLPLib `maxmineig2`
  with primal heuristics off returned `optimal` at 0.5900715 (optimum 0.3955069) in 1 of
  24 runs. Every row and term is now relaxed by that tolerance before anything is deduced
  from it. `DISCOPT_KERNEL_PROPAGATION_ROBUST=0` restores the exact deductions.
- **`solve()` no longer hangs on an integer variable with no bound.** The nonlinear dive took the
  `1e20` "no bound" value for a real bound, halved down to where `m + 1 == m`, and never
  returned; `time_limit` could not stop it. `compute_iis()`, which drops bounds, hit it on small
  models too.
- **`solve()` no longer raises `OverflowError` on unbounded integer variables.** A search that
  had split such a variable out to the end of the float range failed while choosing the next
  split, or in the in-tree neighborhood search. That node now counts as unproven instead.
- **`TreeFormulation(scaling=...)` applies the scaling.** It was accepted and ignored, so the
  solve certified the optimum of the unscaled ensemble. It now means what it does for a network.
- **The ONNX reader refuses two graphs it used to misread:** a `Gemm` whose bias is a computed
  tensor (the bias was dropped) and a graph whose output is not the end of the path (the later
  layers were included). It also reads biases that ONNX broadcasts, such as a scalar.
- **The sklearn reader averages `ExtraTreesRegressor`,** whose trees it used to add up. AdaBoost,
  bagging and other ensembles that are neither a sum nor a mean of trees, and gradient boosting
  with a custom `init` model, are refused instead of loading as a different function.
- **Boolean arrays index and iterate like arrays.** `m.boolean("y", shape=(1,))` can be indexed, so
  a loop over `n` options works for `n = 1`, and a 2-D array iterates by row instead of raising
  `IndexError`. `len` of a 2-D array is its number of rows.
- **Large models return closer to `time_limit` (#2833).** HiGHS can go several seconds between two
  looks at the clock; `Model.solve` now stops waiting 0.5 s (or 1% of the run time, if longer) after
  the limit and keeps the solution and bound HiGHS last reported. The HiGHS run ends at its next
  look and may keep a core busy until then. The data for the final incumbent check is built before
  HiGHS starts, not after the limit, and three whole-model scans before the convex-MINLP route stop
  at the deadline. At a 30 s limit `mbtd` went from 32.9-33.4 s to 30.7-30.9 s and `ising2_5-300_5555` from 32.8-34.4 s to
  30.6-31.1 s; at 28 s `milinfract` went from 33.2 s to 28.1 s.
- **`time_limit` holds when HiGHS stops responding in a MILP cross-check (#2819).** The second,
  presolve-free HiGHS solve that confirms a pure-MILP certificate could loop at the root node and
  ignore its limit, so `Model.solve(time_limit=20)` never returned. It is now abandoned 5 s (or
  10% of its run time, if longer) after its stop falls due. The solution is returned uncertified.
  The abandoned thread can keep a core busy until the process exits.
- **Rounding in a row no longer cuts off an integer.** `min x` subject to
  `x**3 + 0.1*y + 0.3*z >= 0.4` over integer `x` and binary `y`, `z` certified 1 instead of 0:
  `0.1 + 0.3` is 6e-17 below `0.4` in floating point, and bound tightening took the cube root of
  that before rounding `x` up. An integer cut is now kept only if the row widened by the 1e-6
  feasibility tolerance makes it too.
- **`FDBuilder(method="forward")` is explicit Euler with algebraic variables too.** The algebraic
  equations were written at the end of each interval while the ODE used them at the start, so
  `s' = a, a = -s` gave the implicit Euler solution.
- **`MOLBuilder` accepts a grid of one interior point.** `SpatialSet(..., npts=1)` raised
  `ValueError`.
- **Custom pricing oracles on models with narrow, far-off boxes (#2793).** `solve` shifted such
  variables first, so the oracle's answers did not fit and the solve raised
  `PricingContradiction`. Models with custom oracles are now solved as written.
- **No certificate at a pole that an outer function makes finite.** `exp(log(x))`,
  `tanh(1/x)` and `x / (1/x)` evaluate to an ordinary number at `x = 0`, because
  `exp(-inf)` and `1/inf` are 0. `min exp(log(x))` over integer `x` in `[0, 3]` certified 0
  instead of 1. Such a point is now undefined. A continuous variable whose pole is at the end of
  its box, as in `exp(-E/T)` with `T >= 0`, keeps its limit there. An undefined constant or
  `Parameter` under `maximum`, such as `maximum(sqrt(-1), x)`, is undefined too, and
  `x / (y - y)` no longer raises `ZeroDivisionError`.
- **`if_else` on an integer condition has no shared boundary point.** `if_else(x >= 3, 10, x)`
  could return the else value at `x = 3`, which certified a wrong optimum for integer `x`. The
  condition now fails by `x <= 2`. Conditions in continuous variables are unchanged.
- **Transformations keep rows added with `add_linear_constraints`.** `integer.bilinear`,
  `integer.multilinear` and `nonsmooth.epigraph`, applied through `discopt.transformations`,
  dropped them. `Model.solve` was not affected. `argmin_kkt` dropped the follower's.
- **`BilevelProblem` refuses a nonlinear follower that may have no KKT multipliers.** With the
  follower row `y**2 <= 0` a feasible problem was certified infeasible. The follower must now
  provably have a strictly feasible point or a common descent direction for every leader
  decision; `assume_constraint_qualification=True` asserts it instead. Followers whose rows are
  linear in their own variables are unaffected.
- **`build_extensive_form(minimize=False)` works with `CVaR` and `MeanCVaR`.** The model was
  unbounded. The risk measure now applies to the worst tail of profit.
- **`Model.solve` no longer raises `KeyError`** on a model with a choose-one row, an on/off link
  and a row such as `x*x + x*z - x*y <= 0`.
- **`to_sympy` keeps `x[1]` and a variable named `x_1` apart.** They became one symbol, so
  their difference was 0.
- **Geometric programs and `Model.sensitivity` accept rows added with
  `add_linear_constraints`.** Such a program was solved without its certificate, and
  `sensitivity` raised an error.
- **No wrong certificate after widening a bound of a transformed model.** The output of
  `discopt.transformations` for the `gdp` lowerings, `gdp.bound_pretransformation`,
  `gdp.cuttingplane`, `gdp.bilinear`, `integer.*`, `binary.multilinear`,
  `discrete.finite_domain` and `nonsmooth.epigraph` keeps numbers computed from the variable
  bounds. Raising a bound on it afterwards could certify a wrong optimum. The box used is now
  recorded, and solving outside it raises an error saying to transform again. Narrowing a bound
  is still fine, and `Model.solve` on the original model was correct already.
- **`nonsmooth.epigraph` output refuses a changed `Parameter`.** Its auxiliary bounds were computed
  from the old value, so `max min(p*x, 3*x)` could certify the old optimum.
- **`compute_iis` works on models with `atan2` or `piecewise`.** Relaxing a bound in a probe tripped
  those functions' own domain checks and raised. A bound an `atan2` row still needs is kept, and
  `proven_irreducible` is then `False`.
- **Small integer models no longer end `unknown` when a local solve fails.** The spatial search
  dropped such a node without a proof although it had integers left to branch on. It now splits the
  node. `DISCOPT_FAILED_NODE_INT_SPLIT=0` restores the old behaviour.
- **A GDP lowered once no longer certifies a wrong answer after a `Parameter` changes.** The big-M
  values and pretransformed bound rows written by `discopt.transformations` (`gdp` with `big-m`,
  `mbigm` or `auto`, and `gdp.bound_pretransformation`) hold only at the parameter values they were
  computed from. Re-solving the lowered model after `p.value = ...` could report a wrong optimum, or
  `infeasible` for a feasible model, as certified. The values used are now recorded, and solving
  after a change raises an error saying to lower again. `Model.solve` on the original model was
  never affected, since it lowers on every solve.
- **`Parameter`s work in big-M disjunct and indicator rows.** `m.if_then(b, [x <= p])` and
  `m.either_or([[x + y <= p], ...])` failed with a message about unbounded variables, because the
  big-M enclosure did not read the parameter's value.
- **Convex QPs with redundant equality rows solve.** A QP with more equality rows than free
  variables returned `error` even when the rows were consistent. It is now solved on a linearly
  independent subset, and the point is checked against every row.
- **`atleast`, `atmost` and `exactly` accept compound operands**, such as
  `dm.atleast(2, a & b, ~c, d)`, as documented. They raised `TypeError`.
- **`from_sympy` reads `Max` and `Min` back**, which `to_sympy` writes for `maximum` and `minimum`.
- **No certificate at a hidden division by 0.** An outer `maximum`, `minimum`, `sign` or
  `** 0` also hid `1/x` and `x/x` at `x = 0`: `min x` subject to `max(1/x, 0.3) <= 1e4`
  over integer `x` in `[0, 3]` certified 0 instead of 1. A zero denominator, or a zero
  base of a negative power, now makes a point undefined there too, as it already did with
  no such function around it. The same holds for an argument of integer variables at an
  infinite end, `log(0)`, `log1p(-1)` or `atanh(1)`. Where the values such an argument can
  take are known, the solve gets the exact row and finds the right point; otherwise the
  point is withheld.
- **`f(x) ** 0` in an all-integer model solves.** `exp(x) ** 0 + x` in a row or the
  objective raised `RuntimeError: the Rust MILP engine declined a model routed as a pure
  MILP`. It is 1 wherever `f(x)` is defined.
- **`from_gams` reads GAMS statements as GAMS runs them.** Many ordinary constructs were
  read as something else, and the wrong model was certified: a `$` on the right of an
  expression was ignored; `sum(i$s(i), ...)`, `prod` and bounds treated a subset test as
  true; `ord` could use another set's order; a `Model m /e1/` list was ignored; assignments
  after a bound or after the `Solve` changed the model; an `if` body always ran, a bound in
  a `loop` applied to every element and a `while` was skipped; `i++1` did not wrap round;
  names that differ in case were different symbols. All of these now follow the language,
  and the reader also takes `and`/`or`/`not`, `ge`-style and `>=`-style relations, `for`,
  `repeat`, multi-dimensional sets, `s(i)` domains, `(a,b).c` data, lags in equation
  domains, `sameas`, `x.lo` read back, and `$eolCom`. Anything it cannot read exactly
  raises `GamsParseError`, where text it did not know used to be skipped with a warning or
  none. Of 57 models from the GAMS library it reads 42 (8 before, three of them wrongly).
- **`to_gams` gives every symbol its own name.** GAMS ignores case and has one namespace,
  so variables `x` and `X`, or one called `obj_var` or `sum`, made an invalid file. Clashes
  are renamed, with a comment that names the original.
- **`.l` starting values of a matrix variable read by `from_gams`** no longer stop the solve
  with a `TypeError`.
- **`prod()` of a matrix exports** to `.nl` and `.gms`; it was refused as a matrix norm.
- **`MOLBuilder` is second order in the grid with Neumann boundaries.** The boundary value
  came from a two-point difference, so the error halved, instead of quartering, per
  refinement (0.0323, 0.0174, 0.0090 on 9, 19 and 39 points of a heat equation).
- **`estimate_parameters` refuses an array-valued response up front**, as
  `method="trf"` did, instead of failing inside the solver.
- **No certificate at a point where the model is undefined.** An outer `maximum`,
  `minimum`, `sign` or `** 0` hid the NaN of the function inside it, and `xlogx` returns a
  number below 0, so `min x` subject to `max(acos(x), 0.3) <= 100` on `[-3, 3]` certified
  -3 instead of -1. The feasibility check now tests each such argument against its domain,
  the solve treats those domains as constraints, and a point outside one is withheld. The
  bound tightening that already read the domains of `log` and `sqrt` also reads those of
  `asin`, `acos`, `acosh`, `atanh`, `xlogx` and `centropy`.
- **An embedded tree ensemble no longer claims a leaf no input reaches.** With a split
  threshold on the edge of the input box, the far leaf was infeasible by only `split_eps`,
  within the slack a large bound is allowed: a tree whose reachable value is 1 certified
  999.9. Such a leaf is now fixed off, and the band around a split of a continuous feature
  grows with the threshold.
- **Pyomo duals have the right sign, and are no longer missing.** The `dual` and `rc`
  Suffixes held discopt's own multipliers. They now follow Pyomo's convention (the change
  of the objective per unit of the bound, in the model's sense), as its HiGHS plugin does:
  the sign flips for `<=` and `==` rows of a minimize, and for `>=` rows and reduced costs
  of a maximize. An LP, and any model with a two-sided row, loaded no row duals at all.
- **numpy's own functions work on `A @ x` through `discopt.np`.** `cumsum`, `ravel`,
  `outer`, `size`, `zeros_like` and the rest read such an expression as one scalar and
  silently built another model.
- **Dantzig-Wolfe pricing counts the capacity a setup variable uses.** A knapsack block
  whose setup was named only by its `x <= y` rows was priced without the setup's own
  weight, so a solve ended uncertified with a poor point or none.
- **Dantzig-Wolfe keeps its bound with unbounded variables.** Rounding of the duals could
  leave a reduced cost of `-1e-16` along an unbounded direction and discard the bound.
- **`discopt.np` products and reductions match numpy on matrices.** `vdot` and `inner`
  were `a @ b`, `dot` was wrong on 3-D operands, and `mean`, `max`, `min`, `dot` and
  `linalg.norm` treated any expression built over `A @ x` as a scalar. A model written
  with one of them was silently a different model, and its wrong optimum was certified.
- **`solve_benders` and `solve_lagrangian` accept array-valued linear rows** such as
  `A @ x + B @ y >= b`, which were refused as nonlinear.
- **Tree predictors keep every value of an integer input.** An integer equal to a split
  threshold was infeasible, so an optimum there was missed. Splits over integer features
  are now separated exactly (`integer_features`, set by `add_predictor`); continuous
  features keep the `split_eps` band.
- **`Model.if_else` works with `gdp_method="loa"`, `"gloa"` and `"ric"`**, which raised
  `ValueError`.
- **`complementarity(..., method="sos1")` reports `infeasible`** when an operand is
  negative over its whole range, instead of raising `lb > ub`.
- **Pyomo's `solve(load_solutions=False)` results load** with `model.solutions.load_from`,
  duals and reduced costs included; it raised `AttributeError: _cuid`.
- **A MILP search that ends without a proof reports `unknown`**, not `time_limit` when no
  limit was reached.
- **A convex QP whose rows pin the optimum onto a variable bound is certified.**
- **Decompositions no longer drop rows added in bulk (#2793).** `solve_benders` ignored rows
  from `add_linear_constraints()`, `from_mps()` and `from_lp()`, and certified 2.0 on a model
  whose optimum is 11.0. Benders, Lagrangian and Dantzig-Wolfe now read the rows; Generalized
  Benders refuses such a model and the advisor proposes no decomposition for it.
- **`solve_lagrangian` finds the coupling rows of a model written as one array constraint.**
  With no coupling marked it raised "no coupling constraints"; it now looks row by row.
- **`weighted_tchebycheff` finishes when objective terms cancel at one weight**, instead of
  ending the sweep with `ParameterCancellationError`.
- **The Rust MILP presolve no longer fixes away an optimum on badly scaled rows (#2793).**
  Its dominated-column rule ignored a row whose coefficient for the moved variable was about
  1e-9 of the row's largest, so it took the move to be unlimited. A 3-binary model with
  optimum 0 was certified at 1.
- **An optimum with an integer far from zero is certified again.** With an integer near
  50000 and decimal coefficients, a row that holds in doubles missed by `2.5e-12` once the
  solver shifted the variable to the origin, and the correct optimum came back as `feasible`
  or without a point. A shifted row that narrowly misses is now judged on the row as
  declared, including `add_linear_constraints` blocks.
- **`gdp_method="hull"` no longer raises `TypeError`** on a fractional power whose base is
  negative at the origin, such as `(3*x - 1.7)**0.5`.
- **`gdp_method="loa"`, `"gloa"` and `"ric"` accept an array element as an indicator**
  (`m.if_then(b[1], ...)`); they raised `AttributeError`, as did `repr` of one.
- **Disjunctions accept every bounded elementwise function.** `tanh`, `atan`, `log10`,
  `sigmoid`, `cosh`, `x**-2`, `2.0**x`, `max`, `min` and others were refused with "its
  interval enclosure is unbounded".
- **`solver="sgo"` returns values in the declared shape** (a scalar came back as `(1,)`) and
  holds its incumbents to the model's own feasibility check, so a row with small terms no
  longer ends in `error`.
- **A certificate no longer survives a feasible point that refutes it.** When a verified
  point crossed the proved bound, or the result said `infeasible`, the contradiction was
  logged and the certificate kept. The certificate and bound are now withdrawn and the
  point is reported uncertified (`solver_stats["certificate/refuted_by_point"]`, or
  `unresolved_by_point` when the two cannot be told apart). A point that contradicts the
  proof only through the row tolerance still leaves it alone.
- **A convex certificate no longer rests on a slope that is only rounding noise.** On
  `sqrt((70*x)**2 + (168*x)**2) <= 182*x`, true with equality for every `x >= 0`, the row's
  computed slope is `3e-14` and the multiplier `2e13`; their product passed for a
  stationary point and `max 0.5*x` on `[0, 5]` certified 2.11 instead of 2.5. The bound now
  pays for the cancellation between a row's terms, and drops such a multiplier.
- **`solve_gbd` no longer certifies infeasible models.** It took the recourse NLP's
  `optimal` status as proof of feasibility, and a bound far above the incumbent as a closed
  gap. The point is now checked on the declared rows, and the gap test is two-sided in
  `solve_gbd`, `solve_benders` and `solve_lagrangian`.
- **An infeasible NLP-BB incumbent is withheld instead of raising.** `Model.solve` could
  raise `RuntimeError: NLP-BB returned an infeasible point` on small models with a square
  root at its kink. It now logs the refusal and returns an uncertified result.
- **`nlp_bb=True` no longer fails in root cuts** with `adding a nonzero scalar to a sparse
  array` when every constraint slope is 0 at both sample points.
- **`EllipsoidalUncertaintySet` uses the covariance it is given.** It added `1e-14` to the
  diagonal, which could move the robust optimum when the counterpart has no interior.
- **Dividing by a constant that underflows to 0** no longer raises `ZeroDivisionError` in
  the problem classifier.
- **The convex kernel no longer certifies a wrong optimum on rows with large cancelling
  terms.** #2797 fixed this for the other routes. The kernel (reached with
  `DISCOPT_CONVEX_MINLP_ROUTE=0`) still rewrote its cuts from slacks to variables in plain
  floats, which on terms near `1e8` could move a cut past the optimum. That rewrite, the
  native MILP engine's copy of it and the Rust MIR separator now relax the cut by a bound on
  the rounding, once it can matter. Cuts on well-scaled rows are unchanged.
- **The GP route keeps terms with a coefficient below 1e-12.** They were dropped, and a
  solvable model such as `9e-13*x**1.5*y**1.7 + x/y <= 1.009` returned `error`.
- **GBD bounds carry their rounding (#2798).** Generalized Benders built its optimality
  cuts and objective floor in plain doubles, so terms that cancel in the Lagrangian could
  lift the reported `bound` above the optimum. The cuts are now formed in exact arithmetic
  and lowered by the evaluator's error, and the bound is withheld when that error has no
  finite limit. A variable declared without a bound now uses the one the constraints
  imply, here and in the rounding slack of outer-approximation tangents, which was charged
  over a unit distance. GBD also uses it in its master, so some models with an unbounded
  first stage now solve where they stopped without a bound.
- **Large cancelling terms no longer certify a wrong optimum (#2788).** On a row whose
  1e8-sized terms cancel to about 3, rounding was enough to force a free binary to 0, and
  the solve certified 1 where the maximum is 2. Outer approximation now keeps every
  affine row (`dm.sum`, array-valued constraints) exactly as written, and relaxes the
  other tangents by their rounding error. The NLP-BB root stage charges the same error in
  bound propagation and in its c-MIR, cover and Gomory cuts, and publishes the root LP's
  safe dual bound instead of its primal objective. The Rust MILP presolve folds fixed
  columns into a row without accumulating rounding, and the Rust Gomory separator relaxes
  or drops a cut its arithmetic cannot support; both also affected plain MILPs on the
  native engine.
- **A nonconvex row with small coefficients is no longer called convex.** The
  two-variable quadratic-over-affine recognizer compared a discriminant cubic in the
  row's coefficients with `-1e-10`, so `1e-4*(x**2+x-1) <= 1e-4*(x+1)*y` passed as
  convex and the convex route certified -1.0 on a model with a feasible point at -1.15.
  The test is now exact rational arithmetic, and it reads the row's right-hand side.
  The perspective-product recognizer likewise accepted a square's weight down to
  `-1e-10`; it now needs a positive one.
- **The exact row check of #2773 covers array rows and function calls.** It only judged
  scalar rational rows, so the issue's own models still certified a false optimum with
  `x` of shape `(2,)`, or with `sqrt(x)`, `sin(x)`, `expm1(x)` or `log(1 - x)`. Rows of
  array bodies are now judged one by one and function calls through outward-rounded
  enclosures, in the verifier and in the infeasibility proofs. In a model solved in shifted
  coordinates (a variable with a large offset), the row judged is the declared one, not
  its copy with a rounded constant, which withheld some valid certificates.
- **A HiGHS "optimal" point holding NaN is treated as an engine error.** The nonconvex
  pump fixed a binary at such a value and `Model.solve` raised
  `ValueError: ... contains NaN`; it now falls back to the Rust engine.
- **Recentring folds constants exactly (#2740).** A model with a variable far from the
  origin was rebuilt with constants rounded in binary64, which near `2**28` could move a
  row past its feasible point and certify `infeasible`. Folded numbers are now exact and
  rounded once; if that rounding moves a row or a multiplied term by more than 1e-8,
  the model is solved without recentring.
- **The LP dive finds the gastrans points without `highspy` (#2796).** On the Rust engine
  a node whose envelopes have more or fewer rows than its parent's lost the parent's basis
  and was solved cold, some to the 2 s node cap. The basis is now carried over row by row
  and completed with logicals, and a singular one is completed too. On either engine the
  dive also moves to its shallowest open node after 60 nodes instead of staying under a
  wrong early decision. On the 23 gastrans instances at 30 s, two repetitions, discopt
  without `highspy` certifies 29 of 46 (8 of 23 before, in one repetition) and has a point
  on every instance where discopt with `highspy` has one.
- **Native MILP presolve no longer cuts the optimum through an equation (#2756).** The
  earlier fix relaxed an inequality by the rounding of a doubleton substitution but left
  an equation exact. An equation is now relaxed too, once that rounding could move a
  bound derived from it by more than 1e-9.
- **The HiGHS MILP route no longer certifies `infeasible` on equations with near-integral
  coefficients.** HiGHS labels some feasible models of this kind infeasible (for example
  `2 x + (4 + 2**-30) y = 8192 + 2**-19`, exact at `(0, 2048)`), with presolve on and
  off. The label is now declined and, by default, the Rust engine solves the model.
- **FBBT no longer treats an overflowing lower end as infinity.** `exp(y)` for `y` in
  `[1000, 1001]` was enclosed as `[inf, inf]`, so `x / exp(y) <= 0.1` fixed `x = 0` and
  the solve certified a wrong optimum. The lower end is now the largest double. A model
  with `x / y**200` also raised `OverflowError` instead of solving.
- **Native MILP presolve: two more wrong cuts after a coefficient cancels (#2756).**
  Fourier-Motzkin read a row with two infinite sides as a real cut, which the equation
  fix above had made easier to reach. And a substitution that leaves a coefficient made
  mostly of rounding is now refused, in the doubleton rule when the kept column is
  unbounded and in the aggregator always.
- **The HiGHS infeasibility guard also covers inequalities**, so a near-integral equation
  written as two inequalities is caught, and rows where substituting a two-column
  equation nearly cancels a coefficient.
- **A symbolic `discopt.np.expm1` keeps its digits near zero (#2780).** It was built as
  `exp(x) - 1`, which rounds `exp(x)` near 1 before subtracting, so a row that rescales
  the difference could accept an infeasible point and certify it. `expm1` is now an
  intrinsic of its own (`dm.expm1`, `discopt.expm1`) in the evaluators, relaxations,
  bound propagation and both native kernels. `.nl`, GAMS and SCIP have no `expm1`, so
  those paths still write `exp(x) - 1`; a point SCIP returns is checked against the
  declared model.
- **The Rust evaluator's `sigmoid` no longer returns 0 for arguments below about -37
  (#2780).** The AD tape was already accurate there.

- **More time no longer buys a worse answer on `heatexch_gen2` (#2566).** The root pump
  could run to the deadline even when the solve already held a feasible point, so integer
  local search and the tree never ran. Once a point is held it now gets a quarter of the
  time left, at least 2 s (`DISCOPT_ROOT_PUMP_IMPROVER_SHARE`, default on, `=0` opts
  out). At 10 s `heatexch_gen2` returns 750019 instead of 1032993, and `heatexch_spec3`,
  `deb6` and `var_con10` also find better points; bounds are unaffected.
  `DISCOPT_HEUR_ENTRY_SHARE` is retired.
- **The Rust MILP engine's HiGHS search could return a point at or above the objective
  cutoff (#2674, found through #2722's test).** `HighsEnv::accept` did not check
  `objective_cutoff`, so a search run under a cutoff (where `Infeasible` is read as "nothing
  beats the cutoff", an optimality proof) could report a point that does not beat it; on the
  #2722 instance the search returned `Optimal -28` under the cutoff -28.5. Found points at
  or above the cutoff and seeds above it are now refused (counter
  `HighsIncumbentAboveCutoff`); a seed at the cutoff, a restarted search's own incumbent,
  is kept.
- **Exact residuals are no longer forgiven as cancellation noise (#2773).**
  `verify_point` allowed `1e-9` times a row's term scale as floating-point noise. A row
  built from constants, variables, `+ - * /`, `abs` and integer powers is now re-judged
  on its exact rational residual whenever it passes only because of that allowance.
  `64 j + 63 x b >= 65536 + 2^-15` at `j = 1024, b = 0` misses by exactly `2^-15`, and
  two routes certified an objective one below the true minimum. Two exact proofs let
  those routes close the search: the native spatial kernel fathoms an undecided node
  whose integers are all fixed when a rational row is proved empty over its box, and
  LP/NLP-BB adds a no-good for an integer assignment proved infeasible the same way.
  A proof needs the row's exact enclosure to miss by more than the verifier's own
  allowance plus a bound on the row's float rounding, so a decimal row such as
  `0.1 x + 0.2 y <= 0.3`, exactly infeasible at `(1, 1)` by representation error, is
  never proved empty. Both routes now certify the true optima (1025 and -0.001953125).
- **The native MILP search closed a node on a rounded incumbent that cost more than
  the node's LP bound (#2774).** A vertex integral within `INT_TOL` rounds to a point
  that may use slack the vertex did not. The node is now kept open with a branch hint
  on the rounded column unless the rounded point closes the node's own gap. The
  reported case certified 0 against a feasible -0.0156252.
- **Integral-row side rounding required only near-integral coefficients (#2775).**
  `DISCOPT_MILP_ROW_SIDE_ROUND` (and the cut separators' integral-row view) accepted a
  coefficient within `1e-9` of an integer, an error that scales with the column value:
  `(1 + 2^-30) z` at `z = 8192` is `7.6e-6` off, and the rounded side cut off the
  optimum. Coefficients must now be exactly integral.
- **A requested `constr_viol_tol` now also holds active indicator and disjunct rows
  (#2776).** The #2584 check judged only the algebraic rows, so an active `if_then`
  row violated by `2.98e-8` was certified against a requested `1e-9`.
- **The native spatial kernel certified a false optimum on MINLPLib `maxmineig2`
  (default options).** #2649's tolerance-robust Farkas verdict (a node LP empty only
  within the feasibility tolerance is bounded over the widened box, not fathomed) ran
  at the root only. Since #2715 the kernel is seeded at 0.40455, both children of the
  root were fathomed by exact rays, and the solve returned `optimal` at 0.39737 (the
  optimum is 0.3955069). `DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES` (default ON; `=0`
  restores root-only) applies the verdict at every node. The same rule had let GDPlib
  `cstr_nt5_hull_0008` certify 3.008872066 to a 1e-6 gap while a point at 3.0088622
  passes `verify_point`. On 654 kernel-routed MINLPLib instances at 30 s: wrong 1 -> 0,
  certified 360 -> 362, wall unchanged. A very tight gap on such models costs more: a
  1e-6 certificate on `cstr_nt5_bigm_0006` is no longer reached in 120 s.
- **The LP/NLP-BB route without `highspy` restarted its lazy master too late (#2721).**
  `DISCOPT_LP_NLP_BB_LATE_RESTART_GATE` (default ON) turns off #2223 restarts at the
  check-in where the #2470 HiGHS phase would have fired. With `highspy` blocked,
  `batchs121208m` and `squfl030-100persp` certify again (231 -> 233 on the 323 routed
  MINLPLib instances).
- **`maxmineig2` certifies again (#2649).** Since #2593 root OBBT tightens the root box,
  and every local NLP the NLP-relaxation pump's seed solved over the tightened box landed
  in a worse basin (0.697 against the optimum 0.3955); the solve ended `feasible` at the
  60 s limit. The pump now also seeds from one local solve over the root box as it was
  before root OBBT. That solve starts from the root LP point over that same box and is
  budgeted by iterations (the solve's `max_iter`, with a 15 s wall backstop), so neither
  how far the time-boxed OBBT got nor machine load decides it: from the tightened root's
  LP point it reached 0.3955 only when OBBT finished (0.697 with 85 of 135 bounds
  tightened), and a 3 s wall cap failed it under load. The pump skips the post-OBBT seed
  when that point closes the root gap (`DISCOPT_PUMP_PRE_OBBT_SEED=0` restores the old seed). The
  incumbent-cutoff OBBT phase no longer runs in an iteration whose gap is already closed
  (`DISCOPT_PERIODIC_OBBT_GAP_GATE=0`). The 0.17.0 known issue is resolved, and the xfail
  on `test_maxmineig2_is_certified_at_its_optimum` is removed.
- **The native spatial kernel no longer declares a root infeasible when its LP is empty
  only within the feasibility tolerance (#2649).** `maxmineig2` is infeasible in exact
  arithmetic and feasible to ~1e-8; after root OBBT the kernel's root LP was empty by
  ~1e-8, its Farkas ray certified, and the kernel reported the root infeasible and handed
  the solve to the Python tree. At the root the kernel now applies #2581's rule: a Farkas
  fathom stands only if the ray also proves the box widened by 1e-8 (bounds and row
  slacks) empty; otherwise the root is bounded by re-solving the same rows over that
  widened box, or left undecided and branched. Below the root the kernel keeps exact
  verdicts: applied at every node, the rule took `gdp_cstr/cstr_nt5_bigm_0006` at
  `gap_tolerance=1e-6` from certified in 7.2 s to the 120 s limit (679 of 1393 node LPs
  empty only within 1e-8). `DISCOPT_FARKAS_ROBUST_MARGIN=0` turns the rule off on both
  routes.
- **The kernel seed stops sooner once it holds a point (#2649).** The continuous
  multistart's stall stop (#2430) now also arms on a point an earlier seed source has
  already verified (`DISCOPT_KERNEL_SEED_STALL_HELD=0` restores the old rule), and the
  kernel's cutoff OBBT is skipped when the seed already closes the gap against the root
  probe's bound (`DISCOPT_KERNEL_CUTOFF_OBBT_GAP_GATE=0`). `maxmineig2` certifies on the
  kernel at 1 node in 13.8-16.9 s (5 runs), down from 25 s with the rule alone; the
  remaining cost is root OBBT (5.7 s) and the seed (5 s).
- **A separable convex objective is proved optimal on the native spatial kernel
  (#2651).** The kernel's convex-form cuts treated a sum of squares as one form and added
  one combined tangent per round, which stalled; the 100-variable model from the 0.17.0
  known issue did not return without `time_limit`. Each independent block of a form now
  gets its own tangent (`DISCOPT_KERNEL_CONVEX_CUT_SPLIT`, default ON, `=0` restores the
  old cuts), and that model is certified at the root in about 3 s.
- **The Python spatial tree's infeasibility re-verify no longer crashes on a
  pool-extended node LP, and its recovered bound keeps the objective offset (#2660).**
  When `DISCOPT_INCREMENTAL_POOL_EXTEND` widened the node LP, the re-verify passed the
  unpadded objective to the equilibration and raised `ValueError: operands could not be
  broadcast` (reached from `debug=` and `node_callback` solves). The objective is now
  padded with zeros for the extension columns. The same path also dropped the
  relaxation's constant objective offset when equilibration recovered a feasible point,
  so a model with a negative constant in its objective could get a lower bound above the
  LP optimum; the offset is now added back. The issue's pooling model solves to 402.028
  in 13 nodes, as with the extension off.
- **The native kernel prices its seed and hook points at their published value (#2702,
  #2701).** The seed and the in-tree primal hook give the tree NLP points whose objective can
  be bought with a small residual, so the gap closed on a value the published point does not
  attain and the certificate was then withdrawn. On kall_circlesrectangles_c1r12 without
  `highspy` the pair missed the 1e-4 gap by 5e-9 relative; it now certifies. On the 74 corpus
  instances plus that one at 20 s, certified goes from 60 to 61 of 75 with `highspy` blocked
  and stays at 61 by default.
- **`estimate_parameters` retries a stalled Gauss-Newton fit with the exact Hessian (#2671,
  #2663).** With the default `gauss_newton="auto"`, a Langmuir-Hinshelwood fit with large
  residuals stopped at `iteration_limit` and raised. A fit that stops on an iteration limit or
  an error is now solved once more with the exact Hessian, and this one converges to
  10.67587131 in 3.8 s (0.13 s with `gauss_newton=False`). An explicit `gauss_newton=True` is
  not retried; its error now suggests `'auto'` or `False`.
- **`estimate.fisher` and second-order sensitivities no longer depend on units (#2748,
  #2741).** Both judged rank on an unscaled matrix, so a change of units could flip the answer.
  Fitting `y = k1*x + 1e-8*k2*x**2` in 1e-8 units reported a singular FIM; it now gives rank 2
  and the same standard errors as in plain units. An unidentified parameter now gets `nan` in
  the covariance instead of pseudo-inverse values (an uninformed one used to get variance 0).
  `sipopt.pounce_sensitivity(order=2)` no longer refuses a well-posed problem as a degenerate
  KKT point when a variable is scaled by 1e-8 or 1e8.
- **Four reporting fixes (#2672).** The MILP debugger showed every strong-branching child with
  the last child's box (#2664); solve warnings repeated at every solve even under `"once"`
  (#2665); early exits filled `bound` but left `root_bound`, `root_time` and `root_gap` as None
  (#2666); and the POUNCE pinned-bound retry cap read only the continuation's iteration log
  (#2667).
- **An OA or ECP run that ends on its budget reports the limit, not `error` (#2699, #2696).**
  When `solve_oa` or `solve_lp_nlp_bb` stopped before any candidate verified, `Model.solve`
  rejected the refused candidate they returned and reported `error` with an "unsound presolve
  mutation" alarm. It now withholds the point and reports `time_limit` or `iteration_limit`,
  keeping the bound: `nvs23` with ECP at `time_limit=5` went from `error` to `time_limit`.
- **The first `solver="bb"` solve in a process no longer dies on an import deadlock (#2763,
  #2757).** The solve thread and the LP dive thread could import the convexity package in
  opposite lock orders and raise `_DeadlockError` or `ImportError: ... partially initialized
  module`. The package now imports its submodules on first use. Two threads racing first
  imports crashed in 16 to 29 of 30 runs per pair and now in 0 of 60.
- **A linear-objective MILP no longer runs out of memory in the perspective pass (#2681,
  #2678).** The pass allocated a dense n x n objective Hessian, 9.1 GiB on a 34,940-variable
  flow MILP, which died with `_ArrayMemoryError`. It now reads the sparse matrix: 0.40 MiB at n
  = 35,000.
- **NLP branch and bound and GBD no longer build dense Jacobians of large sparse models (#2711,
  #2718, #2709).** The NLP-BB root-cut stage compared two dense Jacobians, 7.2 GiB on MINLPLib
  topopt-* (14,323 x 33,600), and `MemoryError` escaped `Model.solve`. Linear rows are now
  found on the sparse Jacobian, the stage declines above 2 GiB, and a per-node certificate LP
  that then ran past the limit (killed at 28 min) gets the time left:
  topopt-cantilever_60x40_50 returns `time_limit` at 601.6 s of 600 s with peak RSS 1.2 GiB
  (#2711). GBD's phase-1 NLP and recourse cut use sparse derivatives too (#2718).
- **Deep models no longer reserve a fixed 512 MiB stack (#2762).** The deep-recursion worker's
  stack is sized from the model's depth (1 KiB per node, 32 to 512 MiB), so `ulimit -v` no
  longer aborts a large LP and its peak address space on a 100k x 200 LP drops from 1.37 to
  0.83 GB on the default route. An FBBT check that segfaulted on a 160k-node bilinear chain now
  runs on that worker too.
- **`time_limit` holds on very large models (#2746, #2725, #2723).** At `time_limit=30`,
  watercontamination0202 and 0303 (about 10^5 columns and rows) returned at 35.7-37.0 s and now
  at 30.25-30.35 s: `verify_point` takes 0.34 s instead of 0.66-1.05 s, set-up scans stop at
  the deadline, time is kept back for the work after the search, and garbage collection per
  solve fell from 4.0-4.2 s to 0.8-1.0 s (#2746). pedigree_ex1058 ended 4-5 s past a 30 s limit
  inside the exact pure-MILP probe, which now stops at the deadline (the solve takes 30.07 s),
  and the LP dive ends 0.03-0.06 s after its deadline instead of 0.78-0.85 s (#2725).
- **Standalone heuristics return within `time_limit` plus 1 s (#2724, #2504).** A heuristic
  whose start NLP used the whole budget no longer starts and returns `time_limit`, and a
  `round_and_fix` round that is past the deadline after its screen stops there. With
  `time_limit=10` on watercontamination0202/0303, `integer_local_search` went from 11.17-11.35
  s to 10.40-10.84 s. `Model.solve`, which always passes a start, is unchanged.
- **The IIS exact reduction honours its deadline (#2661).** Two of its row rules re-summed the
  row for every entry, in exact arithmetic, and read the clock only between rows. On MIPcc27
  public model 13, which has a row with 103,249 entries, a 400 s engine run was still inside
  the reduction after 33 minutes; it now ends at 400 s, and the reduction stops at its 10 s
  cap.

### Known issues

- **MINLPLib `fo7` finds no feasible point in 40 s on Linux CI runners (#2881).** This
  started with #2797, which keeps exactly affine rows in the OA master (36 rows become 47).
  On the CI runners neither the tree nor the HiGHS primal phase finds a point on the larger
  master within the budget. On macOS a point is still found. No run returned a wrong bound.
  The slow-lane test checks the bound on every run and is marked expected-fail only when
  no point comes back.
- **The `maxmineig2` slow-lane tests miss their certificate on some CI runners.** Two of
  the four slow-lane runs for this release failed the same way: the feasibility pump finds
  0.395507, but the run ends with 0.395589 and an uncertified gap of 2.2e-4. The other two,
  and five bisect runs of the same tests, passed. The answer is never wrong; the certificate is withdrawn.

### Retracted

- **The 0.17.0 known issue "MINLPLib `oil2` certifies about 5x slower than in 0.16.0"
  was wrong, and has been removed from the 0.17.0 notes (#2648).** It rested on two
  120 s runs and a bisect that blamed the kernel tangent cuts (#2629), all from one
  session on one machine. The same solver code was rerun for #2655 on that machine in
  the release environment, in a fresh environment and on Linux: with the tangent cuts
  on, `oil2` certifies in 24-49 s at 33 nodes, even at 1-minute loads of 92-224. That
  is at or near 0.16.0's ~25 s, and no run came near 120 s. The cause of the original
  timing was not identified. #2655 also made the exact Farkas check that `oil2` spends
  its node time in cheaper, with node counts and bounds unchanged.

## [0.17.0] - 2026-12-19

### Added

- **Exact Boolean polynomial route by variable elimination (#2642).** Models whose only
  content is a polynomial objective over binaries (plus fixed variables and bounded
  continuous variables that enter multilinearly) are minimized over the Boolean cube by
  bucket elimination with exact integer arithmetic. The witness must pass `verify_point`
  before `optimal` is returned; anything out of scope, wider than 24 or over budget
  declines to the normal route. `DISCOPT_BOOLEAN_ELIMINATION` graduated default ON: on 95
  in-scope MINLPLib models at 60 s, certified went from 17 to 54 with 0 violations in
  524 checks (sporttournament14: time limit to 0.5 s). `=0` restores the old routing.
- **SCIP's locks heuristic, ported (#2643, contributes to #2492).** Binaries are fixed in
  lock order with Rust FBBT after each fixing, then a sub-NLP runs on the propagated box;
  it runs first in the heuristics-first phase and offers only verified points.
  `DISCOPT_HEUR_LOCKS` is default ON (panel: 0 problems in 155 checks, certified 61 = 61,
  points 77 to 78). Two related rules ship default OFF with their measurements in the
  flag audit: `DISCOPT_SUBNLP_DAG_REFUTE` and the exact signed-square FBBT rule
  `DISCOPT_FBBT_SIGNED_SQUARE` (#2595).

- **`estimate_parameters(method="trf")`, a trust-region least-squares route (#2618, #2619).**
  It solves the weighted fit with `scipy.optimize.least_squares(method="trf")` on the
  residuals and their exact Jacobian, with the parameter bounds as its box. It stops on step
  and chi-squared change, so it finishes fits whose residuals come from an adaptive ODE solve,
  where gradient noise keeps the interior-point KKT test from passing: on a noisy-Jacobian
  decay model the default route hit `iteration_limit` in 10.5 s, and TRF returned
  `local_optimal` in 0.6 s. The default `method="nlp"` is unchanged.
- **`estimate_parameters(compute_covariance=False)`, and less fixed cost per call (#2625,
  #2626).** The new option skips the post-fit Fisher step for refits that need only the
  optimum (profile likelihood, multistart, bootstrap); `fim` and `covariance` are then `nan`.
  discopt now turns on JAX's disk compile cache even when `jax` is imported first, and the
  Fisher step no longer compiles the responses twice. On a 4-parameter, 40-response
  `dm.custom` model, a `method="trf"` call went from 0.725 / 0.771 s to 0.060 / 0.136 s (two
  rounds), and a `method="nlp"` call from 0.983 / 0.933 s to 0.369 / 0.298 s.
- **Frustrated-cycle rows on the exact binary MILP route, as an opt-in (#2590, #2620).**
  `DISCOPT_MILP_CYCLE_ROWS=1` separates triangle and chordless 4-cycle inequalities over the
  pair-product columns of the exact `binary.multilinear` MILP reform before HiGHS solves it.
  It stays default OFF: graph-partition models ran 2.6-3.2x faster, but dense edgecross and
  chimera graphs ran 1.3-2.1x slower.
- **Two eps-free hull lowerings for GDP, as opt-ins (#2614, #2633).**
  `DISCOPT_HULL_HOMOGENIZE_CONVEX=1` gives a convex polynomial disjunct row the homogenized
  perspective, and `DISCOPT_HULL_LIFT_NONCONVEX=1` gives a nonconvex non-polynomial row a
  lifted perspective, in place of the `eps = 1e-8` perspective that leaves node LPs
  undecided. Both stay default OFF: the lift is harmful when two lifted disjuncts compete
  over one region (time limit at 30 s, against 13 nodes with it off), and the homogenized
  form without the lift loses #1858 seed 114.
- **Native-kernel decline reasons in the debug log (#2634).** When the native spatial kernel
  declines a model, the solver logs at debug level the check that refused it, for example
  `univariate root interval: exp p=0 t=[0, 2.5e+08]`. A new script,
  `discopt_benchmarks/scripts/gdp_attrib.py`, attributes a GDP solve's time to its phases and
  engines.
- **The in-process GAMS link prints the Python stack when a solve dies on a signal (#2582,
  #2592).** On SIGABRT, SIGSEGV, SIGBUS, SIGFPE or SIGILL, `faulthandler` prints every
  thread's stack to stderr, which shows which native library was running; the exit status is
  unchanged. This does not fix #2582's heap corruption, which could not be reproduced.

### Changed

- **`pounce-solver>=0.22` (core dependency and the `pounce` extra; was `>=0.21`).**
  POUNCE 0.22.0 is the current release, a release of fixes. Square systems whose
  equations are smaller than `tol` now solve instead of stopping with an error.
  `qp-ipm` reports an unbounded LP with a redundant equality row as unbounded. Two
  time-limit overruns are gone. Its one breaking change is in the `pounce-algorithm`
  Rust API (`square_system::FeasibilityTest`), which discopt does not use. The staged
  Pyodide wheel for the browser page (`crates/discopt-wasm/web/wheels/`) is POUNCE's
  own 0.22.0 build, copied from the `v0.22.0` tag. The MIPcc27 image pins
  `pounce-solver==0.22.0`.
- **Projected hull rows for big-M selector blocks, graduated default ON (#2588, #2594,
  #2597, #2598).** `DISCOPT_BIGM_HULL_CUTS` adds valid rows for the convex hull of each
  "pick one mode" block of binary selectors and big-M rows. Each right-hand side is proven in
  exact rational arithmetic, and only rows violated at the relaxation point are added. On a
  115-model panel, instances certified in every rep went from 76 to 90 and total wall from
  1422.2 to 1267.4 s. `DISCOPT_BIGM_HULL_CUTS=0` opts out.
- **Shared-service perspective cuts and the cutoff noise relaxation, graduated default ON
  (#2591, #2598, #2606).** `DISCOPT_SHARED_SERVICE_CUTS` adds per-mode perspective tangent
  cuts for `sssd`-type models. `DISCOPT_MILP_NOISE_RELAX_CUTOFF`, which the cuts depend on,
  relaxes a roundoff matrix entry over a validated seed's cutoff box where the #1296
  tiny-entry gate would withdraw the certificate. On 141 instances, certified went from 101 to
  112 and total wall from 1902 to 1668 s; all 9 `sssd` movers went from 0/3 to 3/3. `=0` opts
  out of either flag.
- **Tangent cuts of univariate atoms in the native spatial kernel, graduated default ON
  (#2629, #2630).** `DISCOPT_KERNEL_UNI_TANGENT_CUTS` adds tangents of `w = f(a.x + c)` at the
  node LP point, and undoes a round that does not raise the node bound. On 804 MINLPLib
  instances at 30 s, chakra, cvxnonsep_nsig40r and hhfair are newly solved and none is lost;
  kriging_peaks-full100 is 1.4x slower. `=0` opts out. New counters `tree/uni_cut_rounds` and
  `tree/uni_cuts_added`; `tree/cut_rounds` and `tree/cuts_added` count convex-form cuts only.
- **The GP route takes geometric programs whose positivity the rows imply, default ON
  (#2589, #2627).** `DISCOPT_GP_IMPLIED_POSITIVITY` proves positive lower bounds with FBBT
  and hands the GP route a copy carrying half of each proved bound; recentring (#1537) now
  leaves a GP-route model alone. prob07 went from a 4.6 % gap at 60 s to certified in 0.2 s.
  `DISCOPT_GP_IMPLIED_POSITIVITY=0` opts out.
- **`lp_dive` graduated default ON, and it now runs beside the heuristics-first phase
  (#2595, #2617).** `DISCOPT_HEUR_LP_DIVE` was a default-OFF opt-in in 0.16.0 and is now
  default ON after its section 5 panel (0 incorrect, certified 50 = 50); `=0` opts out. The
  dive runs concurrently on a clone (`DISCOPT_LP_DIVE_CONCURRENT`), presolves assignments
  before refuting them (`DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE`) and solves its completion NLP
  on a substituted model (`DISCOPT_LP_DIVE_REDUCED_NLP`), all default ON with `=0` opting
  out. On gastrans582 cool12 the completion model drops from 2186 to 492 columns.
- **Better first points from `oa_rounding` and the second heuristics pass (#2535, #2596,
  #2597).** `oa_rounding` starts its completion NLP from the L1 projection of its MILP point
  (`DISCOPT_OA_PROJECT_START`, default ON). The second heuristics-first pass runs the
  heuristics the first pass cut short or never started ahead of the rest
  (`DISCOPT_HEUR_FIRST_CUT_FIRST`, default ON), and a pump whose build the deadline cut now
  reports `time_limit`, so that pass retries it. Over 137 instances certified went from 60 to
  63, and routingdelay_bigm and heatexch_gen3 from 0/3 to 3/3. `=0` opts out of either flag.
- **Root FBBT runs before the primal phases (#2635).** A model that root FBBT refutes no
  longer pays for the early primal pass, the trivial points, heuristics first and the LP dive
  before infeasibility is proved: a GDP subproblem with `x**2 >= 4` on `x in [0, 1]` went
  from 7.04-7.20 s to 0.16-0.17 s. The check is capped at min(0.25 s, 1% of the limit).
  `DISCOPT_FBBT_BEFORE_HEURISTICS=0` opts out (default ON).
- **The GDP configuration dive no longer re-solves configurations (#1775, #2638).**
  `one_hot_config_dive` skips a configuration whose first start returned a point, and stops
  once every one-hot configuration is done. modprodnet big-M went from 3.24 s to 2.06 s; the
  other gdplib cells are unchanged. `DISCOPT_GDP_DIVE_MEMO=0` opts out (default ON).
- **A verified point of a constant objective is a certified optimum (#2579).** For `min c`,
  the first point `verify_point` accepts gets objective = bound = `c` and `gap_certified`,
  and a verified caller `initial_solution` ends the solve with no search. camcns, gancns and
  gastrans135, which hit the 30 s limit on 0.16.0, now certify, and korcns went from 14.0 s
  to 0.8 s. A verified caller point is also never dropped from the result.
- **Continuous models whose convexity check runs out of time take spatial B&B (#2600,
  #2604).** Such a model used to get one local NLP with no dual bound, so a shorter
  `time_limit` returned less than a longer one. Only an explicit `skip_convex_check=True`
  now takes the local NLP route. On six QPLIB instances at 20 s, each such run now has a
  finite bound (QPLIB_1931: bound -75.70, objective -55.709, the reference optimum).
- **Exact Farkas checks back off per node-LP structure (#2614, #2633).** The backoff for
  refused exact-Farkas checks now keeps 8 structures per thread, so a node LP and its retry
  no longer reset it. On #1858's seed-41 hull GDP tree: 97.5 s to 54.8 s, with the same 743
  nodes, objective and bound.
- **Gauss-Newton is the default Hessian for `estimate_parameters` (#2603, #2609, #2615).**
  `estimate_parameters` passes the new `Model.solve(gauss_newton="auto")`, which uses
  Gauss-Newton where it applies and logs at INFO where it declines; `solver_options=
  {"gauss_newton": False}` opts out. New `estimate_parameters(parameter_scale={name:
  magnitude})` maps onto POUNCE user scaling. On a black-box (`dm.custom`) Arrhenius fit the
  solve went from 8.42 s to 5.03 s, and `fisher()` from 180 s to about 2 s.
- **Less memory to build large NLP evaluators (#2293, #2569, #2575, #2577).** Two short-lived
  build tables are smaller, and on glibc the chunked build tapes each chunk as it goes. On
  #2293's reproducer (229,376 rows) the whole-build peak fell from 858-868 MiB to 744 MiB
  (nonlinear rows) and from 942 to 820 MiB (shared rows). macOS keeps trees by default unless
  `MallocLargeCache=0`; `DISCOPT_TAPE_BUILDER_TAPES=auto|1|0` overrides the choice.
- **On macOS, freed large Rust blocks go back to the OS (#2576, #2578).** The `_rust`
  extension serves each allocation of 1 MiB or more with its own `mmap` and unmaps it on
  free, since macOS `malloc` keeps freed large blocks in the footprint. On #2293's
  reproducer a macOS build now sits at about 861 MiB footprint, against 1.8 GiB before.
  Solves are unchanged, and Linux is not affected.

### Removed

- **`DISCOPT_OA_MASTER_ROW_SCALE` and the OA-master row scaling behind it (#2598, #2606).**
  The default-OFF flag was retired with its implementation. Made conditional on the hazard,
  it fired on 0 of 141 panel instances.

### Fixed

- **`mip_nlp_method="ecp"` reports an infeasible convex MIQCP as `infeasible`, not
  `error` (#2647).** When the outer-approximation loop ended without a verified point, it
  returned its best rejected candidate, even after the master problem had proved the
  model infeasible. The exit check then rejected that point again, and the result became
  `status="error"`. A proven-infeasible master now keeps its `infeasible` verdict, in
  `solve_oa` and in `solve_lp_nlp_bb`.
- **The Rust MILP engine's probing and clique code now stops at `time_limit`.** Probing,
  solution enumeration, clique extraction, clique merging and clique separation (ported
  from HiGHS) stopped only on work budgets, which are large on dense set partitioning: a
  200 x 20000 model ran 82 s on a 30 s limit in presolve, and the root round could run
  50 s past it. These loops, in presolve, the root separation and the search set-up, now
  check the deadline between items; a solve that finishes within its limit is unchanged.
- **A short `time_limit` no longer runs the Rust MILP engine past it.** The engine's first
  slice was floored at 0.5 s even when less time was left after the Python set-up, so a
  loaded machine overran the limit (a 100 x 2000 set-partitioning model at `time_limit=1`
  returned after 1.6 s on a contended core). The slice is now capped at the time left.
- **In-tree presolve ran on no node after root aggregation (#2581).** Root presolve's
  `aggregate` pass shrinks the repr it returns, and every later model-space consumer
  (in-tree presolve on the spatial and NLP-BB loops, root FBBT, C3 cutoff FBBT) then refused
  it. Those consumers now get the pre-presolve repr with the propagated bounds
  (`DISCOPT_NODE_SPACE_REPR=0` restores the old behaviour).
- **Farkas certificates now respect the feasibility tolerance.** A ray that proves a node
  LP empty only by less than 1e-8 is declined, and the node is re-solved on a box widened by
  that tolerance. maxmineig2, feasible only to ~1e-8, had its optimum fathomed by such a ray;
  it now certifies (`DISCOPT_FARKAS_ROBUST_MARGIN=0` restores the old check).
- **`deterministic=True` no longer depends on machine speed in the native kernel.** The
  kernel ran its pseudocost reliability pass only when ~512 more nodes fit in the time
  left on the wall clock, so a node-capped bound changed run to run (tspn10 at
  `max_nodes=300`: three bounds in three runs). Under `deterministic` the pass now always
  runs; `time_limit` still stops the search. Default solves are unchanged.
- **`pounce_options` (and the GAMS `discopt.opt` keys `tol` / `constr_viol_tol`) no
  longer move a solve off the native spatial kernel (#2584).** The kernel route has passed
  the caller's NLP options to every NLP it runs since #2421; the routing check predated
  that. A `constr_viol_tol` below 1e-6 now also holds the published point to it: a
  certified result whose point misses it is reported `feasible`, uncertified, with the
  measured excess in `solver_stats["certificate/requested_feasibility_excess"]`.
- **A POUNCE option POUNCE refuses now refuses the solve on every route (#2584).** On the
  Python spatial tree the refusal was swallowed by heuristic error handling and the solve
  returned `optimal` with the option dropped.
- **NLP options that keep a convexity-certified MINLP off the MIP-NLP route now say so
  (#2584).** That route runs its NLP subproblems at its own options, so `pounce_options`
  keeps such a model on NLP branch-and-bound (on `fac2`: uncertified in 4.5 s instead of
  certified in 1.6 s). This used to happen without a word.
- **A recentred model no longer skips the model-level certificate guards (#2281, #2573).**
  `min -x` with `x >= 999_000` integer and no upper bound was certified `optimal` at the
  invented default bound `x = 1e6`. The default-box, user big-M and conservative
  robust-counterpart guards now run on the recentred path too.
- **Row checks treat the +-1e20 open side of a one-sided row as no bound (#2571, #2574).** A
  row whose value passed 1e20 on its open side read as violated, so a feasible optimum was
  withheld with `status="error"` (`y - x**4 <= 0` at `x = 5e5` showed a violation of 6.2e22).
  Eleven checks now share one helper, `row_bound_excess`. The issue's model now certifies
  (objective -9.99999994, bound -10.0000000006) in 3 nodes.
- **A withdrawn incumbent keeps the limit the search stopped on (#2583, #2585).** When an
  exit-gate-refused incumbent was withdrawn just under `time_limit`, the status read
  `"unknown"` and GAMS got MODELSTAT 13 / SOLVESTAT 10 (solver failure). The status is now the
  route's limit, and GAMS gets 14 with solve status 3 (resource), 2 (iteration) or 8 (user
  interrupt).
- **The native kernel's incumbent pricer accepts a verified repaired point (#2580, #2587,
  #2629).** A point repaired to an excess of 2.5e-17 rather than exactly 0 was discarded, so
  the kernel fathomed against the unrepaired objective and publication then withdrew the
  certificate; the kernel now uses publication's rule, that the repaired point verifies. A
  point that misses a row by a little (1.1e-6 against 1e-6 on ex8_5_2) is now priced at its
  repaired point when no coordinate moves more than `1e-4 (1 + |x|)`, instead of falling to
  the Python tree.
- **The LP/NLP-BB early exit no longer certifies a bound the MILP master withdrew (#2591,
  #2598).** The #1296 tiny-entry gate withdrew an unscalable master's certificate, but the
  search's check-ins still reported the tree's bound, and the route's early exit certified on
  it. With shared-service cuts on, `sssd18-08persp` was certified at 833428.92 against the
  known optimum 832795.59.
- **`max_nodes` is honoured on the convex auto-route, and a dense multiplier fit no longer
  hangs (#2588, #2594).** An explicit `max_nodes` now declines the #1059 auto-route to
  `lp_nlp_bb` (`rsyn0805m` at `max_nodes=5`: 238 nodes before, 7 after). SciPy
  `lsq_linear(method="trf")` could loop forever on a rank-deficient fit in dual recovery;
  dense fits now use `bvls`.
- **`estimate_parameters(initial_guess=...)` now reaches the solver (#2601, #2605).** The
  guess went only to `create_model`, so every fit started from the default point. Guessed
  parameter values now go to `solve(initial_solution=...)`, clamped with a warning when out
  of bounds. Fitting `y = sin(k)` from guesses 0.2 / 3.0 / 6.2 now gives k = 0 / pi / 2 pi
  instead of 0 / 0 / 0.
- **Sensitivities, `fisher()` and `estimate_parameters` handle `dm.custom`, `dm.external`
  and every intrinsic (#2602, #2607, #2608).** The post-solve response Jacobian crashed with
  `TypeError: Unhandled expression type: CustomCall`, and it lacked atan, sinh, erf, sigmoid
  and a dozen more. The parametric compiler now builds the NLP compiler's tape, so both
  lower the same nodes, and a shape-`(1,)` parameter stays an array as on the NLP path.
- **An unconverged convex-NLP point that the verifier rejects is no longer returned as
  `feasible` (#2622, #2624).** A convex model infeasible by about 1e-5 to 1e-4 came back
  `feasible` with POUNCE's least-infeasible iterate. Such a point must now pass
  `verify_point`, or the solve goes on to spatial B&B, which proves infeasibility; AMP's
  convex shortcut continues into its own loop instead of returning `error`. Over 11 margins,
  verifier-rejected `feasible` results went from 7 to 0.
- **GP routes report a valid bound, and fall through when they do not certify (#2589, #2627,
  #2639).** `solve_gp` reported the interior-point objective as its bound, which on prob07
  (154990.234083) sat above a verified feasible point (154990.229402); it now reports the log
  solve's dual bound, and `solve_gp_minlp` prunes on it. An uncertified automatic GP result
  now falls through to the other routes: nemhaus certifies in 0.26-0.27 s on the convex-QP
  route. A GP objective built with `sum()` is now recognised as a GP.
- **A standalone heuristic call's `time_limit` now bounds its node FBBT and NLPs (#2504,
  #2628).** A `discopt.heuristics` function called outside a solve ran those passes
  unbounded: `integer_local_search` on watercontamination0202 at `time_limit=10` took 47.8 s,
  and now 10.6 s. Calls made inside a solve are unchanged.
- **HiGHS refusals and a HiGHS segfault on the pump's projection MILP no longer end the
  solve (#2631, #2632, #2633).** The point-only MILP entry used by primal heuristics now
  returns an error result on a HiGHS row refusal or on a row whose integer/continuous
  coefficient ratio would crash HiGHS's MIP presolve scaling, and the pump re-solves on the
  Rust engine. gdplib `gdp_col` under the hull lowering raised `ValueError`, and `syngas`
  hull killed the process with SIGSEGV; `syngas` hull now certifies 4669.023507773668. The
  bound-publishing `solve_milp` still raises.
- **`lp_dive` works on GDP models and on array variables (#2633, #2635).** On a model with
  declared disjunctions it raised `AttributeError`; it now dives on the big-M lowering and
  verifies the point on the declared model. On a model with an array variable it raised
  `ValueError: propagate_box: lb/ub must have N entries`.

### Known issues

- **`maxmineig2` certifies in about 19 s instead of 2.5 s (#2649).** The sound root OBBT
  box introduced by #2593 sends the feasibility pump to a worse starting basin. Under
  load the 60 s slow-lane test `test_maxmineig2_is_certified_at_its_optimum` can miss
  its certificate, so it is marked expected-fail when uncertified. Its soundness checks
  (no bound above the optimum, no incumbent below it) still run every time.
- **A separable convex objective in many variables may never be proved optimal on the
  native spatial kernel (#2651).** On a 100-variable sum of squares with one `sin` row the
  kernel finds the optimum at once, but its lower bound stalls about 2% below it, so a
  solve without `time_limit` does not return with `nlp_solver="pounce"` or `"ipm"`.
  The answer is never wrong. 0.16.0 behaves the same. `DISCOPT_NATIVE_SPATIAL_KERNEL=0`
  certifies it in under 2 s. `tutorial_solver_selection.ipynb` keeps its earlier saved
  outputs until the fix.
- **Two time-budget monotonicity tests can fail on a slow runner (#2566).**
  `test_finder_entry_share_stops_the_throughput_collapse` and
  `test_incumbent_quality_is_monotone_in_time_limit[legacy]` in the on-demand slow lane
  count `heatexch_gen2` nodes inside 5 s and 10 s wall-clock budgets. On the release CI
  runner the 10 s solve reached 3 nodes against 7, with or without the entry-share cap.
  An interleaved rerun of 0.17.0 and of a passing pre-release commit on a dev machine
  showed no collapse (10 s always explored more nodes than 5 s). The new locks heuristic
  costs about 0.5 s per solve. These tests check speed, not answers. Each is to be
  rebuilt on a work budget instead of a wall clock.

The first two are the only instances of the 1,610 MINLPLib models that 0.16.0 certifies and
0.17.0 does not, confirmed in two interleaved reruns. Release panel at 30 s: 0.17.0
certifies 801 (0.16.0: 727, SCIP 10.0: 827), with 0 wrong answers and all 1,487
returned incumbents verified.

## [0.16.0] - 2026-12-13

### Added

- **RENS primal heuristic, and three more inputs to the early primal pass (#2516, closes
  #2493).** New `discopt.heuristics.rens`, on by default (`heuristics={"rens": False}` or
  `DISCOPT_HEUR_RENS=0` turns it off). The #2471 early primal pass also gains an exact
  linearization of binary-product rows, the model's declared start, and a last-resort HiGHS
  MILP. Node-NLP retries now share the node budget (wallfix 33.6 s to 30.1 s). First points on
  arki0011, crudeoil_lee2_09, telecomsp_metro and gabriel02; points on the population went
  from 65 to 81.

- **New first-point heuristics and phase schedules (#2534, contributes to #2491).** New
  heuristics `nl_dive` (a Rust nonlinear fix-and-propagate dive, `heuristics.nl_dive`),
  `feasibility_nlp`, `oa_rounding` and `lp_dive`. The heuristics-first phase gains class
  schedules, a stop at the first feasible completion, a second pass for heuristics the first
  pass starved, and a repaired shared start. New FBBT rules: backward propagation through
  `abs` (`MathFunc::Abs`) and `x*x` treated as a square. Flags, all with `=0` opting out:
  - graduated default ON on §5 panels: `DISCOPT_HEUR_NL_DIVE`, `DISCOPT_HEUR_FEASIBILITY_NLP`,
    `DISCOPT_EXACT_CONSTANT_ABS`, `DISCOPT_FBBT_FUNC_ABS_BACKWARD`, `DISCOPT_FBBT_SQUARE_MUL`,
    and together (panel p17) `DISCOPT_HEUR_FIRST_COMPLETION`, `DISCOPT_HEUR_FIRST_EXTEND`,
    `DISCOPT_NLP_START_REPAIR`, `DISCOPT_HEUR_OA_ROUNDING`, `DISCOPT_FEASIBILITY_NLP_POLISH`;
  - added default ON: `DISCOPT_HEUR_FIRST_LINEAR_ROWS`, `DISCOPT_NL_DIVE_LBFGS_FIRST`;
  - added as an opt-in (`=1`): `DISCOPT_RECENTRE_SELECTIVE`. It was default ON on `main`
    and was turned off for the release because it broke #1153's budget-monotonicity gate
    on heatexch_gen2: at 20 s, 824551 with the flag on against the best known 635839 off.
    With the flag off, the first points it found on deb9, primary and
    watercontamination0303 are not found;
  - `DISCOPT_HEUR_LP_DIVE` stays default OFF, a documented opt-in (it pays off only above
    30 s).

  Points on the 31 target instances went from 14 to 16, and from 92 to 97 overall; certified
  60 to 60. A tightening of `verify_point` made on the branch was retracted and reverted;
  `verify_point` is unchanged (§147.17).

- **Revised LP feasibility pump and undercover from an LP reference (#2496, contributes to
  #2492).** All graduated default ON on §5 panels, `=0` opting out:
  - `DISCOPT_LP_PUMP_CYCLE_LOOP`: SCIP `heur_feaspump.c`'s pumping loop, independently
    implemented (sub-NLP only on an integral projection, 3-cycle detection, perturbation every
    100 rounds, a 100-round stall limit). Standalone pump at 30 s on 32 instances: 11 to 24
    verified points.
  - `DISCOPT_HEUR_FIRST_LP_PUMP` (default `1`): the pump runs early in the #2469
    heuristics-first phase instead of only in the native kernel seed.
  - `DISCOPT_UNDERCOVER_LP_REF`: undercover fixes its cover at an LP solution over the linear
    rows first, fixing in bisected blocks. New keyword
    `heuristics.undercover(lp_reference="first"|"only"|"off")`. Panel: points 77 to 83, none
    lost, certified 60 to 60.
  - `DISCOPT_UNDERCOVER_SUBSTITUTE`: undercover reads its cover from a copy with free columns
    defined on short linear equalities substituted out; it acts only when such a column
    exists. Panel: points 83 to 86 (all three nd_netgen instances).
  - `DISCOPT_HEUR_START_ITERATE`: a heuristic whose NLP relaxation stopped on a time or
    iteration limit starts from the clipped last iterate instead of the box midpoint.

  New read-only Rust binding `PyModelRepr.fbbt_from(lb, ub, ...)`. Of #2492's 33 instances,
  18 now get a verified point at 30 s (1 on 0.15.0); the issue stays open.

- **Exact pure-MILP route for binary-polynomial models (#2495, closes #2487).**
  `_exact_binary_multilinear_milp` is now asked before the convex auto-route, which steps
  aside when it returns a pure MILP (`DISCOPT_CONVEX_ROUTE_EXACT_MILP_FIRST`, default ON).
  Also: one-sided Fortet rows (`DISCOPT_BML_ONE_SIDED_FORTET`, default ON); a new
  `discrete.finite_domain` transformation registered in `transformations.py`; tangent rows of
  certified-convex nonlinear rows added to the MILP (`DISCOPT_BML_CONVEX_TANGENT_ROWS`,
  default ON); an exact-quadratic curvature proof in the relaxation's DCP check
  (`DISCOPT_DCP_EXACT_QUADRATIC`, default ON, bound-neutral on its panel); all `=0` opt out.
  New keywords `solve_milp(max_improving_sols=)` (Rust `MilpOptions::max_improving_sols`, a
  port of HiGHS's `mip_max_improving_sols`; 0 means no limit) and
  `extract_quadratic_support(max_support=)`. Over 1454 checks, 0 problems; incumbents 252 to
  258 and certified 103 to 108. `tls4` and `pedigree_ex485_2` now certify.

- **Opt-in solver components, default OFF (see each PR for the measurement):**
  - `DISCOPT_PRESOLVE_APPLY=1` (#2553): SCIP-style linear aggregations applied to the solved
    model (`presolve/substitute.rs`; THIRD_PARTY_NOTICES entry added). Panel: certified 118
    to 121, with ann_fermentation_exp lost.
  - `DISCOPT_HIGHS_ROOT_REDCOST` and `DISCOPT_HIGHS_RESTART_INCUMBENT` (#2532, contributes to
    #2531): HiGHS's root reduced-cost heuristic (measured harmful, kept as a documented
    opt-in) and restart-incumbent handling.
  - `DISCOPT_MILP_SYM_SEEDED` (#2540, contributes to #2531): a seeded MILP search under the
    restart flag keeps the in-tree symmetry methods. Default path unchanged.
  - `DISCOPT_KERNEL_OPEN_FACTORS` (#2537).
  - `DISCOPT_HEUR_FIRST_PRESTART_RERUN` (#2554): rerun the pre-start LP pump in the second
    pass (mpbp_21 0/3 to 3/3).

### Changed

- **`pounce-solver>=0.21` (core dependency and the `pounce` extra; was `>=0.20`).**
  POUNCE 0.21.0 is the current release. It now refuses three option values that it used
  to accept and then silently replace (`nlp_scaling_method=equilibration-based`,
  `alpha_for_y=acceptor`, `fixed_variable_treatment=make_constraint`). discopt passes
  none of them. The staged Pyodide wheel for the browser page
  (`crates/discopt-wasm/web/wheels/`) is POUNCE's own 0.21.0 build, copied from the
  `v0.21.0` tag. The MIPcc27 image pins `pounce-solver==0.21.0`.

- **Spatial branching scores `exp`/`log`/`sqrt` terms (#2560).** The #1978 gap-scored rule
  now also measures the secant gap of `exp`, `log` and `sqrt` of an affine function of one
  column (`DISCOPT_SPATIAL_SCORE_UNIVARIATE`, default ON, `=0` restores the products-only
  score). Branching only: no bound or cut moves. Panels at 30 s: default route 138 -> 138
  certified on 198 instances; with `DISCOPT_PRESOLVE_APPLY=1`, 119 -> 120 on 264
  (ann_fermentation_exp), no loss.

- **Linear MILPs with `lazy_constraints` run on the LP branch-and-cut (#2513, #2514).** A
  linear MILP whose only callback is `lazy_constraints` now goes to
  `solve_milp_with_lazy_cuts` instead of the spatial tree (`DISCOPT_MILP_LAZY_NATIVE`,
  default ON, `=0` opts out). On this route the callback context's `best_bound` and `gap`
  are `None`. A point the lazy callback vetoes is repaired with a sub-MIP
  (`DISCOPT_MILP_LAZY_REPAIR`, default ON, `=0` opts out; new `milp_lazy/*` stats). FrontierOR
  orienteering: medium from no solution to prize 1041, large 61 to 128.

- **Worklist root probing is the default (#2510, closes #2507).** `DISCOPT_PROBE_WORKLIST`
  graduated default ON (`=0` restores the sweep). Probing time fell 79-89%; the GIL is
  released during root presolve; new probe stats. Panel: solved 170 to 171.

- **OA node cut cap scales with the model (#2515, SP-4).** `DISCOPT_OA_NODE_CUT_CAP_SCALE`,
  default ON (`=0` restores the flat cap): the cap is `max(500, 8·n_objects)`. New stats
  `oa/node_cut_objects` and `oa/node_cut_cap`. Newly solved: squfl020-040 and squfl025-025.

- **Heuristics-first is skipped on a provably convex model (#2517, contributes to #2490).**
  `DISCOPT_HEUR_FIRST_CONVEX_SKIP`, graduated default ON, `=0` opts out. A verified point
  inside a certified gap is now adopted when its evaluated objective is better, and the
  #2471 seed is offered to certified results too. Panel: points 200 to 204, certified 62 to
  62.

- **Exit-gate fallback keeps a verified result (#2548).** `DISCOPT_EXIT_VERIFIED_FALLBACK`,
  default ON, `=0` opts out; see Fixed.

- **The native kernel applies the #1869 separable objective floor (#2537).** On the default
  route under `DISCOPT_SEPARABLE_POLY_BOUND` (already default ON) whenever an original
  column is open. ex8_1_4 certifies in 43 nodes.

- **Faster set-up on the perspective/facility-location class (#2528).** Bound-neutral:
  `classify_fractional_epigraph_constraint` stops at the third variable object and a
  `_generic_has_a_row` pre-check is added. Set-up is 2.2 s faster on average (rewrite 8.1 s
  to 1.0 s on emfl100_5_5).

- **Bound-neutral HiGHS-path speedups (#2532).** Presolve aggregator calls from about 15 ms
  to 0.9 ms; pre-root heuristics, the pump and symmetry detection are skipped once past the
  deadline.

- **`DISCOPT_KERNEL_BLF_HOLD` is now a per-solve spec key (#2552).** It was cached
  process-wide in a Rust `OnceLock` and leaked between solves. Kernel bindings
  (`solve_spatial_tree_py`, `propagate_spec_py`, `solve_spatial_node_py`, `SpatialNodeLp`)
  take a new keyword `monomial_hold_big`, default `True`.

- **The #2432 master-point phase asks for the first improving point (#2495).** After a
  budget-stopped round, later rounds stop at the first improving point instead of doubling
  the node budget; the tree after the phase folds vetoed rows instead of restarting. Acts
  only when the #2470 HiGHS primal phase is off (no `highspy`, or `deterministic=True`).

### Removed

- **Three default-OFF lazy-master flags and their code (#2521):**
  `DISCOPT_MILP_LAZY_HIGHS_SEARCH`, `DISCOPT_MILP_LAZY_HIGHS_PRIMAL` (with its `_SHARE` and
  `_AT` companions) and `DISCOPT_MILP_LAZY_ROW_AGE`. Setting them now has no effect.
- Flags added and retired before release, never shipped: `DISCOPT_PROBE_MAX_USELESS`
  (#2510), `DISCOPT_HEUR_FIRST_SEED_SKIP` (#2517), `DISCOPT_KERNEL_KEEP_UNSEEDED` (#2536).

### Fixed

- **False optimum from `solver="amp"` (#2541, closes #2539).** Certified -1159.77 against a
  true -1731.21. Rust MILP dual-fix probing used HiGHS's tolerant redundancy test, fixed the
  row's columns and kept the row; the test is now exact (`<= 0.0`), a deliberate divergence
  from HiGHS. The Farkas verifiers also zeroed reduced costs within 1e-7·|y| toward finite
  bounds, so a feasible box could be proved empty; fixed with `farkas_column_term`. Fuzz:
  1,211 masters, 0 mismatches.

- **False dual bounds from three MILP presolve rules (#2544, #2539 class).** Column
  stuffing, forcing rows and domination implied-bound fixing fixed a column on a
  tolerance-only argument while keeping the limiting row; all three are now exact (fuzz: 18
  false dual bounds to 0). The Farkas zero band toward infinite bounds is now the
  dot-product rounding floor, with one retry that zeroes noise multipliers. This retracts
  #2541's statement that column stuffing is bound-safe. MIPLIB-38: certified 70/76 in both
  arms. New `discopt_benchmarks/scripts/presolve_exactness_fuzz.py`.

- **False `infeasible` from root FBBT (#2542, closes #2538).** Models with a point that
  `verify_point` accepts were certified infeasible, because backward propagation used the
  exact rhs while the emptiness test allowed `FEAS_TOL`. Suspect results are now
  re-derived against rows widened by `FEAS_TOL` (`fbbt.rs`, `probe_worklist.rs`,
  `fbbt_fp.rs`, plus a `fbbt_fp` re-queue bug). 300/300 random models certify optimal.

- **False optimum from `solver="mip-nlp"` on integer-free models (#2551, closes #2550).** A
  non-optimal local NLP exit was certified optimal with bound equal to the objective (e.g.
  -18.512 against a true -19.723), across oa/ecp/goa/lp_nlp_bb/SHOT. These now use
  `_convex_nlp_certificate` (unscaled KKT plus a rigorous tangent bound) and publish that
  bound.

- **False certificate in the default batched lazy OA master (#2521, closes #2494).**
  -412 certified against a true -380 on a two-knapsack: node rounding and the dive checked
  only the original rows, not folded lazy rows. A folded or staged lazy or node row now
  overrules the separator's accept. New counters `LazyFoldedRowScreened`, `LazyRequeue`,
  `LazyRequeueCapHit`, `lazy_overruled_callback` and `callback_stats["lazy_overruled"]`.

- **Exit-gate refusal discarded a proof or a verified incumbent (#2548).** ex7_3_6 returned
  `unknown` after a root infeasibility proof and now certifies `infeasible`;
  sepasequ_convent lost its verified point and now returns `feasible` 491.499.

- **Box clip discarded points the exit gate accepts (#2523).** Clipping a point about
  1e-12 outside its bounds (the #2483 funnel and the #1537 E repair) moved columns and lost
  the point; maxmineig2 now certifies at 0.395507.

- **Crashes and hangs on unbounded integer columns (#2555).** `integer_local_search`
  (`OverflowError`), `nl_dive` (`ValueError`, or an infinite loop holding the GIL under
  `deterministic=True`), `integer_box_search`, AMP's integer rounding and fixed-bound
  builders, and warm-start `_repair_discrete`.

- **Heuristic crashes and a lost optimum (#2536).** `recentre` freed a fixed binary
  (carton9 returned `status="error"`, discarding a valid optimum; no unsound bound);
  `undercover._value_choices` raised `OverflowError` on an open integer bound.
  `lp_feasibility_pump` now declines on SOS, logical, indicator and disjunctive constraints
  instead of raising `AttributeError` (#2526).

- **`RecursionError` on deep expressions (#2517, #2496).** `repr`/`str`,
  `Model.summary()`, `to_gams`, `to_lp` and `to_mps` no longer raise on deep expressions,
  and the heuristics-first phase now runs with deep-recursion headroom (pedigree_ex1058).

- **Time-limit overruns.**
  - MILP post-solve work stops at the deadline (#2509). A time-limited MIP can now return
    `constraint_duals=None`; `wall_time` covers the whole solve. Overrun from +8.4 s to about
    +0.8 s (HiGHS) and from +5.2 s to about +0.3 s (Rust).
  - LP engine retries and cleanup re-solves are skipped past the LP deadline (#2511).
  - The #2483 box projection uses `post_solve_evaluator`: overrun +3 s to +0.24 s (#2524).
  - The postsolve repair LP gets a grace of `min(2% of time_limit, 1 s)`, fixing a 1.93e-6
    row violation on mik-250-20-75-3 (#2543).
  - The #1537-E incumbent repair takes a deadline (waterno2_12: 39.2 s to 30.8 s on a 30 s
    limit); the MILP driver's postsolve repair LP honours the solve deadline; the
    relaxation builder's RLT passes poll `abort_deadline` for every caller (#2496).
  - MILP symmetry detection stops at the caller's deadline (#2495).
  - `time_limit`'s clock starts before `Model.solve`'s decorators run (#2570). It used to
    start in the body, so the decorators' work fell outside the budget and the #844
    no-incumbent fallback's grant ended past the caller's limit: 1.16 and 1.39 ms past
    6 s on CI's coverage lane. Merged after the rest of this section was written.

- **Objective reconciliation and the #2483 box projection skipped N-D variables (#2508,
  closes #2506).** Affected every DAE model.

- **A HiGHS restart dropped the bound proved before it (#2532).** mik-250-20-75-5
  returned bound `None`; the restart now keeps `restart_bound`.

- **The verified early primal seed is adopted over a worse route incumbent on an
  uncertified result (#2518, contributes to #2471).**

- **Browser page: certificates raised on 32-bit `intp` (#2558).** The vectorized
  `verify_point` (#2534) passed int64 counts to `np.repeat`; on wasm32 (Pyodide) that cast
  fails, so every browser solve was reported uncertified or failed. Never in a release.
- **Python reverse-AD FBBT treats `x * x` as `x ** 2` (#2559).** Matches the Rust rule
  graduated in #2491 (`DISCOPT_FBBT_SQUARE_MUL`, `=0` opts out) on the opt-in
  `presolve_reverse_ad` route; `x * x <= 4` on `[-3, 3]` now tightens to `[-2, 2]` there too.
- **Docs, tests and benchmark tooling.** SCIP-parity plan and its recorded experiments,
  including falsified ones: #2512 (plan), #2519 (SP-7/8/9 falsified, `kernel_decline_scan`
  fixes), #2525 (SP-10), #2529 (SP-11), #2546 (phase 1, §149), #2547 (phase 2, §150;
  `DISCOPT_KERNEL_SEED_WIDE_STALL` never shipped), #2549 (phase 4;
  `DISCOPT_KERNEL_ROOT_MILP_CUTS` reverted, never shipped). Test-only: #2520, #2530
  (closes #2527). Benchmark scripts: `scip_parity_panel.py` (#2533),
  `scip_parity_scoreboard.py` (#2545).

### Known issues

- **On slower CPUs, MINLPLib `heatexch_gen2` can return a worse incumbent at a 10 s
  time limit than at 5 s (#2566).** The heuristics added to the pre-search phase in
  this release (#2517, #2534) take about 1.2 s there and find nothing on this
  instance. Round-and-fix therefore starts later and does not reach its first
  improvement within 10 s, while a 5 s solve goes on to the tree and finds a better
  point. Measured on CI: the 5/10/20 s ladder was non-monotone in 12 of 15 repeats
  on AMD EPYC 9V74, EPYC 7763 and Xeon 8573C runners, and monotone in 9 of 9 on
  EPYC 9V45 and locally on Apple silicon. Every returned point is feasible, and no
  bound or certificate is wrong. The slow-lane gate
  `test_incumbent_quality_is_monotone_in_time_limit[legacy]` fails when it lands on
  an affected runner.

## [0.15.0] - 2026-12-09

### Added

- **Cheap root primal pass before setup (#2471), default ON after its §5 panel
  (`heuristics={"early_primal": False}` / `DISCOPT_HEUR_EARLY_PRIMAL=off` opt out).** On 273
  corpus instances at 30 s it gave 145 instead of 88 instances an incumbent (57 gained, 0
  lost), kept 60 certified, cut the median time to first incumbent from 1.47 s to 0.72 s,
  and moved solve wall by +0.13 s (sd 1.67); `docs/dev/minlp-primal-heuristics-plan.md`.
  Re-run on the merged head over the 181 instances with no point at 30 s: 11 to 61 with an
  incumbent (51 gained, 1 lost, gabriel01, whose tree find depends on timing in both arms).
  `Model.solve` runs trivial and lock points, Feasibility Jump, and two new Rust
  fix-and-propagate dives over the model's linear rows (clique and shift-and-propagate,
  `_rust.fix_and_propagate_rows`, written from Berthold and Hendel 2015 over the HiGHS
  `Domain` port), each polished by a sub-NLP, before the setup phases, in `min(5 s, 10% of
  the limit)`. A point that `verify_point` accepts seeds the native kernel, is injected at
  the end of the Python tree's root, and is adopted (never over an infeasibility proof or a
  certificate) when the route returns no incumbent. It does not run under
  `deterministic=True`, since its sub-NLP polish is wall-budgeted (#912), and declines on
  a model the solve classifies as LP, QP or MILP. Also standalone
  as `discopt.heuristics.early_primal`.

- **`linear_rounding` primal heuristic (#2469).** Rounds a reference point onto the
  model's linear rows with a node-capped MILP (the integer point nearest it), then
  fixes those integers in a sub-NLP. Rounding column by column broke assignment and
  cardinality rows, so the sub-NLP was refuted before solving on most MINLPLib
  instances that still had no point. Standalone as `discopt.heuristics.linear_rounding`;
  in a solve it runs second in the heuristics-first phase, which now gives each
  heuristic a capped share of its budget and respects `heuristics={...}`. Panel (254
  instances, 30 s): points 149 -> 160 (20 gained, 9 lost), certified 60 -> 60.
  `heuristics={"linear_rounding": False}` or `DISCOPT_HEUR_LINEAR_ROUNDING=0` opts out.

- **Primal heuristics run first (#2469).** Before presolve and the relaxation build,
  `Model.solve` now runs the standalone heuristics (subnlp, the nonconvex pump,
  undercover, round-and-fix) on the model as stated, under at most 30% of the time
  limit (10 s cap), and stops at the first point `verify_point` accepts. The point
  seeds the native kernel's incumbent and is reported when the solve ends on a limit
  with none, or uncertified with a worse one; the bound is unchanged. Skipped for LP
  and MILP. On the in-repo corpus plus the 181 MINLPLib instances where a 30 s solve
  found no point and SCIP 10 does: points 100 -> 148 (32 -> 81 on those 181),
  certified 60 -> 60, measured before main's #2471 pass merged in.
  `DISCOPT_HEUR_FIRST=0` opts out. It runs after the #2471 pass and only when that
  pass found no point. It is skipped for:
  - QP classes and `deterministic=True`;
  - an `initial_solution`, a warm start, or callbacks.

  The point is adopted through #1440's verified-incumbent path, which refuses a point
  that crosses a proved bound. On the merged tree (same 254 instances): points
  148 -> 176 (34 gained, 6 lost), certified 60 -> 60, 79 -> 107 on the 181.

- **The native spatial kernel takes univariate atoms, their compositions, powers and
  `sqrt` (#2420).** `exp`, `log`, `entropy` (`dm.xlogx`), `tanh`, `sin` and `cos` of an
  affine form, including forms over lifted columns (`sin(x - x*y)`), and integer powers
  (`|p| <= 64`) and `sqrt` of affine forms are kernel terms whose envelope rows are
  regenerated per node box in Rust, instead of declining the model to the Python tree.
  A split picked on such a term's output moves to its argument. Two flags, both default
  ON on their section 5 panels: `DISCOPT_KERNEL_UNIVARIATE_ATOMS` (120 instances,
  certified 77 -> 84, none lost) and `DISCOPT_KERNEL_COMPOSED_ATOMS` (17 changed
  instances, certified 10 -> 14 per rep, none lost, wall 231.5 -> 118.8 s per rep).
  Measurements in `docs/dev/flag-retirement-audit.md`. Merged with #2421, which built
  the same `UniTerm` in parallel: both flags are retired as entry points, and the atoms
  are `DISCOPT_KERNEL_LINFORM_UNI` terms (`=0` opts out). The split-through rule is
  `DISCOPT_KERNEL_UNI_BRANCH_THROUGH` (default ON, `=0` opts out). **If you set
  `DISCOPT_KERNEL_UNIVARIATE_ATOMS=0` or `DISCOPT_KERNEL_COMPOSED_ATOMS=0`, they are now
  ignored; use `DISCOPT_KERNEL_LINFORM_UNI=0`.**

- **New public API: scipy-style `linprog`, `milp`, `qp` and `minimize`, plus
  `discopt.np` (#2392).** `discopt.optimize` mirrors the `scipy.optimize` signatures,
  builds a `Model` and solves it with `Model.solve()`, so changing an import gets the
  global, certified answer. Results subclass scipy's `OptimizeResult` and add `bound`,
  `gap`, `gap_certified`, `discopt_status`, `model` and `solve_result`. `minimize`
  traces `fun` and constraint functions once into the model (`integrality=` makes it a
  MINLP); a scipy local method name gives one uncertified local solve from `x0`, and
  `blackbox=True` takes user `jac`/`hess` and returns no certificate. `x0` is not a warm
  start for the global search unless `use_x0=True`: on `scipy.optimize.rosen` the start
  `[0.5, 0.5]` took 12,921 nodes / 47 s against 2,117 nodes / 1.6 s without it.
  `presolve=False`, unknown options, `tol` and `callback` are refused, not ignored.
  `discopt.np` is a numpy namespace whose functions build expressions when given one,
  and `TracingError` names the fix when a traced function uses numpy ufuncs, `math` or
  value branches. All of these resolve lazily, so `import discopt` does not import
  `scipy.optimize`. New tutorial `docs/notebooks/tutorial_scipy_api.ipynb`.

- **`discopt.estimate.fisher` and bound-aware estimation statistics (#2368, closes
  #2367).** `fisher(result, parameters, responses, sigma, hessian=...)` returns the
  Jacobian, sensitivities, FIM, covariance, standard errors, active bounds, reduced
  gradient and rank, with `hessian="gauss-newton"` or `"observed"`; it is sparse and
  needs no JAX (0.36 s at 229,380 rows). `estimate_parameters` uses it and takes
  `hessian=`; `EstimationResult` gains `active_bounds` and `information`. **Behaviour
  change:** a parameter on a bound, including a `fixed_parameters` entry, now gets a
  `nan` standard error.

- **Pinned-bound reporting and retry for POUNCE NLPs (#2369, #2378, closes #2366).**
  `SolveResult.pinned_bounds` reports variables an NLP solve left pinned at a bound, and
  an unconverged `solver="pounce"` NLP raises a `UserWarning` naming them. When the
  solve stalls on such a bound, it retries once with the bound opened by a relative slab
  of 1e-8 (route label `pounce:nlp [#2366 bound-slab retry: <vars>]`);
  `DISCOPT_POUNCE_PINNED_RETRY=0` turns the retry off. The `skip_convex_check` local-NLP
  arm reports too. On the issue's case E the solve goes from `iteration_limit` (48 s) to
  `local_optimal` 223.58690464 (51.7 s), and case D from `local_limit` to
  `local_optimal` (77.0 s). The docs recommend `lb=-1e-8` over an exact 0.

- **Solve-free structural sweep in the MILP IIS engine (#2333).** Between filter phases
  and on the final answer, `compute_iis` drops the integrality and bounds of columns no
  kept row touches, rows that hold over the column boxes, and rows a monotone
  (pure-literal) column can always satisfy. Every step is an exact argument on the
  current subsystem, so the answer stays infeasible and its certificates stay valid. On
  the MIPcc27 instances dijle and dingo, with 600 s per instance, the answers shrink from
  3961 to 2785 and from 3768 to 2197 elements, both passing the competition checker.

  `MilpIIS.n_swept` counts the dropped elements; `DISCOPT_IIS_SWEEP=0` turns the sweep
  off.
- **MILP IIS engine: implied binaries, an exact lattice gate, certificate repair and
  integrality relaxation (#2331, #2339).** `_lift_implied_binaries` lets the CDCL
  candidate stage run when continuous columns act as binaries: on neos-1461051 the
  answer goes from 3979 elements on main to 335 (checker PASS, 164 s; Gurobi's reference
  is 3238). The new `_iis_lattice.py` replaces the mod-2 test with an exact integer
  Farkas test (it arms on enlight4, enlight11 and neos-807454). `_polish` gains
  forced-violation certificate repair and an add-one move, and anytime answers get an
  integrality-relaxation filter with 90% of `total_time_limit`; opt-outs are
  `DISCOPT_IIS_CERT_REPAIR=0`, `DISCOPT_IIS_ADD_ONE=0` and `DISCOPT_IIS_RELAX_INT=0`. On
  the smallset, minimal answers go from 42 to 47 of 49 decided: enlight11 122 to 96,
  dingo 2197 (114 certified) to 1867 (all certified), neos-807454 65 to 41,
  hexgrid_03_052 308 to 159.
- **MILP IIS block-master oracle and closing pass, five flags default ON (#2348).** The
  new `_iis_blocks.py` adds a block-master oracle and a closing pass under
  `DISCOPT_IIS_BLOCK_MASTER`, `DISCOPT_IIS_ORBIT_QX`, `DISCOPT_IIS_BLOCK_CONFINED`,
  `DISCOPT_IIS_IMPLIED_INT` and `DISCOPT_IIS_CLOSE`, **all default ON**, each with an
  `=0` opt-out; `DISCOPT_IIS_BLOCK_LEX=1` is an opt-in. no-ip-65059 and no-ip-64999 get
  certified 513-element IISs with minimality proven (176.5 s and 165.9 s), where before
  no subsystem was confirmed inside the limit. 44 of 50 smallset pairs are
  byte-identical and no ON answer is larger. The flags missed their kill criterion
  (they arm on only one held-out model family) and graduated anyway: the rule is
  structural, keyed to no name or size, and byte-neutral where it does not arm.
- **MIPcc27 portfolio: polish every answer, timing, and partial answers (#2374, #2380,
  #2385).** Every distinct complete portfolio answer is polished (with a re-hold move and
  pass-2 integrality), the fast wait gets a budget floor capped at 300 s, CIB-n joins the
  default portfolio, and mipcc records `proven_irreducible` and `n_uncertified`. On
  gate8, 50 of 50 pass the checker, 48 are proven minimal, and 9 answers shrink with
  none larger (for example jjliu_clique 279 to 255, sumineq 276 to 225, neos-942886 45
  to 37); against Gurobi, 49 are at or below its size and 1 above (stein45inf 225 vs
  213). `MilpIIS.timing` and per-member `t_done` report when each stage finished, and the
  mipcc log line prints them. `collect_partials=True` signals running members to hand
  over partial answers (30 s wait, 60 s polish); it is off in the library and on in the
  entry (`mipcc.COLLECT_PARTIALS`, `MIPCC_COLLECT_PARTIALS=0` opts out). dingo at 3600 s
  goes from 1891 to 1867, the Gurobi reference size.
- **MIPcc27 container image (#2372).** `docker/mipcc27/` holds the `Dockerfile`,
  `build.sh`, `README.md` and `constraints.txt`, with an allow-list `.dockerignore` at
  the root. `DISCOPT_COMMIT` is a required build argument and `--version` prints it.
  `mipcc.write_atomic` now writes the solution file with mode 0644 (was 0600).
- **Rust MILP engine: symmetry handling, default OFF (#2341, #2361).**
  `DISCOPT_MILP_SYM_LEX` adds lex rows over verified symmetries; `DISCOPT_MILP_ORBITOPE`,
  `DISCOPT_MILP_SYM_DYNAMIC`, `DISCOPT_MILP_SYM_ORBITAL` and `DISCOPT_MILP_ORBITOPAL` add
  orbitopes, dynamic orbit handling, orbital fixing and orbitopal fixing. All are default
  OFF. The orbital and orbitopal code is derived from SCIP 10.0.2 (Apache-2.0); the
  license is in `THIRD_PARTY_NOTICES.md`. #2361 supersedes #2342-#2345. With
  `DISCOPT_MILP_SYM_LEX` and conflict analysis both on, no-ip-65059 is certified
  infeasible in 270.8 s and 12,730 nodes; with neither it hits the 300 s limit.
- **Collocation mesh error estimates and refinement (#2365, #2370).**
  `DAEBuilder.error_estimate(result)` (also on a collocation `MOLBuilder`) evaluates the
  defect `x_p' - f(t, x_p, z_p, u)` of each state's collocation polynomial between the
  nodes, using the solved value of every variable the RHS reads, and reports the
  per-element, per-state estimate `h_i * max |defect|`, the worst element, and every
  point where the polynomial leaves the state bounds while the nodes stay inside. A
  `MeshAdequacyWarning` fires when an element is out of tolerance.
  `MeshErrorEstimate.refined_boundaries()` splits the flagged elements and keeps every
  existing boundary; `discopt.dae.refine_mesh(build, mesh, ...)` loops build, solve,
  estimate, refine, warm-starting each round from the previous polynomials
  (`warm_start_from`). On the issue's pulsed CO-oxidation fit (32 uniform elements,
  coverage bound -1e-8: `local_optimal` at objective 2,444,086 with 6 of 10 rates at a
  bound), `refine_mesh` reaches an adequate 49-element mesh in 4 rounds, at objective
  223.58 with no rate at a bound. Against a 779-element reference solve, the estimate was
  at or above the true error on every element of the 32- and 39-element meshes, by 10 to
  70x on this stiff system, so it can flag elements that are already within tolerance.

- **`discopt.heuristics`: a public module of standalone primal heuristics, with
  per-heuristic switches and attribution (#2443, contributes to #2441).** Each function
  takes `(model, *, start=None, incumbent=None, time_limit=None, deterministic=False,
  seed=0, **options)` and returns a `HeuristicResult` whose `x` is keyed by `Variable`
  (usable as `Model.solve(initial_solution=)`) and whose point has passed
  `verify_point`. `Model.solve(heuristics={key: True | False | "auto"})`,
  `SolverTuning.heur_<key>` and `DISCOPT_HEUR_<KEY>` switch each one; an unknown key or
  value raises, and `stream=True` refuses the two per-thread MILP switches.
  `solver_stats["heuristics"]` reports per-heuristic `calls`, `wall`, `found`,
  `offered`, `rejected`, `improvements`, plus `incumbent_source` and
  `time_to_first_feasible`. No solve's search changes: on the 74 in-repo instances,
  63 of the 64 that finish inside the limits are identical in status, nodes, objective
  and `gap_certified`.

- **Two new primal heuristics in the native kernel's seed stage, both default ON:
  linear-shift repair and Undercover (#2447, #2449, contribute to #2441).**
  `linear_shift_repair` snaps integers and then shifts columns that enter rows affinely
  to close violated rows (SCIP's `proposeFeasibleSolution` idea, written independently);
  a partial repair becomes the start point of the seed's sub-NLPs. `undercover`
  (Berthold and Gleixner 2014) fixes a minimum cover that makes every row affine,
  solves the resulting MILP and polishes with a sub-NLP. Both only offer points to the
  verified-incumbent gate. Standalone as `discopt.heuristics.linear_shift_repair` and
  `discopt.heuristics.undercover`. Undercover panel (122 instances, 30 s): certified 60
  ON vs 59 OFF (tspn10 gained, none lost). Opt out with
  `heuristics={"linear_shift_repair": False}` / `DISCOPT_HEUR_LINEAR_SHIFT_REPAIR=0` and
  `heuristics={"undercover": False}` / `DISCOPT_HEUR_UNDERCOVER=0`.

- **The native spatial kernel takes the square of a multi-column affine form (#2419).**
  `(a·x + c)**2`, such as a squared distance `(x0 - x2)**2`, is now a kernel term with
  per-box envelope rows, instead of declining the whole model to the Python tree. This
  admits the kall_* packing family, du-opt, du-opt5, fac3, st_e02 and spectra2.
  Default ON after its §5 panel (127 instances, 30 s): certified **73 -> 77**, none
  lost. `DISCOPT_KERNEL_LINFORM_SQUARE=0` restores the decline.

- **The native spatial kernel takes `sqrt` reaching 0, monomials of pinned variables,
  and model rows on a multi-column square (#2429, closes #2423).** Three more decline
  classes become kernel terms, each behind a flag graduated default ON on one bundle
  panel: `DISCOPT_KERNEL_SQRT_ZERO` (the vertical tangent at `t = 0` becomes a vacuous
  row), `DISCOPT_KERNEL_PINNED_MONOMIAL` and `DISCOPT_KERNEL_SQUARE_ROWS`; `=0` on each
  restores the decline. Panel (91 instances, 20 s): certified 67 -> 71 (hs62,
  kriging_peaks-full010/020/030).

- **Nonconvex feasibility pump, default ON; `feasibility_pump` is renamed `round_and_fix`
  (#2453, closes #2456, #2441 item 3).** The pump of D'Ambrosio, Frangioni, Liberti and
  Lodi (2010) alternates an NLP projection (POUNCE) and a MILP projection over the
  McCormick relaxation (Rust MILP engine), and runs in the native kernel's seed after
  Undercover. Public as `discopt.heuristics.nonconvex_pump` (with `PumpStats.trace`);
  `heuristics={"nonconvex_pump": False}` / `DISCOPT_HEUR_NONCONVEX_PUMP=0` opts out. On its
  section 5 panel (122 instances, 30 s): certification 1 gained (tspn10), none lost;
  incumbents 8 gained, none lost. **Rename: the old heuristic never projected, so
  `feasibility_pump` is now `round_and_fix` everywhere (function, `discopt.heuristics`,
  the `heuristics=` key, `DISCOPT_HEUR_ROUND_AND_FIX`). The old names still work but raise
  a `DeprecationWarning`; update calls and keys now.**

- **NLP diving, MPEC and constraint-consensus multistart heuristics, all default ON
  (#2468, #2466, #2465, #2441 items 4-6).** Ports of SCIP 10.0.2 `heur_nlpdiving.c`,
  `heur_mpec.c` and `heur_multistart.c` (Apache-2.0, in `THIRD_PARTY_NOTICES.md`), public
  as `discopt.heuristics.nlp_diving`, `.mpec` and `.consensus_multistart`. NLP diving runs
  in the native kernel's seed after the LP pump; MPEC (binary MINLPs) after it; consensus
  multistart on pure-continuous models ahead of `continuous_multistart`, which still runs.
  Each is cert-clean and neutral on its panel and graduated because SCIP runs it by
  default (section 5 bar 2(a)); NLP diving improved the incumbent on 3 of the 44 instances
  where it ran. Opt out with `heuristics={"nlp_diving" | "mpec" | "consensus_multistart":
  False}` or `DISCOPT_HEUR_NLP_DIVING=0` / `DISCOPT_HEUR_MPEC=0` /
  `DISCOPT_HEUR_CONSENSUS_MULTISTART=0`.

- **Large-neighbourhood search: GINS and ALNS default ON, DINS and crossover available
  (#2475, closes #2441).** Ports of SCIP 10.0.2 `heur_dins.c`, `heur_gins.c`,
  `heur_crossover.c`, `heur_alns.c` and its bandits (Apache-2.0). Public as
  `discopt.heuristics.dins`, `.gins`, `.crossover` and `.alns`; in a solve, `gins` and
  `alns` run once an incumbent exists, in the native kernel (a new Rust LNS hook) and the
  Python tree, at most 2 s per call. `dins` is an opt-in (`DISCOPT_HEUR_DINS=1`);
  crossover has no in-solve key. `heuristics={"gins": False}` / `DISCOPT_HEUR_GINS=0` and
  the same for `alns` opt out. Closing measurement for the #2441 roadmap, on the #2431
  49-instance set at 30 s: a feasible point on 10/49 with every #2441 key off, 17/49 by
  default, none lost.

### Changed

- **Third-party attribution completed, and the license files ship as license files
  (#2478).** The HiGHS-derived parts of the in-house simplex (`dual.rs`, `primal.rs`,
  `hfactor_lu.rs`) and the SCIP-derived dual-proof analysis (`bnb/dual_proof.rs`) now carry
  provenance headers and `THIRD_PARTY_NOTICES.md` entries; `test_third_party_notices.py`
  keeps that complete. The wheel no longer installs `LICENSE`, `THIRD_PARTY_NOTICES.md`,
  the Cargo files and the Rust sources loose into `site-packages/`: those entries are
  sdist-only, and the license files are `[project] license-files` in `.dist-info/licenses/`.
  No code was ported from a copyleft source.

- **A solve that runs out of time with no point now reports a verified trivial one
  (#2469).** `Model.solve` checks the zero, lower-bound and upper-bound points
  (#2436's trivial heuristic) during its prework, with the same verification every
  incumbent gets, and reports the best as status `feasible` when the solve ends on a
  time, node or iteration limit with no point of its own. The bound is left as the
  solve proved it, `gap_certified` stays False, and an `infeasible` or `error` result
  is never overridden; it runs after the #844 fallback, so that fallback still gets
  its turn. Before, #2436 tried these points only at the native kernel's root, which
  setup did not reach in 30 s on most of the no-point set. Panel over the in-repo
  corpus plus the 181 no-point MINLPLib instances at 30 s: points 79 -> 94,
  certified 60 -> 60, no incumbent failed feasibility. `DISCOPT_TRIVIAL_PRIMAL_EARLY=0`,
  `DISCOPT_TRIVIAL_PRIMAL=0` and `heuristics={"trivial": False}` switch it off.

- **Less of the time limit goes to setup before search starts (#2469).** The Rust
  root presolve stops when a sweep changes nothing: a fixing of an already-fixed
  variable no longer counts as progress (carton9 ran 16 sweeps, now 2),
  probing seeds each probe from the box instead of cloning the model, the redundancy
  pass compares only rows with equal sorted left-hand sides (faclay75 41.4 s -> 7.5 s
  at a 7.5 s budget), FBBT builds the reduction-count table once per call instead of
  once per row and pass (elec200 11.4 s -> 0.2 s), and aggregation answers its
  occurrence checks from one index per scan. On 125 setup-bound MINLPLib instances at
  a 7.5 s presolve budget the total presolve wall fell from 999 s to 590 s; 121 had
  hit the budget, now 56; no returned box is looser. The #1981 sign LP ranges in the
  bilinear-equality rule are memoized per model (gabriel09: 76 ranges, 17.7 s ->
  29, 6.5 s) and, new and default ON, stop after 10 consecutive ranges that decide
  no sign (`DISCOPT_FBBT_SIGN_LP_USELESS_LIMIT`, `=0` opts out): waste 20.3 s -> 0.3
  s, waterno2_24 27.2 s -> 2.9 s; a bound where there was none on crudeoil_li05,
  gabriel09, waste and waterno2_24. On the 181 instances #2469 lists without a point
  at 30 s (measured before the sign-LP limit), points found 11 -> 15 and searches
  started 68 -> 73.

- **The native kernel's relaxation build is faster (#2469).** The cold build keeps its
  LP rows in a native buffer and builds each product's four McCormick rows in Rust,
  through the same core the kernel regenerates them with per node; the interval
  bounds of a product of plain variables are computed directly instead of by
  reconstructing and walking the expression; the 0-d `Interval` product runs on
  Python floats; and `canonicalize` interns `x_i * x_j` directly and merges terms by
  node identity. Each change leaves the relaxation and the canonical form bit for
  bit unchanged (hash-checked on the in-repo corpus). Kernel-mode build, before the
  series against after, two interleaved runs each at load below 1:
  maxcsp-ehi-85-297-12 20.1/21.2 s -> 10.0/9.8 s, faclay60 24.2/26.5 -> 14.2/16.0 s,
  celar6-sub0 12.8/13.4 -> 6.5/6.7 s, autocorr_bern50-50 9.1/9.8 -> 4.5/4.6 s,
  eg_int_s 13.2/12.6 -> 9.8/11.2 s.
  A shared setup budget for the optional pre-search passes (#2469 item 2) was built
  behind a flag and measured: 2 of 181 no-point instances gained a point and 2 lost
  one, against a kill bar of about 20, so it was removed.

- **Kernel route defaults outside the #2420 flags.** These apply to every model the
  native spatial kernel takes, and `DISCOPT_KERNEL_LINFORM_UNI=0` does not undo them:
  - An explicit `nlp_solver="ipopt"` (or `"cyipopt"`) or a non-empty `pounce_options`
    now routes the solve to the Python tree, with the #1615 warning naming the option.
    The kernel's in-tree NLP always ran POUNCE with default options, so these requests
    were dropped without a word; the Python tree honours both, and is slower.
  - The reported objective is `f(x)` at the incumbent rather than the kernel's
    relaxation reading of it (they differed by about 6e-14). The certificate is
    re-checked on the final objective/bound pair.

- **Default LU factorization is now a Rust port of HiGHS 1.15.1 `HFactor` (#2406).**
  `DISCOPT_LU_ENGINE` defaults to `hfactor`; `DISCOPT_LU_ENGINE=feral` restores the
  previous factorization. The build, FTRAN/BTRAN and Forrest-Tomlin update replay
  bit-exact against HiGHS (120 builds, 4,608 solves, 5,760 updates, 0 differences), and
  per-pivot cost on piperout-d27 falls from 1.26 ms to about 0.26 ms. A failed solve is
  retried on feral and kept only if it passes the same audits. The same PR graduates
  `DISCOPT_LP_PRIMAL_DUAL_CLEANUP_WIDE` to default ON (the #2236 dual clean-up now also
  runs behind the warm and dense primal entries: 117 rescues instead of 51; `=0` opts
  out), adds a simplest-point candidate on tight node boxes (`solver._simplest_in_box`),
  and adds `DISCOPT_LP_DUAL_DSE=choose` and `DISCOPT_LP_DUAL_DSE_EXACT_START`
  (default OFF here; #2413 graduates both, see Changed). Panel on 120 MIPLIB 2017 instances at 20 s: 0 violations, certified 13 to
  15, total wall 2121 to 2092 s; the MINLP corpus is cert-clean, certified 114 = 114.
  Provenance is in the file headers and `THIRD_PARTY_NOTICES.md` (MIT).

- **Rust MILP engine: conflict analysis and the clique domain graduate to default ON
  (#2341, #2347, #2349, #2350).** `DISCOPT_MILP_CONFLICT` (conflict analysis, the HiGHS
  cut pool and `generateConflict` cuts) and `DISCOPT_MILP_CLIQUE_DOMAIN` (clique table
  and probing implications in the search domain, presolve probing, node
  `separateImpliedBounds`) are **now default ON**; `=0` opts out of each. LP dual proofs
  skip rows whose needed side is infinite, as HiGHS's `storeDualInfProof` does; before,
  47% of c513's LP-infeasible nodes produced no proof. c513 goes from uncertified at
  225,093 nodes in 120 s to certified infeasible at 27,824 nodes (HiGHS: 7,249). Joint
  panel: nodes -22% at a 2,000-node cap (6,341 to 4,944) and -20% at 5,000 (8,719 to
  6,987), with 0 dual-bound losses. These act in discopt's Rust MILP engine; under the
  default `DISCOPT_LP_ENGINE=auto`, pure-MILP models go to HiGHS.

- **Rust MILP engine: HiGHS root probing default ON, and HiGHS-config LP members on in
  the MILP engine (#2360, #2364).** `DISCOPT_HIGHS_SEPA_ROOT_PROBE` **graduates to
  default ON** (`=0` opts out): 0 bounds above the oracle on its panel, node SGM ratio
  1.089 (0.991 without MIPLIB 2122). `DISCOPT_HIGHS_SEARCH_SEPA` and
  `DISCOPT_HIGHS_NODE_ITER_LIMIT` are added default OFF, and a warm-only cost-perturbation
  clean-up is always on. #2360 supersedes #2351. `DISCOPT_LP_DUAL_PHASE1` and
  `DISCOPT_LP_DUAL_ITER_LIMIT_EXIT` are now on in the MILP engine (off elsewhere unless
  `DISCOPT_HIGHS_CONFIG=1`; `=0` opts out): neos17 goes from feasible at 900 s with
  12.48M phase-1 pivots to optimal in 107 s with 700k. At defaults, 163 of 180 panel rows
  are identical and the 17 that change have 0 status or certificate changes. Rust MILP
  engine only.

- **Termwise convexity proofs, default ON (#2390, closes #2388).** The new
  `_relax/convexity/termwise.py` proves, in exact rational arithmetic, the curvature of
  rational-log, entropy, log-of-product and CES blocks the composition rules left
  UNKNOWN. Proofs hold on a box tightened by FBBT over the linear rows relaxed by
  `1e-4 * max(1, |b|)`; once a termwise proof is used, the convex-NLP certificate and the
  OA cut generators refuse tangents anchored outside that box (skip reason
  `anchor_outside_proof_region`). The LP sign premises behind `_refine_sign` now use the
  same row slack on every model, which can only drop a strict sign. Gate
  `DISCOPT_TERMWISE_CONVEXITY`, **graduated default ON**; `=0` restores the old
  classifier. chem, arki0019 and arki0020 go from uncertified at 60 s to optimal in 0.2,
  1.6 and 7.1 s, and arki0021 in 16-27 s; certified on the 82-row panel 57 to 61, 0
  bounds past an oracle.

- **Perspective (`*persp`) class: cone rewrites, sparse OA rows, support-cut fix
  (#2391, contributes to #2387).** Rotated-cone rows `sum w_i a_i^2 + c <= k*y*z` become
  `sqrt((4/k) q + (y - z)^2) <= y + z` (squfl010-080persp: 800 of 800 cones, was 617).
  Generic quadratic-cone detection (`_relax/quadratic_cone.py`, `DISCOPT_QUAD_CONE_DETECT`,
  **default ON**) reduces an unproven quadratic row to signed squares in exact arithmetic
  and rewrites it only under an exact sign certificate, and only if the whole model then
  classifies convex; it runs only for `solver=None`, `"bb"` or `"mip-nlp"`. Panel: 0
  violations over 96 oracle checks, certified 5 to 12, wall 3,106.5 to 2,726.1 s
  (ndcc16persp lost its incumbent on the ON arm). OA rows come from the CSR Jacobian
  instead of a dense `(m, n)` matrix (312 MB on squfl030-100persp), bit-identical on
  34,750 rows. `DISCOPT_OA_SUPPORT_INTEGER_SLICE` (**default ON**) skips support-point
  rows whose nonlinear part holds an integer column; its first panel was retracted, and
  the "+2 certified" still awaits a re-run. Also fixes: a vetoed integral node now
  branches on an unfixed integer column instead of being fathomed, and a native
  `gdp_method` no longer sends a convex model onto the MIP-NLP route that refuses it.

- **Presolve singleton elimination and the convex OA route are faster (#2408, #2409,
  contribute to #2387).** `presolve/leaf_occurrence.rs` keeps a per-leaf occurrence index
  so `eliminate` and `factorable_elim` walk each body once and pick exactly the leaf the
  old scan picked (318 of 318 calls identical over 106 instances). Over those calls,
  `eliminate` goes from 41.4 s to 0.03 s, `factorable_elim` from 28.5 s to 0.03 s, and
  full presolve from 149 s to 9.7 s; squfl030-150persp's presolve from 51.5 s to 1.15 s.
  The LP/NLP-BB lazy path judges OA cuts on their nonzeros (`_sparse_row_exceeds`, with a
  dense re-test inside the rounding margin; new `OACutGenerationReport.nonzeros`), with
  objective, bound and 18 nodes identical on squfl030-150persp. The NLP-BB root-cut
  stage, node safe bounds, node waves and in-tree presolve now stop at the caller's
  deadline: a 60 s solve that returned at 71.7 s returns at 60.2 s.

- **GDP: the disjunct-configuration wave runs before the root node (#2405, closes
  #2399).** `DISCOPT_GDP_CONFIG_PREROOT` (**graduated default ON**; `=0` restores the
  old schedule) runs the configuration wave without the dive once before the spatial
  search, seeded from `initial_solution` or the box midpoint. On the issue's Pyomo.DAE
  lyophilization GDP, a 30 s solve goes from `time_limit` with no incumbent to 24537.24;
  the 662-column variant goes from no incumbent and no bound at 120 s to 24523.01.
  Panel: 0 incorrect, certified 59 = 59, GDP wall SGM 28.61 to 28.98 s, and the 3 GDP
  incumbents that moved all improved.

- **Pure-MILP HiGHS route: presolve rule 14 back on (#2338, closes #2335).** The
  pure-MILP route now turns off only presolve rule 13 (`MILP_PRESOLVE_RULE_OFF`); the
  `milp_highs` masters keep rule 14 off as `MASTER_PRESOLVE_RULE_OFF`.
  `ROW_FORM_MIN_HIGHS` is removed. The #1733 re-derivation is no longer capped at the
  equality yardstick: the route had published -38.1894295 where the LP gives
  -38.1894279. Panel: 846 solves, 0 incorrect.

- **MIPcc27 entry: evidence-based portfolio wait (#2381).** Once the first member
  completes at time t, the wait floor ends at `t + max(10t, 60)` s
  (`_iis_milp.PORTFOLIO_FLOOR_EXITS`, `grace_floor_exit`). The entry defaults to
  `mipcc.PORTFOLIO_WAIT="evidence"`; `MIPCC_PORTFOLIO_WAIT=fast` restores the full floor,
  and the library default is unchanged. Replayed over 208 runs, waits total 16654 s
  against 27409 s; a live A/B on 20 instances kept every size and cut wall from 6264 s
  to 4003 s (kedron 300.4 to 63.5 s).

- **`pounce-solver>=0.20` (core dependency and the `pounce` extra; was `>=0.19`;
  #2412).** 0.20.0 ships `pounce.examples/flash_results_v3.schema.json`, the

  `pounce-flash-results/3` contract the #2395 flash artifact is validated against.
  Every install now has it, so validating that artifact no longer needs POUNCE `main`.
  The staged Pyodide wheel for the browser page (`crates/discopt-wasm/web/wheels/`) is
  POUNCE's own 0.20.0 build, copied from the `v0.20.0` tag. The MIPcc27 image pins
  `pounce-solver==0.20.0`.
  0.20.0 renames `NlProblem.jacobian_structure()`/`hessian_structure()` to
  `jacobianstructure()`/`hessianstructure()` with no aliases. discopt accepts both since
  #2397; **discopt 0.14.0 does not**, and with `pounce-solver` 0.20 its POUNCE NLP paths
  raise `AttributeError` (the browser page's QP, MIQP, NLP and MINLP examples did, on the
  0.14.0 wheel). Upgrade to 0.15.0, or pin `pounce-solver<0.20` with 0.14.0.
- **Gate-1 flash artifact is `pounce-flash-results/3` with the cold arm inside (#2411,
  closes #2395).** Every record carries `start` (`"pounce"` or `null`), and
  `cold_arm(...)` builds the `comparison.cold` block that `augment_pounce_artifact(...,
  cold=)` emits. A POUNCE without the v3 schema raises `FileNotFoundError` instead of
  falling back to v2. `COLD_ARM_SCHEMA`, `cold_arm_artifact` and
  `validate_cold_arm_artifact` are removed, and the runner's `--cold` is now a flag.
- **Two-pass integrality phase in the MILP IIS engine (#2336).** With bounds as
  elements, the integrality filter first relaxes columns jointly (integrality plus both
  bounds), starting with every general-integer column in one probe, and only then tries
  integrality alone, batched, on the columns that refused. Every probe in the first pass
  can only shrink the counted size, so an answer cut off by the time limit is smaller.
  On MIPcc27's dijle at 600 s the answer goes from 2785 to 2401 elements (the reference
  is 2402); dives goes from 7152 to 7127 and dingo stays at 2197, all passing the
  competition checker. `DISCOPT_IIS_INT_TWO_PASS=0` restores the single pass.
- **The highspy floor is now `highspy>=1.16` (was `>=1.11,!=1.12.0`; #2332, #2334).**
  1.11.0-1.15.1 return `kInfeasible` with presolve off on feasible MILPs (#2332), and
  1.12-1.15 also cycle in MIP presolve on the #1667 hand-off (#1671); 1.16.0 fixes both.
  The sparsify re-measure on 1.16 (#2335) is the #2338 entry above. CI's HiGHS-version
  lane now runs 1.16.0 and the latest release.

- **Dual simplex pricing now defaults to dual steepest edge (#2413).**
  `DISCOPT_LP_DUAL_DSE` defaults to `choose` (DSE with HiGHS's switch to Devex) and
  `DISCOPT_LP_DUAL_DSE_EXACT_START` to on; both were added default OFF by #2406 earlier
  in this release. This changes the pivot path, not any bound, of every in-house
  simplex solve, including the MINLP per-node LPs, so node counts can differ from
  0.14. `DISCOPT_LP_DUAL_DSE=0` restores Devex. Graduation panel (74 instances, 60 s):
  certified 59 = 59, total wall 1146 -> 1133 s. `DISCOPT_LP_DUAL_DSE_CARRY` (weight
  reuse across solves) is added default OFF: it made solves nondeterministic.

- **The convex route's lazy OA master is priced with Devex (#2416, closes #2415).**
  Under the new DSE default the in-house LP/NLP-BB master picked different optimal
  vertices and solved more fixed NLPs. `DISCOPT_OA_MASTER_DUAL_PRICING` (default
  `devex`; `default` follows `DISCOPT_LP_DUAL_DSE`) sets the master's pricing; an
  unknown value is refused. On the 22 in-repo instances that route to `lp_nlp_bb`:
  fixed NLPs per rep 335 -> 303, certified 44 = 44.

- **The convex LP/NLP-BB route finds first incumbents and keeps its bound (#2444,
  closes #2432).** A tree with no incumbent after 1,000 nodes now solves its master as
  a plain MILP, separates that point and restarts (`DISCOPT_LP_NLP_BB_MASTER_PRIMAL`,
  default ON). The route claims its proven bound so the #1059 merge keeps it
  (`DISCOPT_LP_NLP_BB_CLAIM_BOUND`, default ON; `fo9` reported 6.672 instead of about
  0), and the #1066 guard judges the route by the #2013 bound-stall test
  (`DISCOPT_CONVEX_ROUTE_SINGLE_TREE_TREND`, default ON). Each has an `=0` opt-out. On
  the 27 MINLPLib instances where the route found no point in 30 s: 0 -> 18 with a
  verified point, 0 wrong.

- **Native-kernel node LPs: presolve, NS dual repair, Devex warm starts and sign-flip
  symmetry, all default ON (#2446, contributes to #2430).**
  `DISCOPT_KERNEL_PRESOLVE` (with compaction; includes a kernel domain-edge fix),
  `DISCOPT_KERNEL_NS_REPAIR`, `DISCOPT_KERNEL_DEVEX_WARM` and
  `DISCOPT_KERNEL_SIGN_SYMMETRY` (detects and exactly verifies sign-flip generators,
  then bounds one column per generator at 0) each have an `=0` opt-out. Sign symmetry
  fires on 12 of the 61 kernel-routed MINLPLib instances with a symmetric box; its
  panel (146 instances, 30 s): 116 -> 116 certified, SGM wall 0.996. orth_d3m6_pl
  bound at 60 s: 0.0211 -> 0.0847.

- **The native kernel's root probe and capped trial share one budget slice (#2435,
  closes #2431).** On an integer model with no verified seed, the Python tree it hands
  off to used to get about a quarter of the time limit. The probe and trial now run
  inside half of what is left, and the seed's `subnlp` FBBT refutation is bounded by
  its own budget. FBBT's linear-row range LPs (`poles._LinearRows`) run on discopt's
  Rust simplex instead of `scipy.optimize.linprog`. On #2431's 49 MINLPLib instances
  at 30 s: 1/49 -> 6/49 find a point; the corpus panel stays 62/62 certified.

- **In-house MILP presolve substitutes doubleton equations before aggregating
  (#2434, closes #2433).** This is HiGHS's order; the old order could rescale a budget
  row so that only exact lattice points were reachable, and RENS sub-MIPs proved their
  boxes empty. Same reductions, new order; `DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST=0`
  restores the old order. `portfol_roundlot` on the OA route with the in-house master:
  34.64 s -> 4.09 s (mean of 6), now 1.4x the HiGHS master instead of 11.9x.

- **Pure-LP route on the Rust engine: cold dual, LP presolve and cheaper pivots
  (#2425, contributes to #1953).** Graduated default ON, each with an `=0` opt-out:
  `DISCOPT_LP_STD_COLD_DUAL` (dual from the slack basis on the equilibrated LP),
  `DISCOPT_LP_PRESOLVE` (new LP presolve with dual and basis postsolve, five rules),
  `DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`, `DISCOPT_LP_DUAL_REFRESH_AT_REFACTOR` and
  `DISCOPT_LP_COLD_DUAL_REPAIR` (#2427: a deadline-free cold primal is capped at 2,000
  pivots, then diverted to the cold dual with an NS dual repair; hda root 25.8 s ->
  2.6 s). These apply where the Rust engine solves the LP (`DISCOPT_LP_ENGINE=rust`, no
  `highspy`, or the HiGHS-error fallback). Cold dual on 50 LPs at 60 s: decided
  47 -> 49.

- **Rust MILP engine: HiGHS restart, presolve and search ports (#2448, closes #2231,
  #2452, #2454).** Ports, each behind its own flag with an audit row: about seventeen
  presolve rules (probing, forcing columns, `scaleMIP`, ...), root integral-row
  rounding and the feasibility pump, PRICE switch rules and lazy bound flipping,
  restarts (`DISCOPT_HIGHS_RESTART`), node basis storage, HiGHS 1.16.1's
  strong-branching budget (`DISCOPT_HIGHS_SB_BUDGET`) and sub-MIPs that take presolve's
  infeasible verdict (`DISCOPT_SUBMIP_TRUST_INFEASIBLE`). MIPLIB-38 on the Rust engine
  certifies **106/114 with the defaults** (main: 87/114). Lurking reduced-cost bounds
  (`DISCOPT_HIGHS_LURKING_REDCOST=1`) and `DISCOPT_HIGHS_DIVE_RELIABILITY_RESET=1`
  (#2450, measured harmful on this stack) are opt-ins.

- **The Rust MILP engine's RENS/RINS dive backtracks and retries, now default ON
  (#2450, #2448, closes #2445, #2451).** When a RENS or RINS sub-MIP fails at its root,
  the dive backtracks to half its depth, halves the fixing rate and retries, as HiGHS
  does. **`DISCOPT_MILP_DIVE_BACKTRACK` was default OFF in 0.14; set it to `0` to get
  the 0.14 dive back.** On the `portfol_roundlot` OA masters 2, 3 and 4: 36,583 /
  23,149 / 161,726 nodes -> 1 / 1 / 1. The opt-in `DISCOPT_HIGHS_SEARCH_LAZY` that
  #2444 added in this release cycle is retired with its implementation.

- **The native seed's continuous multistart stops once it stalls (#2458, closes #2430).**
  Once it holds a verified point, no new start begins after `t_imp + max(2 s, t_imp -
  t_enter)`. Primal only; off under `deterministic=True`; `DISCOPT_KERNEL_SEED_STALL=0`
  restores the full 12 s window. Panel (105 instances, 30 s): certified 79 -> 80, none
  lost; wall over the 79 certified in both arms 387.8 -> 252.3 s.

- **NLP-BB root-cut stage: tail-off exit and c-MIR rows in Rust (#2459, closes #2303).**
  The loop stops once the last 20 rounds moved the root LP bound by less than 2% of its
  movement since the OA-only baseline (`DISCOPT_NLPBB_ROOT_CUTS_TAILOFF`, default ON, `=0`
  opts out). c-MIR row evaluation is a bit-exact Rust translation
  (`discopt._rust.cmir_rows_py`). On #2303's convex GDP the solve goes from 4.1-4.3 s to
  1.42-1.66 s, faster than 0.12 and than the HiGHS root-cut route.

- **Convex route: norm-ball models run on the HiGHS OA master (#2461, closes #2237).**
  When the route picks its own master and `highspy` imports, a model for which the #2059
  SOC outer block is built now runs on the HiGHS lazy master, where the block exists
  (`DISCOPT_CONVEX_ROUTE_SOC_HIGHS`, default ON, `=0` opts out). The test is structural;
  no syn/rsyn instance has a norm-ball row. `portfol_classical050_1` goes from fallback,
  uncertified, to certified on the route in 52.7 / 52.5 s; `portfol_robust050_34` slows
  from 4.2 / 4.5 s to 8.3 / 8.2 s.

- **Native kernel: no default node cap, and three fixes to a stalled dual bound (#2473,
  closes #2472).** When the caller names no `max_nodes`, the native spatial kernel now runs
  uncapped and the clock, the gap and the frontier memory budget govern; an explicit
  `max_nodes` is passed through exactly (`DISCOPT_KERNEL_FULL_BUDGET=0` restores the 100k
  cap). Branching gaps of held univariate terms and affine-form products are shared by
  width, and operand intervals are clipped to the range a row places on the same linear
  form (`DISCOPT_KERNEL_HELD_WIDTH_SHARE`, `DISCOPT_KERNEL_BLF_WIDTH_SHARE`,
  `DISCOPT_KERNEL_FORM_ROW_RANGE`, each default ON, `=0` opts out). The 12 MINLPLib
  instances in #2472 now all certify at 30 s; none did before.

- **Convex route on the in-house master keeps its budget and gains a HiGHS primal phase
  (#2482, closes #2470).** The route no longer hands its budget to a fallback that
  improved the dual bound on 0 of 84 runs (`DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD`, default
  ON), and runs the HiGHS lazy master for 20% of the remaining budget as a primal phase
  whose bound is discarded and whose points are verified
  (`DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE`, default ON, off under `deterministic=True`).
  `=0` opts out of each. On #2470's 90 instances, incumbents 71 -> 80 and median primal
  gap 12.5% -> 5.6%. Also: the route gets the time left after setup, not the whole limit
  (`squfl030-100persp` ran 43.6 s on a 30 s limit), reports `time_limit` instead of
  `iteration_limit` at the wall, and the elastic restoration NLP uses sparse derivatives
  (it built 9.5 GB of dense Hessians on `squfl030-100persp`).

- **Convex route: primal heuristics and pool cuts under the in-house lazy master (#2488,
  closes #2481).** The Rust MILP engine's primal heuristics now run under a lazy separator,
  each point checked by the fixed NLP before adoption (`DISCOPT_MILP_LAZY_HEUR`), and
  node-GMI pool cuts are folded into the master's LP (`DISCOPT_MILP_CUT_LP_LAZY`). Both
  default ON, `=0` opts out of each. On #2470's 90 instances: median primal gap 9.9% ->
  5.3%, certified 3 -> 6, none lost.

- **Rust IIS engine reaches 40 vs HiGHS's 41 complete on the MIPcc27 smallset (#2486,
  closes #2225).** For `DISCOPT_IIS_ENGINE=rust` or an install without `highspy`; **the IIS
  default stays HiGHS**. The exact-certified Farkas ray is the one exported, symmetry
  search goes past the first individualisation, and exact Farkas tests and heuristic
  completion LPs are cheaper. New default-ON flags, each with an `=0` opt-out:
  `DISCOPT_FARKAS_EXPORT_CERTIFIED`, `DISCOPT_SYM_DEEP_FIND`,
  `DISCOPT_MILP_SYM_ROOT_SYMMETRIZE`, `DISCOPT_HEUR_SKIP_DRIVE_OUT`,
  `DISCOPT_MILP_COMPLETION_WARM`, `DISCOPT_MILP_FIX_COMPLETE_DIRECT`,
  `DISCOPT_FARKAS_FLOAT_CERT`, `DISCOPT_FARKAS_BASIS_SOLVE`. **Every pure-MILP solve on the
  Rust engine** now uses absolute presolve slacks at HiGHS's MIP `primal_feastol` 1e-6
  (`DISCOPT_MILP_PRESOLVE_MIP_FEASTOL`; `=1e-9` restores).

### Removed

- **`DISCOPT_MILP_PREINC_SCORE` is retired (#2457 follow-up).** The Rust MILP engine's
  HiGHS-design search branches with HiGHS's cutoff/inference weight (`1e-4`) throughout,
  as HiGHS does; the variable is no longer read and the `PreIncScoreBranchings` profile
  counter is gone. The #2457 re-panel found it no help (certified 177 = 177 on
  MIPLIB-38 + M) and mostly worse where it fired (`enlight8` 81 -> 717 nodes). Users who
  set `DISCOPT_MILP_PREINC_SCORE=0` get the same behaviour as before; `=1` is ignored.

### Fixed

- **False optimum from the Rust MILP presolve on a near-zero singleton row (#2498, #2499).**
  Dual-fix probing can cancel a row down to a coefficient at rounding level, such as
  `3.6e-9 * y <= 0`. The singleton-row rule divided by that coefficient and fixed `y`,
  cutting off the optimum: a GBD master returned -87.51 as optimal where the optimum is
  -125.27, so GBD certified a wrong answer. The rule now does what HiGHS's
  `computeSingletonRowBounds` does and drops a row that is met within the feasibility
  tolerance at every point of the box, instead of deriving a bound from it. Regression
  test `test_2498_singleton_row_tolerance.py`, with an enumeration oracle.

- **`RecursionError` in the square-difference bound rule on a deep sum (#2471).**
  `SquareDifferenceLowerBoundRule._collect_square_sum` walked a `+` chain one Python frame
  per term; it is now an explicit-stack walk with the same visiting order (results are
  bit-identical, pinned by a test against the recursive form). Reachable only from a caller
  outside the solve's deep-recursion guard; found through the early primal pass's sub-NLP on
  pedigree_ex1058 (one row 289k nodes deep), which now also runs under that guard.

- **Root probing could fix a binary outside its box (#2469).** The Rust presolve's
  probing read a fixing from a probe on a value the box already excluded, and a later
  pass overwrote a tightened bound instead of intersecting it. A model whose fixings
  were contradictory could come back feasible. A fixing outside the box now makes the
  probe infeasible, bounds are intersected, and a contradictory re-fixing reports the
  model infeasible.

- **A heuristic that raised leaked its tuning (#2469).** The heuristics' private
  `deterministic=True` tuning stayed in force for the rest of the solve when a
  heuristic raised (34 test failures on CI). Every registered heuristic now restores
  the tuning on exit.

- **Three heuristic bugs (#2469).** The additive and product term flatteners in
  `milp_relaxation` recursed per term and raised `RecursionError` on sums past ~1000
  terms (mpbp_07, gabriel09, sonet23v4 and three more in the nonconvex pump); they
  are iterative now, with the same output order. The term classifier read `.body`
  off SOS constraints (waters, watersbp); it now takes the algebraic rows of
  indicator and disjunctive constraints and skips SOS and logical ones, and the
  nonconvex pump declines a model with such constraints, saying why.
  `heuristics.subnlp` ran unbounded when its start used the whole `time_limit`, and
  neither it nor `round_and_fix` bounded its FBBT refutation by its deadline
  (densitymod: 93 s and 42 s on an 8 s cap; now 18 s, from the start solve, and 10 s).

- **Two pre-search LPs ignored the solve deadline (#2469).** The #1981 sign LP in
  the bilinear-equality rule got no time budget: on hvb11 (9817 vars, 10251 rows)
  one LP ran about 50 s and a 30 s solve returned at 47.6 s; it now returns at
  30.4 s. The native kernel's clamped-box screen LP (`relaxation_floor`) had none
  either; on nuclear49 it ran past 300 s once setup reached it earlier. Both now take
  the time left to the deadline, and an LP the deadline stops makes no claim.

- **`solve(time_limit=T)` no longer overruns on large kernel specs and long `+` chains
  (#2462).** The native kernel's presolve (`DISCOPT_KERNEL_PRESOLVE`) and sign-symmetry
  pass (`DISCOPT_KERNEL_SIGN_SYMMETRY`) took no deadline and scaled quadratically and
  cubically: autocorr_bern55-28 and qspp_0_11_0_1_10_1 did not return within 85 s at
  `T=30`. Both passes were rewritten (presolve 348 s -> 1.1 s, symmetry > 85 s
  -> 0.4 s, outputs bit-identical) and decline past a saturated role-2 deadline. Two
  overruns of the same contract are fixed with it: canonicalizing a long left-folded
  `+` chain built every prefix sum (O(n^2); a 20,000-term Python-built objective spent
  over 45 s there), and root OBBT's per-round relaxation build had no abort deadline on
  the objective walk; it now takes the root-setup abort deadline (#1924) and keeps the
  tightening already proven. A full MINLPLib run then found three more passes inside
  `solve()` with no deadline, now bounded too: the #2389 free-column repair summed every
  curvature support's value over every multiplier row (emfl100_3_3: 27 s per repair,
  three per solve; now summed over the rows a probe moves, bit-identical, and declined
  past the solve's deadline; 88 s -> 20 s), the generic cone pre-gate tested every row
  before the scan's deadline check (johnall: about 190 s; now polls the pass deadline),
  and `Model.validate`'s exact like-term collection ran outside the limit
  (telecomsp_nor_sun: 50 s; now stops between rows and the solve returns `time_limit`).

- **MILP restarts no longer reset the solve's profile counters (#2457).** Each
  `DISCOPT_HIGHS_RESTART` restart (since that flag graduated default ON) reset the
  per-solve block `DISCOPT_PROFILE=1` prints, so it reported only the last restarted search (the flag panels parse it; in-process
  `profile_counters_py` totals were unaffected). No solver result changes.

- **A kernel-routed solve reported a point a barrier distance off its active bound
  (#2421).** The Python tree ends with a KKT re-solve of its incumbent in the declared box
  and the #1043 crossover onto a weakly active bound; the native kernel route had
  neither. On `min x exp(x) + cos(y) + z**3 - z**2` it certified `y = 3.1415369`
  (examiner stationarity 5.6e-05, tolerance 1e-06). The kernel exit now runs the same
  polish, adopting a point only when it verifies against the posed model, is no worse,
  and does not cross the bound; the certificate is re-tested on the final pair.
  `DISCOPT_KERNEL_EXIT_CROSSOVER=0` opts out.

- **Bound tightening cut off the optimum on a tiny negative square (false certificate).**
  `SeparableQuadraticUpperBoundRule` treats a square coefficient in `[-1e-12, 0)` as
  convex and dropped it as zero, which is a relaxation only for a coefficient >= 0. On
  `-4e-13*x**2 + y <= 1` over `x in [-1e6, 2e6]` the dropped term is worth -1.6: the
  rule implied `y <= 1` where `y = 2.6` is feasible, and a solve seeded with a
  feasible 1.41 certified 1.41 as the optimum (true 2.58). The minimum of a tiny
  concave square is now taken at the box ends, and the interval tightening moves
  `a*max(lb^2, ub^2)` into the right-hand side instead of dropping it. On main the bad
  bound was hidden whenever the seed already sat past it; the #2421 probe hook seeded
  below it and exposed it.

- **The kernel seed ran to its 12 s deadline after it had its answer (#2421).** Two
  cases. A seed whose NLPs all fail (`log(x) <= -709` on `[0, 1]`) found nothing in
  12 s, while the kernel's root node finds the optimum; the root probe now runs with the
  solve's pricer and primal hook, and a verified root incumbent that attains the root
  bound replaces the seed search (`DISCOPT_KERNEL_PROBE_HOOK`, default ON, `=0` opts
  out): 15.3 -> 2.0 s. And the pure-continuous multistart, a single seed candidate, ran
  all its starts after one had attained the root bound; the stop rule now reaches inside
  it (600-column `sin(sum(x)/100)*y + y`: 13.5 -> 3.0 s; `DISCOPT_KERNEL_SEED_ROOT_PROBE=0`
  restores the full seed).

- **Kernel spatial splits on integer columns (#2420).** A spatial split point on an
  integer column (a lifted term over an integer operand, or the widest-column fallback)
  could leave one child empty and the other equal to its parent, so the tree re-solved
  the same box until its node limit (100,000 nodes on a separable `sin` of integers).
  The split is now snapped to the integer split at or below it that leaves both
  children non-empty, reasoning over the integers the box contains; a split that was
  already proper is unchanged. This applies to every kernel model.

- **Convex-NLP certificate on models with unbounded variables (#2393, closes #2389).**
  The tangent bound returned `-inf` whenever a rounding-size slope (1e-12 to 1e-14) faced
  an unbounded variable side, so the certificate was withheld (all 13 tangent bounds on
  arki0011). `_exact_free_repair_bound` now makes those slopes exactly zero in rational
  arithmetic, through row-multiplier corrections and curvature supports, and re-checks
  every condition exactly; when the certificate is still withheld, the convex route
  re-solves once warm-started and keeps the result only if it certifies.
  `DISCOPT_CERT_FREE_REPAIR` **graduates default ON** as the prerequisite of #2388;
  `=0` restores the unrepaired bound. Panel: certified 57 = 57, 0 problems, wall ratio
  1.005. On relaxed arki0011-0014 the bounds are within 1.3e-7 to 1.3e-5 relative.

- **The #1551 objective guard fails closed on an unbounded enclosure (#2404, closes
  #2402).** An incumbent just past a domain edge (`y = 1.0000000000004823` in
  `xlogx(1 - y)`) gave an objective enclosure of `[-inf, inf]`, which the guard read as
  "not applicable", and the solve certified -15.75 although a feasible point scores
  -16.1875. A domain failure now withdraws the certificate and bounds
  (`certificate/objective_eval_error_unbounded`); an atom with no interval rule is still
  a recorded skip. `b**e` with a variable exponent is now enclosed as `exp(e * log b)`
  for `b > 0` under `DISCOPT_INTERVAL_VARIABLE_EXPONENT` (**graduated default ON**,
  `=0` opts out): 0 violations in 20,000 samples, and certified 20 to 60 on 60 synthetic
  models.

- **Rust MILP engine: tiny coefficients no longer derive bounds (#2363, #2371, closes
  #2362).** Domain propagation skipped no entry, so on a permuted MIPLIB 2122 a solve
  certified -189678.33 against the optimum -187612.94. Entries with
  `|a| <= 1e-9 * max(1, max|a_row|)` now derive no bound, here and at every other site
  the sweep found (implied integrality, variable bounds, objective propagation, implied
  bounds, substitution, aggregation, elimination, the Python root presolve and cuts,
  and OBBT's equality-defined bounds); tiny terms stay in activities. A/B: 57 of 57 MILP
  and 74 of 74 MINLP instances identical.

- **Rust MILP engine: gap tolerance and postsolve repair (#2355, #2359, closes #2354,
  #2357).** `_solve_milp_simplex` now resolves an unset `abs_gap_tol` to the 1e-6
  `Model.solve` judges by, so the engine stops on the same criterion: neos17 goes from
  feasible at 900 s to optimal in 215 s, 6 of 12 synthetic knapsacks from refused to
  certified, and gsvm2rl3 pays for the tighter stop (137 s to 831 s). `solve_presolved`
  repairs a postsolved point the original rows reject instead of re-solving cold, a port
  of HiGHS `transformNewIntegerFeasibleSolution`: 148 of 149 OA masters bit-identical,
  master 33 from 5.32 s to 2.21 s.

- **Reported objectives match the returned point (#2353, #2358, closes #2352, #2356).**
  The spatial B&B reports the objective at the snapped point it returns (it was 3.75e-9
  optimistic). `repair_point` accepts a step on inconsistent fixed-integer equalities
  when the worst row improves: portfol_roundlot's OA incumbent excess falls from 1.165e-6
  to 1.17e-7.

- **Solves honour their deadline through the multilinear split and root set-up (#2400,
  #2410, closes #2394, #2407).** `split_multilinear_products` dropped the solve deadline,
  so the root-bound fallback ran minutes past `time_limit` on `autocorr_bern55-41`; the
  split now carries it and `MccormickLPRelaxer` takes `deadline=`. Per-term O(n_vars)
  work and curvature proofs that can only abstain are removed, and the relaxation build
  goes from about 402 s to 12 s, bound-neutral (identical relaxation hashes on 75
  instances). A long left-folded sum no longer raises `RecursionError` in
  canonicalization. Every root-setup `solve_at_node` call now passes `solve_deadline`, so
  an LP no longer gets a fresh grant after `time_limit` has passed.

- **GDP flash certifies cold (#2397, closes #2396, contributes to #2395).**
  `build_pounce_flash` bounds each Peng-Robinson root by interval-certified
  `root_enclosures(T)`, and `one_hot_config_subnlp` treats `sum(binaries) <= 1` packing
  rows as selection groups, ranks "none" last, and starts a candidate whose zero start is
  singular from the box midpoint. The Gate-1 flash now certifies with no POUNCE
  incumbent at all five temperatures on both exact arms (10 of 10 cells, 11-13 s); main
  had 4. A duplicated `DISCOPT_SUBNLP_REDUCED` block that reduced twice is removed.

- **MILP IIS engine correctness and robustness (#2340, #2346, #2375, #2376, #2377,
  #2379).**
  - `_filter_integrality` adds a pass that relaxes an integrality alone with its box
    kept, so `_add_one`'s re-filter returns an irreducible answer (stein45inf was
    `minimal=False`).
  - `_iis_backend.pin_highs_threads` and a `threads=` budget on the portfolio keep
    members to `MIPCC_THREADS` (three members had used about 975% CPU at 3).
  - Audit fixes: `proven_irreducible` is reset after the closing exchange; the exact
    reduction rationalizes decimal data (a feasible `0.3a + 0.7c = 1` had been reported
    infeasible); `_pb_rows` no longer wraps at int64; the lattice table is capped at 2e7
    cells (it had reached 24 GB RSS); set-up is vectorized. A 1e6-row portfolio that hit
    `TimeoutError` at 264 s returns a proven size-3 IIS in 162 s.
  - `mipcc.checker_verdict` mirrors the checker's solve and `mipcc._checked_answer`
    falls back through `MilpIIS.fallbacks`, a repair and the full model; misc06inf goes
    from checker FAILED to PASSED, qual from 1037 to 229 elements, gran from 5733 to 4.
  - Out-of-float-range data in the exact-reduction export is now no conclusion instead of
    an `OverflowError` (dell: 1220 to 157 elements, certified).
  - A killed portfolio member is recorded as `"died"` with a `RuntimeWarning`, and the
    survivors' answers stand; `RuntimeError` is raised only if no member answers.

- **Concurrency and interrupt safety (#2386, closes #2382, #2383, #2384).**
  `_serial_tape_eval_in_wave` is reference-counted and `_solve_owns_model` is
  interrupt-safe; the cyipopt tests use `importorskip`.

- **Solves on CPython 3.12 no longer lose time to frame-stack chunk thrashing (#2401,
  #2403).** CPython 3.12, 3.13 before 3.13.13 and 3.14 before 3.14.4 unmap a 16 KiB
  frame-stack chunk as soon as it empties (python/cpython#142183), so a per-node call that
  landed first in a chunk mapped and unmapped one on every call. Whether a solve hit this

  depended on the caller's stack depth. `solve_model` now runs through a trampoline
  frame too large for an ordinary chunk, which puts the whole solve in its own 128 KiB
  chunk at a fixed offset. On `ex8_1_6` (CPython 3.12.3, caller depth swept over a
  chunk in 384-byte steps, 1.5 s per solve), 9 of 44 depths thrashed before (up to 111k
  minor faults) and none after. Interpreters without the bug are unchanged.
- **`solve(presolve=False)` on the HiGHS MILP route no longer cross-checks a
  presolve-off result with another presolve-off solve (#2332, #2334).** The #1634
  cross-check now runs the configuration the primary did not: presolve on when the caller
  pinned it off. #1655's exemption of integer-data models from the cross-check (an
  argument about HiGHS presolve) no longer applies to a presolve-off primary. HiGHS
  1.11.0-1.15.1 return `kInfeasible` with presolve off on feasible MILPs that presolve on
  solves (fixed in 1.16.0); on one such model the route used to lose the certificate
  under `presolve=False` and now certifies the optimum. The IIS test helpers decide
  infeasibility with a shared oracle that needs a verified point or both presolve
  settings agreeing (`python/tests/_highs_oracle.py`).
- **MIPcc entry: models with matrix entries of 1e15 or more (#2337).** The competition
  checker reads models with HiGHS's `large_matrix_value` set to infinity; the entry
  refused them at the reader (MIPLIB `control30-5-10-4`, 1100 entries up to 6e23). Past
  the reader, the HiGHS IIS backend ignored the status of `passModel`, so a model HiGHS
  refused left an empty model behind and the engine reported "could not prove the model
  infeasible within the time limit" in under a second. The reader takes
  `large_matrix_value` (default 1e15, as HiGHS), the entry passes infinity, the backend
  and the checker-settings re-solve lift the cap as the checker does, and a refused model
  or row now raises. An unsupported MPS section's error names it (`unsupported section
  INDICATORS`).
- **Test flakes (#2330, #2373).** The `.gms` smoke solve's time limit is a backstop and
  the #1062 sub-NLP accounting tests use a deterministic work budget instead of a wall
  clock. No solver change.

- **AMP could certify an objective below the true minimum (#2440, closes #2438).** The
  NLP backend's internal bound relaxation returned incumbents about 1e-8 outside the
  variable box, or past an active inequality row, and AMP published their objective
  with `gap_certified=True`. AMP's NLP subproblems now request an unrelaxed point
  (`bound_relax_factor=0`), clip it onto the box, and the pure-continuous recovery path
  checks constraints before adopting a point. st_e34: `optimal` 0.0156177 (rel err
  -1.15e-4) before, `optimal` 0.01561956 after (`=opt=` 0.0156195252).

- **A heuristic no-good cut could let the convex LP/NLP-BB route certify a gap (#2444,
  closes #2432).** With `add_no_good_cuts=True`, a fixed NLP that failed without an
  infeasibility proof cut off integer assignments, yet the bound stayed labelled proven.
  The bound is now `heuristic`, it no longer certifies a gap, and a finished master
  exits `optimal` only on a proven bound. The route's proven bound is also no longer
  dropped when it hands over to the fallback.

- **Rust MILP presolve FBBT could fix an integer away from the optimum through a tiny
  coefficient (#2448).** Integer rounding in `fbbt_row` used a fixed 1e-6 slack in
  column space, so on a row like `1.7e-10 x_24 + s = 304.0000000001871` it fixed binary
  `x_24 = 0`; p0548's restart model then certified 8763 against the optimum 8691. The
  slack is now `max(1e-6, FEAS_TOL/|a_ik|)`, which only loosens. The PR notes the same
  code was on main.

- **Spatial node LPs with a weak warm-start dual bound are re-solved cold (#2414).**
  Under the `hfactor` LU default (#2406), an ill-conditioned inherited basis could reach
  an optimal vertex whose Neumaier-Shcherbina bound was far below the LP optimum, and
  the tree could not close (power_nlp ran to its node limit). A warm node that ends
  optimal with `obj - bound > 1e-9*(1+|obj|)` is re-solved cold and the higher certified
  bound kept. `DISCOPT_NODE_LP_DUAL_RETRY=0` opts out. power_nlp on Devex: `node_limit`
  at 2000 nodes, bound -2.34e-6 -> certified in 57 nodes.

- **The HiGHS-design MILP search dropped a proved root bound when the root LP hit the
  deadline (#2425).** The search now reports `max(root node bound, tree global lower
  bound)`. neos-3703351-marne at 20 s: `bound None` -> 317,056.2103854 (optimum
  317,056.210386). After an optimal equilibrated solve, `RustEngine` also re-solves the
  original LP warm from that basis, fixing a certification regression on badly scaled
  LPs.

- **Warm starts on models with many GDP selector binaries were rejected (#2418, closes
  #2417).** `complete_initial_point` repaired the appended selector columns with one
  search under a fixed 512-evaluation budget, which ran out above about 16
  complementarity pairs (and skipped repair above 64 columns). The repair now splits
  the columns into independent blocks and scores all blocks per evaluation; an
  incomplete completion now logs a WARNING. 32 pairs: 48 rows violated -> 0; 64 pairs:
  128 (repair skipped) -> 0.

- **A certified objective could sit just below the proven optimum (#2484, closes
  #2483).** An incumbent up to 1e-6 outside its declared bounds (inside the box-check
  tolerance) was priced where it sat, and the tree capped its bound there. The spatial
  tree now clips a candidate onto the box and re-prices it before it can prune, and
  `result.x` is moved onto the declared box when `verify_point` accepts the moved point.
  `tricp` was certified `optimal` at -1.0890909e-06 (optimum 0); it is now `optimal` at
  0.0, bound 0.0.

- **A budgeted POUNCE NLP no longer starts a first KKT factorization it cannot afford
  (#2485, closes #2476).** POUNCE cannot interrupt its first factorization, so a sub-NLP
  could overrun its wall cap many times over. discopt now predicts that factorization's
  cost by symbolic analysis (`discopt._rust.ipm_kkt_work`) and returns `TIME_LIMIT` at
  iteration 0 without starting POUNCE when it cannot fit; `DISCOPT_NLP_FACTOR_BUDGET=0`
  opts out. On `telecomsp_metro`'s polish sub-NLP with `max_wall_time=1.0`: 9.78 s before,
  0.55 s after.

- **Post-solve work after the time limit no longer re-walks the objective (#2480, closes
  #2479).** The objective's degree and family answer are memoised per model structure, so
  the post-solve incumbent repair does not repeat the walks; results are unchanged. On
  pb302055 at `time_limit=30`, `post_solve_evaluator` went from 5.27 / 5.19 s to 0.002 /
  0.002 s.

- **The convex route could accept a point violating a lazy row it had already returned
  (#2488).** A point violating a row staged but not yet folded was accepted:
  `squfl010-080` was accepted at 408.9 against the optimum 509.7. Every separator call
  now screens staged rows first.

## [0.14.0] - 2026-11-24

### Added

- **`strategy="relu_icnn"`: input-convex ReLU networks embedded as an LP, with no
  binaries (#2323).** One epigraph row per layer (`z >= zhat`, `z` boxed in
  `[max(lb,0), max(ub,0)]`), after Amos, Xu & Kolter 2017. The rows relax the network's
  graph, so exactness is checked on every result rather than assumed: the outermost
  `Model.solve` / `solve_model` repairs each network variable to its forward value,
  re-verifies the whole model with `verify_point` and requires the objective to be
  unchanged, and raises `ICNNExactnessError` otherwise (for example when the output is
  maximised). An `unbounded` relaxation is refused, a network that is not input-convex
  is refused at build time, and `serialize.dumps` and the `.nl` / LP / MPS / GAMS
  writers refuse to write the bare relaxation for another solver.
- **LP-tightened ReLU big-M constants, `DISCOPT_NN_LP_BIGM` (#2323).**
  `ml.bounds.lp_tighten_bounds` minimises and maximises each pre-activation over the
  triangle relaxation of the earlier layers (Tjeng, Xiao & Tedrake 2019; Grimstad &
  Andersson 2019). Every bound is proved by the Neumaier–Shcherbina bound of its LP's
  duals and intersected with the interval bound, so it is never looser, under a
  deterministic work budget. On by default for `relu_bigm` after its §5 panel; off, as
  a documented opt-in, for `relu_extended` and `relu_partition`, whose panels measured
  harm. `=1` / `=0` force it on / off for every formulation.
- **`milp/root_dual_violation_scaled` (#2300).** A diagnostic stat beside the root-dual
  gate's per-column value, with each column's scale floored at
  `‖c‖∞ + ‖A‖∞·‖y‖∞`, so round-off duals read as round-off. Reported only, never gated;
  #2309's 4,420-MILP panel (#2310) kept the per-column gate.
- **A structural guard over every native solve entry point (#2296).** A test asserts
  that each `discopt._rust` `solve_*_py` call runs inside `charge("rust")` and that
  every callback it receives is wrapped as interpreted.

### Changed

- **`pounce-solver>=0.19` (core dependency and the `pounce` extra; was `>=0.18`).**
  0.19.0 carries the pounce half of #2293. pounce#1254 adds `build_nl_problem(con_linear=)`,
  used for affine rows. pounce#1262 adds `keep_expressions=False` and removes the dense
  Hessian seeds. pounce#1263 adds `NlProblemBuilder`, used by the chunked build (#2324).
  discopt still detects each feature before using it, but with this floor every install
  has all three. Measured on #2293's reproducer at 229,376 rows (bytes per row resident
  after the evaluator build, 0.18.0 -> 0.19.0): linear rows 2150 -> 1118, nonlinear
  4149 -> 2011, kinetics-style shared rows 4015 -> 2410.

- **Affine constraint rows reach POUNCE as coefficients, not taped expressions
  (#2293).** When the installed POUNCE's `build_nl_problem` takes `con_linear=`, the
  tape evaluator's arena lowering hands each purely affine row (`x`, `-x`, `c*x`
  leaves, optionally one trailing constant) to it as a sparse linear segment. The
  row then has no `NlExpr` nodes, no expression tree and no AD tape. Bit-identical
  by construction: constraint values, Jacobian and Hessian match the taped path
  exactly on every in-repo corpus instance (`test_2293_linear_rows.py`). On the
  issue's 229,376-row implicit-Euler reproducer, linear rows go from 2227 to 1201
  B/row resident and from 2644 to 1766 B/row at the build peak (Linux, glibc).
  Rows with a nonlinear part are unchanged. With an older POUNCE every row is taped
  as before.

- **`DISCOPT_DEFINED_VARS`, a new dependent-variable detector, graduated default ON
  (#2308).** `full_space` neural embeddings searched far worse than the same network
  written per neuron, with bit-identical root bounds. The old detector considered only
  size-1 variables and read an affine row over `x[k]` as nonlinear.
  `dependent_vars.find_defined_variables` keys array elements individually, treats
  indexed references as affine leaves and gives each affine defining equality one output
  by greedy minimum degree, under the scan work budget. `=0` restores the legacy
  detector, unchanged.
- **The shared POUNCE problem is built a chunk of rows at a time (#2324, #2325).**
  `TapeNLPEvaluator` builds through `pounce.NlProblemBuilder`, dropping each lowered
  chunk after it is handed over, and passes `keep_expressions=False`. Cuts are taken
  only where they cannot change POUNCE's sharing, so the evaluator is bit-identical to
  the one-call build on values, gradient, constraints, Jacobian, Hessian and both
  structures. `DISCOPT_TAPE_CHUNKED_BUILD=0` is a documented opt-out.
- **Less Python bookkeeping per constraint row on the tape evaluator path (#2294).**
  Fingerprint id columns are packed `uintp` bytes, `evaluator_fingerprint` no longer
  materialises a per-object `__dict__`, and bounds are float64 arrays: Python heap from
  462 to 205 B/row on #2293's reproducer. A latent stale-id hit in `_structure_memo` is
  closed by pinning the bodies it keys on.
- **Native solve time is charged to the `rust` bucket (#2289, #2292).** Only one of the 15
  native `solve_*_py` call sites was charged at the FFI boundary, so the rest landed
  in `python_time`; all 15 now are, and callbacks into Python stay out of that bucket.
  The phase1 `interop_overhead` criterion now reads 0.387 against its 0.05 target; it
  is still an honest FAIL, and the target is kept (`docs/dev/performance-plan.md`).
- **The convex route's `master=` label names the engine that ran (#2301, #2311).** An
  explicit `milp_solver=` overrode the route's master without updating
  `algorithm_route`. `lp_backend.resolve_milp_backend` now names the engine
  `get_milp_solver` selects, through one shared selector.
- **The bridge-scan truncation warning names remedies that exist (#2299, #2305):**
  `model.mark_coupling(...)` and `detect_decomposition(model, dec_file=...)`.

### Fixed

- **`y = x[k]; ... y[s]` no longer exhausts memory in a solve (#2293).** The
  time-stepped indexing idiom built a nested `x[k][s]` node that the structure layers
  (relaxation canonicalizer, multilinear split, linear extractors, OBBT) did not
  recognize as a variable reference, so each one became an opaque relaxation node,
  with no envelope and an interval-cache key holding a copy of the whole variable box.
  On the issue's model at 14,336 rows a full `Model.solve()` passed 14 GB and was
  killed; written `x[k, s]` the same model peaked at 310 MiB. Three changes:
  - The `[]` operator builds an all-integer chain on a variable as the single node
    `x[k, s]`, so every layer sees one spelling. Chains with a slice, mask, `None` or
    `Ellipsis` are left as before.
  - `resolve_scalar_slot` also resolves a genuine nested chain (one built with
    `IndexExpression(...)` directly), and the tape's fast path now delegates to it.
  - Interval-cache keys over the full box share one bytes object per distinct box,
    instead of a copy per node. Keys compare exactly as before.

  The issue's model as written now peaks at 259 MiB (N=512) and 973 MiB (N=2048,
  57,344 rows). A model written with `x[k][s]` now solves identically to the same model
  written `x[k, s]`. Before, it could take a different route: on a small kinetics
  model the chained spelling was declined by the native spatial kernel and needed 5
  nodes instead of 1. No in-repo corpus instance contains such a chain, so corpus
  results are unchanged.

- **Feasibility and bound soundness fixes (#2312–#2317, #2320).**
  - #2312: `feasible_distance_cap`'s absolute floor scales with the row's Jacobian, and
    `verify_point` and both `_check_constraint_feasibility` gates no longer accept a
    positive residual below `SMALL_ROW_ABS_FLOOR` without the gradient test.
  - #2313: `_rowless_lp_safe_bound` sums exactly and rounds down once;
    `separable_poly_bound` uses directed rounding.
  - #2314: a non-finite term scale or residual counts as a violation, and the fixed-box
    shortcut that returns `infeasible` defers to the node NLP on an unreliable row.
  - #2315: overflowed row scales are recomputed from the exact term sum before
    re-testing.
  - #2316: the LP spatial B&B's dive, feasibility-pump and post-cut-round LPs honour
    the remaining time limit.
  - #2317: a root-cut row with a non-finite value or Jacobian stays out of the LP.
- **Lost #1654 certificate on a big-M row whose binary is fixed by a singleton row
  (#2304, #2307).** New `fold_fixed_columns` moves a fixed column's entries into the
  right-hand side, only when exact in rationals, before the coefficient-tightened
  re-solve.
- **The in-house OA master no longer dives to points already beaten (#2302, #2307).**
  After a separator veto the lazy MILP driver asks for a separator-verified incumbent
  (`MilpLazyHook::incumbent_candidate`), validated like a seed, so the tree prunes
  against it. #2303 (NLP-BB root GMI) remains open.
- **IIS: the SAT-candidate stage's time share starts when the stage starts (#2318,
  #2319),** and a refinement cut by the clock returns the first core instead of a
  partial one.
- **`nonlinear_to_pwl` no longer silently skips array-valued constraints (#2308).**
  Non-affine array rows are split per element and `sum(f(v))` into a sum of elements;
  anything still unexpandable is reported in `skipped`.
- **Browser page (#2295, #2297, #2298, #2306).** `from_nl` failed on every `.nl` with
  linear rows under Pyodide (`VarBlock` passed int64 `repeats` to `np.repeat`, whose
  `intp` is int32 on wasm32), and the deep-recursion runner raised
  `can't start new thread` where Pyodide has no threads; it now runs inline. On the
  74-file corpus under real Pyodide 0.28.3: 6 errors to 0, and fac2, launch, tspn05
  and nvs12 regain their certificates.
- **The browser page staged pounce-solver 0.14.0 against a `>=0.18` floor (#2291,
  #2292).** `build-wheel.sh --check` now reads the floor from `[project]
  dependencies`; the page now stages pounce-solver 0.19.0 (#2326).
- **`test_root_round_is_never_declined_by_the_admission_check` no longer depends on
  runner speed (#2290, #2292).**

## [0.13.0] - 2026-11-22

### Added

- **`stop_reason` for native MILP and IIS results (#2251, #2261).**
  - `milp_last_solve_stats()["stop_reason"]` names why the Rust MILP engine stopped:
    - node or open-node cap: `node_limit`;
    - time or stall: `time_limit`;
    - work budget: `iteration_limit`.
  - `MilpHandle.solve` now records stats, and `HandleResult.stop_reason` carries the
    same value for IIS probes.
- **Element-level decomposition structure** (`discopt.decomposition.graph.element`).
  The advisor's structure graph treated each array variable as one vertex, so
  scenarios sharing an array read as one block. `ElementGraph` has one vertex per
  column and per constraint row (from the evaluator's row map and Jacobian
  sparsity), tagged with its array and index; `coarsen(var_axes, con_axes)` is the
  index coarsening of Allen & Westerberg (1976) and Kalamaris & Maravelias (2026,
  arXiv:2611.23472). The advisor proposes Benders / Lagrangian / independent-block
  candidates the array view cannot see, and `solve_lagrangian` takes its blocks
  from element-level components. On an 87-model panel 84 recommendations are
  unchanged and 3 shared-array models move from `NONE` to an exact decomposition.
- **`find_separators`** (`discopt.decomposition.graph.separator`): the
  partitioning program of Kalamaris & Maravelias (2026, §4) choosing complicating
  variables or constraints, with type-preserving coarsening and every result
  re-verified on the element graph. An explicit tool: use a variable separator as a
  Benders first stage via the new `DecompositionStructure.master_columns` (honoured
  by `solve_benders`, refused by `solve_gbd`). Not run by the advisor -- see
  Removed.

- **`discopt.modeling.from_mps` / `from_lp`: read MPS and CPLEX-LP files.** Both
  use the in-house HiGHS-compatible parsers. The model is built in vector form: one
  integer and one continuous variable (`x_int`, `x_cont`), the rows as matrix blocks
  (`eq`, `le`, `ge`), and the objective as array sums. A quadratic LP-file objective
  is included. `model.file_columns` keeps the file's column names and maps a result
  back to file order (`values(result)`, `as_dict(result)`). Semi-continuous columns
  and an MPS quadratic section are refused, not dropped. Compared with converting to
  `.nl` and using `from_nl` (one scalar variable per column), large files skip
  per-column Python passes. On MIPLIB `tbfp-network` (72,747 columns, 20 s budget),
  the Rust engine got 20.9 s instead of 19.8 s, and the wall was 21.8 s instead of
  26.3 s. (#2220)

- **`discopt mcp`: a Model Context Protocol server.** Install with
  `pip install 'discopt[mcp]'`, then register it with Claude Desktop (or any MCP
  client) using the entry `discopt mcp --print-config` prints. Tools:
  `solve_python`, `solve_file` (`.nl`, `.gms`, `.dopt`/`.json[.gz]`, `.py`),
  `model_summary`, `convert_model` and `discopt_info`. Every request runs in a
  subprocess worker, so solver output cannot corrupt the stdio JSON-RPC stream and
  an overrunning solve is killed. See `docs/mcp.md`. (#2215)

### Changed

- **Batched (parallel) search for the #2069 independent MILP confirmation (#2247,
  closes #2235).**
  - The confirmation solve now runs on the batched search via a new
    `batched_search` option (`solve_milp_csc_py(batched_search=)`,
    `milp_simplex.solve_milp(batched_search=)`).
  - The 21 confirmation masters: 20.2 s to 2.3 s.
  - The #2059 test solve: 250/257 s to 74/76 s.
  - The `portfol_classical050_1` master: 211.7 s to 36.7 s.
- **Rust MILP: score the search for an incumbent before one exists (#2229, closes
  #2224).**
  - `DISCOPT_MILP_PREINC_SCORE` is default ON (`=0` opt-out). Before the first
    incumbent, the top-level search weights the cutoff-rate and inference terms at 1
    instead of 1e-4.
  - Widened screen: 7 gains, 0 losses.
  - §5 panel: certified 150 to 153 (`enlight_hard`); `10teams` 842 to 148 nodes.
- **Rust MILP pseudocosts no longer record the 1e30 infeasibility sentinel as a bound
  gain (#2219).**
  - An infeasible child now counts as a cutoff observation, as in HiGHS `getScore`
    (weight 1e-4).
  - 4,381 of 105,035 pseudocost updates were polluted, across 27 of 58 instances.
  - Nodes 18,197 to 17,953 on 35 rows.
  - Known cost: `enlight8` and `blend2` lost their incumbents under a node budget;
    #2229 addresses that.
- **Rust MILP root clique separator, and a path-separator spin fix (#2230,
  contributes to #2225).**
  - `DISCOPT_HIGHS_SEPA_CLIQUE` is default ON (`=0` opt-out).
  - The ported path separator could spin. It now has a progress guard
    (`HighsSepaPathSubstCap`): `neos-3135947-otra` ran past 140 s against a 20 s
    budget and now stops at 20.5 s.
  - §5 panel: certified 147 = 147; nodes 18,168 to 18,061.
  - MIPcc27 smallset: `hole9` 10,185 to 115 nodes; `hole10` went from undecided to
    117 nodes.
- **Rust MILP: gray-zone node LPs are decided by a sided tolerance box (#2261,
  contributes to #2225).**
  - `DISCOPT_MILP_TOL_ROBUST_SIDED` is default ON (`=0` opt-out).
  - Before it, 67 of 371 `bell3ainf` IIS probes came back `node_limit` with
    `stop_reason="none"`.
  - The exact Farkas check is cheaper. On one probe: rounds 1100 to 190, exact time
    2551 to 885 ms, probe 3.5 to 1.7 s.
  - §5 panel: certified 147 = 147.
  - IIS sizes (HiGHS in parentheses):
    - `bell3ainf` 174 to 124 (130);
    - `bell3binf` 148 incomplete to 121 complete (121).
- **LP: warm dual clean-up of a refused cold primal solve, graduated (#2256, closes
  #2236).**
  - `DISCOPT_LP_PRIMAL_DUAL_CLEANUP` is default ON (`=0` opt-out). When a cold primal
    solve ends `Numerical` and is refused by the bounds check, a warm dual clean-up
    runs. Its result is accepted only with a certified value (weak duality or the
    projected Neumaier-Shcherbina bound).
  - The #671 row-filter trigger now also fires on an optimal LP with a loose safe
    bound.
  - It fired on 3,393 refusals across 20 of 74 instances. The #2236 fixture is now
    decided at -0.06756047745692018 (HiGHS: -0.06756047745692995).
  - Panel: 806 checks, 0 violations; certified 59 to 59; nodes 5,894 to 5,910; wall
    2,135 to 2,150 s.
- **Convex-MINLP route: OA master cut-noise relaxation and lazy restarts (#2228,
  closes #2223).**
  - New flags:
    - `DISCOPT_OA_MASTER_RELAX_CUT_NOISE`, default ON;
    - `DISCOPT_MILP_LAZY_RESTARTS=<K>`, default 3.
    - Both have `=0` opt-outs.
  - Route population: certified 90 to 92; wall 391.6 to 268.2 s.
  - syn/rsyn: certified 30 to 30; wall 637.5 to 621.7 s. For comparison, the HiGHS
    master: 29 certified, 709.9 s.
  - `clay0303hfsg` 35.2 to 3.9 s; `cvxnonsep_psig40r` 35.3 to 1.8 s.
  - The false-`infeasible` fix in the same PR is under Fixed.
- **Rust MILP: deep dives no longer overrun the search deadline (#2267, contributes to
  #2225).**
  - `openNodesToQueue` was O(depth x stack) on a deep dive. A `chain_branched` flag
    removes the rescan. Bound-neutral.
  - `enlight4` IIS probe:
    - 3 s limit: 21 s to 3.3 s;
    - 5 s limit: over 60 s to 5.6 s;
    - 30 s limit: never returned (over 150 s) to 27.6 s.
- **`analyze_decomposition` and the decomposition drivers validate the model
  first**, as `Model.solve` does (`Model.validate` canonicalizes the bodies in
  place). Without it a shared sum (`r = r + r` repeated) was expanded as a tree:
  an out-of-memory kill in the advisor, a hang in `solve_benders` /
  `solve_lagrangian`.
- **`milp_highs.solve_milp` / `solve_milp_with_lazy_cuts` enforce `max_nodes`**
  (HiGHS `mip_max_nodes`; across restarts for the lazy-cuts variant). It was
  accepted and ignored; the default `1_000_000` is now a real cap, as on the
  simplex engine. The default MILP route already forwarded it.
- **`gdp_method="auto"` recommends hull only when hull's coverage guard accepts
  the disjunction**; otherwise mbigm / big-M. A body like `(A @ X)[0] + y` made
  `auto` choose hull, which then refused it.

- **`pounce-solver` floor raised to 0.18** (`>=0.18`, core dependency and the `pounce`
  alias extra). 0.18.0 carries jkitchin/pounce#1232 and #1236, the pounce half of
  #2283 (memory retained by a large tape problem). discopt's pounce-facing tests pass
  on 0.18.0 (582).

- **A convex node keeps its proved bound; the published bound is re-capped at the
  exact objective (#2274).** `DISCOPT_CONVEX_NODE_KEEP_PROVED_BOUND`, graduated
  default-ON (`=0` opt-out). A convex node whose proved bound is above its NLP
  objective imports the proved bound, and after the objective is re-valued exactly the
  bound becomes `max(bound, min(proved, objective))`. Fixes a certificate lost on CI
  when the NLP objective was 1.5e-6 below the exact value at an optimum of 0. The tree
  now also reports `proved_lower_bound` and `bound_contradicted` in `stats()`.

- **An integral convex node is valued at its box-clipped point (#2276).**
  `DISCOPT_CONVEX_NODE_CLIP_POINT_VALUE`, graduated default-ON (`=0` opt-out). The
  interior-point node solver can return a point ~1e-8 outside a node's box; on a steep
  objective that understated the incumbent value (2.2e-3 low on `nvs15`). Such a node now
  records the point clipped into its box, provided it passes the same constraint gate.
  No bound changes. Extended to NLP-BB batches imported without a proved bound, i.e.
  nonconvex models (#2280).

- **Deterministic NLP-BB root cuts stop on a round budget (#2277).** Under
  `deterministic=True` the root-cut stage's wall budget is inert, so on `nvs07`/`nvs15`
  it ran until the deadline and the #844 LP-spatial fallback answered. It now stops at 20
  rounds; other modes are unchanged. The #844 fallback is named in `algorithm_route`.

- **Chained integer index `x[k][s]` resolves to one tape slot (#2284, contributes to
  #2283).** Both the Python tape walk and the Rust `tape_program` now lower a chain of
  integer index parts ending at a variable to the same slot as `x[k, s]`, instead of
  materializing the whole variable per row (O(1), not O(n_variables)). A 1,200-row
  stepped model builds in 0.11 s instead of 0.24 s. `TapeNLPEvaluator` also releases its
  expression roots once the shared problem is built.

- **highspy 1.16.0 is supported again** (`highspy>=1.11,!=1.12.0`; #2221). 1.16 swallows
  an exception raised in a HiGHS callback and ends the run in `kSolveError`; every
  discopt callback is now wrapped and every such run goes through `run_checked`, which
  re-raises it, so a broken separator or stop rule still crashes the solve on every
  release. An LP that 1.16 labels `kUnknown` with feasible primal and dual solutions is
  handed to the usual re-verification instead of failing. CI tests 1.11.0, 1.15.1 and
  the latest release. (#2242)

- **The LP-file reader (`from_lp`, `discopt._lpfile.read_lp`) now follows HiGHS
  1.16.0's rewritten reader** (it was a port of 1.15.1's), so some files now read as a
  different model. Measured against highspy 1.15.1 / 1.16.0 on the same files: a column
  given more than one objective cost (`2 x + 3 x`) gets the costs **summed** (5; the
  last one used to win, 3); sections are parsed in **file order**; and a quadratic
  objective `[ 2 x^2 ]` written without the trailing `/ 2`, which used to be refused,
  is now accepted with Hessian entry 4, **twice** the `[ 2 x^2 ] / 2` reading (2). A
  file that repeats no cost and writes `/ 2` is unaffected by the first and last change.

- **One engine switch, `DISCOPT_LP_ENGINE=auto|highs|rust`, and HiGHS is again the
  default for pure LP, pure MILP and IIS (#2233).**
  - `auto` (the default) uses HiGHS when `highspy` imports. If the HiGHS route returns
    `error`, discopt re-solves on the in-house Rust engine. The error cases are a model
    HiGHS refuses (coefficients or bounds near 1e15 at `passModel`) or an answer that
    fails discopt's verification. One case: on `1e-13*y >= 5` HiGHS returned
    `kOptimal` with the row violated by 5.
  - A fallback is recorded as `[engine fallback: ...]` in `algorithm_route` and as
    `solver_stats["lp/engine_fallback"]`. It is taken only from `error`, never from a
    certified status.
  - Without `highspy`, `auto` is the Rust engine. `highs` and `rust` pin one engine
    with no fallback.
  - The per-seam variables (`DISCOPT_LP_BACKEND`, `DISCOPT_LP_MILP_BACKEND`,
    `DISCOPT_IIS_ENGINE`) and the `milp_backend=` keyword still win, also with no
    fallback.
  - Decomposition masters and the per-node MINLP LP stay on the Rust simplex.
  - Evidence: 624 interleaved solves, 0 incorrect.
    - MIPLIB-38: certified 111/114 (HiGHS) vs 90/114 (Rust); total wall 325 vs 727 s.
    - IIS fixtures: 53/53 identical.
    - Rust was faster only on the small-MILP panel (geo-mean wall ratio 0.76).
  - This reverses the Rust defaults from earlier in this cycle: #2196 and highs-parity
    D1 (LP) and P6.4 (IIS).
- **`highspy` is a core dependency again.**
  - `pip install 'discopt[highs]'` is kept as a no-op alias.
  - An install without `highspy` (Pyodide, `--no-deps`) still works: every default
    path runs on the Rust engine.
  - Explicit HiGHS opt-ins raise `MissingHighsError` naming the extra. These are
    `milp_backend="highs"`, `highs_options=`, `DISCOPT_LP_ENGINE=highs` and a per-seam
    variable set to `highs`.
- **`highs_options=` applies to any pure LP or MILP solved on the HiGHS route, which
  is the default route under `auto`.**
  - Options are a request for HiGHS. A HiGHS `error` under them is reported, not
    re-solved on Rust.
  - Without `highspy` they are refused.
  - A `UserWarning` ("highs_options was not used") remains for a solve that took no
    HiGHS route, e.g. a MINLP, `DISCOPT_LP_ENGINE=rust` or `milp_backend="native"`.
- **The convex-MINLP route's OA master (#1059) is not governed by
  `DISCOPT_LP_ENGINE`; it stays on the in-house lazy master (#2241).**
  - syn/rsyn panel (47 instances, 30 s):
    - in-house: 31 certified, 537 s;
    - HiGHS master with SCIP: 32 certified, 624 s;
    - HiGHS master without SCIP: 30 certified, 640 s.
  - Small masters run 2-4x slower on HiGHS.
  - `DISCOPT_CONVEX_ROUTE_OA_MASTER=highs` is the documented opt-in. It never falls
    back and raises `MissingHighsError` without `highspy`. With it,
    `portfol_classical050_1` certifies in 38.2 s; the in-house master does not certify
    in 203.5 s.
  - `auto` or an unknown value raises `ValueError`. A blank value now means unset; it
    used to raise.
- **`milp_backend="native"` runs the Rust MILP engine**, which now honours `strategy`,
  `branching_rule`, `milp_cuts`, `node_callback` and `lagrangian_bound`.
- **`milp_solver="pounce"` (AMP, OA, GDP, `milp_relaxation`) is a deprecated alias** for
  the Rust simplex MILP engine and emits a `FutureWarning`.
- **New defaults on the Rust MILP engine:** big-M coefficient tightening before the
  search (`DISCOPT_MILP_RUST_COEF_ENTRY`), default-box sides passed as "no bound"
  (`DISCOPT_MILP_RUST_OPEN_DEFAULT_BOX`), and no hand-off when the stall slice finds no
  incumbent. Each graduated on recorded §5 panels; `=0` opts out of the first two. (#2220)

### Removed

- **Four default-OFF Rust flags retired under §5 (#2214, closes #2211).** Each flag
  and its implementation are deleted:
  - `DISCOPT_PRIMAL_EXPAND_RESET`;
  - `DISCOPT_LP_UNSTABLE_PIVOT_RECOVERY`;
  - `DISCOPT_CVX_NATIVELP` (wall 26.2 vs 19.9 s with it off);
  - `DISCOPT_LP_FACTORIZATION_HARDENING`.
  - Setting any of them now has no effect.
- **The advisor's separator search** (`SeparatorGenerator`,
  `analyze_decomposition(..., separator_search=True)`), briefly opt-in on the
  development branch, retired before release: on two-stage stochastic LPs it
  recommended Benders slower than the monolith (0.17-0.55x before its own
  12-66 s search) and was break-even on a mixed-integer family.
  `find_separators` remains as a tool; `docs/design/decomposition-advisor.md`
  §4.1 records the panels.

- **The Python MILP branch-and-bound tree (`solver._solve_milp_bb`).** Every pure MILP
  runs on a verified engine (HiGHS under `DISCOPT_LP_ENGINE=auto`, otherwise Rust).
  Where the engine cannot certify, the result says so (`feasible` with no bound, or
  `unknown` with no point and no bound) instead of handing off. The opt-outs that only reached or skipped that tree are gone:
  `DISCOPT_MILP_ENGINE`, `DISCOPT_MILP_NO_STALL_TREE=0`, `DISCOPT_IPX_RACE_STALL_EXIT`,
  `DISCOPT_P3_FORCE_CUT_PATH`. A model the classifier calls a MILP but the exact-linearity
  check rejects now raises a "routing defect" `RuntimeError` instead of falling back to
  that tree. `batch_size` has no effect on a MILP any more (it sized that tree's batches). (#2196, #2220)

### Fixed

- **A contradicted tree certifies nothing on the Python B&B drivers (#2275).** When an
  integral node's value comes in below its ancestors' bound, the tree flags
  `bound_contradicted` (#1296). The MILP driver already acted on it; spatial B&B,
  NLP-BB and MIQP-BB now withdraw the certificate too (`optimal` → `feasible`,
  `infeasible` → `unknown`, bound dropped, `tree/bound_contradicted` recorded). With an
  invalid root bound injected, NLP-BB had returned `optimal` with `gap_certified=True`.

- **No certificate on the default integer box (#2281).** An integer variable
  declared without `lb`/`ub` gets the fallback `0` / `1e6`; a result whose point sat
  on that invented side was still published `optimal` with `gap_certified=True`
  (`min -x - y` s.t. `x - 2y >= -3`, `x >= 0` integer, is unbounded and was
  certified at `x = 1e6`). Such a result is now `feasible` with no dual bound, and a
  warning names the variable. A written `ub=1e6` is honoured. The record of which
  sides were defaulted survives `clone`, `pickle` and `Model.save` (schema
  `discopt.model/1.8`, new `int_default_sides` on a variable record).

- **False certificate: `dm.sum(Q[g])` over a multi-dimensional `Q` was read as
  the single element `Q.flat[g]`** by the Rust core (`index_spec_collect_flat`):
  the LP/MILP extraction optimized a different objective (the default route's
  reconciliation guard withdrew the certificate, reporting `feasible` at a
  non-optimal point), and `solve_benders` certified an optimum of 67.07 for a
  point whose objective is 193.49. A short integer index now selects the
  sub-array, as in numpy.
- **The decomposition layer could not see variables inside `dm.sum` / `A @ x`**:
  coupled models split into "independent" blocks, the Lagrangian dropped such rows
  (a vacuous bound), and GBD's master-only nonlinear guard was skipped. The
  disjunct-local-variable guard and `detect_separability` had the same blind spot.
- **`decomposition="auto"` raised `TypeError` on every block-diagonal model**
  (it passed `max_iterations` to `Model.solve`).
- **`Model.validate` raised `RecursionError`** on a long Python `sum(...)` inside
  a body of unknown static shape (e.g. `dm.sum(y[0]) + sum(x[i] for i in
  range(4000))`); the exact array walk is now iterative, with byte-identical
  output.
- **`solve_benders` reports why it stops** when the first stage is unbounded,
  instead of a bare `status="error"`.

- **MILP presolve could certify a suboptimal answer when costs or coefficients were tiny
  against a wide column range.** The row-dual dominated-column rule and the pairwise
  dominated-columns rule both compared with an absolute 1e-9; a wrong-side fixing costs
  up to that tolerance times the column's range. Measured: a 1e-12 cost on
  `y in [0, 1e9]` gave `optimal` 2.999 against a true 2.999995; a 1e-9 cost difference
  on two unbounded columns fixed the wrong one at 0. Both tolerances are now divided by
  the column range (exact for an unbounded column). (#2220)
- **`compute_iis` reported infeasible matrix-row models as feasible.** Rows added through
  `add_linear_constraints` -- and, since this release, every row of a linear model read
  by `from_nl` / `from_mps` / `from_lp` -- were invisible to both IIS engines. They are
  now rewritten as expression constraints first, **on the model passed in** (the model
  is mathematically unchanged; its rows move to `model._constraints`). (#2220)
- **`from_mps` / `from_lp` refuse a row with an impossible side** (lower bound `+inf`,
  upper bound `-inf`, or NaN) instead of dropping it and loading an infeasible model as
  feasible. (#2220)
- **`DISCOPT_LP_DUAL_SPARSE_SOLVES=` (empty) no longer turns the default-ON sparse
  solves off**: an empty value now means unset for every HiGHS-configuration member
  switch, as for every other flag. (#2220)

- **`deterministic=True` no longer lets the wall-priced improver governor pick the
  incumbent (#2216).** The #2176 governor (`DISCOPT_HEUR_WALL_COST`) admits RINS /
  local branching / enumeration by comparing measured walls, so load changed which
  improvers ran. `cvxnonsep_nsig30` returned 130.6287126437295 or
  130.62871265397885 from run to run at the same nodes and bound. Under
  `deterministic` the governor now uses the fixed-cost test (as with `=0`). (#2217)

- **macOS: cyipopt and torch in one process now raise instead of aborting it
  (#2205).** Each brings its own `libomp` (torch's wheel ships one; cyipopt's Ipopt
  often links Homebrew's), and the second to load called
  `abort()` (`OMP: Error #15`) with no traceback. Every discopt import of either
  package (`nlp_solver="ipopt"`, the cyipopt NLP backend, `load_torch_sequential`)
  now first compares the OpenMP runtimes already mapped into the process with the
  ones the package would load, and raises
  `discopt._openmp_guard.OpenMPRuntimeConflictError` (a `RuntimeError`, so
  `except ImportError` fallbacks do not route around it) naming both files. "Would
  load" covers both a runtime the wheel ships (torch) and one its binaries link
  through their Mach-O load commands, followed through `@rpath`/`@loader_path`
  dependencies (cyipopt's Ipopt linking Homebrew's `libomp`, which cyipopt does not
  ship). An explicit `nlp_solver="ipopt"` is checked once at solve entry and
  refuses the solve; it is never silently replaced by another backend. Every broad
  handler around an NLP-backend call re-raises the refusal instead of absorbing it,
  and an auto-chosen heuristic backend that steps past it logs one WARNING. Builds
  that share one `libomp` pass. `KMP_DUPLICATE_LIB_OK` is never set by
  discopt; if the user sets it the check only warns. On macOS the test suite skips,
  with a #2205 reason, a test that would load the second runtime into a worker,
  instead of losing the worker. Not covered: a bare `import torch` / `import
  cyipopt` in the caller's own code, and a runtime loaded with `dlopen` at run
  time. Linux is unaffected. (#2207)
- **MINLPLib `nous1` no longer stalls on undecided node LPs (#2202).** The 0.12.0
  known issue ("on macOS/arm64 `nous1` no longer certifies with
  `DISCOPT_DUAL_PROOF_PROPAGATION` on") was not a dual-proof defect. A child's node LP
  starts from the basis its parent ended on; on `nous1` that start sends the warm dual
  simplex into a breakdown, and the cold fallback ends `Numerical` too, so the node is
  undecided and branches with its parent's bound. Whether a run falls into this
  depends only on the order of floating-point work: with the kernel's rows permuted,
  Linux stalls the same way (bound 1.485 at 120 s, ~1,400 undecided nodes) with the
  flag on **or** off. The native kernel now re-solves an undecided node LP once from
  the slack basis, through the same audits and Farkas verification as every node LP;
  that decides all 40 captured failing LPs, agreeing with HiGHS, and all 24 permuted
  runs certify. `DISCOPT_NODE_LP_SLACK_RETRY=0` restores the previous behaviour.
  `solver_stats` gains `tree/slack_retries`, `tree/slack_retry_decided` and the
  kernel's `tree/dual_proof_*` counters. (#2209)
- **`solve(nlp_bb=True)` certified a wrong optimum on a convex integer QP (#2264,
  closes #2262).**
  - On a 2-variable convex integer QP whose optimum is 0, it certified 332.28.
  - Cause: c-MIR complemented integer columns against fractional bounds, or against
    invented ones (`generate_root_cuts` passed 0/1e5 placeholders). GMI cuts
    inherited the error.
  - Fix:
    - `separate_cmir` rounds integer bounds inward;
    - `_cmir_row` complements only against real finite bounds;
    - the root-cut callers pass the real separation bounds.
  - Covers NLP-BB root cuts and `lp_spatial_bb`.
  - On a random convex integer QP generator: wrong answers 15/100 to 0/100;
    certified 38 to 44.
- **Duplicate entries in a sparse `add_linear_constraints` matrix produced a false
  certificate (#2260, closes #2258).**
  - Each consumer summed the duplicates in binary64, in its own order.
  - For entries `2**53, 1, -2**53` (exactly `x <= 1`), the solve certified x = 10,
    while `verify_point` rejected x = 5.
  - Duplicates are now coalesced once, exactly (`Fraction` sums rounded once). The
    example returns optimal 1.0.
- **A fractional bound on an INTEGER variable gave a dual bound above a feasible
  point (#2255, closes #2252).**
  - The `Variable.lb`/`.ub` setter now applies one integer-range rule:
    - a bound within 1e-6 of an integer snaps to it;
    - otherwise `lb` rounds up and `ub` rounds down.
  - Before: `x - 1/x` with `lb=1.000001` returned optimal 1.5 with bound
    1.499999999999, but x = 1 gives 0. Now: 0.0.
  - An empty integer box (`lb=1.2, ub=1.8`, i.e. [2, 1]) is reported `infeasible`
    instead of failing `validate()`. `lp_spatial_bb` used to certify `optimal` on such
    a box.
  - OA publishes the snapped point.
- **`verify_point` accepted integer values outside their bounds (#2254, closes
  #2253).**
  - It applied the continuous relative bound tolerance to integer columns, so it
    accepted x = 99990 for `lb=100000` and x = 100020 for `ub=100010`.
  - The rounded value must now lie in `[ceil(lb - INT_TOL), floor(ub + INT_TOL)]`.
- **Engines adopted integer points that miss a row by 2e-7 to 3e-5 (#2257,
  contributes to #2252).**
  - `verify_point` refused these points, so users saw `error`, or a `feasible`
    result the verifier rejected, where the model was solvable. On the probe set, 37
    of 216 models failed on main; now 0. Reproducers R1-R5 now return optimal x = 2.
  - Fixes:
    - spatial B&B judges injected candidates at their integral realisation;
    - the HiGHS MILP verifier re-solves at `mip_feasibility_tolerance=1e-9`;
    - OA rounds single-integer cuts and rows;
    - the integer-bilinear lift judges incumbents on the un-lifted model;
    - `validate()` again raises on boxes the caller crossed.
  - 74-instance panel: certified 55 = 55.
- **A row with one free integer column lost its certificate (#2259, contributes to
  #2252).**
  - Example: `2x + y >= 2.0000004` with y fixed at 0 returned `feasible` x = 1 (a
    downgrade; no false certificate) instead of certified optimal x = 2.
  - Such rows are now rounded to exact integer bounds on the Rust and HiGHS routes.
    Rows with |q| >= 5e8 are skipped.
  - New stat `milp/int_row_bounds_rounded`. It fires on 9 of the 38 MIPLIB-38
    instances with statuses and objectives identical; `fiber` on Rust goes from 58
    to 23 nodes.
  - Follow-up (#2269): the rounding's noise allowance scaled with |q|, but the float
    error in q = (b - rest)/a scales with |b| and |rest|. On a cancelling row
    (`z + 1.01e-8*w <= 0.5000000101` with z = 0.5) q came out 0.9999999948, and the
    floor removed the feasible w = 1. A box-MCP GDP reformulation then returned
    `infeasible`, a false certificate. The allowance is now
    `1e-9*max(1, |q|, (|b| + sum|a_k x_k|)/|a|)` in both the sparse and OA forms.
- **The route/fallback merge certified a bound nobody claimed valid (#2272, closes
  #2271).**
  - `_merge_route_and_fallback` kept the tighter dual bound from either side
    without checking the loser's `bound_valid`, so an unclaimed bound could replace
    a proved one under a live certificate: `tloss` and `cvxnonsep_nsig30r` (0.12.0)
    returned `gap_certified=True` with `bound_valid=False`.
  - A loser's bound is now adopted only when it is claimed valid, or when the
    winner's own bound is unclaimed too; the #1913 certificate hand-over also
    requires a claimed bound.
- **Point-feasibility checks accepted overflowing or NaN rows (#2248, closes #2245;
  #2246, closes #2244).**
  - `_matrix_solution_feasible` accepted points whose row activity overflows f64, e.g.
    `2**900*x <= 1` at x = `finfo.max` (violation about 1e600). It also accepted rows
    where nan or -inf cancelled. It now decides these exactly in `Fraction`.
  - `_check_constraint_feasibility` accepted a NaN activity, or +-inf against an
    infinite row bound, when no gradient was available. These are now rejected.
- **The native MILP engine called a feasible model `infeasible`, with
  `gap_certified=True` (#2227).**
  - The ported HiGHS path separator substituted `min(lb, ub)` for narrow columns
    regardless of coefficient sign. This produced invalid cuts on the #2156 ReLU
    model.
  - It now substitutes `lb` for a positive coefficient and `ub` for a negative one.
  - Invalid cuts 7 to 0 of 701; certified 47 = 47.
- **A lazy-constraint hook stop before any incumbent could report `infeasible` (#2228,
  closes #2223).** Before the fix, 12 of 48 such stops were false `infeasible`; after,
  0.
- **Rust FBBT and the AMP piecewise relaxation cut off feasible points (#2213).**
  - The sin/cos backward rule used an absolute 1e-12 slack. For
    `sin(TH0 + 1e-12 n) >= 0.5` this gave optimal -1 (truth -2), or a false
    `infeasible`. It now uses a rounding-error margin.
  - AMP piecewise 1-d secant rows cut feasible points: 2,307 misses, and the
    relaxation cut the optimum 0.02 by 2.8e-8. They are now guarded by
    `envelope_1d_slack`.
- **Nine soundness fixes in convexity detection, FBBT, interval arithmetic and the
  exporters (#2210).**
  - The Gershgorin slack certified `sqrt(exp(x))` concave, which gave 14.784
    instead of 9.2556.
  - Log FBBT declared the feasible `log(x) <= -709` infeasible.
  - An atanh cancellation certified -15.312667 instead of -15.313221.
  - `x**1e19` crashed or segfaulted.
  - `Interval.__pow__` hung.
  - `x**k >= 3` with x in [-2, -1] was declared infeasible.
  - `max x + 0.5*abs(x)` certified 0 instead of 0.075. The sign envelope rows were
    also corrected, and the per-atom ulp budgets were revised.
  - The exporters treated |b| >= 1e18 (or 1e19) as no bound, so `x <= 1e18` became
    unbounded after a `.nl` round trip. They now use `constants.bound_is_open`
    (9.999e19).
- **The native spatial tree reported `infeasible` for a feasible problem (#2218,
  contributes to #2212).**
  - When it closed width-exhausted regions (an `x**6` example), it reported
    `Infeasible`. It now reports `Exhausted`.
  - `solve_lp_warm_csc_py` panicked in `PreparedDual::prepare` on an inconsistent
    start basis. The basis is now refused.
- **Rust MILP cut separators: integer overflow (#2234, closes #2232).**
  - `fast_floor` panicked under overflow checks, and returned a sign-flipped floor in
    release builds, for x <= -2^63.
  - The lifted knapsack-cover and mixed-integer-cover casts could overflow and emit
    invalid cuts. They are now refused (`exact_i64`).
  - Lifting has a new work budget, `MAX_LIFT_WORK` = 2^24.
  - Bound-neutral on 38 MILP fixtures.
- **A free-column bound check lost a certificate on the default route (#2238, closes
  #2226).**
  - #2196 had moved `_verified_free_column_bound` to Rust, and `ex8_5_3` became
    `feasible` with bound -0.5665. It again tries HiGHS first under `auto` and
    certifies at -0.0041359.
  - Panel: certified 56 vs 55, 0 incorrect.
- **The no-incumbent native-MILP exit reported `time_limit` on a node-cap stop (#2251,
  closes #2239).** It now reports `node_limit`, `time_limit` or `iteration_limit` from
  the engine's actual stop reason.
- **`compute_iis(include_integrality=True, portfolio=True)` raised `TypeError: 'bool'
  object is not iterable` (#2208, closes #2206).**
  - `portfolio=True` now means the default portfolio and `False` means none.
  - A bare string raises a `TypeError` with a hint.
- **Mixing a scipy sparse matrix with an expression gave an opaque error (#2263).**
  - `A @ x` raises `AttributeError`, pointing to
    `Model.add_linear_constraints(A, x, sense, b)` or `A.toarray() @ x`.
  - `x @ A` and `x + A` raise `TypeError`. Previously these raised "ValueError:
    setting an array element with a sequence".
- **Rust MILP engine fixes from the Python-tree retirement (#2220).**
  - An unbounded LP relaxation was reported as a certified unbounded MILP.
  - A seeded unbounded MILP was reported `Optimal`.
  - `time_limit` is honoured.
  - A `dominated_pairs` near-miss produced a false certificate: -1.5 where the
    optimum is -2.49999999.
  - The lazy master's gap test is absolute below unit scale.
    `DISCOPT_OA_MASTER_GAP_SCALED=0` restores the old test.
  - Sub-MIPs run on a deterministic work budget, `DISCOPT_MILP_SUBMIP_WORK` (default
    2.5e9). `=0` restores the wall-clock share.
  - A fractionality clamp took `portfol_roundlot` from 60 s uncertified to 8.6 s.

## [0.12.0] - 2026-11-07

### Added

- **Faster, smaller irreducible infeasible subsystems for MILPs (#2093, #2108,
  #2110–#2114, #2118, #2122).** `compute_iis(include_integrality=True)` treats an
  integrality restriction as an IIS member and gains several candidate generators
  and confirmation routes, all decided exactly: an in-house CDCL SAT solver
  (`discopt._rust.PySatSolver`) for clause, cardinality and pseudo-Boolean rows; a
  GF(2) parity certificate for integer equality rows; a staged-oracle ladder for
  big-M models; and an exact decider that projects continuous columns out first
  (about 2000x faster on MIPcc27 `otra`). `portfolio=` / `workers=` run several
  deletion orders in parallel against one `total_time_limit` and return the
  smallest result; under a deadline the base set is confirmed up front, so a run
  that times out still returns a valid (if large) subsystem.
- **The browser page shows and explains an IIS (#2109)**: member table, a
  constraint–variable graph, and links back to the declaring line.
- **Smooth ReLU-like activations with a sharpness parameter (#2135, #2139).**
  `DenseLayer.beta` for `SOFTPLUS`, `SQUAREPLUS`, `SWISH` (alias `"silu"`) and
  `GELU`; the torch reader keeps `Softplus(beta)`. Each activation is defined once
  (value, exact interval image, symbolic form) in `discopt/ml/activations.py`.
- **Stronger MILP encodings for trained ReLU networks (#2134, #2140):**
  `strategy="relu_partition"` (Tsay et al. 2021) and `strategy="relu_extended"`
  (Anderson et al. 2020), plus the `AndersonCutSeparator` ideal-cut callback.
- **GDP primal heuristics.** A feasibility-first fallback for the disjunct
  configuration search, default ON (`DISCOPT_GDP_CONFIG_FEAS_FALLBACK`; #2144,
  #2173); the root LOA proposer's proved bound now reaches the tree, so GDPlib
  `syngas` certifies under hull and big-M at 120 s (#2143, #2166).
- **Relaxation soundness fuzzers (#2200)**: `scripts/fuzz/fuzz_relax_atoms.py` and
  `scripts/fuzz/fuzz_relax_trees.py` search for a point that violates a relaxation
  bound and confirm it in mpmath. The developer `/adversary` command
  (`discopt-dev adversary`) is tracked in the repository again and documents the
  method as its soundness-fuzzing mode.
- **The benchmark harness refuses to run on a broken external solver (#2186).** Each
  configured solver must solve a probe with a known optimum first; a missing or
  demo-licensed binary no longer shows up as a solver column of timeouts.

- **A `discopt-expert` subagent**, the generalist beside the domain
  specialists. It knows the codebase as a whole: the repository map, the order
  `Model.solve` and `solve_model` route a model, how a `status`,
  `algorithm_route` or `gap_certified` traces back to code, how incumbents are
  verified, how to debug a solve, and the rules in `CLAUDE.md` for changing
  discopt. It routes each question to the specialist that owns it, and for
  POUNCE internals to pounce's `pounce-expert` (installed from pounce). It reads
  the source rather than answering from memory. It complements the `discopt`
  skill, which covers using discopt. Ships with `discopt install-skills` and
  `uvx knowhow add jkitchin/discopt`.

- **`relu_complementarity` strategy for ReLU networks (#2167, slice 1).**
  `NNFormulation(m, net, strategy="relu_complementarity")` encodes each unstable ReLU
  neuron as `y - s == z` with a declared complementarity relation `0 <= y ⊥ s >= 0`
  (new role `ComplementarityRole.FROM_ACTIVATION`, `parent` = layer, `index` = neuron)
  instead of an indicator binary and big-M rows; the relations are on `nn.relations`.
  They are registered but not lowered, so `Model.solve()` refuses until
  `solve_mpec(m, nn.relations, method=...)` picks `"sos1"`/`"gdp"` (exact; reproduces
  `relu_bigm`'s certified objective) or `"scholtes"` (local). The strategy needs no
  `input_bounds`. Checked by `python/tests/test_2167_relu_complementarity.py`.
- **Multistart local mode for complementarity models (#2167, slice 2).**
  `discopt.mpec.solve_mpec_multistart(model, pairs, starts)` and
  `NNFormulation.solve_local(n_starts=...)`, which uses forward-pass warm starts from
  `NNFormulation.local_starts`. Each start runs a Scholtes continuation and then an
  active-set polish that leaves the point exactly complementary. A point becomes
  `result.x` only after `accept_local_incumbent` verifies it. The result is always
  local (`local_optimal` / `local_infeasible`, no bound), and `result.multistart`
  logs every start (a new `SolveResult` field).
- **Native complementarity lowering and branch (#2167, slice 3).**
  `solve_mpec(method="native")` encodes each pair as `f·g <= 0` over `f, g >= 0`.
  This is exact, has no binaries, and needs no finite bounds. With
  `DISCOPT_COMPL_BRANCH=1` (default off) the spatial tree splits a violated pair
  into `ub(f)=0` / `ub(g)=0` before its other branching rules.
- **The GAMS link reads a `discopt.opt` option file.** With `optfile = 1`, the link
  reads GAMS's usual solver option file and accepts three keys: `tol` and
  `constr_viol_tol`, forwarded to every POUNCE NLP the solve runs (as
  `Model.solve(pounce_options=...)`), and `frontier_memory_mb`, the open-frontier memory
  budget for that solve only. An unknown key, a bad value, a repeated key or a missing
  file ends the job as `9 Setup Failure` with the offending line in the log, rather
  than solving at defaults the job did not ask for. Previously the link logged that
  `optfile` was ignored. See `docs/gams_solver_link.md`. Checked by
  `python/tests/test_gams_option_file.py`.
- **The browser page explains infeasibility.** A new seventh example, an infeasible
  two-mill blending LP, calls `compute_iis()`. Any `IISResult` a script leaves in a
  top-level variable is now drawn below the output: a summary (member counts, model
  size, whether the IIS is *proven* minimal), a table of members with the variable
  elements each touches and a button that selects its declaring line in the editor, and
  a constraint–variable graph that also shows, dashed, the constraints outside the IIS
  that share its variables. The table holds everything the graph shows; membership is
  never shown by colour alone. Each run now gets a fresh namespace, so an earlier run's
  IIS is never redrawn. Data: `crates/discopt-wasm/web/iis_view.py` (served with the
  page, not in the wheel); drawing: `web/iis_render.js`. Checked by
  `python/tests/test_wasm_iis_view.py`, the Pyodide harness, `node --test`, and a new
  Chromium harness (`crates/discopt-wasm/tests/iis_page.mjs`, axe in both themes,
  320 px reflow) in the `Browser page` workflow. The example dropdown no longer scrolls
  the page sideways on a 320 px screen.

- **Exact lowering of box-constrained MCP relations (#2058).** `F(x) ⊥ z ∈ [l, u]`
  (`Model.mcp`, `mpec.box_mcp`) used to be represented but refused at solve time.
  Every exact lowering (`mpec.gdp`, `mpec.sos1`) and Scholtes now reduce it to the
  existing NCP halves: a fixed box gives rows only; a one-sided box gives one
  half; a free variable gives `F == 0`; a two-sided box splits
  `F == w⁺ - w⁻` with `(w⁺, z - l)` and `(w⁻, u - z)`, where `w±` are bounded
  by the interval enclosure of `F`. A residual with a non-finite enclosure, an
  empty box, array bounds or declared residual bounds other than the box's own
  are refused with a `ValueError`, as is a box pinned at `±inf`; a refused call
  (any relation of it, any element) leaves no rows behind and registers nothing.
  `w±` are enclosed over `z` restricted to the relation's own `[l, u]`.
  `Model.mcp(..., method="gdp"|"sos1")` lowers on the spot.

### Fixed

Correctness first. Every item below is a case where a solve could report
`optimal` (or `infeasible`) with `gap_certified=True` and a wrong objective or
bound; each has a regression test that fails before its fix.

- **Nested powers inside a product keep their sign (#2200).** The canonicalizer
  folded `(b^q)^e` to `b^(q*e)` and `(x*y)^e` to `x^e*y^e` with no sign check, so
  `x*(x**2)**0.5` became `x**2` (true value `-x**2` for `x < 0`) and
  `1/(x**2)**0.5` became `1/x`. Such a factor now folds as `|b|`, the exact identity
  wherever the expression is real. Found by the new relaxation soundness fuzzers.
- **The odd-power hull no longer uses the secant when the tangency is near 0
  (#2198, #2199).** For `t**p` with odd `p` over a box whose lower end is a tiny
  negative number, the tangent search started at `1e-12` and missed a root near
  `1e-16`; the secant it fell back to lies above the graph. The trigger is
  ordinary: `(1 - x)**3` with `x` in `[0, 1]` has the rounded enclosure
  `[-2.2e-16, 1]`.
- **Sound `sin`/`cos`/`tan` enclosures after argument reduction (#2190, #2193).**
  Reducing by the rounded `2*pi` was not enclosed, so `sin(1e15)` came back as the
  point 0.850 (true 0.858). Endpoint values now come from the unreduced
  arguments, and extrema near a reduction boundary are counted conservatively. The
  same rounding was fixed at four other trig sites.
- **Exponents and Hessians that are nearly special are no longer treated as
  exactly special (#2191, #2192, #2195; #2194, #2197).** `np.isclose` decided
  whether an exponent was 0, 1 or an integer, and `|H| <= 1e-300` counted as a zero
  Hessian, so `x**(1 - 2**-17)` could be certified affine or a nonconvex model
  convex. Exact tests replace both, in the convexity layer and on the LP/QP routing
  path.
- **Like terms are collected exactly (#2090, #2097, #2098, #2099, #2100; #2094,
  #2106).** `(2**53*x + x) - 2**53*x` is exactly `x`, but every float consumer read
  it as `0*x`. A row whose coefficients cancel catastrophically is now rewritten
  from an exact `Fraction` collection, including array rows, sums that are exactly
  zero beside a large term, and `verify_point` called before `solve`. Collecting
  terms of a shared sub-expression no longer walks it as a tree (exponential time
  on deep sharing).
- **`.nl` complementarity rows use AMPL's flag semantics (#2056, #2057).** The
  bound bits were swapped and the relation was taken against `x` instead of its
  bound.
- **Binary bounds are rounded after tightening (#2081, #2087)**, so a round-off of
  `1.6e-13` can no longer invert a selector's box; **LOA no longer stops on an
  unresolved re-proposal (#2082).**
- **The default GDP hull path takes the Neumaier–Shcherbina safe bound on every
  ill-conditioned OBBT probe (#2088, in #2086)**, which removes a false certificate on
  `clay0303`; spatial OBBT edges are safe bounds, and a box whose bounds cross by
  round-off is widened instead of panicking.
- **`compute_iis` no longer returns a feasible subsystem (#2093).** Finite bounds
  of a partly free vector were applied in every probe but never reported; size-1
  variables also kept their shape on the POUNCE tape again.
- **Fewer sound certificates declined.** The HiGHS MILP route accepts the
  fixed-integer LP's Neumaier–Shcherbina verdict (#2183, #2188) and certifies its
  round-off refusals on ReLU networks (#2187, #2189); the in-house Rust MILP engine
  certifies trained ReLU big-M MILPs that it used to leave undecided (#2163, #2165).
- **Deadlines.** The per-node interval objective bound stops at the deadline
  (#2071, #2073); every step of a native GDP solve, including lowering, is charged
  to `time_limit` (#2079, #2080: `stranded_gas` overran 120 s by 97 s, now by 2 s);
  under `deterministic=True`, per-NLP wall caps are role-2 budgets, so the answer
  reproduces (#2120, #2124).
- **GDP robustness (#1917).** LOA/RIC sub-NLPs keep a sparse Jacobian and Hessian
  and refuse an `i32` KKT overflow instead of panicking (#2078); the hull splits an
  unboundable `log(sum)` operand instead of refusing the model (#2076); a raising
  disjunct-configuration constructor is logged at WARNING with its traceback, not
  DEBUG (#2138).
- **A failed pickle closes its children-first scope (#2180, #2181)**, which had
  left later deep expressions pickling recursively until `RecursionError`.

- **The HiGHS MILP route no longer certifies a feasible model infeasible (#2156).**
  HiGHS's MIP answered `kInfeasible` on feasible models with continuous columns of width
  `0 < xu - xl < 1e-6`, and the route certified it, because each cross-check (the
  presolve-free solve, the other form, the coefficient-tightened form) ran the same MIP
  code. With every integer fixed at a feasible point, HiGHS still answered
  `kInfeasible` after zero LP iterations: domain propagation decided it. A HiGHS-only
  infeasible label on such a model is now reported as `error`, uncertified, with the
  reason. A Farkas proof of the root relaxation is still certified, and no `optimal`
  is affected. On the 30-network panel below, the unmerged `relu_extended` encoding
  had 8 false certified-infeasible results and now has none. The 89 correct
  certificates on the same panel are all kept. Checked by
  `python/tests/test_2156_highs_sub_tolerance_infeasible.py`, which includes a
  canary that fails once HiGHS stops mislabelling a shipped 13-row sub-model.
- **`relu_extended` and `relu_partition` certify trained ReLU networks (#2156).**
  Networks with many weights near 1e-6 to 1e-8 gave `relu_extended` auxiliaries whose
  whole range was below HiGHS's feasibility tolerance. HiGHS then reported feasible
  models infeasible, with presolve on and off, or returned a wrong optimum. A partition
  whose range is at most `NEGLIGIBLE_PARTITION_RTOL` (1e-4) of its neuron's range is now
  folded into the neuron's widest partition. Any partition gives the same MILP, so the
  integer-feasible set is unchanged, and the LP loosens by at most that fraction per
  merged partition. On the issue's network `relu_extended` now certifies −6.37458671,
  agreeing with `relu_bigm`; before, it returned `feasible` with gap 0.69. On a
  30-network panel of 2-32-32-1 tiny-weight nets, `relu_extended` went from 0/30
  certified (24 wrong or no point, 8 of them `infeasible`) to 30/30 certified and equal
  to big-M; `relu_partition` with P = 4 went from 0/30 to 30/30. Checked by
  `python/tests/test_2156_relu_negligible_partitions.py`.
- **The in-house simplex certifies LPs with huge-but-finite bounds (#2125).** A bounded,
  feasible multi-row LP with a finite variable bound in `[1e10, 1e20)` used to return
  `SolveStatus.ERROR` from `lp_simplex.solve_lp`. Measured on the issue's GDPlib
  `batch_processing` mbigm LPs at `u >= 3e16`: 7-8 of 40 agreed with HiGHS before, and
  40 of 40 now. On a seeded multi-row sweep it was 72 of 192, and is now 192 of 192.
  Three fixes, each held to the original LP's audit:
  - the row audit lets a row's own slack absorb its rounding;
  - a cold solve drops the huge sides and verifies the relaxation's answer;
  - an active huge bound is fixed and certified from duals.

  One case is still refused rather than certified: a vertex whose huge interior value
  sits in a binding row. `DISCOPT_LP_HUGE_BOUND_RELAX=0` restores the previous engine
  (bit-identical on 257 LPs measured); an unrecognized value is an error.

- **The in-house MILP driver bounds nodes of translation-invariant masters
  (#2115).** Its node bound (Neumaier-Shcherbina from the node dual) was `-inf`
  whenever an open column -- a free variable arrives split `x+ - x-` -- had a
  reduced cost zero only up to rounding. On MINLPLib `m6`'s final OA master (42 of
  86 columns free) it abstained on 3194 of ~29k nodes, so without `pyscipopt` the
  #2069 confirmation could not close the master and `m6` ended `feasible` at 60 s
  (bound 62.83, optimum 82.2569). A new last rung of the ladder
  (`lp/simplex/project.rs`) builds an enclosure of a nearby dual whose reduced
  costs on those columns are exactly zero and evaluates the bound rigorously over
  it. `m6` now certifies in 14.8 s and `m7` in 44 s with SCIP blocked; panel of 91
  instances cert-clean, certified 63 -> 64. Opt-out for A/B only:
  `DISCOPT_NS_PROJECT=0`.
- **Rounding residue of `y` no longer passes as a real sub-`tol` reduced cost
  (#2115 follow-up).** The #1595 re-pricing judged `d_j` only against its own
  terms, so a single-entry open slack (`d_j = -a y_i`) always looked real however
  small `y_i` was; the simplex entered it, refused the resulting `c^T d = 0` ray,
  and returned `Numerical` for an LP its dual had solved (13 LPs on `m6`'s
  master, 6 on `m7`'s). The noise test now also uses `||a_j||_1 ||y||_inf`, and
  such columns go through the #1953 suspect verification. Panel cert-clean and
  outcome-neutral; shipped as a verdict fix. Opt-out:
  `DISCOPT_SUBTOL_NOISE_GLOBAL=0`.
- **A convex node's NLP objective is no longer imported as its lower bound
  (#2067).** NLP-B&B (and the spatial loop's convex mode) used the objective of
  the node NLP's approximate minimiser as the node bound; it sits above the
  relaxation's optimum by the solver's residuals, and QPLIB_8153 certified a
  bound 1.57e-7 past a reference point feasible to 2.7e-15. Each convex node now
  imports a Neumaier-Shcherbina bound on its LP linearisation
  (`discopt.solvers.convex_node_bound`), valid at any point of the box; the NLP
  objective stays the incumbent value of an integral node, whose proved bound
  floors the tree bound (`safe_fathom_floor` in the tree stats; a
  `point_values=` argument on `PyTreeManager.import_results`). Opt-out for A/B
  only: `DISCOPT_CONVEX_NODE_SAFE_BOUND=0`.
- **Lowering-derived auxiliary bounds are re-derived at every solve (#2061
  review).** The split `w±` of a box MCP, the SOS1 aux and the GDP operand lift
  of an NCP pair are bounded from an interval enclosure over the model's box at
  lowering time. Widening a variable afterwards (`x.ub = 50` after declaring
  `x <= 1`) left that bound in place, and the stale big-M cut the optimum: a
  certified `optimal` -10 against a true -50. The NCP lifts had the same defect
  before #2058. `Model.solve`, `solve_model` and `save` now recompute every such
  bound (`mpec.refresh_lowering_bounds`; an unchanged model is left exactly as
  it was). A lowering read from a file carries no derivation, so widening a
  bound or moving a parameter it reads after `load` is refused at solve and save.
  An enclosure that reads discopt's default `±9.999e19` bounds now counts as
  unbounded rather than as a finite big-M.
- **`Model.if_else`'s auxiliary box is re-derived at every solve and save
  (#2061 review).** `w = m.if_else(x >= 0.5, x, 2 * x)` on `x in [0, 1]`, then
  `x.ub = 10`, `maximize(w)` was certified `optimal` at 1 against a true 10:
  `w`'s bounds were the branches' enclosure at declaration. Bounds the user sets
  on `w` are kept (the new derivation is intersected with them). A model read
  from a file has its `if_else` disjunctions recognised; a widening that the
  saved box no longer encloses is refused at solve and save.
- A GDP-lowered complementarity whose side has no finite enclosure (typically a
  box relation whose `z` is declared free) is still refused at solve, but the
  error now names the relation and the side, and says to give `z` its own
  bounds; it used to stop at `constraint '<unnamed>'`.

### Changed

- **The `pounce-solver` floor is now 0.16 (was 0.14 in v0.11.1; #2132 raised it to
  0.15 during this cycle)**, for both the core dependency and the `pounce` extra.
  POUNCE 0.16.0 fixes a false infeasibility verdict at a point that satisfies the
  model (most visible under L-BFGS), makes declared complementarity much faster on
  large models (wide paired rows are lifted into a variable) and complementary to
  `tol` rather than `sqrt(tol)`, and classifies two more convex infeasibility cases
  correctly. 0.15.0 added the declared-complementarity driver and capped the
  slack-row inertia perturbation. Neither has an in-memory solve report, so
  `_pounce_report.py` keeps its temporary-file route. The Pyodide wheel in
  `crates/discopt-wasm/web/wheels/` is still 0.14.0; it is built in the POUNCE
  repository and is updated separately.
- **Flags graduated to default ON this cycle** (the measurement behind each is in
  its PR and in `docs/dev/flag-retirement-audit.md`; `=0` opts out):`DISCOPT_ROUTE_ABANDON_CROSS_CHECK` and `DISCOPT_OA_SOC_OUTER`
  (`portfol_classical050_1` now certifies, #2059, #2064);
  `DISCOPT_SUBNLP_REDUCED`, `DISCOPT_HEUR_FIXING_SCREEN`,
  `DISCOPT_ROOT_WARMSTART_FIRST`, `DISCOPT_GDP_LOA_PROPOSER`,
  `DISCOPT_GDP_LOA_PROPOSER_BOUND` and `DISCOPT_ROOT_PUMP_SKIP_WITH_INCUMBENT`
  (#2143, #2166); `DISCOPT_DUAL_PROOF_PROPAGATION` and
  `DISCOPT_HULL_EXACT_PERSPECTIVE` (GDPlib `cstr` certifies under big-M, #2142,
  #2169); `DISCOPT_HEUR_WALL_COST` (#2176, #2175);
  `DISCOPT_GDP_CONFIG_ROOT_SKI` (#2182, #2184).
- **The root-pump skip requires a closed gap (#2170, #2175).** It skipped both root
  feasibility pumps whenever any incumbent existed; it now requires that incumbent
  to meet the solve's own gap test.
- **`DISCOPT_OBBT_NS_STRICT` (#2077)**, a documented opt-out (default OFF):
  tighten OBBT/DBBT only to the Neumaier–Shcherbina safe bound.
- **Bound-neutral speedups.** The nonlinear FBBT scan skips rows a rule
  structurally cannot match (#2159); curvature proofs that must abstain are skipped
  when the Hessian at a point of the box is provably indefinite (#2160); the
  multiple-big-M GDP LP relaxation is sparse and memoized (#2075).
- Measured and not adopted, so absent from this release: per-LP caps on
  persistent OBBT probes (#2065, #2068), `DISCOPT_HULL_PLAIN_EQUALITY` (#2137),
  `DISCOPT_SUBNLP_FBBT_BOX` (#2141), `DISCOPT_ROOT_FIXPOINT_EVEN_SPLIT` (#2162),
  `DISCOPT_NLP_LADDER_SCOPED` (#2161, retired in #2177) and
  `DISCOPT_KERNEL_PRESOLVE` (#2168, #2171). Their measurements are in
  `docs/dev/flag-retirement-audit.md`.

- **The open branch-and-bound frontier has a memory budget, on by default (#2092).**
  `DISCOPT_FRONTIER_MEMORY_MB` (default 2048 MiB; `0` = no budget) becomes an open-node
  cap for the native spatial kernel and the Python-tree loops. A search whose gap never
  closes keeps every frontier node live, and on 1-hour runs that reached 28–42 GiB. A
  solve with no `max_nodes` can therefore now end with `node_limit` once its frontier
  reaches the budget (never before 1,000 open nodes), with the incumbent and a valid
  bound; it stops, it never prunes. Raise the budget on a machine with more memory, or
  set `0` for the old unbounded behaviour. The same release cuts what each open node
  stores (measured: about 37% less frontier growth in the native kernel, 48% less per
  open node in the Python tree): sibling nodes share their parent's box, and in the
  Python tree also the parent solution and basis.
- **`.nl` complementarity rows with flag 3 (both bounds) or flag 0 (free
  variable) are now imported (#2058)** as a box MCP and as `body == 0`
  respectively, instead of refused. Flags 1/2 are unchanged.
- **OA convexity certification uses a Taylor form for one-variable rows (#2062).** A row whose
  curvature depends on a single variable is now tested piece by piece with a Taylor expansion
  of `f''` with a Lagrange remainder (new `_relax/convexity/interval_jet.py`) before #2054's
  interval-Hessian bisection. The PFR rows `(1-k)(e^t-1)/(e^{(1-k)t}-1)` and
  `(1-k) t e^t/(e^{(1-k)t}-1)` now certify in ~50 pieces instead of 2048-8192, so they get OA
  cuts. On a 40-model reactor-choice panel under `gdp_method="loa"`: certified 20 -> 25,
  0 lost, LOA iterations 93 -> 48. Default ON; `DISCOPT_OA_CONVEXITY_TAYLOR=0` restores the
  previous behaviour.

### Known issues

- **On macOS/arm64, MINLPLib `nous1` no longer certifies within 150 s (#2202).**
  With `DISCOPT_DUAL_PROOF_PROPAGATION` on (the new default) the tree stalls at a
  valid bound of 1.3457 (optimum 1.5671); with `DISCOPT_DUAL_PROOF_PROPAGATION=0` it
  certifies in about 11 s. Linux is not affected (25.5 s with the flag on). No bound
  or answer is wrong. Bisected to #2169.
- **On macOS, importing `cyipopt` and then `torch` in one process aborts it**
  (`OMP: Error #15`: two copies of `libomp`). This is an interaction between those two
  packages' bundled OpenMP runtimes, not discopt code, but it affects a process that
  uses `nlp_solver="ipopt"` and the torch reader together, in either import order.
  Run the two in separate processes until the runtimes are reconciled. Since the next release discopt raises
  `OpenMPRuntimeConflictError` instead of letting the process abort.

## [0.11.1] - 2026-10-29

A debugger follow-up to 0.11.0: the built-in frontends now show the node
lineage that 0.11.0 put on `DebugContext`. No change to solver math.

### Added

- **The REPL and the JSON protocol show node lineage (#2049).** 0.11 put each
  node's parent, depth, creating branch and status on `DebugContext` (#2043), but
  the shared command engine never read it, so only a custom Python `Frontend`
  could see the tree.
  - `print node <i>` adds `parent`, `depth`, the creating branch as text
    (`x <= 0.5`, `y[1] >= 2`, or `root`) and `status`, in the printed lines and
    in `data`. It also works where the route reports lineage but no box.
  - `print nodes` prints one line per node with parent, depth, branch and
    status; `data["nodes"]` holds every row.
  - New `print created` (at `after_process`) lists every child the batch made,
    including those pruned before selection. Elsewhere it prints "no children
    created at this checkpoint".
  - The JSON `pause` event carries `batch` (`ids`, `parent`, `depth`,
    `branch_var`, `branch_side`, `branch_value`, `status`) when the route reports
    lineage, and `created` in the same layout at `after_process`. `n_batch` is
    kept. The `hello` capabilities advertise `pause_batch_lineage` and
    `pause_created`.
  - Branch text uses the model's variable names on the Python tree. The pure-Rust
    MILP hook carries no model, so it prints `x[j]`. A model whose size disagrees
    with the tree's box width is not used for names.
  - Only the debugger's output changes. No solver math is involved.

## [0.11.0] - 2026-10-29

A debugger release. `Model.solve(debug=...)` is no longer silently bypassed on
any route, and the debugger now reports the search tree itself. Plus one
correctness fix to L3 sensitivities. No change to solver math: a solve without a
debugger takes the same route and gives the same node count and objective
(bound-neutral panel, 19 corpus instances, #2046).

### Added

- **The debugger reports each node's parent, depth, creating branch and status
  (#2043, #2046).**
  - `DebugContext.batch_lineage` (`after_select` .. `after_process`) and
    `DebugContext.created` (`after_process`: every child the batch made,
    including those pruned before selection) are `discopt.debug.NodeLineage`
    arrays: `parent` (-1 for the root), `depth`, `branch_var`, `branch_side`
    (`"down"`/`"up"`), `branch_value` (the bound the branch imposed) and
    `status` (`branched`/`pruned`/`fathomed`/...). Shortcuts:
    `batch_parent`, `batch_depth`, `batch_branch_var`, `batch_branch_side`,
    `batch_branch_value`.
  - Same fields on the Python tree and the Rust MILP engine. The branch is
    recorded when the child is created (`Node.branch` in the Rust core), so a
    later tightening of the child's box does not change it.
  - `PyTreeManager.node_lineage(ids)` and `PyTreeManager.last_created()`.
  - A frontend no longer has to rebuild the tree from box containment, which
    was O(N^2) and missed children pruned before they were selected.
- **`discopt.debug.instruments_this_solve()`** (#2042): True when a debugger is
  attached to the outermost solve.

### Fixed

- **`Model.solve(debug=...)` was silently bypassed on several routes (#2042,
  #2045).**
  - The native spatial kernel fires no checkpoint, so a debugged continuous
    nonconvex solve recorded nothing and still returned `optimal` (105 nodes,
    0 checkpoints). An attached debugger now routes the solve to the Python
    tree, as the callbacks already did, and the existing route warning names
    `debug`.
  - A pure MILP took HiGHS, which fires none either. With a debugger attached
    it now takes the Rust MILP engine, which fires them through its hook.
  - Routes with no tree to step through (LP, convex QP/NLP, the convex-MINLP
    decomposition) now warn, naming the route, when a debugged solve fires no
    checkpoint at all. `DebugSession.checkpoints_seen` counts them.
- **L3 sensitivities keep every equality row in the KKT system, whatever
  `active_tol` (#2039).**
  - `find_active_set` counted an equality as active only when `|g(x*)| < tol`,
    with the bound-activity tolerance `active_tol`. A converged solve leaves
    equality residuals at the solver's tolerance: measured at ~1e-11 on a
    water-gas-shift steady state under pounce 0.14, ~1e-20 under pounce 0.10.
  - So a caller that tightened `active_tol` (1e-13, so that tiny positive
    variables are not read as pinned) silently lost equality rows. The reduced
    system came back either singular (`l3_failed`) or finite and wrong:
    `min (x-1)^2+(y-2)^2 s.t. x+y == p` returned `dx/dp = 0` instead of `1/2`,
    with no failure flag.
  - Equalities are now always active; `tol` decides inequality and bound
    activity only. L3 already refuses a non-`OPTIMAL` solve, so the point is
    feasible.
  - Found by discopt-mkm, where degree-of-rate-control values went wrong
    after the 0.10 upgrade.

## [0.10.0] - 2026-10-28

### Added

- **The Claude Code bundle installs with knowhow v0.3
  (`uvx knowhow add jkitchin/discopt --all`) (#2016).**
  - New Agent Skill `discopt` (`python/discopt/skills/skills/discopt/SKILL.md`):
    building a model, solving it and reading a `SolveResult`. Because it follows
    the Agent Skills spec, it also works outside Claude Code.
  - Root `commands/`, `agents/` and `skills/` symlinks point into the package
    data, so knowhow and `npx skills` find the 8 commands, 17 agents and the
    skill at the repository root. `knowhow validate --strict` is clean.
  - `discopt install-skills` now also installs skills, to `.claude/skills/<name>/`.
    `discopt.skills` gains `skills_dir()` and `iter_skills()`.

- **`dm.external` and the spectral norm `dm.norm(X, 2)` run without JAX, and the
  spectral norm certifies (#1903).**
  - The default tape evaluator now supports numpy-evaluated "holes"
    (`discopt/_tape_holes.py`). The node becomes extra tape columns filled by
    numpy (the caller's `fn`/`jac`/`hess` for `dm.external`; SVD-based value,
    gradient and Hessian for σ₁), folded back into the model's variables by the
    chain rule. It matches the JAX evaluator to 3e-15.
  - Building a `dm.external` block no longer imports JAX.
  - σ₁ of a matrix also gets a relaxation: dual-norm cuts `w >= uᵀXv` plus
    interval bounds. It routes to the spatial branch-and-bound, because it is
    non-differentiable where singular values tie, which is where its minimizers
    sit.
  - Box maximization, `min σ₁` with a tied optimum and a small MINLP all certify
    at their exact optima.

- **Matrix 1-/inf-norms certify, and more models run without JAX (#1873 second
  follow-up).** `dm.norm(X, 1)` / `dm.norm(X, "inf")` of a 2-D `X` (largest
  absolute column / row sum) are evaluated by the default tape evaluator,
  relaxed through the existing abs/max envelopes, and routed to the spatial
  B&B like vector norms. They used to need JAX and had no dual bound: `min
  norm(X, 1)` on a 2x3 `X` stalled at 3.91 against the optimum 1.0. `dm.prod`,
  `max`-norms over more elements than the tape's nesting limit (10,000) and
  `dm.sum` of a zero-size array also lower on the tape now. The spectral norm
  `dm.norm(X, 2)` still needs `discopt[jax]`.

- **`sign` has a relaxation, so models containing it can be certified (#1873
  follow-up).** It used to be refused by the canonicalizer, which left such models
  with `bound=None`. The default engine now relaxes `sign(t)` by the closed convex
  hull of its graph over the argument box. Discontinuous terms certify only once
  branching separates `t < 0` from `t > 0`; a box keeping `0` inside stays loose.

- **`discopt.ml.train()` and `discopt.dae.fit` run without JAX (#1873 follow-up).**
  The POUNCE tape now lowers stacked (batched) matmul, which `TrainableNetwork`
  emits per layer, and array-valued Gauss-Newton residuals. Those models move from
  the JAX evaluator to the tape on JAX installs too: same iterations and objective
  on the four reference training models, about 10× less wall time per fit.

- **`solver="scip"`: hand the whole model to SCIP (#1784; `pip install discopt[scip]`).**
  Like `solver="gurobi"`, this bypasses discopt's own solvers. Unlike it, it
  accepts general MINLP models. The expression DAG is translated in memory into
  PySCIPOpt expressions, with no `.nl` file and no subprocess. Vectorised
  constraints, fast-API rows and disjunctions are supported; disjunctions are
  lowered with `gdp_method` first. A function SCIP cannot express exactly
  (`atan`, `erf`, `min`/`max`, `dm.custom`) raises `ScipUnsupportedError`; it
  is never approximated. **Nothing the route returns is certified**: a SCIP
  `optimal` is reported as `status="feasible"`, and a SCIP `infeasible` or
  `unbounded` as `status="unknown"`, all with `gap_certified=False` and
  SCIP's bound tagged `bound_source="external_solver"` (new). On MINLPLib
  `ex1252a`, SCIP's presolve certified a bound past the true optimum. SCIP's
  point is re-verified by discopt. An answer resting on SCIP's numerical limits
  (a pole, a value past `numerics/hugeval`) carries no bound.

- **`dm.sum` folds per-element linear sums (#1712; `DISCOPT_SUM_CANONICAL=0` opts out).**
  `dm.sum(c[i] * x[i] for i ...)` builds one Python node per term, and every
  solver pass walks each one. Now the terms that name every entry of a variable
  exactly once, each as `x[i]`, `-x[i]` or a scalar constant times `x[i]`,
  become `dm.sum(C * x)`. A `Parameter` coefficient is never folded. Sums under
  32 terms and partial or repeated coverage are left as written. On the issue's
  90,000-variable transport LP, `solve()` takes 2.7 s with the fold and 9.0 s
  without (54.5 s before #1712). Results are unchanged on a 26-instance OFF/ON
  panel (`docs/dev/performance-plan.md` §78.2).

- **On/off (semicontinuous) units in `LinearTreeFormulation` (#1707).** The new
  `active=` argument takes `True` (a `{prefix}_active` binary is created) or an
  existing binary expression such as `on[t]`. When the unit is off, the inputs
  and outputs are forced to zero and no leaf is selected; when it is on, the
  tree applies as before. Both the hull and big-M encodings support it, with
  big-M constants computed over the input box extended to include the origin.
  Tests compare the on/off MILP with brute-force enumeration including a fixed
  cost on the binary.

- **Linear model decision trees in `discopt.ml`: `LinearTreeDefinition` and
  `LinearTreeFormulation` (#1703).** Trees with oblique (hyperplane) splits and affine
  leaves are read from the solver-neutral v1 `hyperplane_tree` spec written by
  jax-ldt and `difftree.export.to_spec`, with no dependency on either package,
  and embedded as a MILP with either the hull (disaggregated, no big-M) or the
  big-M encoding. Splits are separated by `split_eps * ||a||` on both sides,
  following `TreeEnsembleFormulation` (#1447). `add_predictor` accepts a
  `LinearTreeDefinition`, a spec dict, or a spec `.json` path
  (`method="hull"` by default, or `"bigm"`). Tests compare both encodings with
  an exact per-leaf LP enumeration and check that the tree evaluated at the
  returned point reproduces the returned outputs.

- **POUNCE Gate-1 phase-changing flash feasibility check** (#1526). A reusable
  ethane/n-butane benchmark rebuilds POUNCE's MPCC fixture with algebraic
  Peng--Robinson root identities, explicit root-count and nontrivial-stationary-
  point disjunctions, and the original named complementarity pairs. GDP and
  SOS1, warm-started from the POUNCE point, recheck its feasibility and regime
  (not an independent exact solve); a fixed-branch Scholtes formulation
  retains the distinct local/no-bound contract. The five-point PR path and
  optional 34-point runner preserve source and lowered residuals separately and
  augment a real POUNCE artifact under the shared version-2 JSON schema.

- **`SolveResult.solve_report`: POUNCE's structured solve report** (#1534). On
  the routes that make a single POUNCE call (the continuous single-NLP route, the
  continuous QP route, and the LP route when POUNCE answered it) the result now
  carries the `pounce.solve-report/v1` document, the same data as
  `pounce --json-output <file> --json-detail full`: iteration count, the
  per-iteration trajectory (objective, `inf_pr`, `inf_du`, `mu`, step sizes,
  regularization, line-search flag), restoration counts, and timing. It is `None`
  on branch-and-bound routes, as `kkt` is. Tested against the table POUNCE prints
  on the same solve: the main-phase rows match column for column except `inf_pr`,
  which in the report is POUNCE's internal slack-form residual. The inner
  restoration rows (`24r`, ...) are not in the report; only the `"R"` entry row and
  the counts are. Both gaps are on the POUNCE side (jkitchin/pounce#979). Costs about 1 ms per solve to
  write and parse; branch-and-bound node solves do not request it. Also exposed
  as `solve_report=True` on `solvers.nlp_pounce.solve_nlp`, `lp_pounce.solve_lp`
  and `qp_pounce.solve_qp`.

- **`Model.piecewise` / `dm.piecewise`: declared piecewise-linear functions**
  (#1482). `y = m.piecewise(x, breakpoints, values, method=..., name=...)`
  declares a tabulated univariate function (a pump curve, a tariff schedule, a
  property table) and returns a variable equal to its piecewise-linear
  interpolant; `values` may also be a callable sampled at the breakpoints, and an
  array input applies the function elementwise. The call lowers, at declaration,
  to one of four **exact** MILP encodings, so the model solved is the model
  declared and solves certify as usual: `"incremental"` (default), `"log"` (the
  Gray-code SOS2 embedding from `_relax/embedding.py`, which thereby gains its
  first production caller), `"disaggregated"`, and `"sos2"` (a declared
  `Model.sos2` set). Default chosen by measurement: on two interleaved panels of
  seeded random nonconvex tables (60 + 75 runs,
  `discopt_benchmarks/scripts/piecewise_method_panel.py`, every run certified and
  all methods agreeing on every objective) `"incremental"` had the lowest shifted
  geometric-mean wall time (0.857 s / 0.509 s) against `"log"` (0.867 / 0.671),
  `"disaggregated"` (1.427 / 0.786) and `"sos2"` (4.629, roughly 40x slower on
  33-breakpoint tables because its generic lowering adds O(n^2) rows). An input
  whose domain is not inside the breakpoint span — an infinite bound included —
  raises `PiecewiseDomainError` instead of being silently clamped; the check is
  recorded on the model, repeated by `validate()` before every solve (so a bound
  widened afterwards is caught), and carried through `dm.dumps`/`dm.loads`.
  Repeated breakpoints (jumps) and multivariate tables are refused. New notebook
  `docs/notebooks/piecewise_linear.ipynb` and gallery example
  `example_piecewise_pumps`.

- **`dm.nonlinear_to_pwl`: piecewise-linear approximation of nonlinear terms**
  (#1482, the second half). Replaces every maximal univariate nonlinear
  subexpression of a bounded scalar input by a PWL MILP construct, on a copy of the
  model (the original is never mutated); multivariate terms, vector nodes,
  `Parameter`-dependent terms and unbounded or huge-range inputs stay exact and are
  reported in `.skipped`. A PWL approximation is not a relaxation, so the
  certificate question is answered explicitly by two modes:
  - `mode="outer"` (default) is a **rigorous outer approximation**: `w - chord`
    is confined per segment to a band that provably contains `g - chord`, the
    intersection of a direct interval evaluation and two mean-value tapers with
    `g'` enclosed by interval AD (`monotonicity.derivative_enclosure`, new; the
    module leaves `incubating`). The relaxation's bound is therefore valid for the
    original model; the transformed solution is verified on the original (and
    polished by a local NLP with integers fixed), and the result is `optimal`/
    `gap_certified=True` only when that verified incumbent meets the bound.
    Otherwise the partition is refined (the relaxed point plus the widest tenth of
    the segments, capped at `max_breakpoints`) and re-solved; an infeasible
    relaxation certifies infeasibility of the original. Every band is also
    self-checked against point enclosures at build time, and a bound that passes a
    verified objective raises -- both guards are exercised by mutation tests.
  - `mode="approximate"` uses the chord interpolant and **never** carries a bound
    (`bound=None`, `gap_certified=False`, `algorithm_route` states the model solved
    was an approximation); `feasible` only for a point verified on the original.

  Measured over the in-repo corpus instances with a reference optimum
  (`discopt_benchmarks/scripts/nonlinear_to_pwl_corpus_panel.py`): outer mode, 0
  soundness violations; approximate mode, 0 contract violations. It is **slower**
  than discopt's own spatial branch-and-bound on those instances, and is offered as
  the tool for producing a MILP on purpose, not as a faster default. Gallery
  example `example_valve_point_dispatch` (Walters & Sheble 1993).

- **`dm.external`: external functions with caller-supplied derivatives (#1478).** — the
  grey-box node, discopt's analogue of Pyomo's `ExternalGreyBoxModel`. Wrap a
  compiled simulator, a subprocess or a legacy kernel by supplying `fn`, `jac`
  and (for the NLP path) `hess`; discopt consumes them instead of trying to
  differentiate the body. This closes a real gap: measured before this existed, a
  plain-numpy body failed on *every* path including `solver="direct"` with
  `TracerArrayConversionError`, and a hand-rolled `jax.custom_jvp` got its
  Jacobian consumed and then died on `hessian(): Pure callbacks do not support
  JVP`, ending `status="error"` with the incumbent withheld.

  The mechanism is **nested** `jax.custom_jvp` — one rule contracting the
  caller's Jacobian with the tangent, and the Jacobian itself a `custom_jvp`
  function whose rule contracts the caller's Hessian. That second level is what
  makes the block twice differentiable. Validated against an analytic Hessian and
  a symbolic twin before implementation: 9/9 exact agreement (0.000e+00),
  including under `jit` and in the forward-over-reverse HVP pattern POUNCE
  requests; end-to-end through `Model.solve()` the external model matched its
  symbolic twin to 1.558e-08 on the objective and 1.821e-08 on `x`
  (constraint residual 4.842e-12). No evaluator or solver-core change was needed.

  It reuses `CustomCall`, so it inherits that contract **unchanged and
  deliberately**: no global certificate (`status="feasible"`, `bound`/`gap`
  `None`), a hard refusal with integer/binary variables, and a refusal from `.nl`
  export. `jac` is required — for a genuine black box the honest tool is
  `dm.custom` with `solver="direct"` — and a model containing a Hessian-less
  block is refused up front with a message naming both fixes rather than failing
  deep inside POUNCE.

- **discopt runs in the browser (#1474, #1476).** `crates/discopt-wasm/web/` is a single static
  page — CodeMirror editor, console, Run button, and a dropdown with one model
  per problem class — that installs discopt and `pounce-solver` as emscripten
  wheels into Pyodide 0.28.3 and solves entirely client-side. It is published
  with the documentation at `/wasm/`, linked from the landing page and from the
  new `docs/browser.md`. Both wheels are committed rather than built in CI,
  because building one needs ~1 GB of toolchain; `build-wheel.sh --check` and a
  load-time check in `worker.js` guard against a version-stale wheel.
  `crates/discopt-wasm/tests/examples_in_pyodide.mjs` solves all six examples in
  a real Pyodide interpreter as part of the docs workflow, which is the only
  check that catches browser-only failures.

- **A named transformation registry, `discopt.transformations`, plus `Model.clone()` (#1486).**
  `apply_to` changes a model in place, `create_using` works on a `Model.clone()`, and `check` returns a model diff without solving.
  `copy.deepcopy(Model)` used to raise on `from_nl`, solved and fast-API models. It now copies them (`Model.__deepcopy__`).
  Bound-neutral: the solver's call sites now go through `Transformation.apply`. A 115-case panel shows no change.

- **`Model.to_latex()` produces publication typography (#1517).**
  Coefficients are now exact by default and rounding is opt-in through `precision=`. The old 6-significant-figure rounding changed 82 of 11,294 corpus rows.
  New `standalone=True` gives a compilable document.
  Fixed: MathJax failed with "internal buffer size exceeded" on models larger than about 5 KB (e.g. casctanks), and a builtin `sum()` of about 3000 terms raised `RecursionError`.

- **`Model.solve(milp_backend="highs"|"native")` selects the engine for pure LP/MILP (#1538).**
  `"native"` runs discopt's own LP/MILP branch and bound. It accepts `milp_cuts=False` and `branching_rule=` (`pseudocost`, `most_fractional`, `least_fractional`, `strong`).
  Fixed: `node_callback` and `cut_callback` were silently ignored on pure-MILP routes (0 calls measured). Now a `node_callback` keeps the solve on the MILP tree and a `cut_callback` sends it to spatial B&B. A MILP with callbacks therefore runs on a discopt engine, which is slower, rather than on HiGHS.
  Two combinations are refused: `"highs"` with any callback, and `nlp_bb=True` together with an explicit `milp_backend`.

- **`solver="pounce"` runs a single POUNCE interior-point solve (#1539).**
  LPs and QPs proved PSD report `optimal`. Every other model reports `local_*` with no bound. `pounce_options` is an alias of `ipopt_options`.
  Refused: integer variables, GDP/SOS constraints, lazy constraints or callbacks, and any `nlp_solver` other than `"pounce"`.

- **`Model` can be pickled, and serialized documents are checked when they load (#1748).**
  `pickle` used to raise on solved, `from_nl` and fast-API models. For `from_nl`, the source's SHA-256 digest is checked.
  **False certificate fixed:** an out-of-range `active_value` in a loaded document dropped its row, and the relaxed optimum was then certified.
  Also fixed: copies lost decomposition marks; registered atoms lost their envelope (31 vs 5 nodes); deep expressions raised `RecursionError` (now verified at 50,000 levels); 18 attributes set after `__init__` were silently dropped. Schema 1.3 -> 1.4.

- **A schema version policy and `discopt upgrade-model` (#1776, #1783).**
  Unknown keys are refused, including nested and repeated keys. A newer minor version loads with `SchemaVersionWarning`. Keys starting with `x-` are annotations.
  Pickles carry a format stamp: a different layout raises `TypeError`, and a different version warns with `ProvenanceSkewWarning`.
  New CLI: `discopt upgrade-model <in> [<out>] [--check] [--import MODULE]`. Also fixed: a real objective stored in the placeholder slot was lost without warning.

- **Serialization now covers logical, GDP and indexed-model state, schemas 1.5-1.7 (#1785, #1801, #1803).**
  1.5 saves `Model.logical` constraints, which used to be refused, and complementarity-lowering rows, which used to be dropped.
  1.6 saves `None`/`Ellipsis` indices (`DAEBuilder.add_control`, `TrainableNetwork`) and a disjunction used as a disjunct member.
  1.7 saves Disjunct-block state: nested blocks, OR blocks and local variables.

- **The serialization reader is hardened by fuzzing and a builder sweep (#1788, #1797, #1805).**
  Fuzzing with hypothesis found these, now fixed: a negative CSR column index wrapped onto another variable; an `indptr` overrun caused a Rust panic; `{}` was read as an empty list; the nested atom `sq(sq(x))` lost its outer tag.
  A `Model.disjunction` nested inside `either_or` crashed dumps, pickle, deepcopy, `clone` and `create_using`. This was found by the 56-case builder sweep.
  Types are now checked at decode time. A disjunct indicator mapped to a continuous column used to load, and the solve then ran on a different model with no warning. `transform_current_disjunctive_state` also no longer leaves `start` stale.

- **Faster and leaner model serialization (#1804, #1807, #1820).**
  Unpickling a 200k-node model takes 147 ms instead of 327 ms.
  Writes are streamed and reads are lazy, with the format unchanged. Peak memory falls 34-55 % at about 5-8 % more time; for example, `dumps` on acopf_caseactivsg70k_qcqp goes from 3.35 to 1.83 GB.

- **GDP modeling: indicators, nested blocks, OR semantics and disjunctive state (#1782, #1789, #1791, #1795).**
  `either_or` returns its disjunction. `d.indicators` are `BooleanVar`s created on first use. `gdp_tree` exposes the structure. `DeclaredLogic` now requires the selected disjunct to hold, and `simplex` refuses indicators that have been read.
  Added `Disjunct.add_disjunction`, `Disjunct.subject_to(m.disjunction(...))` and local variables through `Disjunct.variable`. Rows added after lowering used to be lost without warning; they now raise.
  Added `gdp.state.reduced_subproblem`, `fix_disjuncts` and `transform_current_disjunctive_state`, which returns a reversible token.
  OR (at-least-one) semantics work under big-M, `auto`, `simplex` and `binary_multiplication`; `hull` and `mbigm` refuse them.

- **`discopt.pyomo.gdp.from_pyomo_gdp` converts a Pyomo GDP model to native discopt (#1800).**
  `check_evaluation_parity` compares how the two models evaluate.

- **New GDP lowerings and reformulations (#1821, #1838, #1851, #1853, #1857, #1860).**
  `hull` now lowers nested disjunctions. An explicit `gdp_method="hull"` on nested blocks used to fall back to big-M; the bounds are now as tight or tighter. A bug that dropped the content of hulled blocks with no rows is fixed.
  New `gdp_method="binary_multiplication"`, `gdp.cuttingplane`, `gdp.partition_disjuncts` / `between_steps` (P-split), `gdp.basic_step.apply_basic_step` and `gdp.bilinear`.
  A user-supplied `big_m=` on `either_or`/`disjunction` is validated by LP. If the value cannot be certified the certificate is withheld, and an M that is provably too small is refused.

- **Default-OFF GDP relaxation options (#1824, #1837, #1884).**
  `DISCOPT_MBIGM_CONDITIONED`, `DISCOPT_GDP_BOUND_PRETRANSFORM` (with `gdp.bound_pretransform`) and `DISCOPT_HULL_CONIC_QUADRATIC`. All three are default OFF.

- **Native GDPopt-style algorithms: `loa`, `gloa`, `lbb`, `ric`, `enumerate` and `ldsda` (#1861, #1864, #1865, #1872, #1880, #1887, #1890, #1897, #1900).**
  These are selected with `gdp_options`. They share building blocks for masters and subproblems and initialization strategies. `enumerate` takes `max_configurations` and propagates logic: syngas goes from 8,388,608 to 1,440 configurations.
  `loa` defaults to `subproblem="global"`. On the gdp_parity panel it solves 12 instances instead of 8, with 0 incorrect.
  Default-path changes: one-hot searches skip pinned binaries (33.7 s -> 0.68 s), and `integer_local_search` uses the node box. On the MILP path, an `ITERATION_LIMIT` result with no incumbent used to return a zero vector as its point; it now returns `x=None`.
  Fixed: the converter's constant folding crashed on an empty `lor()`.

- **A proof of infeasibility from `lp_nlp_bb` now has `gap_certified=True` (#1882).**

- **New `SolveResult.termination` field says why a solve stopped, and every gap is computed by one formula (#1590).**
  Its values are listed in `discopt.status.TERMINATION_REASONS`: `gap`, `exhausted`, `node_limit`, `time_limit`, `iteration_limit` and `interrupted`.
  Reported gaps now all use `|obj - bound| / max(|obj|, |bound|, 1e-10)`, so some values differ slightly from earlier releases.
  An invalid POUNCE option now raises `PounceOptionError` naming the bad key, instead of failing opaquely on an indefinite QP.

- **New `Model.convexity()` reports what discopt can prove about a model's convexity, returning a `ConvexityReport` (#1663, #1684).**
  It uses the same PSD predicate as the solver. An early version overclaimed, and #1684 corrected that before release.

- **New `Model.solve(highs_options={...})` passes options straight to HiGHS (#1648).**
  Also new: `discopt.export.nl_column_order`, which gives the `.nl` column order. OA progress is now logged at INFO level.

- **Badly scaled models now trigger a warning before the solve (#1483, #1693).**
  It fires when the coefficient range exceeds 1e9. The data is available from `PyModelRepr.scaling_diagnostics()`. The check is default-ON, and `DISCOPT_SCALING_DIAGNOSTICS=0` turns it off.
  The check has an expansion budget, so it no longer hangs before the solve on large models (#1693).

- **Sensitivity results now carry the objective's derivative (#1641).**
  `SensitivityResult.dobjective_dp` and `predict_objective` are new. The old prediction was a constant.

- **QP warm starts now carry the dual iterate (#1684).**
  `Model.solve(warm_start=<previous result>)` on the qp-ipm route seeds POUNCE with the full primal-dual iterate, which is exposed as `SolveResult.pounce_qp_iterate`.

- **New `nonsmooth.epigraph` transformation, applied by default on the mip-nlp route (#1501, via #1511).**

- **Squared-form second-order cones are recognised as convex (#1936).**
  A row `sum w_i a_i**2 + c <= k t**2` with `t >= 0` provable on the box is
  rewritten exactly to `sqrt(sum w_i a_i**2 + c) <= sqrt(k) t` before the
  convex-MINLP router, so it takes the convex route instead of spatial B&B.
  `Model.convexity()` reports the rewrite as `"squared_soc"`; row duals are mapped
  back to the row as written (withheld with a warning at the apex `t = 0`).
  Same PR: `min s s.t. sqrt(x0**2 + x1**2) <= s` used to end `feasible` with no
  gap (a NaN at `x = 0`) and now returns `optimal 0`.

- **The convexity detector classifies `c ** f` and sign-proven `g ** n` (#1878).**
  `2 ** x` (constant base `c > 0`) and integer powers `n >= 2` of a non-affine
  base with a proven sign now get a DCP verdict instead of UNKNOWN. MINLPLib
  `cvxnonsep_pcon20/30/40` go from an open gap at 120 s to optimal in 4.6 / 37.9 /
  71.8 s. Default ON; `DISCOPT_POWER_COMPOSITION=0` restores the old classifier.

- **`solver="pounce"`: `qp_*` options and per-attempt statistics (#1992, #1985).**
  `qp_presolve`, `qp_reg`, `qp_hsde`, `qp_equilibrate` and `qp_crossover` are
  forwarded to POUNCE's QP solver (an older pounce that lacks one gets a refusal
  naming the version). Reports carry `statistics["attempts"]` and
  `total_iteration_count`; `iteration_count` stays the published call's own.

- **GDP-LOA/GLOA/RIC cap each global subproblem and log every iteration (#1997;
  #1984).** One subproblem could use the whole budget (849 s of 3600 s
  in the reported case). The default cap is a tenth of the run, within [1 s, 30 s];
  `gdp_options["subproblem_time_limit"]` sets it. A capped, uncertified subproblem
  leaves the master with its valid bound instead of being re-proposed; on the
  reported flowsheet the run used to stop at 2276.14 against an optimum of
  1945.96. LOA logs one INFO line per iteration to `discopt.solvers.gdpopt_loa`.

- **New `termination="unresolved"` for a search that removed a subtree without proof (#1896).**
  `discopt.status.TERMINATION_UNRESOLVED`. It is reported when a tree drains after a
  #467 pin, a non-rigorous sentinel fathom or an open #598 floor. `"exhausted"` now means
  only a complete search (#1585). Before this, such runs reported `"exhausted"` with an open
  gap (e.g. `haverly`: 69 nodes, bound −475 against the optimum −400).

- **Documentation: new notebooks, merged duplicate pages and install guidance for the
  skill bundle (#1602, #1737, #1488, #1477, #2019).**
  - `docs/notebooks/relu_embedding_scaling.ipynb`: ReLU embedding scaling against
    OMLT 1.2.2 + HiGHS, depth vs width at a fixed neuron budget, and best practices drawn
    from those measurements (#1602).
  - `docs/notebooks/external_greybox_pipeline.ipynb`: a pipeline-sizing model with a
    Colebrook friction-factor grey box through `dm.external`, compared with its symbolic
    twin (`optimal`, `gap_certified=True`) (#1737).
  - The Pyomo-solver and parameter-estimation topics each had two pages; each is now one
    notebook (`pyomo_solver.ipynb`, `tutorial_estimation.ipynb`) with nothing dropped (#1488).
  - The README gains a "Related projects" section (#1477).
  - The `discopt` Agent Skill and five commands now tell a new user how to install the
    package (PyPI wheels, Python 3.12+, extras); `/debug` separates PyPI from source-install
    remedies (#2019).

### Changed

- **The `highspy` requirement is now `>=1.11,!=1.12.0` (was `>=1.10`)**, for both
  the core dependency and the `highs` extra.
  - 1.10.0 cannot run the `lp_nlp_bb` HiGHS master. It rejects the
    `mip_heuristic_run_rins`/`_rens` options that #2025 sets, and it lacks
    `Highs.clearCallbacks` and an ndarray `mip_solution` in the callback. The
    default convex route caught the error and fell back, so only an explicit
    `mip_nlp_method="lp_nlp_bb", milp_solver="highs"` solve crashed.
  - 1.12.0 alone returns `kSolveError` on an ordinary MILP
    (`test_1654_lazy_cut_master_repair.py`).
  - The CI floor lane now pins 1.11.0 and runs the new
    `test_2021_highs_floor.py`, which fails on 1.10.0. Measured 2026-10-28
    across 1.10.0 to 1.15.1.

- **The `pounce-solver` floor is now 0.14 (was 0.12)**, for both the core
  dependency and the `pounce` extra. Every release from 0.13.0 carries
  jkitchin/pounce#980, so the 0.12.0 solve-report behavior that
  `_pounce_report.py` documents is now below the pin and kept only for reading
  old reports. The 0.13-only settings that `convex_ipm_pounce.py` refuses on older
  releases are therefore always available. CI already installs POUNCE from git
  `main`, so the CI lanes do not change. The browser page's Pyodide wheel in
  `crates/discopt-wasm/web/wheels/` is now pounce-solver 0.14.0 as well (taken
  from the POUNCE v0.14.0 tag), alongside a rebuilt discopt 0.10.0 wheel (#2037).

- **The manuscript no longer describes retired relaxation features (#2037).**
  `manuscript/discopt.org` drops the ICNN section and the sampled-αBB claims,
  and describes piecewise relaxation as the relaxation behind AMP. It says that
  an ordinary solve imports no JAX. Table 4 now reports the gap reductions
  measured by the rewritten numpy notebook
  `manuscript/piecewise_gap_reduction.ipynb`: 97.9% (exp), 97.0% (log) and
  98.4% (x²). The bilinear row is removed.

- **The convex-MINLP route's HiGHS master no longer runs RINS/RENS sub-MIPs
  (`DISCOPT_HIGHS_MASTER_NO_SUBMIP`, default ON; `=0` restores them) (#2021).**
  - The `lp_nlp_bb` master rebuilds its HiGHS tree after every lazy cut, and HiGHS
    re-ran both sub-MIPs on every rebuilt tree. The separator then vetoed the
    integer points they found. Heuristics do not move a dual bound, so this
    changes the search, not what a bound means.
  - The switch also reaches the #1634 presolve-free cross-solve, through the new
    `milp_highs.solve_milp_with_lazy_cuts(highs_options=...)`. A rejected option
    raises `RuntimeError`.
  - Entry experiment (60 s, route on): slay04m–07m 12.36 → 8.81 s summed, and
    slay08m 29.4 → 18.4 s (3/3 reps). All runs certify the same optimum.
  - Panel (102 routed instances, 30 s): 612 checks, 0 problems. Certified
    96 → 97 (cvxnonsep_pcon30 gained), none lost. Both-certify wall
    125.5 → 97.9 s, total wall 306.1 → 265.9 s. performance-plan §103.7.
  - The routed `SolveResult.solver_stats` now carries `oa/highs_no_submip` when
    the switch applied.

- **The convex-MINLP route's master starts with supporting hyperplanes at each
  convex row's extremes, and the #1066 guard keeps 20% of the budget for the
  fallback (`DISCOPT_OA_SUPPORT_CUTS`, `DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE`,
  both default ON; `=0` opts out) (#2013, #2021).**
  - Each new row is a tangent of a certified-convex function, so the master stays
    a relaxation. That holds only if the certificate is true, so the probe checks
    each tangent against the row's own sampled values. A tangent above one of them
    proves the row nonconvex; the route then withdraws its bound and infeasibility
    proof (`oa/convexity_refuted`). Without this check, a deliberately false
    certificate (the #1673 B4 model) certified 9620.58 against an optimum of
    21.555. On the 102 routed instances it never fired, and every instance's
    support rows were unchanged.
  - Panel (102 routed instances, 60 s): 612 checks, 0 problems. Certified 99 → 100
    (p_ball_10b_5p_4d_m gained), none lost. Total wall 377.6 → 313.0 s.
    performance-plan §103.8.
  - The routed `SolveResult.solver_stats` carries `oa/support_cuts`, the number of
    support rows the master received.

- **The convex-MINLP route strengthens the OA cut of a dense convex quadratic row
  over semicontinuous variables with a diagonal-perspective split
  (`DISCOPT_PERSPECTIVE_ROW_CUT`, default ON; `=0` restores the plain tangent)
  (#2021).**
  - The row has the form `x'Qx <= ...`, where `x = F w + f0` holds by linear
    equalities, `0 <= w_i <= U z_i` and `z_i` is binary. `D = t diag(M)` is split
    off `M = 0.5 F'QF`, keeping `M - D` PSD (Cholesky-certified). The tangent then
    gains the perspective term of each `d_i w_i^2`.
  - The new row is valid for every feasible point, and stronger than the plain
    tangent wherever `z_i < 1`. The portfolio risk row is the witness.
  - Panel (102 routed instances, 30 s): 612 checks, 0 problems, certified 98 → 98.
    The cut fires only on portfol_classical050_1, which gets its optimal incumbent.
  - Portfolio class run (7 instances outside the index, 2 reps): 0 soundness
    problems. portfol_robust050_34 certifies in 14 s (uncertified at 30 s OFF), and
    portfol_robust100_09 finds its optimum (no incumbent OFF). performance-plan §103.10.
  - The routed `SolveResult.solver_stats` carries `oa/perspective_row_cuts`.

- **JAX is an optional extra (#1873; `pip install 'discopt[jax]'`).** `jax`/`jaxlib` are
  no longer core dependencies; the default solve path (POUNCE tape, Rust core, numpy)
  imports no `jax` module. Without the extra, every JAX-only feature raises
  `MissingJaxError`, an `ImportError` naming the feature and the extra. That covers
  `dm.custom`, a model whose expression has no tape opcode (the error names the construct),
  `discopt.estimate`, `discopt.sensitivity`, the differentiable and parametric layers, and
  `discopt.ml.train`. The `dev` extra includes JAX. `discopt.mo` sweeps, the GDP simplex
  lowering's residuals and the nonsmooth lift's warm start used JAX on ordinary models;
  they now evaluate on the tape. Inventory: `docs/dev/jax-optional-inventory.md`.

- **In-tree FBBT now tightens through array-valued rows by default** (#1568).
  `DISCOPT_IN_TREE_ARRAY_ROWS` is graduated to default-ON. Each array-valued
  constraint row (every `discopt.ml` layer and any vectorised `A @ x` or
  elementwise row) is now one scalar FBBT row per element at each node, so
  branching on network inputs narrows the activations. Before this change those
  rows were read through a hull proxy that was never tightened. Graduation panel:
  58 array instances plus the 66 in-repo `.nl` files, 30 s each, 0 violations over
  282 checks. Certificates went +5 / −0 (`discopt.ml` full_space 10x1 s0/s1,
  reduced_space 10x1 s1, reduced_space 25x1 s0/s1), the final bound was tighter on 28 of the
  29 instances neither arm certified, and total wall fell from 1350 s to 1244 s.
  In-tree FBBT cost went from 1.8% to 3.2% of wall. Scalar-layout models are
  unchanged. `DISCOPT_IN_TREE_ARRAY_ROWS=0` restores the previous behaviour.

- **`import discopt` no longer pulls the `_multiprocessing` C extension (#1472).**
  `discopt.modeling` re-exports `solve_batch`, so `discopt.batch` is imported by
  every `import discopt`, and it imported `multiprocessing` at module level —
  a capability only `solve_batch(workers>1)` uses, and one `workers=1` returns
  before reaching. The import now lives in the two functions that build a pool.
  No API change: `solve_batch` is exported and behaves exactly as before.
  This makes the package importable on CPython builds that ship no
  `_multiprocessing` (Pyodide/WebAssembly), where the eager import previously
  made *all* of discopt unimportable. Regression tests reproduce that
  environment with a `sys.meta_path` blocker and solve an LP, a MILP and an
  MINLP with the multiprocessing names unimportable.

- **`DISCOPT_MATMUL_INTERVAL_ENCLOSURE` is now on by default (#1863).** Set `=0` to opt out. On the panel 4 certificates were gained and 0 lost. Closes #1842.

- **`DISCOPT_GDP_CONFIG_DEFER` is now on by default (#1909, #1912).** Set `=0`/`false`/`no`/`off` to opt out; it is off under deterministic mode. SGM on 15 GDP pairs fell from 23.65 s to 13.55 s.

- **The sub-NLP heuristic skips integer assignments that integer-only linear rows rule out (#1907).** This affects only the primal side. It refused 1593 sub-NLPs across 29 instances.

- **Five safeguards that were behind flags are now on by default. Each one passed the soundness-and-benefit panel (#1515, #1518, #1664, #1665, #1691, #1696).**
  - `DISCOPT_CLOSED_EDGE_ENVELOPES`: envelopes at closed domain edges (#1515, extended to entropy and sqrt in #1583).
  - `DISCOPT_IN_TREE_ARRAY_FBBT`: node-level FBBT for array models (#1518).
  - `DISCOPT_MILP_COEF_TIGHTEN`: big-M coefficient tightening. 22/48 certified before, 48/48 after (#1664).
  - `DISCOPT_PERSPECTIVE_OA`: perspective OA cuts (#1665).
  - `DISCOPT_MILP_IMPLIED_BOUNDS`: implied bounds on open-box facility models. 39 certified before, 63 after (#1691).
  - `DISCOPT_CONVEX_LIFT_VERTEX_ENCLOSURE`: on the hull root, the bound went from -1898 to -502.99 and nodes from 148 to 54 (#1696).
  Setting a flag to `=0` restores the old behaviour.

- **Convex MINLPs now default to LP/NLP branch-and-bound instead of OA (#1673).** `DISCOPT_CONVEX_ROUTE_METHOD=oa` restores the old route.

- **The OA master asks for the HiGHS presolve-free cross-check only when its bound could close the gap (#1669).**
  On the perspective test case, wall time fell from 24.2 s to 14.5 s. A big-M case that was uncertified at 60 s now certifies in 15.7 s. `DISCOPT_OA_MASTER_CONFIRM_ON_DEMAND=0` turns this off.

- **Rank-deficient Gram QPs are accepted as convex when the rounding error is provably small (#1690).**
  The new flag `DISCOPT_CONVEX_CHARGE` is default-ON, and `=0` restores the strict refusal. The charge is reported in `solver_stats["convexity/charge"]`. On the panel, 3 of 6 triggered instances now certify, where none did before.

- **The POUNCE qp-ipm solver now equilibrates columns, which cuts iterations on badly scaled QPs (#1692).** The default is ON, and `DISCOPT_POUNCE_QP_COLSCALE=0` turns it off.

- **The default `split_eps` changed from 1e-6 to 1e-5 (#1648).**

- **Sparse models take a sparse HiGHS path, so memory use drops sharply (#1685).**
  On the test model, peak RSS fell from 5117 MB to 228 MB. `solve_lagrangian` also got faster: 9.98 s before, 1.29 s after.
  `constraint_duals[name]` on a constraint block now returns an array.

- **`gradient()` and `sensitivity()` no longer use JAX (#1663).** One test case went from 10.2 s to 0.75 s.

- **`solve(strategy=...)` is validated, and an ignored strategy warns (#1725;
  #1722).** A value other than `best_first` / `depth_first` / `best_estimate`
  raises `ValueError`; it used to return `optimal` on routes that build no tree.
  A non-default strategy that no route consumed now raises a `UserWarning` naming
  the route.

- **An unknown `gdp_method` raises `ValueError` (#1773).** It used to solve
  silently as big-M (including the reserved `"gloa"` and typos), and was ignored
  on models without disjunctions; both cases now raise.

- **`add_quadratic_objective` reads the whole `Q` (#1818).** The objective
  is `0.5·x'Qx` as documented: a non-symmetric `Q` is stored as `0.5·(Q + Qᵀ)`.
  It used to read only `triu(Q)`, so an upper-triangular `Q` doubled its cross
  terms and a lower-triangular one lost them. A caller passing `triu(Q)` to mean
  "the symmetric matrix with this upper triangle" now gets `0.5·x'(triu Q)x`.

- **`time_limit` now covers work done before the solve clock started (#1932).**
  `Model.solve` hands the solver `time_limit` minus its own pre-work (reported by
  `last_solve_prework_seconds()`). Once the budget is spent, mandatory phases
  return `time_limit` with no point and no bound; `DISCOPT_PRESOLVE_DEADLINE=0`
  opts out.

- **`SolveResult.x` no longer lists factorable-lift auxiliaries (#1727).**
  `_fr_aux_*` columns the solve created are dropped from `res.x`; a variable you
  declared with such a name is kept.

- **`SolveResult.value()` refuses a variable that was substituted out (#1827).**
  After `AffineDecisionRule(y, ...).apply()` and a new `m.continuous("y")`,
  `value(old_y)` used to return the new `y`'s value; it now raises `KeyError`.
  Reformulation passes also register the names they create, so a transformed model
  no longer accepts a duplicate auxiliary name that `serialize.loads` then refuses
  (#1823; #1799).

- **GAMS link: `optca=0` is read at floating-point resolution, and status codes
  follow GAMS's definitions (#1893; #1888, #1889).** `optca=0` becomes
  `abs_gap=1e-9` (it had been silently a 1e-6 absolute tolerance). A certified
  optimum reports model status 1 for every problem class; an uncertified discrete
  point is 8 and a proven discrete infeasibility 10. A `feasible` result reports
  its termination reason (time/node limit 3, iteration limit 2, interrupt 8), and
  one whose certificate was withdrawn after the search reports solve status 4.

- **The native spatial kernel branches, warm-starts and cuts like a modern spatial B&B
  (#1904, #1943, #1949, #1942, #1969, #1974).** All of the following are default ON; each
  `=0` restores the previous rule.
  - Pseudocost + reliability integer branching instead of the lowest-index fractional
    column (`DISCOPT_KERNEL_PSEUDOCOST`, #1943). nvs17 over 11 root boxes: 17,229 to
    ≥ 100,000 nodes before, 9,741–13,147 after.
  - Scored spatial branching after SCIP's nonlinear handler: violation share + spatial
    pseudocost, split point pulled 3/4 toward the midpoint
    (`DISCOPT_KERNEL_SPATIAL_BRANCHING`, #1974). nous1 now certifies 1.56707 (was bound 1.24
    at 120 s).
  - Child node LPs warm-start from the parent basis, with a bound-flip repair of a
    dual-infeasible start (`DISCOPT_NATIVE_WARM_START=2`, introduced default-off in #1942,
    graduated in #1949). Graduation panel, 270 instances at 30 s: gained `tanksize` and
    `nous2`, lost none; total wall 1671.9 → 1597.1 s.
  - Per-node outer-approximation cuts for proven-convex quadratic forms
    (`DISCOPT_KERNEL_CONVEX_CUTS`) and an integral-point primal probe
    (`DISCOPT_KERNEL_INT_PROBE`) (#1969). nvs23 and nvs24 now certify at 120 s (optimal
    −1125.2 in 14.7 s; −1033.2 in 17 s).
  - The stop/prune test uses the documented gap criterion, cutoff OBBT runs on the root
    box once a verified seed exists, and the seed falls back to integer local search
    (`DISCOPT_KERNEL_DOCUMENTED_GAP`, `DISCOPT_KERNEL_CUTOFF_OBBT`, `DISCOPT_KERNEL_SEED_ILS`,
    #1904). st_m2 certifies in 1 node / 8.6 s; nous1 finds its optimum 1.56707 (no incumbent
    before).

- **More models reach the native spatial kernel (#1957, #2017).**
  - Models with array (`shape=`) variables, which all ran on the Python spatial tree before
    (`DISCOPT_NATIVE_KERNEL_VECTOR_VARS`, default ON). An array model and its scalar twin
    give byte-identical kernel specs (#1957).
  - A free original column that appears only linearly (`DISCOPT_KERNEL_FREE_LINEAR`;
    `util` 61.4 s uncertified → 5.5 s optimal), a lift/model disagreement re-checked exactly
    before declining (`DISCOPT_KERNEL_DECLINE_EXACT`; `rbrock` 20 s uncertified → optimal in
    3.1 s), and products that claim only the envelope rows using all their columns
    (`DISCOPT_KERNEL_BLF_FULL_SUPPORT`; 11 instances move onto the kernel, wall 35.5 →
    17.8 s). All default ON with `=0` opt-outs (#2017).

- **The integer-bilinear lift is raced against the un-lifted model instead of always being
  adopted (#1948, #1960, #1957, #2017).** `DISCOPT_IPX_RACE` (default ON, `=0` restores the
  legacy rule) runs the lifted model for 5 s, then the un-lifted one for 5 s, then continues
  the arm with the smaller gap. It is skipped under `deterministic=True`, with time limits
  under 15 s, with callbacks, warm starts or lazy constraints, and with cheap-first. Panel
  (43 instances, 30 s): certified 37 → 39, total wall 330.0 → 261.0 s; `conge15` slowed 6.3 →
  13.1 s.
  - The lift slice ends when the native MILP engine stalls (`DISCOPT_IPX_RACE_STALL_EXIT`,
    default ON) (#1960).
  - `DISCOPT_INTEGER_PRODUCT_INDEXED` is now default ON: `x[0]*x[1]` on an array variable is
    seen by the integer-product pass, so an array model takes its scalar twin's path (#1957).
  - The default `max_nodes` is no longer charged per slice, which could leave the next arm
    1 node; tln4 and tln5 now certify (#2017).

- **Unbounded variables are branched and bounded, so unbounded-box models can certify
  (#1896, #1901, #1977).** All default ON with `=0` opt-outs.
  - An unbounded dimension is split at a finite point instead of the node being fathomed
    (`DISCOPT_UNBOUNDED_BRANCH`, #1896).
  - A rigorous lower bound for polynomial objectives over unbounded boxes
    (`DISCOPT_SEPARABLE_POLY_BOUND`), a verified-HiGHS bound for a node LP that every
    in-house certificate declined because of free columns (`DISCOPT_FREE_COLUMN_LP_CERT`),
    and a high-accuracy re-solve of a best point just outside the gap
    (`DISCOPT_ENDGAME_POLISH`) (#1901). haverly, ex7_3_1, ex4_1_5 and prolog all certify at
    defaults (POUNCE 0.13.0).
  - The verified-HiGHS bound is extended to any optimal continuous node LP every in-house
    certificate declined (`DISCOPT_DECLINED_LP_CERT`, #1977). `ex14_1_7`: time limit at
    bound −341.28 → optimal in 3 nodes, 1.7 s.

- **Presolve proves integer quadratic rows infeasible and hands the convex route its
  fixings (#1881, #1891).** All default ON with `=0` opt-outs.
  - `SeparableQuadraticUpperBoundRule` takes an integer column's minimum over its integer
    points (`DISCOPT_INTEGER_SEPARABLE_QUAD`, #1881). `ball_mk3_10/20/30`: time limit →
    infeasible in 0.1–0.2 s.
  - New `IntegerBlockQuadraticRule` bounds small positive-definite integer blocks by their
    integer minimum; it only proves infeasibility (`DISCOPT_INTEGER_BLOCK_QUAD`, #1891).
    `ball_mk4_05/10/15` are proven infeasible in 0.1 s.
  - The convex MIP-NLP route solves a clone with presolve's fixings applied
    (`DISCOPT_ROUTE_TIGHTENED_BOX`, #1891). `ball_mk2_10` 10.32 → 0.20 s.

- **The native MILP engine spends the caller's budget and uses far less memory (#1892).**
  Retired B&B nodes now release their box, parent solution and basis (tln4 full search:
  1,844 MB → 410 MB peak, identical node count). With `DISCOPT_MILP_ENGINE_FULL_BUDGET`
  (default ON), runs are no longer capped at 100k nodes each; the clock, gap and a 2 GiB
  frontier budget govern. An explicit `max_nodes` is now one total over both engine runs,
  as its docstring says (it was per run). tln4 at 120 s: 8.7 → optimal 8.3.

- **Other solver speedups (#1697, #1745, #1988, #1993, #2017).**
  - The sparse interval Hessian is vectorised: a node whose gradient is dense over n
    variables no longer costs O(n²) Python interval operations. On a 600-variable model,
    12.85 → 1.15 s (#1697).
  - The binary-multilinear MILP linearization reads a scalar `@` (`c @ x`, `x @ Q @ x`)
    instead of aborting on it. Subset-sum n=30: feasible at 31.0 s on spatial B&B → optimal
    834 in 0.4 s on HiGHS (#1745).
  - The LP layer's drive-out of basic artificials no longer raises the phase-1 objective
    (`DISCOPT_DRIVE_OUT_MONOTONE`, default ON). Panel: certified 63 → 66; `ex1252a` bound
    0 → 18987 (#1988).
  - The incremental McCormick fast path extends itself with the root cut pool's product
    and even-power columns (`DISCOPT_INCREMENTAL_POOL_EXTEND`, default ON) (#1993).
  - An affine denominator whose range contains 0 is narrowed by the range the linear rows
    imply (`DISCOPT_IMPLIED_DENOMINATOR`, default ON; `minlphi`: no bound → optimal in
    1.2 s). The #1634 presolve-free cross-solve is driven to the claimed bound instead of
    its own gap: certified 82 → 89 on 102 routed instances. `DISCOPT_HIGHS_MASTER_LP_CUTS`
    is a default-OFF opt-in (#2017).

- **A proved-convex continuous model starts fixed columns at their value (#1715, #1718).**
  A column pinned by a single-variable affine `==` row starts at its implied value instead
  of the box midpoint; the box itself is unchanged. On the #1711 chain NLP (N = 10,000):
  101 → 47 POUNCE iterations, about 24 s → 11 s.

- **Opt-in RLT and affine-product distribution for the native kernel (#1946).**
  `DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS` (default OFF) writes a product of two affine forms as
  bilinear pairs that share columns with other products. `DISCOPT_RLT_INEQ` adds
  inequality × bound-factor rows, and `DISCOPT_RLT_LINEQ` rows are now admitted by the
  kernel. #1946 shipped the RLT gates default OFF; on current main both are default ON
  after #1944's graduation panel.

### Removed

- **The `discopt.nn` deprecation alias is gone.** It has warned since 0.9.0
  (#1219) that it would be removed in 0.10. `import discopt.nn` now raises
  `ModuleNotFoundError`; import `discopt.ml` instead. The `nn` install extra
  (`pip install discopt[nn]`) is unchanged.

- **`DISCOPT_TRIVIAL_PRIMAL` is retired (#827, performance-plan §103.11).** It
  seeded the root `initial_point` with a trivially feasible point. It was default OFF.
  On a MINLPLib panel (1516 instances screened, 321 with a feasible trivial point,
  10 s limit), it gave an incumbent on 20 instances that had none, but cost 9
  certificates (`nvs17` went from 75 to 7287 nodes) and gained 0. Every repeat of
  an interleaved 3x rerun agreed. The flag, the seed block and
  `discopt_benchmarks/scripts/issue1422_trivial_primal_graduation_panel.py` are
  deleted. The panel data is in `docs/dev/data/827-trivial-primal/`.

- **The McCormick-"nlp" relaxation route and its options (#1873).**
  `mccormick_bounds="nlp"`, `partitions`, `relaxation_arithmetic` and
  `use_learned_relaxations` now raise `ValueError`, and the CLI's `--partitions` is gone.
  The route fired only for convex models with an explicit option (and `nlp_bb=False`).
  On the in-repo corpus its bound left bound, node count and status identical in 36 of 36
  measured instance/variant pairs. On two instances it turned a certified 2–6 s solve into
  a 27× time-limit overrun and a 13.6 GB out-of-memory kill. 24 modules went with it:
  `relaxation_compiler`, `mccormick_nlp`, the JAX `mccormick`/`envelopes`/`alphabb`
  primitives, piecewise/OA/Taylor/Chebyshev/ellipsoidal arithmetics, the ICNN learned
  relaxations, and the symbolic domain packs and registry. For a bilinear model whose gap
  stalls, use `solver="amp"`. The `gnn`/`learned` extras are now aliases of `jax`. Record:
  `docs/dev/nlp-mccormick-route-retirement.md`.

- **Two default-OFF flags were retired along with the code behind them: `DISCOPT_EXTENDED_DIVISION` and `DISCOPT_POLE_BRANCHING` (#1518).**
  Both were added in #1515 and failed the graduation panel.

- **The SymPy structure-cut presolve (#1971; #1965).** On the in-repo corpus none
  of the 59 instances under its size gate received a cut, and on 7 gas-network
  variants it changed no result while taking 1.6–4.8× longer. `structure_cuts=True`
  now raises `ValueError`; `recognize_and_inject(model)` before `solve` remains as
  an explicit opt-in. On a default install (no `[sympy]` extra) the pass had been a
  silent no-op.

### Fixed

#### False results (earlier answers on these models may have been wrong)

- **A MIQP on a platform without threads or HiGHS could stop at `feasible` with a
  wrong incumbent (#2037).** Without OS threads, MIQP node QPs take the serial
  POUNCE path, which computed its node lower bound with no multipliers. Without
  `highspy` that bound fell to the box-only bound, which was too weak to prune.
  Under Pyodide, which has neither, the browser page's cardinality-portfolio
  example stopped at `feasible` 0.04244 after 13 nodes against a true optimum
  of 0.036667. The serial path now passes the equality multipliers POUNCE
  returns to the Lagrangian bound, as the threaded path already did. That bound
  is valid for any multipliers. The example now certifies 0.036667. Covered by
  `test_wasm32_platform_paths.py`, which simulates the platform on desktop.

- **False certificates and bounds on nonlinear models.** Each of these fixes removes a certified wrong answer.
  - The convex NLP certificate wrongly certified `-log(x)` on the default box: -18.97 certified against a true -46.05 (#1475).
  - asin, acos and acosh were wrong at the edges of their domains. Piecewise-linear models on HiGHS returned false bounds on 60 of 180 panel cases, and now return none. `t**-2` was declared infeasible when it was not (#1492, #1509, #1493, via #1511).
  - A warm basis is now refused at an infinite bound. One case returned Optimal -0.5 against a true -2.07 (#1510, via #1515).
  - With shifted coordinates, MIQP-BB certified 0 against a true -6 (#1547).
  - Clipping of the start window and the node pre-screen produced false "infeasible" certificates. Bound forgiveness produced super-optimal ones. The exact univariate floor certified a shifted cubic at -1.0887 against -4, and affine folding declared st_e36 infeasible (#1550, #1566).
  - The lift cache merged distinct expressions such as `dm.sum([x,1])` and `dm.sum([y,1])`, which certified 1.8095 against a true 4.0 (#1558).
  - NLP-BB certified a point whose integral rounding fails verification: -8 against -7. A new backstop in `Model.solve` catches this and records it in `certificate/incumbent_unverified`, and `verify_point` gained `evaluator=` (#1564).
  - FBBT on an array `dm.prod` cut off the optimum. The product is now relaxed properly (#1584).
  - The OBBT auxiliary cascade certified 7.59956 against a true 6.05822 (#1587).
  - The simplex returned false optima, and LP bounds used the raw objective: 150 false bounds on the adversarial panel before the fix. The convex kernel bound sat above the optimum: 86.9096 against 86.5451 (#1597).
  - The convex fast path certified a bound above the optimum, 0.01005 against 0.01. Its bound is now rigorous, including rounding in the slope, or it is withheld (#1605).
  - When the gap-tolerance exit in `lp_spatial_bb` fired, it published the incumbent as the bound. The Gurobi route now publishes `ObjBound` (#1631).
  - The spatial solver certified a point 5.9e-5 outside a constraint row. A new exit gate catches this (#1659, via #1664).
  - Curvature of a quadratic now needs a PSD proof, which removes 24 false convexity proofs (#1660, via #1665).
  - The native kernel and the Python tree reported "exhausted" with a bound of 562.5 above an incumbent of 400 (#1656, via #1669).
  - A Gershgorin estimate declared a convex MINLP infeasible when it was not (#1673).

- **False optima on MILPs routed to HiGHS.** HiGHS presolve rule 13 returned wrong optima on 205 of 10,000 panel instances, and on none after the fix. Every certified MILP is now cross-checked with a presolve-free solve, which costs an indicative 45-75% more wall time. The same guard now covers the OA and GDP masters, which had certified wrongly on 35 of 1,200 (#1638, #1639).

- **False results from the native MILP cuts and the decomposition methods.**
  - A clique-cut indexing bug returned an "optimal" 1.895 against a true 4.275. Cover cuts dropped tiny coefficients, giving 2.0 against 2.999995. Rejected cuts are counted in `cuts/rejected_by_incumbent` (#1607).
  - The LOA bound for maximization was on the wrong side. Benders reported optimal with the gap still open. The Lagrangian bundle bound was 0.0 where it should be 331.58. `decomposition="lagrangian"` is no longer silently swapped for B&B. The `discopt.ro` budget counterpart dropped equality rows and returned an optimum of 0.0 (#1642).
  - `1e-13*y >= 5` was declared infeasible (#1643).

- **Wrong answers from model handling and input readers.**
  - Solving used to modify the caller's model. Re-solving with p=10 returned the old answer of 8 as optimal (#1610, via #1637).
  - MPS and LP names containing spaces were read as a different model, giving 8 instead of 24 (#1644).
  - `from_gams` misread labels, text and tables. The transport model's 1280 was read as 0.0 and reported as optimal (#1666, via #1672).
  - A binary pinned with `Variable.fix` was exported as free in MPS, LP and GAMS (#1481).
  - The Fisher information matrix in parameter estimation used the partial derivative instead of the total one. That gave zero standard errors whenever a response depends on constrained states. Active-inequality, non-square and singular systems now raise `ValueError` (#1480).

- **False certificate and wrong point fixed: GDP lowering dropped fast-API rows and the objective (#1802).**
  In one repro, a point was reported feasible at 10.0 when the optimum is 1. A nonconvex fast-API QP was certified at a local point (-8.5604; the true optimum is -9.8024). Closes #1798. Adds the gdp_parity panel.

- **Correctness and API fixes from the #1610-#1651 batch (#1653).**
  **Wrong results fixed:** budget rows from the `discopt.ro` affine rule pinned the policy, so every Gamma returned 13.65 (now 11.775 / 12.75); a linear model with lazy constraints lost its certificate (bound 354.7 vs 410.3); a GBD convexity rule now gives optimal 745.439.
  The HiGHS certificate is re-solved at tolerance 1e-8. X-30d is now optimal at 41, and 117 of 119 random MILPs are certified instead of 105.
  Under `DISCOPT_COEF_TIGHTEN` (default OFF), coefficient tightening now covers array variables and implied fixings. The sensitivity KKT gates no longer depend on row scaling. `DISCOPT_PERSPECTIVE_COMPOSITE` is a new opt-in (default OFF).
  Added: `dm.xor` / `a ^ b` and the aliases `dm.at_least` / `dm.at_most`; duals for vector rows; `SolveResult.last_iterate` / `last_iterate_violation`; `termination="presolve"`; `bound_elements` in `compute_iis`. A HiGHS recession ray on the POUNCE LP route now reports `unbounded` instead of `error`.

- **The LP simplex could report `Optimal` for an infeasible LP (#1942). Correctness fix.**
  The final feasibility audit ran in equilibrated units with a 1e-6 floor, so a badly
  scaled column could pass a point that was ~0.1 out of bounds in original units. On a
  `pooling_adhya1stp` node LP it returned `Optimal` (−538.904) with a basic column 0.0179
  below its lower bound. Every scaled entry point now re-audits an `Optimal` point against
  the original LP, re-solves unscaled if the audit fails, and otherwise reports `Numerical`.
  Refusals were common (e.g. `st_e31`: 55 of 3,559 node LPs). Points from such LPs could
  reach the incumbent repair (#1537 E).

- **A solution at the default ±9.999e19 "no bound" box is no longer certified
  (#1701; #1678).** **False certificate:** `min x - z**2 s.t. z*x <= 3` with `x`
  free was reported `optimal` at −9.999e19 with `gap_certified=True`; it is
  unbounded. LP and MILP models that run off along a default side now report
  `unbounded`. NLP/MINLP/nonconvex-QP results at the default corner are `feasible`
  with `bound=None` and a warning naming the variables. Bounds you declared
  (e.g. `ub=1e17`) are treated as before.

- **An unbounded convex MIQP is no longer reported `infeasible` (#1700; #1699).**
  **False infeasible:** it now reports `unknown`.

- **HiGHS MILP route: wrong certified optima from the slack-column form (#1740;
  #1733).** **False certificate:** an epsilon-constraint facility-location MILP
  certified 433.40 warm (403.40 cold) against a true optimum of 363.3962. Each
  row's logical column is now folded into the row bounds before HiGHS sees it
  (HiGHS >= 1.12.0; `DISCOPT_MILP_ROW_FORM=0` opts out), and a HiGHS-only
  `infeasible` is cross-checked against the other form. On 600 issue-family solves
  the old form gave 3 false certificates and the new one 0.

- **HiGHS MILP route: more reliable bounds, incumbents and masters (#1765,
  #1930; #1750, #1759, #1920).**
  - The published incumbent is the snapped, re-verified point with its objective
    recomputed (binaries were off by up to 8.3e-8, e.g. 136.99999884 for 137),
    which broke `epsilon_constraint`'s ε bounds.
  - The bound is now monotone in the time limit (it was −15.30 at 600 s against
    −4.38 at 180 s on a `relu_bigm` network); the presolve-free cross-check runs
    concurrently (`DISCOPT_MILP_CONCURRENT_CROSS`, default ON), and a
    fix-and-propagate start finds a first incumbent (`DISCOPT_MILP_FIXPROP_SEED`,
    default ON). A seeded `kOptimal` with no dual bound is re-solved cold instead of
    "certifying" with `bound=None`.
  - OA masters no longer loop on HiGHS "Solve error" from a 2^44 row scale
    (`DISCOPT_HIGHS_DROP_NEGLIGIBLE`, default ON); an errored master is re-solved
    with presolve off and makes no bound claim.

- **Robust counterparts: several non-robust "optimal" points and false verdicts
  (#1832; #1726, #1831, #1833–#1836, #1841, #1847, #1848).**
  **False certificates:** a box counterpart of `p @ x` certified a point that
  violates the row; a mixed-sign constant vector `c * p` was robustified with one
  sign (`x = 6` where the robust truth is 4); a certain `Parameter` multiplying an
  uncertain one was frozen, so a second pass robustified nothing (7 vs 5.5); the
  polyhedral path gave unknown constant nodes a zero coefficient. Rows not affine
  in the parameter are refused where the formulation needs affinity, an uncertain
  parameter inside `if_else`, a disjunct or a complementarity is refused, and a
  row the counterpart can only bound conservatively withholds the certificate
  (`optimal`→`feasible`, `infeasible`→`unknown`). Box RO no longer reports
  `infeasible` for cancelling terms such as `exp(p) - exp(p)`.

- **GDP: rows whose function is undefined on part of the box gave false optima
  (#1787, #1999; #1779, #1917).** **False certificate:** e.g. `sqrt(x) >= 2` in an
  inactive disjunct with `x ∈ [−1, 10]` returned `optimal 4.0` under
  big-M/mbigm/simplex (true −1); an independent probe found 32 false `optimal` in
  90 checks. Such rows are now lowered by argument disaggregation where possible
  (GDPlib `stranded_gas` lowers in 2.2 s instead of raising) and otherwise refused
  loudly; `gdp_method="auto"` routes `either_or` cases to hull. A few models that
  solved before (an enclosure that cannot show the row is defined) now refuse under
  big-M/mbigm/simplex.

- **GDP and indicator rows: a raw `Constraint` rhs was silently dropped (#1859;
  #1858).** **False certificate:** `Constraint(x, "<=", 2.0)` in a disjunct
  was solved as `x <= 0`. Rows with a non-zero rhs are now refused at
  `either_or` / `if_then` / `disjunction` / `Disjunct.subject_to` and by
  `Model.validate`. `if_else` on a raw `Constraint(body, ">=", 0)` condition
  returned the wrong branch and is fixed.

- **GDP: further false bounds and optima (#1796, #1828, #1862; #1825,
  #1843, #1845, #1846, #1852, #1856).**
  - GDP-LOA dropped the objective constant: `min x - 10` reported bound 0.0 above
    its incumbent with `gap_certified=True`. OBBT's incumbent cutoff had the same
    defect and could cut off the optimum (`x <= 1` where the optimum is `x = 3`).
  - An array-valued constant in a linear row (`x >= np.array([5., 1.])`) was summed
    into one row: `mbigm`, `loa` and `solver="amp"` certified 9.0 / 1.0 / 6.0
    against truths of 5 / 10 / 5. Such rows are now declined.
  - `(a@v)*(b@v)` was treated as a square (certified 2.5, truth 4);
    `sum(B*(A@X))` with 2-D `X` certified 3.8 (truth 7.6); `if_else(y >= 1, p[0], 0)`
    under hull certified 10.001 (truth 11).
  - Reducing or transforming a GDP model dropped a `Constraint` shared with another
    construct and lost fast-API rows (`optimal 1.0` where the answers are 5 and 6).
  - An infeasible nonlinear `either_or` returned `unknown` (now `infeasible`), and
    an `infeasible` result no longer carries a `bound`.

- **`if_then` accepts `1 - z` and refuses non-binary indicators (#1702;
  #1677, #1844).** `if_then(1 - z, ...)` ("if z == 0") used to raise `TypeError`
  inside `solve()`. An integer or continuous indicator is refused; big-M and
  binary multiplication gave different optima on it.

- **A false convexity proof for negatively weighted matmuls (#1736; #1728).**
  **False certificate risk:** `[-1, -1] @ (x**2)` (concave) was classified convex.
  The same PR proves quadratic forms `u @ Q @ u` convex when `Q` is provably PSD
  (60 s `feasible` → 0.3 s `optimal` on the issue model).

- **`skip_convex_check=True` solved the factorable lift, not your model (#1738;
  #1721).** **Wrong answer:** Rosenbrock returned f = 1 at (0, 0); it now returns
  (1, 1). `initial_solution` on this path no longer crashes.

- **Exact coefficients in the fast-API builder, `.nl` reader and presolve (#1816;
  #1813, #1817).** Coefficients below 1e-15 were dropped and values within 1e-15 of
  ±1 snapped to ±1. The redundancy pass compared rows within an absolute 1e-9 and
  let an equality drop an inequality it violates (`x + y == 5` with
  `2x + 2y <= 6`); comparisons are now exact.

- **Native spatial kernel: no incumbent from a point that fails verification
  (#1939; #1938).** **False certificate:** a binary at `1e-6` on a big-M row let
  the kernel adopt −1.00994 below the true optimum −1.005 and exit `optimal`.

- **An `incumbent_callback` veto withdraws the certificate (#1964, #1966).**
  **False certificate:** a veto fathoms the whole node; the reproducer claimed
  `optimal` −4.033 while the pruned box held an accepted point at −8.47. It now
  reports `feasible` with a valid bound. Same PR: the root-LP certificate on
  MINLPLib `prolog` is retracted; its LP is exactly unbounded in floating point
  (#1966).

- **Numerical-soundness batch (#1967; #1952–#1958).** Native LP and MILP routes
  now require a rigorous Neumaier–Shcherbina bound before reporting `optimal`
  (`DISCOPT_MILP_NS_NODE_BOUND=0` opts out of the per-node bound in the Rust MILP
  driver). Lazy rows reach the node LP (the reproducers certify −2.9 / −2.5,
  previously −2.0 / −0.117), FBBT in the convex kernel uses directed rounding, and
  integer lattice bounds use an exact gcd.

- **The in-house MILP driver audits every `Optimal` node LP against the original,
  unscaled data (#1947; #1945).** 314 of 18,930 node LPs on the AMP route had
  passed only on the scaled system. No published result was wrong (later gates
  caught them), but nvs05 under AMP now reaches 5.4709 where it stalled at 7.7542.

- **GAMS link: wrong certified values for several GAMS functions and variable
  types (#1898).** **Wrong answers:** `entropy` had its sign flipped, `errorf` was
  Gauss's erf instead of the normal CDF, `centropy` and the `sl*`/`sq*` smoothed
  forms were mis-translated, semicontinuous/semi-integer variables were relaxed to
  continuous (2.25 instead of 0.25), fixed binary bounds were dropped, and an
  integer `+INF` bound was clamped to 1e9 (the `.gms` reader defaulted integers to
  `ub=1e6`). SOS1/SOS2 variables and `=X=`/`=C=`/`=B=` rows are refused with a
  reason (status 6); `=N=` rows are skipped instead of crashing. Equation levels
  are written back, and `nodlim` is forwarded (`0` means no limit).

- **`from_gams` objective variable and repeated declarations (#1986,
  #2002).** **False certificate:** a bounded objective variable `z` in
  `obj.. z =e= expr` was eliminated, certifying 0.0 where the answer is 2.0; it is
  now removed only when free, unbounded and used nowhere else. `Variables x(i,j);
  Positive Variable x;` replaced `x` with a scalar (GAMS's `trnsport.gms` became
  infeasible); it now gives 7 columns and optimal 153.675.

- **A certified fallback is no longer discarded for a route's uncertified answer
  (#1919; #1913).** The merge treated "certified" as a fixed 1e-6 gap, below the
  default 1e-4 tolerance. MINLPLib `smallinvDAXr2b200-220` and `r5b200-220` go
  from `feasible` to `optimal` 156.6042679.

- **Bound tightening no longer cuts feasible points near tanh/atan/sigmoid/erf/
  softplus/atanh limits or across a tan pole (#1908).** These gave wrong `optimal`
  values and false `infeasible` verdicts.
  - The backward inverses clamped the output to `limit ∓ 1e-12` before inverting.
    So `tanh(x) >= 0.5` imposed `x <= 14.16`, `atan(x) <= 2` imposed `x <= ~1e12`,
    and `softplus(x) >= 0` imposed `x >= -27.6`. Now an output that reaches the
    range limit leaves that side unbounded. Interior endpoints are inverted from a
    guess and accepted only once the forward image's own outward-rounded bounds
    verify them.
  - The forward atanh image no longer clamps its argument away from ±1.
  - The tan branch test now requires the box to lie strictly between enclosures of
    both poles, in the Rust FBBT and in the Python interval `tan`. The double
    `pi/2` sits below the real pole but rounded onto branch 1, so `[pi/2, 2]` was
    given the inverted image `[1.6e16, -2.19]`.

#### Time limits, hangs and crashes

- **Hangs and crashes.**
  - HiGHS presolve's sparsify step looped forever on a unit-commitment model, which now solves in 17 s (#1667, via #1672).
  - johnall at T=10 was killed at 280 s, and now finishes in 16.5 s (#1456, via #1687).
  - Presolve on shared DAGs, such as neural-network embeddings, ran past `time_limit` (#1565, via #1581).
  - Wide sums raised `RecursionError`, and so did `.nl` o54 sums at n=2000 (#1544, via #1549; #1644).
  - AMP crashed on sin/cos, so mathopt3 now certifies. `c @ x` and `sum(c*x)` no longer raise errors in AMP (#1506, #1502, via #1511).
  - Vector variables of zero length or with `ub=inf` crashed (#1643).

- **Out-of-memory kills and hangs on large models (#1651, #1713, #1718, #1747, #1899).**
  - The LP route no longer densifies `A`, and the post-solve screen on DAE models uses the
    tape's CSR Jacobian. Chain LP n=2000: 542.1 → 21.5 MB peak. Batch-reactor DAE nfe=1600:
    10511 → 10.9 MB. `dm.external` gained a per-callable 8-point memo (#1651).
  - The convex-NLP certificate works in CSR above the dense-Jacobian cap. A 100k-link chain
    NLP was OS-killed at ~32 GB; it now certifies at 1.32 GB peak RSS (#1713).
  - POUNCE QP/LP callbacks declared every Jacobian entry and all of `tril(Q)` as nonzero.
    COPS `torsion` 30×30 was OOM-killed at 15 GB; it now takes 5.4 s / 0.27 GB (#1718).
  - An all-affine model's rows and objective are read after HiGHS without building an
    evaluator. The 1000×1000 per-element transport LP was killed at 1200 s; it now solves
    in 64.8 s at 2.40 GB with 0 `jax` modules loaded (#1747).
  - The convexity classifier no longer builds dense model-width matrices. GDPlib biofuel
    at `time_limit=6`: 47 s / 7.6 GB → 25 s / 0.7 GB; the 25 s is still an overrun (#1899).

- **Solves ran past `time_limit` (#1698, #1718, #1915).**
  - `has_factorable_work` walked a DAG as a tree before the time limit was first read: a
    `time_limit=5` model took 40.36 s, now 8.70 s (#1698).
  - B&B tree-node and recovery structured solves ran with no time limit; one ran 12.8 s
    past a 100 s budget. They now get the remaining time (#1718).
  - `solve_milp` started its clock after model construction, granting the tree the full
    budget on top of it. The clock now starts at entry (#1915).

- **A recovered B&B node point that violated a row could crash the solve (#1718).** A
  short-budget callback recovery stopping at Ipopt's "acceptable" level was taken as
  `OPTIMAL`; its point violated a row by 5.57–29.2 and the MILP-BB exit gate refused it with
  a `RuntimeError`. Such points must now pass that gate's test, or the gap is decertified.

- **A default solve of `pooling_bental5tp` crashed with `LinAlgError: SVD did not converge`
  (#2017).** `repair_point` now falls back to LAPACK `gelsy` on that error only; it certifies
  −3500 in 14.3 s.

- **GDP solves respect `time_limit` (#1910, #1911).** The deterministic GDP-configuration wave now stops at the limit (hda: 526 s -> 100.2 s), and the GDP-lowered model keeps the solve's deadline (biofuel hull: 485 s -> 142 s).

- **Solves return close to `time_limit` on large models (#1746, #1763, #1931,
  #1991; #1757, #1758, #1924–#1929, #1989).** Long relaxation builds,
  root fallbacks, root FBBT, dual refits, slack reconstruction, the PSD test on
  large Hessians, node LP recovery retries and node-NLP/QP waves now honour the
  deadline; a build cut off by the deadline is discarded whole, never used
  truncated. QPLIB_3361/3709 had run 103–119 s on a 60 s limit; on a sweep of 41
  slow MINLPLib instances at `time_limit=60`, those finishing within 63 s went
  from 6 to 28 and those killed at 135 s from 6 to 1. Opt-outs:
  `DISCOPT_ROOT_BUILD_ABORT=0`, `DISCOPT_NODE_BUILD_ABORT=0`,
  `DISCOPT_PRESOLVE_DEADLINE=0`, `DISCOPT_NODE_RETRY_PAST_DEADLINE=1`.

- **Entropy canonicalization honours its deadline (#1958).** `hadamard_9`
  at `time_limit=60` finishes in 91.8 s (was 610–660 s).

- **The exit integer-box polish runs on `time_limit` exits (#1875, #1876;
  #1870).** It enumerated 0 cells on clock-limited runs. nvs19 / nvs23 / nvs24 now
  reach their optima (−1098.4 / −1125.2 / −1033.2), and clock exits finish within
  the limit instead of 0.4–0.6 s past it. `DISCOPT_INTEGER_BOX_POLISH=0` opts out.

- **Large vectorized LPs no longer run out of memory (#1732; #1720).** A
  1000×1000 transport LP written with `dm.sum(C * x)` was OOM-killed; it now
  solves in 14.6 s at 1.13 GB peak. A dense Jacobian over 2 GiB raises
  `LPExtractionTooLargeError` instead.

- **`RecursionError` on deep or long expressions (#1764; #1808,
  #1814, #1923).** Fixed for `model_fingerprint` / `check()` /
  `diff_models`, `copy.deepcopy` and `pickle` of a lone expression, rows of
  2,500+ terms in fast-API, disjunct and indicator bodies, `Model.complementarity`
  on a deep operand, and Goldstein–Price / `ex8_1_3`.

- **`Model.solve()` crashed on a numpy coefficient array times a squared vector
  expression (#1717).** `TypeError: only 0-dimensional arrays can be converted to
  Python scalars` on, e.g., COPS `bearing`.

- **`Model.sensitivity` at a degenerate LP vertex (#1762; #1749).** It raised
  `LinAlgError: Singular matrix` (a regression from 0.9.0). A unique derivative is
  now returned; a kink or non-unique derivative raises `DegenerateSensitivityError`
  (a `LinAlgError` subclass).

- **`clone()` and pickle of a big-M-lowered fast-API model (#1854)** no
  longer raise `AttributeError`.

- **GDP block disjunctions: row-less blocks, double placement and cycles (#1793;
  #1790).** A block disjunction whose disjuncts hold only nested disjunctions can
  be solved; a block already placed, or a nesting cycle, is refused when built
  (it used to raise `RecursionError` when lowered). `serialize` refuses a model
  with local variables.

- **Big-M encloses non-integer powers on a nonnegative base and `dm.sum` / `@`
  bodies (#1770; #1767, #1855).** `(x + y)**1.5` and `a + b*V**0.6`
  disjuncts used to be refused.

- **`.nl` SOS suffixes are read (#1921, #1922).** `from_nl` declares
  `sos1`/`sos2` sets from the `.nl` suffixes; they used to be ignored. `camcns` and
  `korcns` (negative powers on a zero lower bound) now return `optimal 0.0`.

- **Exporters: `to_gams()` and `to_lp()` keep lines under reader limits, and the
  GAMS reader takes deep nesting (#1741; #1739).** Large models produced `.gms`
  files GAMS refuses (80,000-character limit) and `.lp` rows of 100,000+
  characters (CPLEX reads 560); lines are wrapped at 255 characters. The `.gms`
  reader no longer raises `RecursionError` at ~170 parenthesis levels.

- **Blocking JAX with `sys.modules["jax"] = None` no longer crashes every solve.**
  Two checks tested `"jax" in sys.modules`, which is true for a blocked entry:
  `import discopt` warned that JAX ran in float32, and `Model.solve()` raised
  `ModuleNotFoundError: No module named 'jax.numpy'`.

- **OA stops at a fixed point instead of repeating it (#1710).** When an OA
  iteration added no cuts, the next master was the same problem, so OA re-solved
  the same fixed-integer NLP from the same warm start until the 50-iteration
  no-progress exit fired: on #1708's model, 51 identical fixed-NLP solves and 51
  master solves for one answer. OA now digests the loop state at each master
  solve (every master input except its wall budget, plus the bounds, incumbent
  and candidate queue) and stops with the same `"stalling"` reason as soon as
  it repeats the previous iteration's state. A converged fixed-NLP solve is
  also reused for a bit-identical later request (32-entry LRU). On the #1708
  model: 1 fixed-NLP solve, 2 masters, same objective and bound.

- **`solver="amp"` now refuses an opaque body instead of failing internally.** AMP
  certifies by linearizing a partitioned relaxation, and an opaque `dm.custom` /
  `dm.external` body has no algebraic form to linearize. It produced no false
  bound, but it reached that state via `AMP: MILP build/solve failed at iteration
  1: too many indices for array: array is 0-dimensional` followed by
  `status="error"` with `objective=None` — nothing naming the cause. It now raises
  up front, naming `solver="direct"`, `solver="surrogate"` and the default local
  NLP path as the backends that do work on an opaque body. This affected plain
  `dm.custom` too, not just the new `dm.external`, and the fix is keyed on
  `CustomCall` so it covers both.

- **Every MILP failed in the browser with `OverflowError` (#2037).** The
  "uncapped" node limit `1 << 62` is passed to the Rust engine as a `usize`,
  which is 32-bit on wasm32. It is now `min(1 << 62, sys.maxsize)`, which is
  unchanged on 64-bit platforms. The Pyodide examples harness now also takes its
  `DISCOPT_*` environment lines from `worker.js` instead of a copy, so it runs
  under the same settings as the page.

- **A threadless platform no longer kills the solve with a Rust panic (#1476).** Rayon
  builds its global thread pool lazily and *panics* when that build fails, and
  the panic reaches Python as `pyo3_runtime.PanicException`, which derives from
  `BaseException` deliberately — so the `except Exception` serial fallbacks at
  both POUNCE wave sites in `solver.py` never fired for it, and the solve died
  instead of degrading. Measured under Pyodide, which has no pthreads: a MIQP
  aborted with `ThreadPoolBuildError { kind: IOError(Os { code: 6, kind:
  WouldBlock }) }`. Every parallel entry point now asks whether OS threads exist
  before entering it — `discopt_core::parallel::threads_available` for
  discopt-core's batch simplex and MILP node loops,
  `solver._os_threads_available` for the POUNCE NLP and QP waves — and takes the
  serial path that was already there when they do not. The catches were *not*
  widened to `BaseException`: a panic from inside a wave is a real bug and stays
  loud. A capability probe rather than a `sys.platform` test, so the next
  threadless environment is covered too. Verified by solving the same MIQP both
  ways: identical certified optimum, and the wave is entered 3 times with
  threads and 0 times without.

#### Certification and incumbents

- **Certificates that used to be lost are now recovered.**
  - Array quadratic forms `x @ Q @ x` had no LP relaxation (#1599).
  - The convex-quadratic objective gate abstained on array models (#1580).
  - The HiGHS root pair is certified through the NS gap (#1636), and a tight-tolerance cross bound recovers more certificates (#1649).
  - Certificates were withheld spuriously (#1508, via #1511, and #1655, via #1664).
  - An integral incumbent is repolished, recorded in `incumbent/repolished` (#1608), and the cross-solve's better verified incumbent is adopted (#1694).
  - Infeasible convex QCPs are now certified infeasible instead of ending in an error (#1507, via #1511).

- **Incumbents that fail the exit feasibility gate are repaired or withdrawn (#1916, #1918).**
  Exit polishing has a repair budget. Before, mod_hens reported a point that violated row 431 by 4.55e-5.
  If the gate refuses an incumbent and no repair is verified, the incumbent is withdrawn. The status becomes `node_limit`/`time_limit`/`unknown`, and the stat `certificate/incumbent_withdrawn` records it.

- **Row-bounded convex QPs certify, and `initial_solution` seeds the root NLP
  (#1735; #1714).** COPS `torsion` 50×50: uncertified −0.4178480 → certified
  −0.4180857. COPS `pinene` reaches 19.8722 from its published start (the
  multistart had reached 27,101 in 120 s).

- **Convex QPs with an IPM point just outside an active inequality certify (#1777;
  #1774).**

- **Large sparse convex QPs certify (#1811; #1809).** The 2,000-variable cap on the
  exact convexity proof no longer refuses sparse `Q`; 25 of 56 eligible QPLIB
  instances flip to certified (all convex in the manifest).

- **Native kernel: fewer stalls on slivered boxes (#1996; #1983,
  #1995).** A cutoff at the LP optimum collapsed node boxes to ~1e-8 slivers where
  the node LP decides nothing. Cutoff OBBT is redone with the kernel's own gap
  when the root is undecided (`DISCOPT_KERNEL_CUTOFF_OBBT_SLACK=0` opts out), and an
  undecided node LP is re-solved over its pre-propagation box
  (`DISCOPT_KERNEL_UNDECIDED_RETRY`, default ON). `nous1` certifies in 24 s (was
  the 30 s limit).

- **Dual bounds through function domains, poles and fractional powers (#1994;
  #1978–#1982).** MINLPLib `ex8_5_1..6`, `chakra` and `hhfair` get a bound where
  they had none, `launch` certifies, and the Python spatial tree uses a
  violation-share branching score. Default ON: `DISCOPT_PY_TREE_SPATIAL_SCORE`,
  `DISCOPT_FBBT_SIGN_DOMAIN`, `DISCOPT_POLE_ENVELOPE`, `DISCOPT_POLY_ROOT_BOUND`,
  `DISCOPT_ENTROPY_ATOM` (`=0` opts out).

- **Repaired incumbents in the native kernel and `repair_point` (#2004; #2000,
  #2001).** GDPlib `cstr` nt=5 hull and big-M go from decertified `feasible` to
  `optimal` in about 6 s. An explicit `abs_gap_tolerance` ≤ 1e-6 now uses the
  documented "absolute OR relative" criterion in the kernel.

- **Integer-product reformulation recognises array-variable entries (#1937;
  #1934).** It never ran on `x[i]`-indexed models. Shipped default-OFF here
  (`DISCOPT_INTEGER_PRODUCT_INDEXED`) and graduated to default ON afterwards.

- **Integer-product lift race: a no-incumbent tie continues the tighter bound
  (#1961; #1944).** MINLPLib `tln6` certifies 15.3 in about 57 s (was the 120 s
  limit).

- **Native-MILP re-entry keeps a better incumbent on a node-limit exit (#1879;
  #1874).** `tln4` at 120 s reports 8.7 instead of 8.9.

- **Sub-NLP incumbents are accepted on verification, not NLP status (#1772;
  #1760).** A GDP whose sub-NLP ends `Error_In_Step_Computation` at a
  feasible point now gets its incumbent (2791.67 at 8 s, previously none);
  `DISCOPT_SUBNLP_VERIFY_ANY_STATUS=0` restores the status gate. The GDP
  disjunct-configuration constructor now runs before the generic root heuristics
  (`DISCOPT_GDP_CONFIG_FIRST`, default ON).

- **`solver="pounce"` no longer reports an under-converged NLP as `local_optimal`
  (#1771, #1778; #1768).** Rows are scaled up to unit gradient, and a
  `Solve_Succeeded` that stopped one barrier update early is continued. On a
  100k-link COPS chain the result moves from −30268.753087 to −30268.937325;
  where the continuation cannot finish, the status is `local_limit`.
  `DISCOPT_POUNCE_ROW_EQUILIBRATE=0` opts out.

- **Matmul interval enclosures (#1850; #1842).** `evaluate_interval` on
  `(k,) @ (k,n)` raised `IndexError`; general 1-D/2-D matmuls now get finite sound
  enclosures (`DISCOPT_MATMUL_INTERVAL_ENCLOSURE`, shipped default-OFF here and
  graduated to default ON afterwards).

- **`deterministic=True` is reproducible on the GDP local-branching path (#2008;
  #1917).** Its sub-MIP slices read the wall clock; GDPlib `positioning` under
  hull explored 147 or 199 nodes depending on load. It is now bit-identical.

- **ex1252a and ex1252 certify: products of three or more variables reach the
  native kernel, and its primal step runs at integral LP points (#1990).**
  - Such products are split into exact bilinear chains for the kernel
    (`DISCOPT_KERNEL_MULTILINEAR_SPLIT`, default on). The kernel's spec builder
    used to decline them, so these models ran on the much slower Python tree.
  - The kernel's in-tree local NLP (`DISCOPT_NATIVE_NLP_PRIMAL`, #1522) is now on
    by default. On a model with integer columns it waits for an LP point
    integral on every integer column with an untried assignment
    (`DISCOPT_HOOK_INTEGRAL_POINTS`).
  - ex1252a: bound 19,389 at 120 s before, certified 128,893.741 in 19 s now.
    ex1252 certifies in 41 s, and st_e03 takes 0.7 s instead of 8.6 s. nous1
    slows from about 21 s to 28 s (`docs/dev/performance-plan.md` §97.1).

- **A failed RLT node LP no longer costs the node its bound, and FBBT bounds a
  factor of a product whose other factor touches zero (#1990).**
  - A node whose level-1-RLT LP gave no certified verdict went to the #671 row
    filter. On ex1252a that filter dropped about 140 rows and bounded a box at
    14,522 that certifies 47,742 without the RLT rows. Such a node is now
    re-solved without the RLT rows first (`DISCOPT_RLT_STRIP_RETRY`, default on).
  - Backward FBBT through `z = a * b` now bounds `a` by `z / (b \ {0})` when `z`
    excludes zero, even when `b`'s interval contains zero
    (`DISCOPT_FBBT_EXTENDED_MUL`, default on). On ex1252a, `x18 = 0.0025*x9*x3`
    at `x18 = 1` now gives `x3 >= 1`.
  - ex1252a's bound at 600 s rose from 56,665 to 92,254 (optimum 128,894). The
    panels are cert-clean (`docs/dev/performance-plan.md` §97). `=0` restores
    either legacy path.

- **A node LP with no rows certifies from a rigorous bound.** The relaxation of
  `min asin(x)` is a cost over a box; with no rows it skipped the warm simplex
  and certified on trust (`trusted_vertex`). Its exact box optimum, rounded
  down, is now its safe bound (`docs/dev/performance-plan.md` §78.1).

#### Other fixes

- **`solver="mip-nlp"` no longer raises on a guarded model with `abs`/`max`/`min`.** The nonsmooth epigraph lift (#1501) rebuilt the model without its validation guards (a `piecewise` domain, an `atan2` sign, a robust counterpart's sign assumption). The transformation registry then refused the lifted model, so any such model on the MIP-NLP route raised a `RuntimeError`. The lift now carries the guards like every other rebuilding pass (#1498).

- **A fast-API objective with nonlinear rows no longer fails to solve.** `add_linear_objective` / `add_quadratic_objective` keep the objective in the Rust builder. The factorable reformulation, entropy canonicalization, multilinear split, nonsmooth epigraph lift and integer-product expansion rebuilt the model without it, so `solve()` raised "objective is a builder placeholder but the model retains no builder objective block". Found by the `modeling_guide` notebook. Each pass now re-issues the builder objective, as the GDP lowering already did (#1798). A pass that rewrites the objective now yields an ordinary objective, so the rewrite is no longer discarded.

- **Solve options that were ignored are now honoured, or a warning is raised.** This covers tuning and kernel levers, `mu_init`, `gdp_method`, the native kernel's relative `gap_tolerance`, `gdp_method="hull"` on `add_disjunction`, and `strategy` and `node_callback` (#1645, #1663, #1689). A gap tolerance below 1e-8 is obeyed (#1583).

- **Routing fixes.** `Parameter*(x+y)` and zero-Q quadratics now route to HiGHS as LPs. `algorithm_route` is named for every route. Decomposition masters use HiGHS (#1646, #1663).

- **Convexity is recognized in more forms:** sparse exact PSD matrices, 0.5 powers, `xlogx`, perspectives and `centropy` in Rust (#1647, #1665).

- **Clearer refusals and messages.**
  - `minimize(None)`, string, NaN or inf, and list objectives are refused, and `x + None` raises (#1635).
  - Every `error` status now carries a reason (#1511).
  - A numerical failure becomes INFEASIBLE only with a proof, and POUNCE code 1 maps to `local_limit` (#1641).
  - `hull` names the unbounded variable it refuses (#1643).

- **Pyomo interface fixes.** `solve()` rejects unknown keyword arguments with `TypeError` and accepts a `time_limit` alias. The incumbent and the bound are written to the correct Pyomo fields, and the bound only when it is valid (#1563).

- **More modeling and interface fixes.**
  - `if_then` accepts `1 - z` and `~b` (#1681), and `BooleanVar` (#1643).
  - `initial_solution` is no longer rejected because of auxiliary columns (#1675).
  - `model_to_repr` accepts `np.newaxis` and `...`, and `y[:1]` indexes correctly (#1518).
  - Vector `dm.norm` now gets a bound (#1515).
  - Exact fingerprints, `diff_models` and `check()` (#1497), validation guards carried through rebuild passes (#1498), and `to_gams` Parameters (#1503), all via #1511.
  - GAMS `Semicont`/`Semiint` are read exactly, SOS raises an error, and indexed parameter bounds are applied (#1644).
  - The LOA incumbent is repaired (#1689).
  - `DAEBuilder.integral` raises `RuntimeError` on misuse (#1648).
  - `to_latex()` renders special functions as math (#1471).

- **Errors are no longer silently swallowed (#1520, via #1523; #1514, via #1518).** Narrowing the catch-all handlers exposed and fixed an unsound linear FBBT fallback, unconverged McCormick-NLP bounds, a wrong cutoff under maximization, a stale declared-box cache, and L3 sensitivities dropped on vector constraints.

- **A `cut_callback` was silently ignored on the native spatial kernel (#1957).** On a scalar
  model on the spatial path, the callback was called 0 times with no warning. The kernel now
  declines a model with a `cut_callback`, and the bypass warning names it.

- **A time-limited point on the default box is now always named (#1915).** When the solve
  hit its limit with the incumbent at the corner of the default box (`x = -9.98e19`),
  `_withhold_default_box_certificate` returned early and the user saw only "the relaxation
  could not bound this objective".

- **`Model` deepcopy is back to its pre-#1764 cost (#1826).** Each node was re-walked; on
  the 66-model corpus `copy.deepcopy` went 557.0 → 433.2 ms (base before #1764: 437.1 ms).

- **GAMS link forwards `reslim`, `optcr`, `optca` and `threads`, and exports the
  dual bound as `objest` (#1706; #1704, #1705).** `reslim` was ignored (nvs17 with
  `reslim=5` ran past 60 s). Registration sets `dictType: 5` so variable names
  reach discopt, and the per-variable `gmoDict failed` lines and the `runpy`
  warning are gone (#1973; #1972).

- **HiGHS route: `presolve=False` reaches HiGHS; native LP reports `lp/iters`;
  array `fbbt_box` tightens per element (#1761; #1751, #1752, #1754).**

- **Clearer local-solve reporting and warnings (#1723, #1753,
  #1755).** `compute_iis` no longer blames you for its own probe bounds; the
  convexity-unknown local NLP names its route; RO and bilevel multipliers are not
  listed in the large-bounds warning. Ellipsoidal RO accepts `dm.sum(p * x)`
  (#1756).

- **Faster dual recovery and LP bounds on HiGHS LPs (#1729, #1730).**
  Dense 1000×200 LP dual matching 45.6 s → 2.0 s, now counted in `wall_time`;
  covering LPs without `ub` go from `feasible`/no bound to `optimal`.

- **`DISCOPT_SCALE_FREE_BRANCHING` is default OFF again (`=1` opts in).** It made
  the native spatial kernel lose MINLPLib `tanksize` (certified in 63 s with it
  off; with it on, a 200 s time limit with the bound frozen at 1.2422 against
  1.2686). Re-measured on the 66-instance corpus at 120 s: certified 53 off, 52
  on, no instance gained. Its original graduation panel ran at 20 s, which could
  not see the loss. `test_tanksize_driver_seeded_certifies` passes again.

- **Hand-written `dm.sum(C * x)` is read by three passes that used to refuse it.**
  The interval Hessian abstained on it. The sparse linear/quadratic extractors
  declined it, which sent a scalar-form sum of squares to `pounce:nlp` instead
  of `pounce:qp-ipm`. The binary-multilinear reformulation aborted with
  "non-scalar constant". All three now read the sum as its coefficients
  (`affine_array_sum`).

- **Per-element LPs spend less time in preprocessing before HiGHS (#1712).** An
  LP written per element (`m.continuous("x", over=P * K)`, `dm.sum(c * x[p, k]
  for ...)`, `m.constraint(P, lambda p: ...)`) spent most of `solve()` walking
  its expression DAG in Python, node by node, before HiGHS got the same matrix
  the vectorized form produces. On the issue's 300x300 transport LP (90,000
  variables), measured as 3 interleaved runs per arm: 54.45 s (sd 2.01) before
  and 18.91 s (sd 0.18) after the first five changes below. Objective, bound,
  certificate and route are identical. Every change produces exactly the same
  result as before:
  - the interval enclosure behind the #1551 certificate guard handles a sum of
    `x[i]` / `c * x[i]` terms in one vectorised pass, bit-identical to the
    per-node walk;
  - the NL tape compiler lowers the same sums, and the `c*x[i] + ...` chains
    that `Model.constraint` rows become, without its per-node traversal. The
    tape it builds is the same, so this speeds up every per-element model that
    builds an NLP tape, not only LPs;
  - the convex-MINLP kernel refuses a continuous or linear model before building
    an NLP tape. It always refused these models, but only after building one;
  - an LP no longer runs convexity classification, since the LP route never
    reads the result;
  - the Rust `ExprArena::quadratic_form` no longer rescans the whole arena for
    every row it extracts. That scan made LP extraction O(rows x arena size);
  - on an LP or MILP, `solve_model` skips the entropy rewrite and the
    `sin`/`cos`/`log`/`sqrt` domain-tightening rules. The Rust degree analysis
    gives every transcendental call unbounded degree, so a linear model has
    nothing for either to act on. The domain pass still runs with no rules, so
    its box checks and crossover snapping are kept. The model is classified once
    for this, before the rewrites, instead of after them. Measured on the same
    model, 3 interleaved runs per arm: 20.19 s (sd 0.73) before and 18.47 s
    (sd 0.35) after.

  - builder rows (`add_linear_constraints`, `Model.constraint` families) reach
    the NLP tape without being built as Python expressions. The tape evaluator
    asks for them lazily: name and sense are set, and the body expression is
    built only if something reads it. The rows are lowered straight from their
    coefficients, making the same `NlExpr` calls as compiling the built
    expression would; tests compare tapes, values and gradients bit for bit. On
    the issue's model no consumer reads a builder row's body during the solve.
    Measured, 3 interleaved runs per arm: 18.21 s -> 13.99 s (sd 0.61) by
    default, and 7.52 s -> 3.87 s (sd 0.09) with `DISCOPT_SUM_CANONICAL=1`.

  By default the issue's model now solves in 14.0 s (54.5 s before); with
  `DISCOPT_SUM_CANONICAL=1` (above) it takes 3.9 s, against 2.5 s for its
  vectorized form.

- **`dm.external` callbacks are called once per distinct point (#1708).** On a
  2-variable MINLP under `solver="mip-nlp"`, `fn`/`jac`/`hess` ran 2236/1872/1769
  times at only 85/71/69 distinct inputs: outer approximation re-solves the same
  fixed-integer NLP from the same warm start, and each solve walks the same
  ~43-iterate path, so every repeat fell outside the 8-point memo. The per-solve
  memo now holds 1024 points per callable (LRU, bounded at 256 MiB of stored
  output), which brings the counts to 85/71/69 with the same answer. New
  `dm.external(..., memoize=True|False|int)` sets the size or turns it off. The
  refusal for an opaque `dm.custom` with integer variables now points to
  `solver="mip-nlp"` for an uncertified local solution.

- **The convex kernel no longer starves the convex-MINLP route** (`fix`, #1624).
  `Model.solve` ran the native convex kernel first with the whole of any
  `time_limit <= 120`; on a kernel-eligible model the #1059 router would divert,
  a kernel that could not certify left `solve_model` ~0 s and the route never
  fired. The kernel now defers to the route on exactly those models
  (`DISCOPT_CONVEX_KERNEL_DEFER_TO_ROUTE`, default ON, `=0` restores
  kernel-first). Panel at 30 s, 77 instances (the 67 routed kernel-eligible
  models plus 10 non-routed eligible controls): certified 31 -> 44, incumbents
  32 -> 67, 0 certificates or incumbents lost, 220 oracle bound checks with 0
  violations; on the 48 routed, kernel-eligible `syn`/`rsyn` rows incumbents
  18 -> 48 and certified 17 -> 28.

- **Row-scaled MILP certificates: regression fixtures; row pre-pass retired** (`test`, contributes to #1537).
  - Scaling a model's rows by powers of ten (10^[-6,6]) makes the #1296 tiny-entry guard withdraw the certificate on m3/flay03m. That is sound (a lost certificate, never a false bound) and is now pinned by regression tests, so a future row-scale-invariant fix flips them visibly.
  - A pow2 row pre-pass in `scaling::equilibrate` that restored these certificates was tried and retired under §5: it lost clay0303hfsg's certificate at 20 s, with 15x the Numerical LP verdicts of the legacy factors, and a legacy-factor retry at every `Scaling` entry point did not reach the failing (unscaled, warm) solves. Measurements in `docs/dev/flag-retirement-audit.md`. No solver code changes.

- **`to_nl` writes the nonlinear rows first, as the `.nl` format requires** (`fix`, #1562).
  - **The bug.** The header's `nlc` names rows `C0 .. C{nlc-1}` as nonlinear, but both writers emitted rows in declaration order. A linear row declared before a nonlinear one therefore produced a file whose header named the wrong rows, and pyscipopt's reader segfaulted on it. Both writers now write `[nonlinear | linear]`, stable within each group, as Pyomo does.
  - **Header.** Line 2 now carries the true `neqns` count; it was always written as `0`.
  - **New `discopt.export.nl_row_order(model)`.** **Behaviour change:** `.nl` row `i` is no longer model row `i`. Use this function to map a reader's per-row output (`.sol` duals, constraint activities) back to the model. The map comes from the writer `to_nl` actually used.
  - **Parameters.** The Python writer now folds a scalar Parameter (or an element of one) as a constant, as the Rust writer always did. A row such as `p*x + y >= 1` is therefore linear in both writers, and the two stay byte-identical.

- **Source residual reports now evaluate active indicator constraints** (`fix`, #1529). A Boolean-active implication reports its wrapped-row violation, an inactive implication reports zero, and fractional selectors remain a separate integrality failure; GDP/MPEC reports no longer become unmeasurable merely because their source model contains explicit one-way indicator rows. Non-binary indicator selectors are refused because the separate binary-integrality check does not cover them.

- **Exact MPEC warm starts now lift generated operand auxiliaries** (`fix`, #1528). `solve_mpec(..., method="sos1"|"gdp", initial_solution=...)` evaluates every generated continuous operand auxiliary at the source point before handing the model to the exact solve, instead of midpoint-filling those columns and silently discarding a source-feasible incumbent. Failed lifts retain caller values and successful auxiliary lifts, and clamping/rounding warnings are emitted only once.

- **An external callable's error now reaches the caller.** POUNCE catches an
  exception raised inside a Hessian callback, logs it as `ERROR pounce::py:
  hessian(): JaxRuntimeError: INTERNAL: CpuCallback error...`, and lets the solve
  continue — so a transposed `hess` produced ~40 stderr lines and then a
  withheld-incumbent `status="error"` while `Model.solve()` returned normally.
  The wrappers now record the first failure and the solver re-raises it, naming
  the callable, the role and both shapes. On the `solver="direct"` path the error
  did propagate but JAX's `INTERNAL: CpuCallback error calling callback` took the
  first line; ours leads now.

- **A `None` return from an external callable is rejected instead of becoming
  NaN.** `np.asarray(None, dtype=float)` does not raise — it returns
  `array(nan)`, with exactly the shape a scalar block declares. A missing
  `return` statement therefore passed validation and fed NaN to the solver as a
  value. `None` is now rejected explicitly, before the (otherwise deliberate)
  lenient coercion that accepts lists and integer arrays.

- **OA's feasibility evaluators now forward `timing_bucket` (issue #74 again).**
  `nlp_ipopt`'s `_charge_evaluator` reads `evaluator.timing_bucket` to decide
  which layer to charge derivative-callback time to; its "undeclared" arm is
  documented as existing for duck-typed evaluators from *outside* the package.
  `oa.py`'s `_FeasibilityEvaluator` and `_ElasticFeasibilityEvaluator` are
  in-tree wrappers that enumerate their members explicitly, so they fell to that
  arm: every OA feasibility subproblem logged a warning aimed at external code
  and left its callback time with the enclosing region, making the layer profile
  over-report that layer by exactly the restoration cost. `solver.py`'s
  cut-augmented proxy has forwarded the attribute since #74; these two were
  written later and did not.

- **The docs site no longer shows `global\_opt` with a visible backslash.**
  In a LaTeX document `\text{global\_opt}` is exactly right; MathJax 3
  implements none of TeX's text-mode escapes and prints the backslash. Measured
  against pdflatex and MathJax 3 (24 compiles x 24 renderings): inside
  `\text{}`/`\texttt{}` *no* spelling satisfies both engines, while inside
  `\mathtt{}`/`\mathrm{}` or bare math, `\_ \% \# \& \$ \{ \}` are exact
  under both. `to_latex()` is documented as markup to paste into a paper, so
  rendering only for MathJax was not an option. `_latex_text` now emits every
  special as a math-mode atom between `\text{}` runs — verified exact in both
  engines over a 15-string corpus — the three affected notebook equations use a
  math wrapper, and a test greps every authored page so the habit cannot come
  back.

- **The docs assistant renders its answers instead of showing their source.**
  The model writes markdown and cites with bracketed numbers, but the panel
  printed the whole reply as one pre-wrapped string: a literal `\[ \min_x … \]`
  where the equation belongs, and `[2]` as three inert characters beside the
  passage list it names. Answers are now parsed into real blocks — headings,
  lists, bold, inline code, fenced code — the book's own MathJax typesets the
  mathematics, and every `[n]` is a link to the passage it cites. The one
  invariant is unchanged: model output is still written only with
  `textContent`, never as HTML, so it cannot inject markup or a
  `javascript:` link.

- **Passage previews no longer show raw TeX.** They are cut at 260 characters,
  often mid-expression, so they drop display equations and unwrap inline ones
  to their symbols (`\in` → ∈) rather than being handed to MathJax.

- **The status line no longer overlaps the question box.** The panel is a flex
  column, so a two-line message was shrunk to its `min-height` and drawn across
  the textarea below it.

- **Math the model writes badly no longer paints a MathJax error box into the
  answer.** A 1B local model opened `\begin{split}` and closed it with
  `\end{aligned}`; MathJax replaced the expression with its red-on-yellow
  "`\begin{split}` ended with `\end{aligned}`" box mid-answer. Nothing caught
  it because `typesetPromise` *resolves* on a TeX error rather than rejecting —
  the failure only exists in the DOM, as an `<mjx-merror>` element. Each
  expression now keeps its source, and any that MathJax rejects is demoted to
  readable prose (`\frac{UB - LB}{|UB|}` → `(UB - LB)/|UB|`) rather than
  repaired: guessing the intended environment would put invented mathematics on
  the page. Small models writing malformed TeX is expected, not exceptional.

- **The published docs assistant now has a search index.** `docs.yml` ran
  `jupyter-book build docs/` and nothing else, but `_static/ask-index.json` is a
  *post-build* artifact — it is generated from the rendered HTML, because the
  heading anchors it cites only exist once Sphinx has run. `make docs` runs both
  steps; the deploy workflow ran only the first, so every site it published
  served a panel whose index 404s on the reader's first question. The workflow
  now builds the index and runs both assistant guards (`ask_retrieval.mjs`,
  `ask_e2e.py`) before uploading, and the browser guard asserts the index is
  fetched *and* served 200 — the exact shape of the bug.

- **The Ask panel makes room for the page instead of covering it** (#1467). The
  open panel pads the body by its own width so the book reflows beside it, its
  left edge drags (and takes the arrow keys) to trade width between the two, and
  the chosen width is remembered. At phone widths there is nothing to reflow
  into, so it still overlays.

## [0.9.0] - 2026-09-24

### Added

- **A page that runs discopt in the browser** (`crates/discopt-wasm/web/`),
  built the way the POUNCE project's Pyodide page is built. A CodeMirror 6
  editor, a console, a Run button, and a dropdown holding one model of each
  problem class — LP, MILP, QP, MIQP, NLP, MINLP. Pyodide supplies CPython
  compiled to WebAssembly and discopt installs into it as an emscripten wheel;
  nothing is uploaded and there is no server component.

  Three things about it are deliberate. **The examples are executed, not just
  shipped**: `python/tests/test_wasm_examples.py` parses `examples.js` and runs
  every model against the local discopt, because an example that raises would
  otherwise only ever fail in somebody's browser — and the dropdown's default is
  the page's first impression. They are the same six models as
  `docs/notebooks/problem_classes.ipynb`, so the page and the notebook cannot
  drift into disagreeing about what the solver does with each class.
  **CodeMirror is vendored, not fetched from a CDN**, with a committed build
  script and a version manifest, so the page has no third-party request and
  works offline. And **the wheel is installed with `deps: false`**, skipping
  `jax`, `jaxlib` and `highspy`, which have no emscripten build and which no
  route this page takes reaches; the worker then imports `discopt.modeling` and
  raises if any of the three turned up in `sys.modules`, so that divergence from
  the declared metadata fails loudly at install time rather than confusingly at
  the first solve.

  This commit lands the page; the emscripten wheel build is separate.

- **An in-browser assistant for the documentation** (`docs/ask.md`), ported from
  the POUNCE project's. A floating **Ask** pill on every page opens a question
  box over the book. It has two independent halves: BM25 retrieval over a
  prebuilt index, which always works, and opt-in generation by a WebLLM model
  running on the reader's own GPU. Nothing leaves the browser — no API key, no
  server, no telemetry — and the model half downloads nothing until the reader
  picks one and clicks. This is unrelated to `discopt.llm`, which calls a hosted
  model through litellm and can see the reader's actual optimization model; this
  one can see only these docs.

  **The index is built from the rendered HTML, not from the source**, which is
  the one design decision worth stating. POUNCE's builder parses mdBook
  markdown; that does not port, and not merely because two thirds of these pages
  are notebooks. The heading anchors are not derivable from the source without
  reimplementing Sphinx's slugifier, and an anchor that does not match is a
  citation that lands silently at the top of the page and looks like it worked.
  Reading `docs/_build/html` takes the anchors, URLs and prose from the artifact
  the reader is served, at the cost of an ordering constraint that `make docs`
  now enforces by running `scripts/build-docs-index.py` as a post-build step.

  Measured on the v0.9.0 book: 1118 passages from 87 pages, 100% carrying a
  heading anchor, 1280 KB — one download, cached thereafter. The generated
  `autoapi/` reference is deliberately excluded (thousands of signature stubs
  would swamp the prose pages a question is actually about). Two guards, both
  under `make ask-check`: `docs/tests/ask_retrieval.mjs` runs 65 checks over the
  index, including a 20-query labelled set that must keep finding the right page
  (currently 18/20 top-1, 20/20 top-5, against floors of 13 and 17), and
  `docs/tests/ask_e2e.py` runs 23 checks in headless Chromium — the panel
  mounts, ask.js locates its own assets from a *nested* page, and every anchor
  it cites resolves and scrolls.

  Two failure modes this cost real time to find, recorded so they are not
  rediscovered. Pygments wraps every code token in its own `<span>`, so the
  obvious way to recover block structure from HTML — joining with newlines —
  shatters `dm.Model` into three lines; the index still looks healthy and still
  returns hits, just never for the name a reader typed. And `html_js_files`
  emits no `id`, while `document.currentScript` is null inside a
  `DOMContentLoaded` handler, so the script could not find itself and resolved
  its index against the current page — which works on `/index.html` and 404s on
  every nested page.

- **Three optional-dependency extras: `torch`, `plot`, `gurobi`** (v0.9.0 release
  audit). Each names a package the code already imported but nothing installed.
  `torch` is deliberately **not** folded into `nn` (which is the small ONNX
  toolchain) nor into `all` — nobody reading ONNX should pay for a
  multi-hundred-MB wheel; `gurobi` stays out of `all` because it needs a license
  as well as the wheel; `plot` (matplotlib, for `ParetoFront.plot()`) is in `all`.

- **`dm.register_function` — a named composite the relaxer treats as one atom**
  (#1248 component A, for the plugin needs in #1249). A plugin knows structure
  that generic factorable relaxation throws away: written in primitives, the
  Redlich-Kister binary a CALPHAD phase is priced with —
  `x(1-x)(L0 + L1(2x-1)) + RT[x ln x + (1-x) ln(1-x)]` — is relaxed term by term,
  which loses every cancellation between the terms.

  `register_function(name, lower)` names that composite. The model still carries
  the **lowering** — an ordinary primitive expression — so evaluation, `.nl`
  export, the Rust core and presolve need no new opcode and are untouched; what
  changes is that the relaxation layer envelopes the whole atom.

  **Measured payoff, with a retraction.** This entry first reported a root gap of
  "4% to 324%", primitive solves of "131 to 7559 nodes", and a "56x–216x" speedup
  from naming the composite. Those numbers were real but measured something else:
  `entropy` had no `_UNIVARIATE_FN` entry, so every `dm.xlogx` term in the
  *primitive* arm reached the relaxation engine's interval floor (#1277). Almost
  the whole ratio was that missing envelope, not this mechanism. With the envelope
  in place (20 interleaved solves on the same family, same optimum in every one),
  the primitive arm needs 23–51 nodes and the registered arm 15–47:

  | L0 | L1 | RT | primitive | registered | ratio | was reported |
  |---:|---:|---:|----------:|-----------:|------:|-------------:|
  | 3.0 | 0.0 | 1.0 | 51 | 35 | 1.46x | 216x |
  | 5.0 | 0.0 | 1.0 | 51 | 47 | 1.09x | 56.5x |
  | 3.0 | 1.5 | 1.0 | 23 | 15 | 1.53x | 116x |
  | 8.0 | -4.0 | 1.0 | 29 | 25 | 1.16x | 69.2x |
  | 20000.0 | 5000.0 | 8314.0 | 29 | 19 | 1.53x | 106x |

  The mechanism still earns its keep — a strict node-count reduction in every row
  at the same optimum, and it is general rather than specific to this family — but
  the honest figure is **1.1x–1.5x, not two orders of magnitude**. The per-row
  table is maintained in `python/tests/test_1248_register_function.py`.

  Nothing is taken on trust. `f` and `f'` are evaluated on the lowering through
  the solver's own tape, and the per-box curvature verdict is an **interval
  enclosure of `f''`** — a proof on that box, not a sample, that abstains when it
  straddles zero. There is no user-supplied envelope, so there is none to be
  unsound: a stronger answer than #1248's "reject an unsound `relax` at
  registration". A registered name may not shadow a built-in operator, and
  re-registering needs `replace=True`.

- **`dm.solve_batch` -- many small independent global solves, optionally in
  parallel** (#1246). `dm.solve_batch(models, workers=8, **solve_kwargs)` returns
  one `SolveResult` per model, in input order. `workers=1` is a plain `m.solve()`
  per model in this process; `workers > 1` uses a spawned pool. Two obstacles it
  exists to absorb: a *solved* `Model` is not picklable (the solve leaves a live
  Rust `PyModelRepr` and module references on the model and its variables), so
  workers receive the model's serialized `.dopt` text and rebuild it; and a
  `SolveResult` holds a back-reference to its model, which the worker clears and
  the parent re-attaches, so `result.value(var)` still works. A model whose solve
  raises comes back as `SolveResult(status="error", error=<reason>)` and the rest
  of the batch runs -- `SolveResult.error` is new, and is the first place a failed
  solve carries its reason. Measured: 32 small global models, `workers=1` 5.73 s
  vs `workers=8` 2.65 s on 4 cores, 32/32 identical in status, objective and
  bound. A wall-clock `time_limit` is not comparable across worker counts, which
  the docstring states.

- **Primal-dual warm start, and `SolveResult.kkt`** (#1247).
  `Model.solve(warm_start=previous_result)` forwards the previous solve's point,
  constraint multipliers, bound multipliers and terminal barrier parameter to
  POUNCE. On a restricted-equilibrium NLP after a 1% change in the conditions:
  7 POUNCE iterations cold, 5 with `initial_solution=` (the point alone), 2 with
  `warm_start=` -- same optimum to 1e-7. On non-NLP routes the primal half is
  still used as the initial point, so a warm start is never silently inert (and
  `stream=True`, which has no seam for either, refuses it). `SolveResult.kkt`
  reports the terminal residuals on the single-NLP routes: the four scaled
  `final_*` values POUNCE's own convergence test runs on, the same four
  `_unscaled` in the model's units (what a certificate stated in problem units
  must use), and `barrier_parameter`. It is `None` on every branch-and-bound
  route rather than carrying an inner subproblem's number.

- **FAIR provenance and the validation report on result files** (#1266, the
  result-side half of #1264). `result_io.serialize_result` emitted
  `schema_version: 1` plus solver metrics and nothing else, so an archived
  `wall_time` had no record of which discopt produced it, with what options, or
  when — a number that cannot be interpreted, let alone reproduced. The
  Examiner `validation_report` was dropped outright as "non-JSON-safe".

  Result documents are now `schema_version: 2` and carry `provenance`,
  `solve_options` and `validation_report`. The bump is additive: a v1 document
  reads unchanged, and `deserialize_result` restores each section when present.

  The load-bearing rule is **a carried value always wins over a freshly
  captured one**, because the provenance of a result is the identity of the
  process that *solved* it — which on the daemon path is not the process that
  writes the file. A warm daemon solves in its own interpreter, so the daemon
  stamps the block and the CLI carries it to disk untouched; recomputing at the
  writer would record the client's version for numbers the daemon produced.
  That is why the wire format carries the block, which #1266 had left open:
  it is one small dict per reply, and the only place that identity exists.

  The validation report round-trips as a real `ExaminerReport`, not a dict —
  the CLI deserializes a daemon reply and then re-serializes it to disk, so a
  report left as a plain dict would be refused by the encoder at exactly that
  step and vanish. A `validation_report` that is not an `ExaminerReport` raises
  rather than being dropped.

  `infeasibility_certificate` is carried too, and the earlier "non-JSON-safe"
  grouping with `_model` was simply wrong about it: it is a three-field
  dataclass (a total violation and two float arrays). An infeasible result is a
  *claim*, and the witness for it is the part worth archiving. One caveat
  travels with it in the docstring: the violation arrays are indexed in backend
  LP row order, not the user's constraint order, and the file does not carry
  that mapping. `_model` remains dropped — it is a live object graph, not data.

  **Every float** written by this module — the scalars, the solution and dual
  arrays, and the nested blocks — now goes through `discopt.serialize`'s
  tagging, and `write_json` dumps with `allow_nan=False` so a value that slipped
  past the encoders raises instead of silently writing a non-standard token.
  Previously an unbounded `objective` wrote a bare `Infinity`, which is not JSON
  and which every parser outside Python rejects. This is not a compatibility
  break in any case that previously worked: such a document was *already*
  invalid, finite values are written exactly as before, and anything going
  through `deserialize_result` sees real floats either way. (`bound` and `gap`
  cannot reach a non-finite value — `SolveResult.__post_init__` nulls one as a
  soundness guard — so `objective` and the timing fields are where this bites.)

  One behavior is now strictly stricter: a `validation_report` or
  `infeasibility_certificate` holding a value this writer cannot faithfully
  encode raises instead of being silently dropped.

- **FAIR provenance on saved models**. A `.dopt` document recorded the schema id
  and `discopt.__version__` and nothing else -- and the version was *written but
  never read*: `serialize.loads` validated only the schema major, so a model
  written by one discopt and reloaded by another produced no signal at all, and
  the rebuilt `Model` could not say what wrote it. There was no timestamp, so a
  saved model could not be ordered against the solve log that produced it.

  `Model.save` / `dumps` now write a `provenance` block: UTC timestamp, the
  software identity (`version`, plus `rust_core` from the `_rust` extension --
  the Expression IR, `.nl` parser and LP layer version independently of the
  Python package, and it is the half `pip show` does not report), the
  `source_fingerprint` and git HEAD of the writing checkout, the interpreter and
  platform, and an optional `author`. It comes back on `Model.provenance`, and a
  version difference between writer and reader now raises `ProvenanceSkewWarning`
  -- its own category, so an exact-version pipeline can escalate it to an error.

  `author` is never inferred: it is recorded only from the `author=` argument or
  `DISCOPT_PROVENANCE_AUTHOR`, and deliberately *not* from the repository's
  `CITATION.cff`, which names the author of discopt rather than of the user's
  model. The block is descriptive metadata only -- no content of it reaches the
  model's mathematics, which is asserted directly by feeding `loads` a corrupt
  block carrying keys like `objective` and `variables` and requiring the rebuilt
  document to be byte-identical.

  Re-saving a loaded model stamps the new document's own `created` and keeps the
  previous block under `derived_from`, capped at one level (the deeper chain
  lives in the files themselves). The schema minor is `discopt.model/1.1`:
  additive, so 1.0 readers still read these documents and this reader still reads
  1.0 documents (recording no provenance, silently -- a document written before
  the block is legitimately provenance-free). Because the block is timestamped
  the default is no longer byte-reproducible; `provenance=False` restores that
  and is what the format's byte-identity fidelity tests now use.

- **Vector `min` / `max`** (#1238). "The smallest element of this vector" had no
  spelling: `dm.minimum`/`dm.maximum` took exactly two operands, a shaped
  `Variable` had no `.min()`/`.max()`, and `np.min(xs)` is refused by the
  `__array_ufunc__ = None` opt-out, so the only route was the hand-written chain
  `dm.minimum(dm.minimum(a, b), c)`. `xs.min()` / `xs.max()` now exist (so
  `np.min` / `np.max` reach them too), and `dm.minimum` / `dm.maximum` take any
  number of operands. A bottleneck constraint or a makespan objective is one
  call.

  These fold into **balanced** binary `min`/`max` nodes rather than the single
  n-ary node `.sum()` gets, and that is a measured choice, not a shortcut. The
  issue's hypothesis was that one n-ary envelope would be *tighter* than the
  fold; over 300 fixed-box comparisons through the default per-node engine —
  both functions, both objective senses, n = 3..8, affine / square / bilinear /
  `exp` / variable-sharing arguments — the two bounds are **identical in
  300/300 cases** with 0 unsound bounds (900 soundness checks), because
  `_build_multivar` already emits
  the exact convex-hull facets and a fold's intermediate auxes project straight
  back out of them. So the issue's own kill criterion fires (recorded in
  `docs/dev/performance-plan.md` §64), and the fold is also the safer arm: four
  consumers — both `expr.rs` evaluators, `fbbt.rs`'s forward interval, and the
  three Python relaxation compilers — index `args[0], args[1]` and would
  silently drop `args[2:]`, which in the FBBT interval is not a loose bound but
  a *wrong* one. `nl_parser.rs` folds the `.nl` `o11`/`o12` minlist/maxlist
  opcodes to binary for exactly that reason (C-8).

  What the balanced shape buys is the part of the issue that is a real defect:
  depth `ceil(log2(n))` instead of `n-1` (12 against 1001 at n = 1000), the
  same left-deep fold `performance-plan.md` §54 records raising `RecursionError`
  out of the LP/MPS/GAMS writers. Node count, math and bound are unchanged, and
  the two-operand `dm.minimum(x, y)` is still exactly one node. `.min(axis=k)`
  is **refused** rather than faked: an axis reduction has to stay array-valued,
  `min`/`max` have no array-valued node to carry it (`sum` has `SumExpression`),
  and the one alternative — an object ndarray of scalar folds — breaks on the
  next `<=`. `dm.minimum(xs)` is refused too, with the reduction spelling named:
  `minimum` is the element-wise op, and re-reading a one-operand call as a
  reduction would make one name mean two things.

- **The modeling surface's NumPy-shaped gaps** (#1233, #1234, #1235). Three
  consequences of one deliberate design choice, fixed together.
  `Expression.__array_ufunc__ = None` is the NEP-13 opt-out that makes
  `x * np.array([1.0, 2.0])` collapse into a single `BinaryOp` instead of an
  object array of two — the basis of the array-valued-body idiom, and it stays.
  Its side-effect is that NumPy habits do not transfer, so every route it closes
  has to be opened on discopt's own surface, and three were not:

  - **All 19 remaining intrinsics are exported from the top level** (#1233).
    `from discopt import tanh` raised `ImportError` while `np.tanh(x)` raised
    `TypeError`, leaving no discoverable way to write a `tanh` model by hand;
    only 6 of `modeling/core.py`'s 25 intrinsics had been re-exported. (The issue
    reported 13 missing of 19; introspecting the module rather than reading the
    list found 19 missing of 25 — `erf`, `sigmoid`, `sign`, `softplus`, `minimum`
    and `maximum` were absent too.) A regression test now enumerates them by
    introspection, so the two lists cannot drift apart again. `abs_` keeps its
    underscore at the top level: `discopt.modeling` exports it as `dm.abs`
    because that namespace is always reached through the `dm.` prefix, but a bare
    `abs` here would shadow the builtin under `from discopt import *`.

  - **Object-dtype arrays combine with a scalar expression elementwise** (#1234).
    `np.array([x, y], dtype=object) * t` — the shape a comprehension over
    expressions produces — died inside NumPy with `ValueError: setting an array
    element with a sequence`, naming neither the operand nor the fix, while every
    neighbouring case (`arr * arr`, `arr + 1.0`, `A @ arr`) worked. All five
    arithmetic operators now go elementwise in both operand orders, returning the
    same object-ndarray contract `concatenate`/`stack` already return. A
    **shaped** expression operand is refused rather than broadcast: `arr * xs`
    with both of length 3 could mean elementwise pairing or nine rows, and
    guessing would produce a wrong model silently. Comparisons are deliberately
    left alone — `arr <= 1.0` cannot work either, because NumPy coerces each
    element to `bool` and a `Constraint` has no truth value.

  - **Shaped expressions have reductions** (#1235). `xs.sum()`, `.prod()` and
    `.mean()` each emit one n-ary node, so the constructed DAG is a fixed depth
    regardless of `len(xs)`; the builtin `sum(xs)` folds left and was the only
    route, building `n-1` `BinaryOp` objects nested `n` deep (measured depth 202
    for n=200). Defining the methods also makes NumPy's reduction protocol reach
    us, so `np.sum(xs)` / `np.prod` / `np.mean` now work. Keywords that cannot be
    honoured are refused by name rather than ignored: `out=` asks for a write
    into a buffer and `dtype=` for an accumulation type, and a caller who passed
    `out=` and got an unwritten buffer back would have a wrong answer, not a slow
    one. `.reshape`/`.flatten`/`.T` are **not** added — "`Variable` has no
    `.reshape`, so declare the shape you want" is a documented position, and
    reversing it is a design change rather than a bug fix.

  Construction cost holds. Over 5 000–200 000 constraint instances discopt's
  per-element build stays **1.1–2.1× faster than Pyomo** at every scale and
  retained memory moves under 0.6%. The dispatch to the elementwise branch is an
  exception raised from `_wrap`, not a type test in each operator, and that
  choice was forced by measurement rather than taste: the obvious spelling — an
  `isinstance(other, np.ndarray)` branch in all ten dunders — cost **+2.2% at 3.3
  sigma** on `x[i] * 2.0`, a scalar literal being ~3 of the 35 calls a row makes.
  Raising from `_wrap`'s `Constant` fallback puts the test where an interned
  literal never reaches it, returning that path to baseline (0.990, −1.3 sigma)
  at the price of ~15% on a genuine ndarray operand, which appears once per
  constraint *form* rather than per row (~8 µs across the 40-form panel). The
  reductions are plain methods and cost a build nothing.

- **`dm.argmin` — an inner NLP as a block of an outer model** (#1216). The inner
  problem is passed as a `Model`, unchanged: its forward pass is a POUNCE solve,
  and its derivatives are the sIPOPT KKT sensitivity wired into the outer solve
  through `jax.lax.custom_root` rather than returned as arrays. Because that rule
  is expressed in ordinary differentiable operations, **first and second order
  both work** — the outer solver's Lagrangian Hessian is a forward-over-reverse
  pass through the node — and the right-hand side is exact, differentiated off the
  compiled DAG instead of finite-differenced.

  The alternative was to hand-write the follower's KKT conditions into
  `dm.implicit_full_space`, which for a nonconvex follower is a *relaxation*: the
  KKT set contains every stationary point, so the leader may select a maximizer.
  On the reporter's projection follower (`min ||y-(p,1)||² s.t. ||y||²=1`, leader
  asking for `y0 = -0.9`) that route returns `y* = (-0.9, -0.436)` — the far-side
  root, not the projection of anything — and certifies it, because that point
  really is optimal for the model as stated. The `argmin` block cannot make that
  substitution and lands on the honest optimum (`p* = 0.05`, objective `0.9024`,
  matching a 20 001-point brute-force scan). Only minimizers POUNCE returns are
  representable, and a KKT point whose reduced Hessian is not PSD is refused.

  Scope is the `CustomCall` contract: local NLP path only (`status="feasible"`,
  `gap_certified=False`, no `.nl` export). `dm.argmin_layer` exposes the same
  machinery as a twice-differentiable `phi(p) -> x*` without an outer model.

- **`dm.argmin_kkt` — the lowered arm of the same block** (#1216). The same trade
  `implicit` / `implicit_full_space` make: instead of hiding the follower behind an
  opaque node, its variables become real variables of the outer model and its KKT
  conditions become real constraints, so the Rust tape, FBBT, a **global
  certificate** and **`.nl` export** all come back. On a convex follower it agrees
  with `dm.argmin` to 1e-4 and returns `status="optimal"`, `gap_certified=True`
  where the opaque arm returns `feasible` with no bound; with
  `method="strong_duality"` (pure algebra — stationarity, primal/dual feasibility,
  and the single bilinear equality `Σ μ_i g_i == 0`) the model writes a valid `.nl`
  file, so the identical formulation can be handed to another solver. The `"kkt"`
  arm's complementarity goes through the GDP/SOS1 encodings, which discopt solves
  and certifies but which have no `.nl` form.

  KKT conditions characterize a follower's optimum only when the follower is convex
  in its own variables, so the lowering runs `discopt.bilevel.BilevelProblem`'s
  convexity certifier and **refuses** anything it cannot prove — including the
  projection follower above, whose nonlinear equality is exactly what makes the
  hand-written version unsound. There is no flag to override that: an unprovable
  follower goes through `dm.argmin`, which solves rather than reformulates and
  reports its answer as local.

- **`from_nl` keeps a `.nl` file's initial point, so a round-trip preserves it**
  (#1225). #1222's writer half shipped in #1224; this is the reader half. The
  Rust parser filled a dense `vec![0.0; n_vars]` named `_x0` that nothing ever
  read, so all 202 corpus instances carrying an `x` block lost it on
  `to_nl(from_nl(f))`. `from_nl` now attaches the segment to the `Model` and
  `to_nl()` writes it back with no argument: **51/51** of the in-repo corpus's
  text-format files with an `x` block round-trip, both the values (against the
  AMPL original) and the column each value lands on (against the writer's own
  canonical reorder). The binary (`b3`) encoding comes along for free — the
  transcoder already carried the segment.

  The point rides **alongside** `ModelRepr`, not inside it — a new
  `ParsedNl { model, complementarities, initial_point }` from the parser and a
  field on `PyModelRepr`, following the route `complementarities` already takes.
  That is the design point, not a convenience: an initial point is indexed *by
  column*, and every presolve transform may remove, fix or renumber columns, so
  a field on `ModelRepr` would have to be remapped correctly by each of ~20
  transforms or be silently stale. Out here a transform's output starts from an
  empty point by construction (tested for `substitute`, `eliminate_variables`
  and `reformulate_polynomial`), and the 172 `ModelRepr` construction sites stay
  untouched.

  New API: `Model.set_initial_point({Variable: value})` attaches one explicitly
  (validated, bound-clamped and integrality-rounded like
  `solve(initial_solution=...)`), and `Model.initial_point` reads it back as
  `{Variable: {element: value}}` — element-keyed because the segment is a
  *partial* map and "this element has no guess" has no array encoding that is not
  a sentinel. A point read from a file is attached **verbatim**, unclamped, so
  the export reproduces its source; only the setter validates, because only the
  setter takes user input. `to_nl(initial_point=...)` still wins over the
  attached point, and `initial_point={}` suppresses the section entirely.

  **The solve path deliberately does not read it.** Warm starting stays
  `solve(initial_solution=...)`: wiring a file's `x` segment into it would change
  how every `.nl`-read model is solved, which is a measured decision of its own,
  not a side effect of fixing the reader. Verified rather than asserted — a
  20-instance corpus panel is bit-identical across the change: same status, same
  objective bits, same `node_count` on 20/20.

- **`.nl` export writes the `x` (initial primal guess) section** (#1222). The
  writer never emitted one — the module docstring listed the section, no code
  wrote it, and on round-trip 202 of 202 corpus instances that carried an `x`
  block lost it. `m.to_nl(path, initial_point={x: 2.5, z: [...]})` (and
  `discopt.export.nl.to_nl(..., initial_point=...)`) now writes it. The guess
  takes the same `{Variable: value}` form as `solve(initial_solution=...)` and
  goes through `validate_initial_solution`, so values are bound-clamped and
  integrality-rounded with a warning rather than written as given. Only
  variables the caller actually supplied get an entry — a partial section is
  what AMPL itself writes (`ex1221.nl` declares 5 variables and an `x2` block)
  — so no starting value is invented for the rest. Without the argument no
  section is written, exactly as before.
- **Source complementarity residuals and the local-vs-certified result contract**
  (#1148, RFC #1123 slice 2). POUNCE's internal barrier/KKT complementarity is a
  property of the *generated NLP*; the MPCC condition `0 <= f ⊥ g >= 0` is a
  property of the *user's model*. They are different numbers and were previously
  neither separated nor reported. Measured on `max x+y s.t. x==y, 0 <= x ⊥ y >= 0`
  after a Scholtes homotopy at `t=1e-8`: the generated rows are violated by
  `1.0e-8` while the source complementarity `min(x, y)` is `1.4e-4` — four orders
  of magnitude apart at the same point, with the returned objective (`-2.8e-4`)
  *below* the true optimum (`0`). `discopt.mpec_report` now measures the declared
  operands (which survive every rebuilding pass, #1147) and reports, each carrying
  the formula that produced it: the complementarity residual (`min(f, g)`, the MCP
  normal map for a box form, `product` or Fischer-Burmeister on request), the
  declared-bound violation per operand, source primal feasibility against the
  *original* rows and bounds, `max_i y_i(1-y_i)` over binary selectors after
  checking `0 <= y_i <= 1`, and the lowered rows' own residual beside them so the
  two can be compared. Tolerances are scaled by the relation's declared scale, and
  the worst-case residual a Scholtes regularization at `t` *admits* (POUNCE Gate 0,
  jkitchin/pounce#794) is reported rather than left to imply exact orthogonality —
  as `Residual.admitted_scale`, per residual definition (`sqrt(t)` for `min`, `t`
  for the product form, `(2-sqrt(2))·sqrt(t)` for Fischer-Burmeister), and
  documented as an upper bound on the admitted residual rather than a limit on
  attainable accuracy: `f·g <= t` also admits `(f, g) = (0, 1)`, whose residual is
  exactly `0` at every positive `t`.
  `SourceResidualReport.as_dict()` is the shared benchmark schema of
  jkitchin/pounce#780.
- **A distinct terminal status for local results** (`discopt.status`):
  `"local_optimal"`, `"local_limit"` and `"local_infeasible"`. A status, not a flag beside
  `"optimal"` — the benchmark harness scores `status == OPTIMAL` with no gap as a
  *proved optimum*, so a local stationary point reported as optimal is read by the
  release gate as a certificate; and every consumer that pattern-matches on the
  status would inherit the bug from a flag. A stalled MPEC continuation reports
  `"local_infeasible"`, never `"infeasible"`, which is a certificate in the other
  direction. `"local_optimal"` means a local *stationary* point and is reserved for
  a point a subsolver converged to; a usable-but-stalled iterate is still reported,
  with its residuals and as a warm start, under the weaker `"local_limit"`, which
  is in `LOCAL_STATUSES` and so inherits the same no-dual-bound guard.
  `SolveResult.__post_init__` **raises** if a local status carries a
  `bound` or `root_bound` and forces `gap_certified=False`: a local result may
  become an incumbent only after independent verification
  (`mpec_report.accept_local_incumbent`, which gates on the source residuals and
  not on the lowered relaxation), and may never become a dual bound. Stationarity
  classifications are never claimed, because discopt checks no C-/M-/S- conditions.
  The benchmark harness gains `SolveStatus.LOCAL` and a shared
  `DISCOPT_STATUS_MAP`, so `--subprocess` cannot score a solve differently from
  the in-process path; both `incorrect_count` and `proved_optimal_count` skip a
  local row.
- **`mpec.solve_mpec` returns one type for every method.** Previously switching
  one keyword changed the returned type, the type of `status` (enum vs. str) and
  whether a certification field existed at all, so no caller could write one
  branch that read a result. All three arms now return a
  `modeling.core.SolveResult`; the Scholtes arm carries its continuation trace
  (per-stage `t`, subsolver status, accept/reject reason and achieved source
  residual) rather than discarding it, and reports the achieved residual
  independently of the final homotopy parameter. A model left carrying a Scholtes
  *relaxation* is now refused by the solve guard rather than certified: the guard
  distinguishes "has a lowering" from "has an **exact** lowering"
  (`mpec.RELAXING_METHODS`).
- **Complementarity is a first-class relation with durable source provenance**
  (#1147, RFC #1123 slice 1). `mpec.Complementarity` was three fields (`f`, `g`,
  `name`) recorded on `Model._complementarities` and then discarded by **every**
  model-rebuilding pass — measured on `main`, `before=1 / after=0` for GDP
  lowering under `big-m`/`hull`/`mbigm`, integer-product expansion and factorable
  reformulation alike. All that survived a lowering was string-level: the pair
  name baked into generated identifiers (`_gdp_aux_disj_pair0_0_0`). A source
  complementarity residual computed against such a model would have measured the
  *relaxed row* rather than the source product, printed a small number, and been
  believed. The relation now carries its source operands, the bounds it declares
  on them, a residual scale, a role (`ComplementarityRole`: NCP pair / box MCP /
  generated-from-KKT / generated-from-disjunct), the generating parent's
  identity, shape/index for vectorized pairs, and per-model lowering state; each
  of the four rebuilding passes forwards the relation set explicitly and raises
  `ComplementarityProvenanceError` — naming the relation and the pass — rather
  than dropping one it cannot resolve. Resolution is by **object identity**, and
  backend-facing flat indices are derived at the solver boundary
  (`flat_source_indices`) instead of persisted through it, because presolve/FBBT
  renumber columns exactly when a stored index would be needed. They are prefix
  sums over the **target model's** variable list, not `Variable._index` (the
  declaring model's position): a relation's operands are shared objects, so a
  model holding them in a different order needs its own layout, and a provenance
  query must never write shared state to get the right answer.
- **The box-bounded MCP form**, `Model.mcp(F, z, lb=..., ub=...)` /
  `mpec.box_mcp`: a residual paired with a variable on `[l, u]`, with the
  symmetric NCP pair as the `l=0, u=+inf` special case (recorded and lowered as
  that pair, so the two forms cannot diverge on the case they share). #1147
  **represents** the general box form and deliberately does not lower it; a model
  carrying an unlowered relation is refused by every `mpec.reformulate_*` entry
  point and by the solver boundary — `solve_model`, so the callers that never go
  through `Model.solve` (the differentiable-solve paths, the primal heuristics)
  are refused too — rather than being solved as though the condition were absent
  and certified. Which form a relation is, is read off its **declared bounds**
  (`Complementarity.is_symmetric_nonnegative`), never off its `role`: the role is
  provenance, and `Complementarity` is public, so a directly-constructed relation
  with box bounds and the default `role=NCP_PAIR` must not be able to talk its way
  into a two-branch lowering.

- **Lowering state is model state**, `Model._lowered_complementarities` — an
  identity map from relation to the method that lowered it into *that* model, read
  via `pair.is_lowered_into(model)` / `pair.lowering_in(model)`. A relation is
  shared, so neither the mark nor the method can live on it: weak references on the
  relation made any model carrying one unpicklable and made `copy.deepcopy`
  silently drop the mark (the clone then refused to solve), and a plain `lowering`
  field held only whichever lowering ran last, so a relation lowered by GDP into
  one model and SOS1 into another stopped describing the first model's rows.
  `carry_complementarities` propagates the source model's own method, and only when
  the source actually carries the rows — keying it on "lowered somewhere" let an
  unlowered source hand the destination a mark for rows neither model had,
  bypassing the solve guard.


- **A declined convex-kernel attempt now publishes its verified incumbent**
  (#1440, closing the other half of #1422's dual-bound recovery). The attempt
  takes `min(time_limit, DISCOPT_CONVEX_KERNEL_BUDGET)` — the caller's whole
  budget for any `time_limit <= 120` — so on a model it declines, everything
  after it runs with ~0 s left. Measured on the 3 kernel-eligible instances among
  66 vendored: `clay0303hfsg` consumes **99.8%** of an 8 s budget and then
  declines, which is the harmed-class signature on the very instance #911 cites
  to foreclose a fractional cap. A declined attempt discards a *feasible point*;
  it is now published after `_incumbent_is_feasible` (#779's row-map verifier)
  against the **pristine** model, and adopted by `Model.solve`, which re-screens
  it through the #772 false-primal guard. Gated by
  `DISCOPT_CONVEX_KERNEL_KEEP_INCUMBENT` (default ON, `=0` opt-out). The
  allocation question itself is settled by measurement rather than left open:
  every non-reallocating repair measured **zero**, and the one mechanism that
  helps is cert-clean but not broadly net-positive, so it ships as a bounded knob
  at default `0` (byte-identical) rather than as a default — CLAUDE.md §5's
  "sound is not helpful" outcome, recorded.

### Changed

- **LLM request timeouts are tunable through `DISCOPT_LLM_TIMEOUT`, and a
  timeout now says how to raise itself.** The limits were six literals scattered
  across `llm/` — 5 s in `commentary.py` and twice in `advisor.py`, 10 s in
  `reformulation.py` and `diagnosis.py`, 30 s in `chat.py` — with no way to
  change any of them short of editing the source. They are tuned for a hosted
  API, and a local backend blows through the short ones on every call, so the
  features most likely to be used with ollama were the ones least able to be.

  Resolution order is now explicit `timeout=` > `DISCOPT_LLM_TIMEOUT` (seconds)
  > the per-call-site default, via `provider.resolve_timeout()`. The call sites
  pass their own value as that *default* rather than as a literal, which is what
  makes one variable raise all six while preserving each site's intent when the
  variable is unset — commentary's 5 s exists so LLM chatter cannot stall a B&B
  solve, and it stays 5 s by default. An explicit argument still wins over the
  environment, so a caller can ask for a *shorter* limit than the shell sets.

  A timeout failure now names the variable and a concrete value to give it
  (`export DISCOPT_LLM_TIMEOUT=120`) instead of only reporting that the request
  expired; non-timeout failures are unchanged, and are not given the advice.
  Timeouts are recognized through the `__cause__`/`__context__` chain by type
  name as well as `TimeoutError`, so provider SDK classes match without
  importing litellm's optional provider dependencies to name them. A malformed
  or non-positive `DISCOPT_LLM_TIMEOUT` is ignored with a warning rather than
  raising: a typo in a shell profile should not take down a working solve.

  No default changes value. `python/tests/test_llm_timeout.py` (24 tests) covers
  the precedence rules, the malformed-value fallback, cause-chain detection
  including a cyclic chain, and that the resolved timeout actually reaches
  `litellm.completion()`.

- **BREAKING: the minimum supported Python is now 3.12** (`requires-python =
  ">=3.12"`, was `">=3.10"`; `1f9585ec`). The 3.10 floor was never real: all 17
  `python-version:` entries across `.github/workflows/` run 3.12, so nothing had
  ever executed a test, an import or a typecheck on 3.10 — which is how #1055
  (macOS and Windows wheels covering 3.12 only) stayed invisible through a
  release. Raising the declaration makes it match what is actually tested rather
  than promising a tier no job covers. `abi3-py310` -> `abi3-py312` in
  `Cargo.toml` moves with it, as `.github/scripts/check_wheel_coverage.py`
  requires, and the `tomli>=2; python_version < "3.11"` dev dependency goes away
  with it (`tomllib` is stdlib from 3.11). Users on 3.10 or 3.11 should stay on
  v0.8.0.

- **`DISCOPT_CONVEX_KERNEL` graduated to default-ON** (#1346). The convex-kernel
  route now runs by default on the models it claims; `DISCOPT_CONVEX_KERNEL=0`
  remains as the opt-out and the legacy path is intact (CLAUDE.md §5). Graduated
  under the Regime-2 gate by
  `discopt_benchmarks/scripts/issue1346_convex_kernel_graduation_panel.py` over the
  66-instance in-repo corpus, arms interleaved within each instance with the arm
  order alternated by index, `deterministic=True`. Gate 1 *cert-clean* PASS (0
  unsound bounds, 0 certification regressions, 0 objective drift, 0 errors); gate 2
  *net-positive* PASS on the routed class::

      clay0303hfsg   off  feasible/UNCERTIFIED 29911.20 (12.2% above opt)  90.2 s
                     on   optimal/CERTIFIED    26669.1096   149 nodes      21.2 s
      syn05hfsg      off  optimal  277 nodes  23.8 s  ->  on  optimal  2 nodes  0.01 s

  Node counts carry that result, not wall: 277 -> 2 is structural, and both outcomes
  reproduced across four independent runs. **Concentration caveat, stated because it
  bounds the claim:** only 3 of the 66 in-repo instances are eligible for this route
  at all. Full numbers in `docs/dev/convex-kernel-plan.md`. The long default-OFF
  period was never a failed panel — #798 proved both §5 bars and #800 deferred
  graduation to #807's *SCIP wall parity*, a bar above what §5 asks; #807 remains
  open as a performance issue and is no longer a graduation gate.
- **Dependency floors raised: `feral` 0.16.0 -> 0.18.0 (Rust), `pounce-solver`
  >=0.10 -> >=0.12 (Python).** A requirement bump only -- no discopt call site,
  default or flag changed with it, and neither dependency's API surface that
  discopt consumes moved. `feral` is source-compatible (`cargo check -p
  discopt-core` clean, `cargo test -p discopt-core` green); the lockfile also
  carries `feral-{kahip,metis,scotch}` 0.2.1 -> 0.3.0, which sit on the
  multifrontal side discopt does not call. `pounce-solver` 0.12.0 is the current
  PyPI release.

  NOT MEASURED: neither CLAUDE.md §5 regime has been run against these floors --
  no certifying panel, no captured-LP fill/nnz comparison -- so nothing here
  claims bound-neutrality or net-positivity for the LU kernel under feral 0.18.0.
  The acceptance split that measurement owes is stated in the pin comment in
  `crates/discopt-core/Cargo.toml`.

- **`discopt.nn` is renamed `discopt.ml`** (#1219). The package was named for one
  of the four things it does: decision trees and tree ensembles (`tree.py`,
  `formulations/tree_ensemble.py`, the sklearn readers) are first-class in it,
  and the `Surrogate` protocol admits GP means, kernel expansions, soft trees and
  symbolic formulas — none of them networks. Its own dispatcher is
  `add_predictor()`, not `add_network()`. Nothing about the formulations changed;
  this is a rename plus a deprecation shim.

  `import discopt.nn` still works, emits a `DeprecationWarning`, and forwards by
  **object identity** rather than by copy: every submodule path
  (`discopt.nn.network`, `discopt.nn.formulations.base`,
  `discopt.nn.readers.sklearn_reader`, …) resolves to the same module object as
  its `discopt.ml` counterpart, so `isinstance(f, discopt.ml.NNFormulation)`
  holds for objects built through the old spelling. `test_1219_nn_shim.py` pins
  that (it fails on 6 of 7 tests with the shim removed). The shim is scheduled
  for removal in 0.10. The `[nn]` and `[ml]` install extras are dependency sets
  (ONNX and scikit-learn respectively), not module paths, and are unchanged.

- **The benchmark neutrality harness refuses wall-limited rows** (#1187, part 2).
  `deterministic=True` cannot equalise work on a run that terminates on the wall
  clock, because the terminating condition *is* the wall clock — `time_limit` is
  role 1 and stays live by design. Two arms that both ended `status=time_limit`
  therefore did different amounts of work: measured on `beuster` at 120 s, two
  builds differing only in Python marshaling cost issued 3858 OBBT probe LPs
  against 942 — 4.1× the work — for the same 3 nodes and the same bound. Reading
  neutrality off such a row is reading noise; #1180's sweep did, on 13 of 66 rows,
  and manufactured a reproducible "0.516× regression" that re-measured as a
  5×-more-nodes, 30 %-tighter-bound improvement. `cert_neutrality.wall_limited_rows`
  names those rows, `check_neutrality(..., exclude=…)` skips exactly the named set,
  and both `check_cert_neutrality.py` and `graduation_gate.py` print them as
  UNMEASURED — an excluded row yields no verdict rather than a silent pass. A row
  wall-limited in only one arm (a *lost* certification) stays a violation, and
  `node_limit` rows stay comparable: that budget is a deterministic count.

  Status alone does not identify these rows, which the #1187 panel demonstrated by
  hitting one: a run cut off by `time_limit` while holding an incumbent reports
  **feasible**, and that is the common case. `tls2` at a 30 s budget ends
  `feasible` at the wall every time and returned 245 / 217 / 179 nodes with three
  different dual bounds across three *baseline* runs — it does not reproduce
  against itself, in either arm of an interleaved A/B. So `wall_limited_rows` also
  takes the per-instance `budgets` and treats an unsettled row that spent >=98 % of
  its budget as wall-limited; both gate scripts now pass them.

- **`interval_eval` did not reduce a `SumExpression`** — it returned the
  operand's *elementwise* enclosure while `dag_compiler` lowers the same node to
  `jnp.sum(operand, axis=...)`. `sum(x)` over `x in [0,10]^2` came back as
  `[0, 10]` instead of `[0, 20]`: an enclosure that **does not contain the
  value**, i.e. unsound in the narrow direction, and the wrong shape. This is not
  confined to a diagnostic — `evaluate_interval` is on the solve path (nonlinear
  bound tightening, the uniform and OA relaxations, the g-convex injection),
  where a too-narrow enclosure is an invalid FBBT tightening of exactly the class
  that cuts the optimum out of the box. Found by the #1148 source-residual probe,
  which read a violation of `0.0` on a row `sum(x) <= 10` at `x = (6, 6)` where
  the truth is `2.0`. The reduction now sums the endpoints (summation is monotone,
  so no interval subtlety) and rounds outward, as the sibling `_eval_matmul`
  reduction already did. The outward step is the **accumulation** bound, not a
  single ULP: measured against an exact `fractions.Fraction` reference over 3000
  random sums (*n* ∈ [4, 600], heavy cancellation at ~1e8), a one-ULP widening
  still returned an enclosure that did **not** contain the true sum on 2289 of
  them, worst shortfall 1.5e-6; with the accumulation bound, 0 of 3000.

  The bound is chosen from the reduction order numpy **actually** used:
  `(log2(n) + 2)·eps·Σ|x_i|` when the reduction runs along the unit-stride axis
  (where numpy sums pairwise) and `(n - 1)·eps·Σ|x_i|` when it runs across a
  strided axis, where numpy accumulates sequentially — its `sum` documentation
  makes pairwise precision conditional on the memory axis, and applying the
  pairwise factor to a strided reduction understates the error by ~*n*/log2(*n*).
  Counterexample: a C-contiguous `(10002, 2)` array of ones with `1e16` first and
  `-1e16` last has exact column sums of `10000`, and the pairwise-factored
  enclosure of `dm.sum(v, axis=0)` was `[-67.89, 67.89]` — missing the value by
  three orders of magnitude, on the same certified-bound path. The magnitude sum
  `Σ|x_i|` is itself rounded up before scaling, since it is a float64 sum too.
  The strided factor is `max(n - 1, log2(n) + 2)` rather than a bare `n - 1`: the
  two cross at `n = 5`, and taking the smaller would make a *soundness* fix narrow
  strided enclosures for a handful of terms — bound-changing, for no benefit. As
  written, the pairwise path is untouched and the strided path only ever widens.

  **Who was exposed:** models built through the Python modeling API that use
  `dm.sum(...)`. The `.nl` reader emits no `SumExpression` at all (measured: 0 of
  the 66 files in `python/tests/data/minlplib_nl/`), so no `.nl` instance, panel
  or gate could exercise this — which is why it survived. Regression coverage is
  `python/tests/test_interval_sum_reduction.py`, including a differential check
  that a dual bound never exceeds the true optimum on Python-API `dm.sum` models.
  The sibling reduction in `_eval_matmul` had the same one-ULP gap over its
  `k`-term dot products (measured: 166 of 400 random products missed the truth, worst shortfall 8.5e-07).
  It was tracked separately as #1161 because widening matmul enclosures is a
  bound-affecting change needing its own differential evidence; that work landed
  in #1171 and is merged into this head, so **both** reductions now go through
  the shared `_widen_sum` and no one-ULP reduction remains in this module.

- **`accept_local_incumbent` trusted a cached source-residual report** and so
  vouched for a point nobody had measured. A `SourceResidualReport` records no
  point and no model, but the gate accepted `result.mpec_report` when one was
  carried and then verified whatever `x_flat` it was handed. On
  `min -x-y  s.t.  x == y, 0 <= x ⊥ y >= 0` with Scholtes rows at `t = 1e-8`, a
  report taken at the exactly complementary `(0, 0)` admitted `(1e-4, 1e-4)`,
  whose source residual is `1e-4` and whose objective `-2e-4` is **below** the
  true optimum of `0` — an invalid incumbent cutoff that, fed to a global solve,
  fathoms the optimum away, and the exact hazard the function exists to block.
  The report is now recomputed at the acceptance boundary against the actual
  candidate and the model's current relations; the `report=` keyword is gone
  rather than left as a way to supply one. The same recomputation closes the
  model-side face of the hole (a report taken before a relation was declared no
  longer vouches for a model that now carries it). Regressions:
  `test_review3_1_*` in `python/tests/test_mpec_source_residuals.py`, both with
  the accepted-at-`(0, 0)` control retained.
- **An iteration-limited MPEC iterate was promoted to `"local_optimal"`**, which
  the new status vocabulary defines as a local *stationary* point. With the
  subsolver allowed zero iterations it performs no optimization and returns its
  own starting point under `ITERATION_LIMIT`; the wrapper published that as a
  stationary point — on the distance model from `x0 = (5, 5)`, a point at which
  the generated product row is violated by `24`. The merge base preserved
  `ITERATION_LIMIT`, so this was a regression introduced by the local-status work,
  in the one direction the vocabulary exists to prevent. The iterate is still
  reported (it is a warm start and it carries its residuals — that is the
  stalled-stage handling added earlier in this entry), but under `"local_limit"`,
  and `ContinuationTrace` now distinguishes *accepting* an iterate from
  *converging*: `ContinuationStage.certified` records whether the subsolver
  converged at that stage, `reported_point_certified` whether the stage behind the
  reported point did, and `converged` reads the latter rather than
  `any_stage_accepted`. Regression:
  `test_review3_3_a_zero_iteration_subsolver_does_not_report_local_optimal`, with
  a converged-run control that must still say `"local_optimal"`.
- **`binary_multilinear_reform`'s abstain guard no longer keys on
  `_complementarities`** (#1147). The guard existed so the pass would not drop
  structure it does not copy — but every earlier rebuilding pass emptied that
  list, so its premise evaporated at a pass boundary: after GDP lowering the
  condition is materialized into ordinary rows and the list was empty. The
  relation set is now forwarded explicitly, so there is nothing left to protect;
  the SOS/indicator and builder-block clauses of the guard are unchanged.
- **Unnamed complementarity relations get a name unique on the model** (#1147).
  The fallback counted within the list handed to the lowering, and
  `Model.complementarity` hands over exactly one relation — so every unnamed
  declaration became `compl0` and emitted `compl0_f_nonneg` twice, silently. The
  name is now assigned at the single point every lowering funnels through, so the
  `.nl` importer (`nl_compl{k}`), the fluent API and a hand-built pair all get a
  unique one; it also makes a relation identifiable in a provenance error without
  parsing generated identifiers.
- **`bilevel`'s KKT complementarity pairs are recorded on the model**, so the
  `FROM_KKT` role and the lower-level row named in `parent` are live provenance
  the rebuilding passes carry, rather than labels nothing ever read (#1147).
- No behavior change to solving. Per CLAUDE.md's bound-neutral regime, over the
  66-instance in-repo `.nl` corpus at a 10 s limit with both arms measured on the
  same idle host: status and objective identical on 66/66 instances, and every
  recorded field (status, objective, bound, `node_count`, `gap_certified`)
  identical on all 45 instances that converged in both arms. The four remaining
  differences are all unconverged (`time_limit`/`feasible`) rows whose node count
  varies with how much wall clock the fixed budget buys — not a bound change.

- **`solver="surrogate"`: the initial design is sized from the dimension alone,
  `2(n+1)`, not from the evaluation budget** (closes #1036). The old rule,
  `max(n+2, min(10n, max_evals // 2))`, made the design — and therefore the whole
  trajectory — a step function of `max_evals`, so two runs at different budgets
  were two different searches rather than one search and its continuation.
  Measured on the `on_evaluation` traces, 17 of 30 budget pairs over
  `{40, 46, 60, 80, 100}` diverged at evaluation 1; after the change, 0 of 30.
  That invalidated every "the incumbent first reached the tolerance at evaluation
  `k`, so a budget of `B > k` has headroom" statement made about this backend,
  including the one the convergence panel's budgets were set from. The smaller
  design is also measurably better: over 8 functions × 12 seeds at
  `max_evals=100`, mean evaluations to 1e-2 relative error (a non-reaching seed
  counted at the full budget) falls from 67.8 to 60.0 with RBF and from 65.6 to
  61.1 with kriging, improving 6 of 8 and 4 of 6 functions respectively. The two
  that regress are the two the module docstring already names as this backend's
  hard shapes — a sharply scaled objective (`goldstein_price`) and a densely
  multimodal one (`rastrigin_2`); `n_initial` remains the override and the
  docstring now says which shapes to raise it for. `n+2` beats `2(n+1)` on the
  RBF panel mean by 0.3% but takes `goldstein_price` from 4/12 seeds reaching the
  tolerance to 0/12, so it was not taken. Full panel:
  `docs/dev/surrogate-initial-design-2026-08-29.md`.
  `test_reaches_the_published_optimum_within_a_small_budget` now asserts a
  population statistic — a quorum of seeds reaching the tolerance plus the median
  relative error — with budgets re-derived as the evaluation at which the last of
  8 seeds first reaches it, plus ~50% headroom. The old single-seed pass/fail on
  a chaotic deterministic search was a statement about one machine's floating
  point: the `hartman_3` failure reported in #1036 does not reproduce on
  Linux/OpenBLAS, where the whole panel passes.
  `test_a_larger_budget_continues_the_same_search` pins the nesting property that
  makes the budget derivation valid at all.

- **`discopt_benchmarks/tests/test_interop.py` deleted; a no-op suite guard added
  in its place** (closes #1050). The file's 20 tests were written against a
  `discopt._rust` surface that never existed — all 14 helpers they referenced
  (`create_test_bounds`, `create_test_sparse`, `get_all_array_outputs`,
  `get_shared_buffer`, `create_batch`, `benchmark_roundtrip`,
  `trigger_test_panic`, …) are absent from the compiled module, and the one
  concrete dtype claim it made was wrong about the real boundary (it asserted
  CSR `indices.dtype == np.int32`; `solve_lp_warm_csc_py` takes `i64`). Its
  intent is covered by executing tests: `python/tests/test_batch_dispatch.py`
  (34 tests) is a class-for-class superset of its array-transfer, dtype,
  zero-copy — the same `ctypes.data` pointer identity — batch-shape, latency and
  invalid-input sections; `test_simplex_lp.py` covers the LP infeasible status;
  `relaxation_harness.assert_containment` covers the sampled McCormick soundness
  property. `conftest.py` now fails any session in which a test skips with a
  placeholder-harness reason ("not yet available", "replace with actual",
  `NotImplementedError`) or in which a module declaring `MUST_EXECUTE` runs
  nothing — the two signatures of a suite decaying into a no-op while reporting
  green. Verified against the deleted file itself: it exits 1 and names all 20.

- **`discopt_benchmarks/tests/test_correctness.py` runs** (#1116, contributes to
  #1050). All 98 of its tests skipped unconditionally on a `solve_instance` stub
  that raised `NotImplementedError`, with the false reason "discopt not yet
  available" — including the two in `TestDeterminism`, the repository's only
  run-to-run reproducibility assertions and therefore the only consumer of
  `solve(deterministic=...)`. They now solve real instances, `TestFeasibility`'s
  two assertion-free bodies check the incumbent and its integrality, the ten
  `TestEdgeCases` stubs are real models, and the module joins CI's
  python-correctness lane. Instances resolve from `python/tests/data/minlplib_nl/`
  and then `$DISCOPT_MINLPLIB_NL`; a missing one still skips, but for a true
  reason. 99 collected, 87 passed, 12 skipped locally.

- **`solve(deterministic=...)` now defaults to `False` and is no longer a dead
  parameter** (`solver`, #1116). It was documented as "Ensure deterministic
  results" and read **nowhere** on the solve path — a default that named a
  guarantee the solver did not provide. It is now wired to the real mode (below),
  and defaults OFF because turning that mode on by default is a bound-changing
  default flip (CLAUDE.md §5) with no graduation panel behind it. Callers who
  passed `deterministic=True` expecting reproducibility now get it; callers who
  relied on the old *default* get today's behaviour unchanged.


- **The feasibility pump's gate/judge tolerance alignment was investigated and
  deliberately not made** (#1449, closed by #1453). The pump's accept gate is a
  *pre-filter*, not the incumbent guard — every candidate it passes is
  re-verified by `validation.feasibility.verify_point` — but the two used
  different row bounds: the gate `tol + rtol*scale` (3.26e-5 at scale 3.16e4)
  against the judge's `abs_tol*max(anchor, scale)` (3.16e-2), a ~970x gap with
  the *filter* stricter than its own *judge*. The entry experiment (CLAUDE.md §4,
  run on real corpus instances before implementing) confirmed the premise: over a
  119-instance MINLPLib sample, **8 of 57 compared rejections (14.0%)** were
  points `verify_point` accepts outright — 7x the issue's own 2% kill criterion.
  The *consequence* did not hold, so the gap is documented as real and
  intentional rather than closed. The measurement is recorded on the issue.

### Removed

- **The G2 effort governor is retired** (`discopt/heuristic_governor.py`,
  `DISCOPT_HEURISTIC_GOVERNOR`; #1431, CLAUDE.md §5 *Retired*). It kept a
  **process-lifetime** miss-streak per heuristic class, so two solves in which
  RENS failed to improve latched it off for the rest of the process
  (`K_DISABLE = 2`) and every later `Model.solve()` in that process ran without
  it — including models RENS is the heuristic that solves. A solve's answer
  became a function of what else the process had solved, which is a
  reproducibility violation and the source of order-dependent false failures in
  the correctness lane.

  Measured: two `ball_mk2_30` solves (8 s) then `portfol_roundlot` (60 s,
  `nlp_bb=True`) returned `time_limit` with **no incumbent** at 2641 nodes;
  with the governor off, or its stats reset, the same solve returned `optimal`
  0.0282905 at **3 nodes**. The root bound was bit-identical across arms and so
  was the first node NLP (same `x0`, `x`, `obj_val`, `iter_count`), so only
  whether RENS ran differed.

  Two defects, both fixed by removal. The latch was **permanent**: `record()` is
  the only place clearing `disabled`, but it is reached only when `allowed()`
  returned True, so a disabled source could never re-enable itself despite the
  docstring promising it would. And the memory crossed **unrelated models**.

  Retirement rather than rescoping, because the entry experiment showed
  `record("rens")` fires **at most once per top-level solve** (max 1 over 6
  instances, vs `K_DISABLE = 2`) — exactly as the module docstring said — so a
  per-solve reset could never reach the threshold and would have been
  indistinguishable from the flag being off, leaving a governor that no longer
  governed anything. The per-solve gap-open condition RENS also carried is
  sound and non-contaminating and is preserved inline at the call site.

  Note this contradicts the 0/13 RENS hit-rate the G2 graduation panel recorded:
  `portfol_roundlot` is a counter-example where RENS is decisive (3 nodes vs
  2637). `rins`, `lbranch` and `enumerate` were never in `GOVERNED_SOURCES`, so
  their `allowed()` gates already returned True unconditionally and were dead
  code; the earlier entry below describing DIRECT as "registered as a governed
  source … alongside `rens`" was likewise never true in effect — `record()`
  early-returns for any source outside `GOVERNED_SOURCES`, so that counter read
  0 always.

- **Six default-OFF `DISCOPT_*` gates retired** (#1388, CLAUDE.md §5). Each was in
  none of §5's three states — a defect the rule names explicitly.

  **Retracted, 2026-09-22 (#1421).** This entry originally continued: "After this
  the number of solver-math gates in that condition is **zero**; the five that
  remain each carry a recorded status." That was false when written, and is now
  measured false by a factor of nine — a re-derived scan counts **45** default-OFF
  gates over solver math, of which 5 carry a recorded status; 37 had no row in the
  audit at all. The claim is withdrawn in full; the six retirements below stand.
  See `docs/dev/flag-retirement-audit.md`.
  - `DISCOPT_GP_MINLP` — **no capability lost.** It gated *auto-routing* from a
    plain `solve()`, never the engine; `solver="gp-minlp"` is unchanged.
  - `DISCOPT_SGO` — **flag only; the 1,532-line signomial global engine was kept**
    and given the entry point it never had, `solver="sgo"`. Its three integration
    tests moved from `DISCOPT_SGO=1` + `solve()` to `solve(solver="sgo")` with
    every assertion unchanged — same certified objective, bound and
    `gap_certified`.
  - `DISCOPT_CMIR_AGGREGATION` — measured **inert**
    (`docs/dev/cut-engine-entry-2026-07-06.md`: flag-ON root bound on
    `nvs17`/`nvs19` bit-identical to cuts-off; the separator "correctly
    self-disables"). Removed end to end, through the `aggregation_mir_cuts_py`
    binding to `crates/discopt-core/src/lp/aggregation.rs`.
  - `DISCOPT_PSD_QFORM` — **superseded.** #936's `DISCOPT_QP_EXACT_CONVEXITY` is
    default-ON on a full panel and makes the identical exact-eigenvalue argument
    from an extractor that also handles the vectorized API. What goes is the
    exact-PSD verdict on *constraint* bodies and on objectives not classified
    QP/MIQP; those fall back to the interval-Hessian + Gershgorin path, which
    abstains rather than mis-certifies.
  - `DISCOPT_PRESOLVE_SUBSTITUTE` — **its §5 panel ran and failed bar 2**: 0
    incumbents and 0 certifications gained over 66 vendored instances, plus an
    open bound regression (`hda` OFF −64,473 → ON −1.56e8). Only the solve-path
    entry is deleted; the Rust `presolve/substitute.rs` pass, `ModelRepr.substitute`
    and `propagate_bounds_to_model`'s use of its tightened bounds all stay.
  - `DISCOPT_DIRECT_HEURISTIC` — the root DIRECT primal heuristic. No benefit
    measurement existed (its own tests scope themselves to "the soundness
    envelope, not the search quality"). **`solver="direct"`, the derivative-free
    backend, is untouched** — a different component, and the one the entry
    experiment in `docs/dev/direct-entry-2026-08-12.md` actually measured.

  Only `GP_MINLP` and `SGO` change anything a caller can address, and both keep an
  explicit `solver=` route. Anyone setting one of the other four now gets a
  silently ignored variable and the default path — which is what they already had.

- **`DISCOPT_LP_SPATIAL_MIXED` retired** (#1357). #860 widened the LP-spatial gate to
  mixed/MAXIMIZE behind this flag; the flag ran its CLAUDE.md §5 graduation panel and
  **failed bar (2)** — sound, but not net-positive — so §5's retirement rule applies
  rather than leaving it default-OFF forever. The measurement that killed it (20 s
  budget, 70 newly in-scope in-repo instances, off vs on) was *cert-clean* (0
  certification regressions, 0 `incumbent_verification_failed`, 0 unsound bounds) and
  net-negative — `gains=1 improved=1 lost_incumbents=2`::

      instance    off                          on
      tspn12      no incumbent (30.6 s)        feasible 262.647 (9.3 s)
      ex1252a     feasible 183660.35 (24.5 s)  feasible 149530.99 (14.9 s)
      tls2        feasible 11.30 (20.1 s)      NO INCUMBENT (13.6 s)
      st_e31      feasible -2.00 (22.2 s)      NO INCUMBENT (14.8 s)

  **What was retired is shipping it, not the capability**: the `mixed=` widening is
  sound and separately tested, and stays available to an explicit caller. The killing
  measurement moved onto `_is_in_scope` so it outlives the flag, and
  `test_1357_lp_spatial_mixed_retired.py` pins the retirement.
- **`DISCOPT_POUNCE_DECLARED_BOX` retired** (#1358). Its §5 panel
  (`scripts/pounce_declared_box_panel.py`, in-repo MINLPLib corpus, arms interleaved)
  came back gate 1 cert-clean **PASS**, gate 2 net-positive **INCONCLUSIVE** — and
  inconclusive *by construction*: only 2 of 66 instances (`st_miqp3`, `st_miqp4`, both
  at exactly 1e15) declare a bound in `[1e15, 1e19)`, the rest being small-bounded or
  default-boxed at 1e20, above POUNCE's own infinity. Re-running cannot change that.
  Under §5 a flag whose panel cannot terminate is deleted rather than held OFF
  forever. The **scoped** `declared_box_honored()` override is kept — it moves the
  threshold for one call rather than for the process, which is the mechanism #1327's
  retry uses, and is why that retry needs no §5 graduation. All three of #1319's
  repros return the correct certified optimum with no flag set.

### Fixed

- **Three imports in the shipped package raised a naked `ModuleNotFoundError`**
  (v0.9.0 release audit). Each reads as a broken package rather than a missing
  optional dependency:
  - `CUTEstProblem.to_instance_info()` did `from benchmarks.metrics import
    InstanceInfo`. `benchmarks` is the **harness** package under
    `discopt_benchmarks/`, and maturin's `python-source = "python"` puts only
    `python/discopt/**` in the wheel — so the method was broken for *every*
    pip-installed user, with no test covering it. Worth naming because it is a
    near-miss: `discopt.benchmarks.metrics` *does* ship and does **not** define
    `InstanceInfo`, so this was never a missing `discopt.` prefix.
  - `discopt.ml.readers.torch_reader` imported `torch.nn`; the `nn` extra is the
    ONNX toolchain and has never included torch.
  - `ParetoFront.plot()` imported `matplotlib.pyplot`.

  All three now raise an `ImportError` naming what to install, matching the shape
  `solvers/gurobi.py` already used. `test_optional_imports_declared.py` pins the
  **class** rather than the three instances: any third-party import in
  `python/discopt/` that is neither declared in `pyproject.toml` nor wrapped in a
  `try/except ImportError` fails the test. It is a static AST check, so it runs on
  a bare checkout with no build.

- **#1329 (correctness, P0): a recycled `id()` served a stale evaluator, and
  with it a false certified optimum.** `evaluator_fingerprint` was built from
  `id(model._objective)` plus the ids of every constraint, variable and
  parameter, and kept no reference to any of them. `id()` is unique only among
  *live* objects, so once an `Objective` was freed a replacement could land on
  its address and inherit the whole fingerprint — the cache then served the
  **old** objective's evaluator for the new one. `m.minimize(f); m.solve();
  m.minimize(f + 20); m.minimize(f + 20); m.solve()` returned the first
  objective's optimum as `optimal`, with a matching bound, in 6 of 6 processes;
  an ordinary weighted-sum sweep hit it on 6-10 of 400 iterations. `#1322`'s
  stale-reference guard is layered on the same fingerprint and shared the hole.
  The fingerprint is now a `Fingerprint` object that holds a strong reference to
  every object whose id it carries, so nothing in it can be freed — and equal
  keys therefore prove the same objects — while equality and hashing stay the
  key's, so it drops in wherever the bare tuple went. Separately, the
  bound/parameter half of the fingerprint now folds `-0.0` onto `+0.0` before
  hashing, so `x.lb = -0.0` after a solve at `0.0` no longer makes
  `sensitivity()` report a DIFFERENT problem and drop a live reference.

- **#1330 (correctness): `solver='direct'` and `solver='surrogate'` reported the
  wrong objective sign on a `maximize` model, and four routes still dropped
  `abs_gap_tolerance` in silence.** Every evaluator in discopt minimizes, so a
  `maximize` model is handed `-f` internally; both derivative-free backends
  returned that internal value verbatim, reporting `objective = -5.0` at the
  point where the user's objective is `+5.0`. Both now map the value back
  through `objective_sense_sign` (the one definition of the flip, per #1299) in
  a helper that sits next to the oracle that applies it. Separately, #1323's
  rule — `abs_gap_tolerance` is honoured or declared, never silently inert — now
  covers the last four routes: `solver='direct'` and `solver='surrogate'` list
  it alongside the `gap_tolerance` they already declared (neither has a dual
  bound, so neither criterion can be met); the deprecated `gdp_method='oa'`
  route warns like its `gdp_method='loa'` neighbour; and the native Rust spatial
  kernel, which takes `min(gap_tolerance, abs_gap_tolerance)` and so declines to
  LOOSEN, now says so when the `min` discarded the caller's value. The kernel's
  refusal to loosen is unchanged — it is the sound direction — and a *tighter*
  absolute tolerance is still honoured silently.

- **#1331 (correctness): a MILP/MIQP exit certified an objective its own `x`
  does not achieve.** `_solve_milp_bb` stored the objective its *node
  relaxation* reported, then integer-snapped the returned point (the C-3 snap)
  and reported the stale value. The snap moves the objective by
  `sum_j |c_j| |dx_j|`, so a 14-variable integer knapsack came back `optimal`
  with `objective = bound = 180.0000462` and `gap_certified=True` at a point
  achieving exactly 180 — an incumbent value no point attains, and one *better*
  than the true optimum, overstated by about 4.6e4 times the requested absolute
  tolerance. Reproduced on 4 of 5 random instances in this family. Both exits
  now recompute the objective from the snapped, feasibility-verified point they
  return; when that recomputation makes the value worse, the convergence test is
  re-run against the honest (incumbent, bound) pair before `optimal` is granted,
  because the tree had fathomed against a cutoff nothing attains. `_solve_miqp_bb`
  had the identical exit and gets the identical fix.

- **#1332 (correctness): a variable's box is now owned and validated, not
  borrowed and trusted.** #1321 froze every installed box but installed a
  read-only *view over the caller's buffer*, so `lo = np.zeros(2);
  x = m.continuous('x', lb=lo); lo[:] = 5` silently moved `x`'s declared lower
  bound and the solve answered 20.0 where 12.0 is correct. Six holes, closed in
  one place — the `lb`/`ub` setter, which every declaration, reader and node
  now passes through:
  (1) the box is **copied**, so nothing the caller keeps can reach into the
  model (the copy is skipped for a box already frozen by this same path, which
  is every hot restore);
  (2) `copy.deepcopy` and `pickle` rebuilt `__dict__` directly and handed back
  writable boxes — and a writable `_bound_stack`, which holds the declared
  domain `fix()` validates against and `unfix()` restores — so
  `Variable.__setstate__` re-freezes both;
  (3) a BINARY with `ub > 1` was accepted by `loads()` and by the setter and
  solved to `b = 5.0`, `optimal`, `gap_certified=True`; it is now refused
  (ulp-scale excursions are snapped, as the `.nl` reader already did);
  (4) `loads()` never validated a `bound_stack` frame — an inverted domain, a
  triple, a single, a wrong shape all loaded silently or raised a bare numpy
  error; every frame is now checked and a bad one raises `SerializationError`;
  (5) the setter validated no shape and no dtype — `x.lb = 5.0` on a shape-(3,)
  variable stored a 0-d array that failed much later with an unrelated
  `IndexError`, `x.lb = None` and `x.lb = nan` were accepted, and a complex
  bound was truncated to its real part with only a `ComplexWarning`; a scalar
  now broadcasts to the variable's shape and the rest are refused at the write;
  (6) the installed box is a view over a **read-only** base, so
  `x.lb.flags.writeable = True` and writing through `x.lb.base` both raise; and
  `m.fixed({x: 1.0}, x=2.0)` no longer silently keeps one of the two values.
  Verified bound-neutral: `node_count` and certified `objective` are exactly
  unchanged on a five-instance panel (spatial, MILP, MIQP, binary, mixed).

- **#1333 (correctness, GAMS reader): `smin`/`smax` in a `$`-condition failed
  open, and parameter data under numeric labels misread signed values.**
  `smin(i, d(i))` parsed into an `ExprFunc` that discarded the index set, so
  the constant evaluator returned `None` — and `None` was read as "generate the
  row". `c1$(smin(i, d(i)) > 10).. x1 =g= 3` with `smin = 1` produced a
  constraint GAMS does not generate, and the solve returned 3.0 for a model
  whose optimum is -5. The construct now keeps its index set and folds over
  constant data (it is still refused, by name, over an endogenous body, per
  #1325), and a `$`-condition that cannot be evaluated raises `GamsParseError`
  instead of defaulting to "include the row" — a condition decides whether a
  constraint *exists*, so neither default is sound. Separately, the label/value
  split in parameter data was a one-token lookahead that a `-` (its own token)
  breaks: in `/1 2, 2 -1, 3 4/` the record `2 -1` lost its label, `a('2')` was
  never set, and `sum(a)` came back 6 where GAMS gives 5. Five of the issue's
  six data forms were wrong; alphabetic labels were unaffected, which is why it
  went unseen. Records are now read as `label[.label] value`.

- **Four defects found by adversarially testing last week's feature PRs**
  (#1309, #1310, #1311, #1312).

  - **#1309 (LP/MILP correctness).** `DISCOPT_LP_MILP_BACKEND=rust` fell
    through to POUNCE (the interior-point engine), not the Rust simplex, and
    on a trivially feasible LP with declared bounds in `[5e15, 2e18]` POUNCE's
    barrier method reported a false certified `infeasible` — Ipopt code 2
    ("Infeasible_Problem_Detected") is not always a sound global certificate
    for a badly-conditioned LP. It is now cross-checked against the same
    elastic Phase-1 LP already used to disambiguate an ambiguous
    `ITERATION_LIMIT`/`ERROR`/`UNBOUNDED` exit; when the check does not
    confirm the infeasibility, the result honestly downgrades to `error`
    rather than certifying a false `infeasible`. Separately, the HiGHS MILP
    route's NS-safe root cross-check (the #1295 backstop) could be silently
    skipped by an ordinary time-budget race, with `gap_certified=True`
    reported anyway; a skipped check now downgrades the result to an
    uncertified `feasible` (keeping the incumbent) or `error`.
  - **#1310 (serialize).** `discopt.load()` never validated name uniqueness,
    so a corrupted document with two variables sharing a name, or a
    variable/parameter name collision, loaded silently into an internally
    inconsistent `Model` — the break surfaced only later, at `solve()` or
    `to_nl()`, or (for the variable/parameter case) never. Both are now
    refused loudly at `loads()` time.
  - **#1311 (scoped variable fixing).** A single `Variable.fix()`/`unfix()`
    cycle silently turned the read-only declared-bounds array into a plain
    writable one, breaking `Model.saved_bounds(copy=False)`'s documented
    aliasing invariant (a naive in-place bound write is supposed to always
    raise). Restoring `unfix()` now keeps the array read-only. Separately, two
    `fixed()` scopes on the same variable held open across a callback
    boundary and closed out of LIFO order would let the outer scope silently
    discard the inner scope's still-active fix with no error until the inner
    scope's own (now stale) exit; this is now refused immediately at the
    point of divergence.
  - **#1312 (GAMS reader).** The equation-body (non-constant) arm of GAMS
    `min`/`max` was hard-coded to exactly 2 arguments, silently dropping the
    3rd+ operand — a wrong certified optimum, not a loose bound, for any
    3+-ary call. `dm.minimum`/`dm.maximum` have been n-ary since #1250; the
    reader now uses `*args` to match.

- **Five defects found reviewing the #1288-#1292 batch itself.** The one that
  mattered: `_sum_along` compiled `sum(x, axis=())` — a reduction over no axes,
  which numpy defines as the identity — into a single full-reduction tape node,
  because `shape[:-0]` is empty and `shape[-0:]` is the whole shape. The tape
  then reported a scalar while `scalarize.sum_result_shape` reported the
  operand's shape, which is the #1160 shape: the tape and the layer that decides
  `sum_is_full_reduction` disagreeing about how many rows a node stands for. A
  repeated axis (`axis=(0, 0)`) was the same disagreement from the other side —
  numpy refuses it, `sum_result_shape` folded the duplicate through its set and
  returned a shape the evaluator never produces. Both are refused or answered
  consistently now, in both layers.

  Also: a 1.1 `.dopt` reloaded a `nan` in `mip_nlp_trace` as the **string**
  `"nan"` (through 1.1 the solution subtree carried a blanket `_enc_tree`, which
  #1292 rightly dropped without a legacy path for that field), permanent after a
  re-save — the model schema goes to `discopt.model/1.2` and the minor now
  selects the decoder, since it is also the first non-additive minor (the
  `{"k": "bool"}` index kind and the list sum axis); `_gams_round` raised
  `OverflowError`/`ValueError` on `INF`/`NA` where the `round` it replaced
  returned them, crashing `from_gams`; and the #1289 unknown-shape refusal —
  correct, an opaque `dm.custom` callable has no static shape — advised shaped
  variables, which is not a workaround for one, so it now names the elementwise
  spelling that is.

- **An incumbent better than the true optimum, and a dual bound past it, are now
  caught on every row — certified or not** (#1204 follow-up). #1195 correctly
  stopped bracketing *uncertified* incumbents against the oracle: an incumbent
  above the optimum is the expected shape of an open gap, and the old check
  hard-failed two graduation-gate arms on `nvs05` sitting 27 % above it. Stopping
  there also stopped catching an incumbent *below* the optimum — a point better
  than the optimum cannot be feasible, which is a wrong answer at any certification
  status — and left the dual bound of an uncertified row unchecked entirely, though
  a bound past the optimum would prune the optimum away.

  One sense-free rule catches both: `min(bound, incumbent) <= opt <= max(bound,
  incumbent)` to correctness tolerance, which holds for a minimization and a
  maximization alike, so it needs no access to the model and lives in the
  solver-free `cert_neutrality` module. It is the one **absolute** check there —
  every other compares two runs and can be invalidated by a budget — so no
  exclusion reaches it: a row the wall rules decline to *compare* is still checked
  against the model's own optimum. Both gate scripts print an executed-assertion
  count, because "no violations" over zero rows read is not a pass.

  Falsified before shipping on 96 real solves (48 vendored instances at 2 s and 8 s
  budgets, small on purpose to force open gaps): 87 rows bracketable, 10 of them
  uncertified, zero violations; the 9 skips are rows with no oracle, no incumbent
  or no dual bound, each reported. Verified to fire end-to-end through the real
  script with one oracle value poisoned.

- **A certification lost at the wall clock no longer hard-fails a graduation-gate
  arm as a soundness fault** (#1204). The cert panel's budgets are wall-clock
  seconds chosen on the machine that generated `cert-baseline.jsonl`, where the
  slowest rows certify at ~half of them (`tanksize` 31.0/60 s, `nvs05` 28.3/60,
  `tls2` 30.4/60). On a runner ~2x slower they tip, and the comparison then read
  that as a lost `optimal` *status* plus a lost certificate — two soundness-class
  violations — so whether an arm failed depended on whether the flag-OFF **control**
  happened to certify the edge rows: two gate runs of identical PR code failed on
  different four-arm subsets, and a `main` run that drifted *more* passed because
  its control lost `tanksize` and disarmed the tripwire.

  Two changes, neither of which weakens a check. **Classification**:
  `wall_limited_arms` reports which side of a comparison ran out of clock, and
  `check_neutrality` applies it *per check* — both arms out of clock is still no
  verdict (#1187); this arm out of clock is a perf-class `wall_regression`, because
  `optimal` is a settled status so a wall-limited row is never certified and can
  hide no false certificate; the reference out of clock stops its nodes and
  incumbent being yardsticks **but leaves this arm's own certificate bracketed
  against the oracle** — the one soundness question still answerable there, which a
  row-wholesale exclusion would have deleted. Perf-class stays fatal in the
  bound-neutral regime exactly as `node_regression` does. **Calibration**: the panel
  now measures the box against the reference machine first (a bounded probe of
  cheap settled rows, equal-node and unrouted) and scales every budget by the
  result, clamped to `[1, 4]` and shrunk further if the panel's predicted wall
  exceeds a ceiling; an unmeasurable calibration leaves the budgets nominal and says
  so. Measured on a box 3.17x the reference: `tanksize` `time_limit` -> `optimal`
  71.4 s, `tls2` `feasible` -> `optimal` 76.5 s, `nvs05` `feasible` (incumbent 27 %
  above the optimum) -> `optimal` at the true optimum — all three at the reference's
  answer (`docs/dev/data/README-1204-calibration.md`).

- **An indexed array `Parameter` was not recognised as a constant, costing the
  convexity certificate** (#1272). The classifier knew a `Constant` and a
  `Parameter`, but not a *static index into one*, so in `mu[k] * x[k]` — the
  natural spelling when a coefficient vector is carried as one array parameter —
  the product rule saw two non-constants and returned `UNKNOWN`. Measured on one
  restricted-equilibrium NLP written two ways: `g` as six scalar parameters
  classified convex and solved to `optimal` on the single-NLP route with KKT
  residuals reported; the identical model with `g` as one array parameter
  classified *not* convex and returned `feasible` from spatial B&B with no
  certificate.

  A static index into a constant leaf now resolves to its value, through numpy's
  own indexing so it agrees with what the evaluator computes. Strictly additive:
  every existing `Constant`/`Parameter` path is kept byte-for-byte and only
  widened. A symbolic index (anything holding an `Expression`, including inside a
  slice or tuple), an index numpy will not resolve, and a non-numeric value are
  all refused rather than guessed — refusing costs a proof, guessing would make
  one.

  The change cannot reach the in-repo corpus (0 `IndexExpression` nodes across
  30 027 expression nodes in all 66 instances); the 66-instance differential
  panel run anyway showed its only three differences reproduced by a same-arm
  control, i.e. budget-driven nondeterminism. The canonicalizer's separate
  blindness (an indexed constant becomes an `opaque` node) was measured and left
  alone: on a nonconvex model and on two convex composites scaled by an indexed
  constant, both spellings' root bounds agree to 1e-13 with identical node
  counts.

- **The parameter staleness check was 4.5% of a parameterised solve** (#1245).
  The tape evaluator re-derives its tape whenever a `Parameter.value` moves, and
  the check guarding that ran in front of *every* objective / gradient /
  constraint / Jacobian / Hessian evaluation -- rebuilding the whole snapshot
  tuple, one `np.asarray(...).copy()` per parameter, on every call. Measured at
  12.15 us/call with 5 scalar parameters, 48 341 calls across 8 solves. It now
  compares against the retained snapshot in place, with a float compare for the
  0-d parameters: 0.82 us/call, 14.7x, with the verdict unchanged element for
  element (exact equality; a NaN-valued parameter still reads as changed).

  The issue also asked for compiled relaxations to be reused across parameter
  changes. That is **declined on measurement** and recorded in
  `docs/dev/performance-plan.md` §65: the relaxation compiler the issue names is
  not on the default solve path (0 calls in 3 solves), the per-solve relaxation
  analysis that *is* rebuilt costs 0.4-3.8% of a solve, only ~35% of it is
  soundly reusable (the rest depends on declared variable bounds that nothing
  versions, so persisting it reopens the #742 false-bound class), and a solve
  with a parameter change was not measurably slower than one without.

- **Native spatial kernel no longer certifies an open gap** (#1262).
  `_try_native_spatial_kernel` set `gap_certified` from bound *finiteness*, so a
  budgeted `time_limit` / `node_limit` exit reported a certificate (nvs13 at
  `max_nodes=5`: 66% gap, `gap_certified=True`). It is now True only on an
  `optimal` kernel exit; `bound_valid` still reports the bound as usable, so the
  two flags now carry different information as #1244 intended. Withdraws claims
  only. On the 66-instance in-repo corpus at `time_limit=10`, one instance flips:
  `tanksize` (`time_limit`, gap 0.75%).
- **Optimality certificates below unit objective scale use the real gap test**
  (#1263). Several certifiers tested `|obj - bound| / max(1, |obj|)`, which for
  `|obj| < 1` is an *absolute* 1e-4 tolerance, not the documented abs-1e-6-or-rel-1e-4
  criterion: the three `feasible -> optimal` re-certification sites in `solver.py`,
  the native spatial kernel (absolute `gap_tol` only) and the convex-MINLP OA route
  (`_compute_gap` with `denom_floor=1.0`). All now apply `_gap_values_converged`'s
  test; the kernel conjoins it with its absolute test via new `rel_gap_tol` /
  `abs_gap_tol` config fields, so it can only tighten. On 169 small MINLPLib
  instances (`|opt| < 1`, `time_limit=20`), certified-optimal results with no
  `gap_criterion` went from 7 to 0: `st_z` (was 2.7e-5, optimum 0), `st_qpc-m3b`,
  `mathopt5_8` and `portfol_roundlot` (was 0.028383, 0.33% above the best known
  0.0282906) now certify at the oracle value, and `ex6_1_2` is reported `feasible`
  (relative gap 3.2e-4) instead of `optimal`. No other instance changed status.
- **An empty B&B tree no longer certifies over an unproven removal** (#1270). The
  NLP-BB, MIQP-BB and spatial exits granted `optimal` whenever the tree had no
  open nodes. An untrusted node fathomed with no branch direction and a finite
  inherited bound seeds the tree's `unresolved_floor` (#598), and only the
  `bound_unresolved` (-inf) variant was checked. With one stalled convex node
  injected into `tls2` on the default `DISCOPT_CONVEX_STALL_ABSTAIN` arm, the
  solve reported `optimal` at 5.3 against a bound of 2.81. All four exits now use
  `_tree_exhausted_with_proof`, the rule the MILP driver already applied; a
  floored tree still certifies when its floor-inclusive gap closes. The #1082
  canary tests no longer wait for tls2 to stall on its own, which it has stopped
  doing: they inject the stall and assert that it fired.
- **Benchmark results keep discopt's `unbounded` and `error` statuses** (#1214).
  The shared `DISCOPT_STATUS_MAP` omitted both, so the in-process runner and the
  subprocess worker recorded them as `unknown`. This intentionally moves rows
  between report buckets without any change in solver behaviour: an `error` row
  now scores as `error` instead of `unknown`, and an `unbounded` row is now
  settled for `cert_neutrality`. `score_result` has no unbounded bucket, so that
  row still scores `unknown`. Unrecognised statuses still map to `unknown`, and
  the `local_*` statuses stay `local`. The category and GDPLib runners no
  longer re-spell the two entries.
- **NLP-BB no longer raises at its exit gate on large-coefficient rows**.
  `portfol_roundlot` with `nlp_bb=True` raised `RuntimeError: NLP-BB returned
  an infeasible point`. The #1059 auto-route hits the same error when it falls
  back to NLP-BB. At the incumbent's lot counts, the rows `c_i x_i = n_i`
  (`c_i` up to 1e5) and `sum x_i = 1` disagree by 3.35e-7. POUNCE's
  gradient-scaled refine moved that residual onto a linking row, where it read
  2.6e-6 unscaled. When the refined point fails the gate, NLP-BB now re-solves
  the refine once with `nlp_scaling_method="none"`. It adopts that point only
  if it clears the gate, and here it does: the worst row is 3.35e-7 and the
  objective is within 1e-7 of `minlplib.solu`. The gate is unchanged. A solve
  whose point already cleared it never takes the new branch.

- **NLP-BB no longer reports feasible nonconvex models as infeasible**.
  `solve(nlp_bb=True)` returned `infeasible` on `nvs08`, `nvs16` and `nvs20`.
  - **Cause:** the serial node loop gives a fractional nonconvex node the bound
    `-inf` so that it gets branched. Its NaN guard then replaced that `-inf`
    with the 1e30 exclusion sentinel. Children take their parent's bound as a
    floor, so the first integer point entered the tree at 1e30 and was dropped.
  - **Fix:** the guard now catches only NaN and `+inf`, and all three instances
    return their `minlplib.solu` optimum.
  - **Also fixed:** a local NLP's `INFEASIBLE` on a nonconvex node no longer
    counts as a proof. A tree emptied that way now reports `unknown`.

- **The #844 fallback gets the budget the primary left unspent**. On
  `nvs17`/`nvs23`, `solve(nlp_bb=True, time_limit=20)` reported `time_limit`
  after 7.4 s with `wall_time` 0.3 s.
  - **Cause:** the primary returned in 0.3 s with no incumbent. The fallback
    still got only its 35% reserve, and its own limit became the solve's
    status.
  - **Fix:** the fallback now gets whichever is larger, the reserve or the
    time left. A primary that spent its share leaves the reserve unchanged.
  - `wall_time` and `python_time` now include the fallback's time.

- **An absolute feasibility tolerance certified an infeasible point as optimal
  on a small-magnitude constraint** (#1254). Every feasibility gate in the
  solver asked only whether the residual was small — 1e-6 in the incumbent
  verifier, 1e-4 in the heuristic gates. On `10**y1 + 10**y2 <= 10**z` with
  `y in [-9,-6]`, `z in [-20,0]`, the point `y1 = y2 = -7, z = -20` violates the
  row by 2.0e-07 against a right-hand side of 1e-20; every gate accepted it, it
  became the incumbent, it met the root relaxation bound, and `solve` returned
  `status="optimal"`, `gap_certified=True` at `z = -20` where the true optimum
  is `-6.69897`. Silent, and 13 orders out.

  A residual is not on its own a statement about the point. What makes a small
  residual tolerable is that the point sits within tolerance of one that
  satisfies the row, and the first-order distance to the row's surface is
  `violation / ||grad g||_inf`. Every gate now also requires that distance to
  stay inside the declared `rel = 1e-4`
  (`validation.feasibility.feasible_distance_cap`, applied as a `min` against
  the tolerance each gate already computed, so it can only ever reject). At the
  bad point above every partial derivative is ~2.3e-07, so restoring
  feasibility needs `Δy ~ 0.87` — a third of that variable's whole box — and
  the point is now rejected by nine orders. The cap is inert unless a row is
  nearly flat in *every* variable: a converged Scholtes-regularized MPEC point
  (`x*y <= t` violated by 40 % of the row's own magnitude, but with `dg/dx = 1`)
  is still accepted, which is why the cap is keyed on the gradient and not on
  the row's term magnitude — the latter cannot tell those two points apart, and
  ranks the acceptable one as worse. The reproducer now returns the true
  optimum, certified.

- **A warm start raised `ValueError` when a solve-time reformulation added
  variables** (#1255). `initial_solution` is flattened against the variables the
  user declared; the GDP pass then lowers each disjunction into selector
  binaries at solve time, so the warm-start site fed a 3-entry point to a
  5-column evaluator and raised `objective: x: expected length 5, got 3` out of
  a model that solves fine without any warm start. The point is now completed to
  the working model's columns (`warm_start.complete_initial_point`) and, when it
  cannot be, dropped with a warning — a hint must never be able to fail a solve.
  The completion is not just padding: the appended discrete columns are repaired
  by a bounded best-neighbour search on total constraint violation, which
  recovers the indicator the given point implies. That needs to accept an uphill
  move — the selectors carry `sum(y) == 1`, so moving off the wrong disjunct is
  a swap, and plain descent stops on the wrong one.

- **`log10` of a sum of exponentials got no dual bound at all** (#1256).
  `minimize log10(sum_i 10**y_i)` returned `status="feasible"`, `bound=None`
  after one node. Three causes, all of them classes rather than instances:

  - `b**e` with a constant base and a variable exponent canonicalized to an
    **opaque** node, and an opaque node has no envelope, so the relaxation had
    no valid objective bound. For `b > 0` it is `exp(ln(b)*e)` identically, and
    `exp` is in the univariate envelope table with a certified-convex verdict on
    every box.
  - `sum(<array expression>)` was opaque unless its operand was a bare
    `Variable`; it is now the sum of the scalar elements
    `_relax.scalarize` already derives for the constraint path.
  - `IncrementalMcCormickLP` built its root box with one entry per `Variable`
    **object** while the lifted layout has one column per flat **element**, so
    on any model with a shaped variable it died with `cannot reshape array of
    size 1 into shape (3,)` and declined — and a correctly-sized flat box handed
    in by the caller was rejected for having the "wrong" length. Vectorized
    models therefore never got the incremental fast path, its cuts, or its
    feasibility pump; they do now.

  A solve that ends with no dual bound also now says so at WARNING rather than
  leaving `bound=None` as the only trace.

  Measured trade, recorded rather than hidden: giving `b**e` an envelope changes
  the relaxation of a row that carries one. On hda's three
  `x == -log(c*4**(a+b*x0) - c)` rows the exp spans 13 decades over the DECLARED
  box, and the envelope coefficients degrade the Neumaier-Shcherbina bound read
  off a raw-box root LP (-5.71e6 -> -9.99e11 with the #671 filter off; the filter
  recovers it to -1.38e9, a 725x tightening where it used to manage 88x). Sound
  throughout, and a raw-box artefact: every real solve runs FBBT/OBBT first, and
  hda end to end is unchanged at a 10 s limit and *better* at 60 s (-64510.17,
  twice, against -122962 / -141697 on the parent). The same lowering moves
  `contvar` the other way — its root LP goes from *uncertified* (no bound at all)
  to a certified 174362.80. Those two are the only rows of
  `docs/dev/data/claim-baseline.jsonl` this change moves, established by
  regenerating the baseline from the parent commit on the same host and diffing
  three ways: 12 further rows differ between the committed file and the parent
  commit *here*, i.e. they are the cross-build float noise that file's gate
  already documents, and they are left as committed rather than rebaselined onto
  one host's arithmetic. The 66-instance in-repo
  differential panel is cert-clean: 0 status changes, 0 certification changes, 0
  objective drift, 0 new exceptions; the three bound differences are time-limit
  variance reproduced within a single arm (nvs05 and tls2 each produce both
  outcomes across 10 interleaved runs per arm).

- **`.nl` header under-declared `nlvo`, so an ASL solver silently answered a
  different problem** (#1222). Header line 4 is `nlvc nlvo nlvb`, and the
  writer put the *raw* count of variables appearing nonlinearly in objectives
  in the `nlvo` field. ASL sizes its nonlinear-column prefix as
  `max(nlvc, nlvo)` and reads the objective-only nonlinear block as the columns
  in `[nlvc, nlvo)`, so `nlvo` is a **prefix bound**: with the canonical
  `[both | cons-only | objs-only | linear]` column order this writer already
  emits, it has to be `nlvc + |objs-only|` whenever an objective-only nonlinear
  variable exists. The raw count truncated that prefix on any model with both
  cons-only and objs-only nonlinear variables, and every column past the
  truncation was mis-assigned — with no error and no warning. On `fuel` (AMPL
  writes `3 6 0`, discopt wrote `3 3 0`) Ipopt reported
  `Optimal Solution Found.` with objective 7269.45 instead of 8457.69; patching
  only that one field made the two files agree bit-for-bit.

  The correction is conditional, *not* the unconditional
  `nlvc + nlvo - nlvb` — a model with a linear objective must keep `nlvo = 0`
  however large `nlvc` is, which is the common case. Measured by round-tripping
  the AMPL-written corpus in `python/tests/data/minlplib_nl` and comparing
  header line 4 against AMPL's own: the new conditional form reproduces AMPL on
  **66/66** instances (0 differ), the old raw count on 61/66, and the
  unconditional form on 37/66 — it breaks all 29 linear-objective instances.

  In-repo benchmark numbers are unaffected — the runner hands external solvers
  the original corpus `.nl`, never a rewrite — and discopt's own reader took
  `max(nlvc, nlvo)` the same way the writer wrote it, which is why the defect
  was invisible from inside.

- **`pounce_sensitivity` ignored the active set** (#1216). The KKT sensitivity
  system was assembled over *all* constraint rows, i.e. as though every constraint
  were an active equality, and variable bounds were not represented at all. On
  `min (y-q)² s.t. y ≤ 1` at `q = 0.5`, where the bound is slack and `dy*/dq = 1`,
  it returned `-2e-10`. On the sIPOPT tutorial's own 6-asset portfolio at a slack
  return target it returned `[8.45, 0.55, -3.85, 4.44, -3.39, -6.20]` where a
  black-box re-solve gives `0` — four orders of magnitude, published as a
  measurement.

  Inactive rows are now dropped (their multipliers are 0 and stay 0) and variables
  on their own bounds are frozen. The active set is identified **against the
  multipliers**, not by distance: POUNCE is an interior-point method, so a
  constraint it drives to its bound stops a barrier's width short of it — on that
  same portfolio at a *binding* target, two weights sit 2.0e-6 and 1.5e-6 off
  their lower bound while carrying bound multipliers of ~1e-3, and an absolute
  threshold calls both free. `SensitivityResult` now reports `active` and
  `at_bound`.

  Two additions ride on the same fix: `order=2` returns `d2x_dp2` (∂²x*/∂p², so an
  outer solver can use an exact Hessian through the solution map), and the
  right-hand side `[∂²L/∂x∂p; ∂g/∂p]` is now formed exactly by default —
  `method="fd"` keeps the central-difference construction as an independent
  cross-check. `_relax.pounce_layer.make_nlp_layer` moves onto the same engine, so
  it too is active-set-correct and no longer reverse-mode-only:
  `jax.hessian(lambda p: layer(p)[0])` used to raise *"can't apply forward-mode
  autodiff (jvp) to a custom_vjp function"*.

- **`x ** k` broke third-order forward-mode AD at a negative base** (#1216). The
  DAG compiler emitted `a[0] ** a[1]` with the exponent as an array, which JAX
  lowers to `pow`, whose derivative carries a `log(base)` term for the exponent
  argument. At a negative base that term is NaN, and any nesting deep enough to
  materialize the (zero) exponent tangent turns it into `0 * NaN`. Values,
  gradients and Hessians were unaffected — which is why it stayed latent — but the
  sensitivity rule of an `argmin`/`implicit` block differentiates one level deeper
  and came back all-NaN. A constant integral exponent is now emitted as a Python
  `int`, which lowers to `integer_pow` and has no such term.


- **`deterministic=True` did not hold on the primal path** (#1187). `clay0303hfsg`
  at `deterministic=True, max_nodes=20, time_limit=120` returned three different
  incumbents — 55092.52 / 46785.55 / 41573.26, a 25 % spread — across repetitions
  of the same binary in one process, at an *identical* 27 nodes and with the dual
  bound agreeing to 12 significant figures. The tree was not moving; a primal
  heuristic was choosing differently, under a flag whose whole promise is that
  this cannot happen.

  The gate was localized by recording the caller of every `perf_counter` read and
  diffing the sequences between a slow repetition and a fast one: the NLP-BB root
  RENS budget, `_RENS_BUDGET_FRAC * (time_limit - elapsed)` capped at
  `_RENS_BUDGET_CAP_S` and handed to a nested `solve_model` as its `time_limit`.
  A fraction of what is left on the clock is the textbook role-2 gate — it decides
  how much of the rounding neighbourhood the sub-MINLP gets through — and it was
  never routed through `_role2_*`. As the process warmed up (the same solve went
  25.5 s → 17.0 s) the same nominal slice bought more sub-MINLP, so the search
  returned a different point.

  It now goes through a new `solver._role2_slice(seconds, whole=…)`, whose no-clock
  value is the caller's own `time_limit` rather than `None`/`math.inf` — a nested
  solve's `time_limit` is its own role-1 contract, and removing it would trade a
  reproducibility bug for a broken promise.

  That collapsed the spread and made the dual bound bit-identical, and exposed a
  second gate the 25 % spread had been hiding: a ~1.3e-14 relative objective wobble
  that still alternated with the run's wall time. The cause is the more instructive
  half of this issue. The GDP-config constructor's plan wave
  (`one_hot_config_subnlp`) *already carried* a deterministic bound —
  `_WAVE_SOLVE_CAP = 48` — but `_gdp_config_deadline`'s 15 s slice always expired
  first, so the cap was decorative and the extent was machine speed: measured
  36 / 37 / 38 / 37 plans across four repetitions, and a different prefix of the
  plan order picks a different disjunct. **A cap that is never reached is not a
  bound.** Under the flag the wave is now bounded by its own cap; the caller's
  deadline is left to the *dive* that follows it, which is what still bounds the
  stage — freeing both was tried and overran `time_limit` (241 s against 120 s)
  while staying nondeterministic.

  Measured after both, five repetitions: `clay0303hfsg` reproduces **bit-exactly**
  on node count, incumbent and dual bound, in 76 s against its 120 s limit, at a
  better incumbent (26669.11) than any wall-truncated repetition found — the #1116
  result again. Where the slice never bound there is no change at all: `flay03m`
  (72 plans in 2.62 s) and `flay02m` (66 in 1.69 s) return identical objectives,
  node counts and plan counts before and after. **Default-off flag; the default
  solve path is unchanged bit-for-bit.**

  One arm is recorded because it cost real time to rule out: `_deadline_wall_cap`'s
  3 s sub-NLP clamp was the leading suspect, and suppressing it under the flag left
  the alternation *exactly* unchanged over five repetitions. It was not shipped.
  The trace had pointed there because it resolved every read in that module to the
  `_now` seam's own frame instead of the site that called it; resolving through the
  seam named the wave immediately.

  The construction that hid this is now scanned for. `test_912_wall_budget_inventory`
  knew two shapes — `clock() + budget` and `clock() - origin <cmp> budget` — and a
  budget carved from what is *left* matches neither, because the subtraction feeds
  arithmetic rather than a comparison. `_scan_carved_slice` + `KNOWN_SLICES` add
  that third shape, discriminating a *fraction or capped piece* of the remaining
  time (role 2, recorded) from *all* of it (role 1, the caller passing its budget
  down).
- **Reported objective could sit BELOW the true global minimum on quotient
  expressions, at `status = optimal`** (#1151). `minimize x/y + y/x` over
  `[1e-3, 1e3]^2` returned `1.998683979470214`; the global minimum is exactly 2
  by AM-GM, so the reported number was attained by no point — its own incumbent
  included, whose true objective is `2.000002247829649`. A false certificate, not
  an accuracy miss. The mechanism is the absolute feasibility tolerance amplified
  by `1/denominator`, so no fixed tolerance widening bounds it: `|delta| x
  denominator` measured flat at ~1.9e-6 across box floors.
  The defect was in the incumbent verifier's **row-scale** term, not in any bound,
  cut or relaxation. `factorable_reform` lifts `x/y` to an aux `w == x/y` whose
  defining equality is cleared to `w*y - x == 0` and then multiplied by
  `1/dmin`, precisely so a fixed *absolute* residual test bounds the error in
  `w`. The verifier's `max_j |J_ij| * max(1, |x_j|)` divided that scaling back
  out: the `max(1, ...)` floor is not a term magnitude, and over-reads a row's
  scale by `1/|x_j|` on every sub-unit column — reading 1000 (the coefficient on
  `x`) where the row's terms reach only 1.4, and so licensing a tolerance of 1e-3
  for a row violated by 9.28e-4. The scale is now the row's first-order term
  magnitude, `max_j |J_ij| * |x_j|`, which bounds each aux *relatively*
  (`|dw| <= abs_tol * max(1, |w|)`) with no dependence on the denominator.
  Strictly tightening — `|x_j| <= max(1, |x_j|)` columnwise — so no point now
  accepted was rejected before.
  The same expression had been written out by hand in **three** places, and
  fixing one left the other two vouching for exactly the point the fixed one
  rejects: measured on the witness, `verify_point` rejected the row at 9.276e-04
  while `validation/examiner.py` reported `[PASS] primal_con_feas (scaled)` — the
  user-facing "is my solution feasible" tool — and `_dual_recovery` admitted the
  row into its KKT active set, where surplus free multipliers can shrink the
  stationarity residual and pass a non-KKT point. All three now share one
  definition, `validation.feasibility.jacobian_row_scales`.
  **User-visible cost**: models in this class now take substantially longer to
  *certify*, because the previous certificate was manufactured by the too-low
  incumbent (the tree stops at `bound >= incumbent - gap_tol`). Measured, 3
  interleaved reps: `x/y + y/x` at box floor 1e-3 goes 0.60 s → 37.95 s, at 1e-2
  0.75 s → 228.16 s. Both still reach `optimal`; the answer changes from
  1.99868 to 2.0.

- **`solve(time_limit=T)` overran its deadline AND lost its dual bound, from one
  defect** (#1152). Two slow-tier tests encoded what read as opposing contracts —
  "return within 1.25x of `T`" (#875) and "the deadline work must not cost the dual
  bound" (#654) — and #1152 asked which one `time_limit` actually makes. Neither is
  retired: both thresholds stand, because the fork was an artifact. A root-setup
  phase polls a deadline between its LP solves but **not inside its relaxation
  build**, and clamps its own budget to *all* of the live remainder — so it both
  runs past `T` and spends the `_ROOT_FALLBACK_RESERVE_S` slice the last-ditch bound
  producer needs. Measured on `casctanks` at `time_limit=5` (in-repo corpus): root
  OBBT enters its round `build_milp_relaxation` at t=4.39 s with 0.61 s left and
  spends 1.85 s in it, and the #654 short-circuit then reports `fallback grant
  0.000s of the 1.500s reserve` — wall **1.29x** and `bound=None`, one cause, two
  symptoms. Fixed as #1152's option 3 (make the long operations interruptible so
  they yield a valid intermediate result), reusing the anytime-build mechanism #694
  built and #832 graduated: `solve_model` threads one root-setup deadline
  (`time_limit` minus the reserve) as the `build_deadline` of the root OBBT round
  build (new `obbt_tighten_root(build_deadline=...)`), the root LP probe and both
  root cut pools, and `_setup_remaining_budget` withholds the reserve from those
  phases' own clamps. The native-kernel spec build is *declined* past that deadline
  rather than truncated — its probe-box and real-box builds' row sets must
  correspond. Same `casctanks` solve after: **5.35 s (1.07x) with bound 1.2584**.
  Sound by construction in every direction the truncation reaches (dropping
  constraint rows enlarges the relaxation polytope, so OBBT tightens less, the probe
  bound is weaker, the pool separates fewer cuts — none of it invalid); the #208 aux
  cascade, whose carried bounds are keyed by column index, is skipped on a truncated
  build. `DISCOPT_ROOT_SETUP_BUILD_DEADLINE=0` restores the legacy path.

  Graduated default-ON per §5 on the in-repo differential panel (66 instances x
  {5 s, 20 s}, both arms interleaved, 132 pairs / 559 comparisons): **0** soundness
  violations, **0** certification regressions, 2 bounds recovered from `None` and 3
  tightened against 1 marginally looser (`tanksize`, 4e-4 relative) and 0 lost; mean
  `wall/time_limit` 0.447 -> 0.440 with no pair newly over 1.25x. The two instances
  #1152 names are not in that corpus and were run separately on the owner's machine
  — `sonet23v4` at `tl=2` and `watercontamination0202` at `tl=30`/`tl=60`, i.e.
  #1152's own two tests: **3 pass** on the default and **3 xfail** under
  `DISCOPT_ROOT_SETUP_BUILD_DEADLINE=0`, back to back at load 5.4, with every
  #875/#654 threshold untouched (the strict xfails #1150 had added come off here).
  One measured counter-example is recorded rather than averaged away: `hda` at an
  8 s budget goes 1.21x -> 1.28x with a bit-identical bound, because setup finishing
  2.4 s earlier lets the search start two more nodes and the last one straddles the
  deadline (#966's per-node residual, not a setup overrun). See
  `docs/dev/1152-time-limit-root-setup-contract-2026-09-04.md`.

- **`TestKnownOptima::test_bound_validity` tested the wrong inequality on every
  maximizing instance** (`discopt_benchmarks/tests/test_correctness.py`, #1050).
  Making the file executable (#1116) exposed a defect in the check itself: it
  asserted `bound <= optimum + tol` unconditionally, with the comment "For
  minimization". Three of the 29 available instances — `procurement1large`,
  `procurement1mot`, `procurement2mot` — maximize, so their dual bound is an
  *upper* bound; the check failed them on valid bounds (`procurement1mot`:
  obj 251.75 ≤ ref 291.54 ≤ bound 3593.69, a consistent upper bound) and, worse,
  could never have caught a genuinely invalid one, because an invalid upper
  bound is one that falls *below* the optimum. The check now reads the sense from
  the parsed model (`_objective.sense`) and asserts the corresponding direction.
  Keeping that arm exercised needed a second pass: the first attempt asserted
  that the corpus contains a maximizing instance, which is true only on a machine
  carrying the MINLPLib snapshot, and CI failed it. The durable fix is two-part —
  the direction decision is now a pure `bound_is_valid()` unit-tested in both
  directions with no corpus and no solve, and `syn05hfsg`, a maximizing instance
  that already ships in `python/tests/data/minlplib_nl/` and solves to optimality
  in under 6 s, joins `KNOWN_OPTIMA` so the maximize arm runs on CI rather than
  only on a developer box. The remaining corpus probe asserts only what holds
  everywhere (every available instance yields a readable sense) and prints the
  split. **Retraction (CLAUDE.md §11):** the claim in PR #1120 that
  "no bound exceeded its reference optimum on any of the 29" was produced by this
  sense-blind check and was therefore not a valid verification for the three
  maximizing instances; the sense-aware re-run is the verification of record.

- **#1119 closed falsified: the singular-endpoint tangent stays default-OFF**
  (`_relax/mccormick_lp`, #1119). #1115 left the flag off because it costs
  +25.6 % wall on `eq6_1` and +54.2 % on `maxmin` for no bound; #1119 asked
  whether gating on *whether the recovered facet binds* could recover that. It
  cannot: binding is near-tautological (a row is emitted because it is violated,
  so the next re-solve lands on it), and what separation exists runs backwards —
  the two instances that pay bind at 1.0000 and 0.9580, the two that gain at
  0.9173 and 0.8509. `eq6_1` has zero non-binding rows, so the proposed gate drops
  0 of 22 874 and saves 0 %, while discarding 14.9 % of the rows on the instance
  the feature is for. `MccormickLPRelaxer.singular_tangent_stats()` keeps the
  instrument (verified bound-neutral: 40/40 exact `node_count`/`objective`
  identities, instrumented vs not); the record is `docs/dev/performance-plan.md`
  §17.

- **The dual bound was a function of machine speed** (`solver`, #1116). The issue
  reported a 13th-digit drift with the node count flipping 301 ↔ 303 on
  `kriging_peaks-full200`. At `max_nodes=1` the defect is far larger: three root
  dual bounds spanning **14 %** (−25371.8 / −28852.0 / −28072.6) in three
  repetitions of one process, with the incumbent bit-identical.

  The cause is **role-2 wall clocks**, in #912's sense: a clock answering *"when do
  we stop?"* (the user's `time_limit`) is role 1 and correct by definition, while a
  clock answering *"how much work do we do?"* makes the ANSWER depend on how fast
  the machine happens to be that minute — what `_work_budget.py` calls "a
  correctness-of-process bug, not a performance detail". Bisecting a confounded
  neutralization showed the clock arm **alone** reproduces bit-exactly, and the
  mechanism is structural rather than float noise: the first root LP came back with
  a different number of **columns** (1532 vs 1469), because a wall-truncated
  tightening stage handed the builder a different box — the root fixpoint returned
  894 vs 898 tightened bounds from *different input boxes*, having spent 237.7 s vs
  247.55 s in OBBT.

  `SolverTuning.deterministic` / `DISCOPT_DETERMINISTIC` (default **OFF**) renders
  role-2 budgets inert at their **origin**: 27 call sites via `_role2_budget` /
  `_role2_deadline` / `_role2_horizon`, 3 direct guards where the budget is a loop
  condition, and the integer-ratio dive in `mccormick_lp.py`. Both halves of the
  search are covered — the dual side (root presolve, declared-box tightening, OBBT,
  per-node OBBT, the root fixpoint, root cuts, the box/probe/pool LP slices, the
  MILP stall slice) and the primal side (native-kernel seeds, root sub-NLP seeds,
  ILS, multistart, one-hot swap, dual recovery), since a machine-speed-dependent
  incumbent moves the cutoff, which moves the tree, which moves the bound. Verified
  on the reproducing instance: 3/3 repetitions bit-identical
  (`-1044.8190276107248`, objective `-3.890198803588073`, 3 nodes) where the
  default arm returns three distinct bounds.

  **Scoped on purpose.** Two role-1 mechanisms are left live — the phase-entry
  gates (`_deadline_exhausted()` / `_remaining_budget() > x`) and the POUNCE
  `max_wall_time = min(30.0, caller_limit)` stall backstop — because neutralizing
  either lets preprocessing overrun the user's `time_limit` without bound, trading
  a reproducibility bug for a broken role-1 promise. So the guarantee is: **a solve
  reproduces when the role-1 budget never binds.** A test pins both residuals so
  widening the flag to swallow role 1 fails loudly.

  **Falsified and recorded** (§4/§11): the issue's own suggested first step (swap
  five `bnb` hash containers to `BTreeMap`) — the crate has 18 hash-container
  declarations and **3** iteration sites, all order-insensitive; thread scheduling
  (rayon + BLAS pinned to 1, still 301 ↔ 303); `Variable.__hash__ = id(self)`
  (replaced with a stable index across 26 377 430 firings, bound still moves); the
  #694 anytime build truncation (`build_truncated=False`, 404/404 constraints); and
  the issue's premise that no `time_limit` was set (`Model.solve` defaults to
  3600 s). `solver.py`'s prior claim that "a deterministic `max_nodes` budget makes
  solves bit-reproducible (6/6 identical)" is **retracted in the file**: a node
  budget bounds the *tree*, not the wall sub-budgets inside a node. Note also that
  the no-clock bound (−1044.819) is *tighter* than every wall-bounded run — an
  early-truncated tightening stage is not merely nondeterministic, it leaves bound
  on the table.

- **alphaBB ran at every node alongside the reduced-space engine** (`relaxation`,
  #1114). `_use_alphabb` keyed on the *lifted* LP relaxer being absent, which is
  exactly the `dm.custom`/`CustomCall` class the reduced-space McCormick engine was
  introduced to bound. The issue asked for a flag and a differential panel on the
  grounds that dropping a term from a `max()` can only loosen a bound; the entry
  experiment says that reasoning does not apply, because on this class alphaBB
  never produces a bound at all. `rigorous_alpha`'s interval-AD walker has no rule
  for `CustomCall` — an opaque user callable has no symbolic second derivative — so
  every box returns `+inf` and `_compute_alphabb_bound` abstains with `-inf`, whose
  only effect at both call sites is `max(lb, -inf)`. The identical function written
  in native expression ops yields a finite alpha; wrapped in `dm.custom` it does
  not.

  Measured over 8 CustomCall models: 51 alphaBB node boxes, all 51 abstaining, → 0,
  with status/node_count/bound/objective bit-identical (32/32 exact-identity
  assertions — the §5 *bound-neutral* regime, not a bound trade). It therefore
  ships unflagged: a default-off knob over a provable no-op is a dead flag (§3). It
  cannot touch the benchmark corpus either, since `CustomCall` is constructed only
  by `dm.custom` and no `.nl` or QPLIB instance can contain one.
  `test_1114_alphabb_customcall_suppressed.py` pins the implication the gate rests
  on, so teaching the interval-AD walker about `CustomCall` later fails loudly here
  instead of silently discarding real bounds.

- **`singular_tangent` recovery missed fractional power atoms (`x**0.5`)**
  (`relaxation`, #1118). `x**0.5` has exactly the vertical tangent at `t = 0` that
  `dm.sqrt(x)` has, but `_build_power` built its derivative by bare exponentiation
  and `p * (0.0 ** (p - 1.0))` RAISES `ZeroDivisionError` for `p < 1` — an
  `ArithmeticError`, which `_emit_1d._tangent_row` catches one branch ABOVE the
  #1111/#1115 recovery. So the facet stayed dropped and the flag's behavior
  depended on how the user spelled the square root (counting
  `_interior_tangent_point` calls through a solve: `sqrt` 6, `x**0.5` **0**).
  `_pow_deriv` now evaluates the `t == 0` limit explicitly — `+inf` for
  `0 < p < 1`, the shape `_dsqrt` already had, and `nan` for `p <= 0` where `f`
  itself diverges and the recovery must decline. Every `t != 0` value is the bare
  exponentiation, bit-identical including its exceptions.

  Sound before and after (the facet was merely dropped), and reachable only with
  the default-OFF flag. `python/tests/test_1118_power_singular_tangent.py` pins
  spelling parity with `dm.sqrt`, flag-OFF byte identity, non-interference with
  integer/`p > 1`/`p <= 0` powers, the no-graph-point-cut soundness sample, the
  differential bound (ON >= OFF and ON <= the true box optimum over 32 objective
  directions, with a counter proving the facet moved the bound), lazy-spec parity,
  and the native-kernel decline of a zero-touching fractional power in both flag
  states; 13 of its 41 tests fail before the change.

- **A `SolverTuning` installed with `set_current()` was silently discarded at the
  `solve()` boundary** (`bug`, #1117). `solver._scoped_tuning` published the
  `tuning=` kwarg for the call, and with the kwarg omitted — every plain
  `m.solve()` — it published a *fresh env-resolved* `SolverTuning()` rather than
  inheriting, so a caller who wrapped a solve in `set_current(...)` got env
  defaults with no warning. Measured on `41abe795`, counting
  `_interior_tangent_point` calls through a solve of the issue's `sqrt` model:
  `solve(tuning=...)` → 6, `set_current(...)` around `solve()` → **0**. The solve
  boundary now calls the new `solver_tuning.enter_scope()`, whose precedence is
  explicit `tuning=` kwarg > ambient context > environment defaults; `set_current`
  keeps its documented `None`-means-env-defaults meaning. Nested solves inherit the
  outer scope for the same reason.

  The same fix in `_scoped_tuning` alone would have been **inert on exactly the
  large models**: `_run_with_deep_recursion` (models deeper than 700 expression
  nodes) runs the solve on a worker thread, and a new thread starts with an *empty*
  `contextvars` context, so the published tuning would not have reached it. It now
  runs the callable inside `contextvars.copy_context()` — writes on the worker
  still cannot leak back to the caller.

  This is the instrument defect behind two retracted #1113 panels, where a probe
  that never fired reported "both arms bit-identical" as a neutrality result
  (CLAUDE.md §6). `python/tests/test_1117_tuning_scope.py` pins the precedence
  order, the end-to-end reproducer, and the worker-thread propagation; 6 of its 7
  tests fail before the change.

- **The McCormick LP downgrade told users to pass the flag they had just passed**
  (`relaxation`, #1112). A model whose nonlinearity lives inside a
  `dm.custom`/`CustomCall` node has no *lifted* relaxation — the body is opaque to
  the DAG walker by construction — so `has_relaxable_nonlinearity` is False, the LP
  relaxer is discarded, and the issue-#120 soundness guard demotes `"nlp"` to
  `"none"`. That demotion is correct and is unchanged. Its *message* was not: it
  advised `Use mccormick_bounds='lp'` to callers who had passed exactly that, and
  it fired even when the reduced-space engine was about to supply a perfectly good
  spatial bound, where there is no fallback to announce. The warning is now
  suppressed (`debug`, with an accurate one-liner) whenever reduced-space bounding
  is forced; every other caller sees the original text verbatim.

  **Two of the issue's own claims are falsified and recorded here rather than
  quietly dropped.** (1) Section (b) states "the node bound it actually gets is
  alphaBB". Measured on an MCBox-traceable CustomCall model with
  `mccormick_bounds="lp"`: the reduced engine is active and bounds 0.5413 against
  `f(0.5, 0.5) = 0.6065` at an independently-checked feasible point — a real
  spatial bound, not an alphaBB-grade one. (2) The `discopt.nn` rows in the issue's
  table are a *different bug*: a tanh network reports
  `has_relaxable_nonlinearity is True` and never reaches the downgrade at all
  (its loose bound is the missing spanning-box S-envelope —
  `_curv_by_sign` returns `None` on an inflection-spanning box and `_emit_1d`
  emits zero rows). `test_1112_downgrade_message.py` pins that distinction so the
  two are not conflated again.

  A branch explaining the opaque cause to a *non*-reduced-space caller was written
  and then removed as dead code: a non-admissible `CustomCall` model returns early
  via `_withhold_local_optimality_certificate` and never reaches the guard, so no
  `CustomCall` model can arrive there without `_force_reduced_space`. That
  reachability fact is itself pinned by a test.

  Was tracked separately as #1114 and is **now fixed** (entry below). The
  reasoning recorded here — "suppressing it is bound-changing, because if the node
  bound is currently the better of the two, removing alphaBB can loosen it" — was
  **falsified** by #1114's entry experiment (CLAUDE.md §11): on this class alphaBB
  abstains at every node, so there is no better-of-the-two to lose.

- **`sqrt`/`asin`/`acos`/`acosh` derivatives no longer divide by zero at a singular
  endpoint** (`relaxation`, #1111). `_dsqrt` and friends evaluate the derivative
  *limit* explicitly instead of computing `1/0`, so the
  `RuntimeWarning: divide by zero encountered in scalar divide` is gone at the
  source rather than suppressed; returned values are bit-identical. Separately,
  `spatial_producer` now declines a zero-touching `sqrt` box: the Rust mirror
  (`bnb/mccormick_patch.rs::univariate_rows`) guards `f` but not `f'` and would
  have written `f'(0) = inf` and a `NaN` intercept into the node LP.

- **Presolve reached its iteration cap on every model with a bound-redundant
  row** (`presolve`, #1053). `SimplifyPass` is `PassCategory::BoundsOnly` — it
  holds `&ctx.model` and cannot remove anything — yet it stamped the rows it
  proved *redundant* into `PresolveDelta::constraints_removed`, which
  `made_progress()` reads as a model change. The rows stayed in the model, the
  next sweep re-derived the identical list, and the `NoProgress` break became
  unreachable. `StructureManifest::implications` had the same defect. Detections
  now go to the new `StructureManifest::redundant_constraints`, which is
  reported but never counted as progress, and a `debug_assert` in the
  orchestrator rejects any `BoundsOnly` pass claiming a model change it cannot
  have made. Measured standalone on MINLPLib `hda` at a 30 s presolve budget:
  16 sweeps / `IterationCap` / 22.68 s before, 6 sweeps / `NoProgress` /
  9.55 s after, with an identical reduction. (Standalone, not end-to-end —
  the in-solve figure is under the next entry, which had to land first.)

- **Presolve counted last-bit numerical noise as a tightening and never reached
  its fixed point** (`presolve`, #1053). `count_tightened` — the single choke
  point all seven bound passes route `bounds_tightened` through — compared
  endpoints with no tolerance, so a bound converging asymptotically reported
  progress forever. Fixing the redundancy defect above was not enough on its
  own: `hda`'s in-solve presolve still ran to `TimeBudget` at 10 sweeps and
  15.00 s, exactly its `0.25 × time_limit` cap. With `max_iterations` pinned,
  sweeps 5..14 moved the returned bound vector by at most **4.0e-14** across
  4650 endpoints while reporting 3-9 "tightenings" each. Movement is now
  ignored below a relative `TIGHTEN_PROGRESS_TOL` of 1e-9 — three orders below
  `FEAS_TOL`, five above the observed noise — scaled by the smaller of the two
  magnitudes so an unbounded endpoint becoming finite always counts. The
  tightening itself is still applied and returned; only the progress *signal*
  is withheld, so presolve stops with a box looser by at most the tolerance,
  which is the safe direction. In-solve on `hda` (782 vars, 778 cons):
  15.00 s / 10 sweeps / `TimeBudget` → 8.87 s / 5 sweeps / `NoProgress`.

- **Convexity classification spent its entire time budget on LPs that answered
  nothing** (`_relax/convexity`, #1053). `_refine_sign` needs only the *sign* of
  an affine expression, but called `LinearContext.affine_range`, which solves a
  POUNCE LP pair whenever the model has any linear row. `affine_range`
  intersects its LP result with the free box enclosure, so a strict box sign is
  already the final answer and the LP cannot change it. The new
  `LinearContext.affine_sign` short-circuits on that case — exact, not an
  approximation. On `hda` all 12 calls were box-conclusive and cost 12.66 s,
  which overran the 12 s classification budget (`0.2 × time_limit`) and aborted
  the classification entirely: three `ConvexityBudgetExceeded` fallbacks to
  convexity-unknown. Classification now completes in 0.33 s and identifies 567
  of 718 constraints as convex.

- **The BARON head-to-head scored a false infeasibility claim as an ordinary
  miss** (`benchmarks`, #1053). A solver asserting "infeasible" on an instance
  with a published finite optimum is making a false claim; `classify` returned
  `n/a`, indistinguishable from an honest out-of-time result. It is now a
  `VIOLATION` for either solver, with its own report section. Diagnosed on
  `hda`: BARON 25.12.10 under the full CMU floating-network license returns
  `19 Infeasible - No Solution` in 0.27 s ("Problem solved during preprocessing
  / Lower bound is infinity"), while the same build with bound tightening
  disabled (`LBTTDo 0 / OBTTDo 0 / TDo 0 / MDo 0`) returns the published optimum
  -5964.5341 — so the fault is BARON's preprocessing, not the GAMS driver as
  #1053 supposed.

- **macOS and Windows wheels covered only Python 3.12** (`fix(release)`, #1056,
  closes #1055). *Superseded later in this same release by the 3.12 floor (see
  BREAKING above): the tree now declares `requires-python = ">=3.12"`, pyo3 builds
  `abi3-py312`, and `tomli` is gone. The 3.10 figures below describe the state at
  the time of #1056 and are kept as the record of that fix.*
  `pyproject.toml` declares `requires-python = ">=3.10"`, but the
  release workflow's macOS and Windows jobs passed no interpreter list, so maturin
  built against the runner's `setup-python` version alone. v0.8.0 published 11
  wheels covering 3 of 12 platform/version combinations off Linux; `pip install
  discopt` on macOS or Windows under 3.10, 3.11 or 3.13 fell through to the sdist
  and failed on a missing Rust toolchain, which reads as a broken package rather
  than a missing wheel. Present since at least v0.7.0, whose file list has the
  identical shape.

  Fixed with `abi3` rather than by extending the interpreter matrix: pyo3 gains
  `abi3-py310`, so **one** wheel per platform serves every supported interpreter.
  The artifact count drops 12 → 6 and the build matrix shrinks instead of
  quadrupling. Verified by building a single `cp310-abi3` wheel and solving the
  same model on 3.10, 3.11, 3.12 and 3.13 — identical objective to the bit on all
  four.

  The stable ABI routes the Python↔Rust boundary through the limited API, and this
  solver crosses that boundary per B&B node, so the cost was measured rather than
  assumed: 5 interleaved reps over a 6-instance panel plus 3 reps on
  `clay0303hfsg`. Node counts are identical on every instance (bound-neutral, per
  `CLAUDE.md` verification regime 1); wall-clock difference is within noise. Full
  numbers in #1056.

- **The release could publish an incomplete artifact set with every job green**
  (`fix(release)`, #1056). Nothing checked *what* was built, only that building
  and uploading succeeded — which is why the gap above survived a release.
  `.github/scripts/check_wheel_coverage.py` now runs on the collected artifacts
  before the PyPI upload and fails if a platform is missing, if a wheel is not
  `abi3`, or if the `abi3` floor has drifted from `requires-python` (bumping one
  without the other would publish wheels claiming support they were never built
  against). The guard was tested against the real v0.8.0 file list, which it
  rejects, and against this release's, which it accepts.

- **`discopt install-skills` crashed on Python 3.10** (`fix(skills)`, #1056).
  `discopt/skills/__init__.py` imported `Traversable` from
  `importlib.resources.abc`, which exists only on 3.11+, so `import
  discopt.skills` raised `ModuleNotFoundError` on the 3.10 floor
  `requires-python` promises. The name is used only in annotations and the module
  already has `from __future__ import annotations`, so the import moved under
  `if TYPE_CHECKING:` with a `sys.version_info` split (3.10 reaches the same class
  as `importlib.abc.Traversable`). Found while fixing the wheel gap above: until
  the `abi3` change, no macOS or Windows user could install on 3.10 at all, so a
  3.10-only crash could not surface there.

- **The correctness tier could not be collected on Python 3.10** (`fix(tests)`,
  #1056). `python/tests/_optima.py` — the reference-optima oracle shared by every
  soundness suite — did a bare `import tomllib` (3.11+), making six test modules
  collection errors on 3.10. It now falls back to `tomli`, matching
  `discopt/profiles.py`, and raises a pointed error if neither parser is present
  rather than degrading to an empty registry, which would silently turn every
  soundness assertion into a no-op. `tomli` is now declared in the `dev` extra
  under a `python_version < "3.11"` marker.

- **Nothing checked that shipped code runs on the oldest supported Python**
  (`test`, #1056). Both 3.10 breaks above survived because all seven CI jobs run
  3.12. `python/tests/test_requires_python_floor.py` AST-scans `python/discopt/`
  and `python/tests/` for module-scope imports of stdlib modules or names newer
  than the `requires-python` floor, ignoring those guarded by `try`/`except`,
  `TYPE_CHECKING`, or a `sys.version_info` branch. It runs on any interpreter, so
  it does not need a 3.10 job to catch the next one. A companion test feeds the
  scanner a known violation plus three correctly-guarded imports, so a broken
  scanner cannot pass vacuously.


- **#1436 (correctness, P0): a raising feasibility callback was swallowed, and
  the search certified a point the callback excludes.** `lazy_constraints` and
  `incumbent_callback` do not *advise* the search — they define which points are
  acceptable — but both catch sites logged a warning and let the node proceed
  "as normal (no cut, no rejection)", so the tree searched the model *without*
  the caller's restriction and then certified the result. On `min -x - y` over
  `x, y in {0..3}` where the callback is the only thing imposing `x + y <= 2`
  (true optimum **-2**): a working callback returns `unknown`/bound -6.0, while
  the same callback raising `KeyError` returns **`optimal`, objective -6.0,
  `gap_certified=True`** at `x = y = 3` — a point the caller's own callback
  excludes. The only signal was a `logger.warning`, and logging is unconfigured
  in most scripts. Both failures are now recorded on a `threading.local` and
  `solve_model` raises `FeasibilityCallbackError` on the way out, carrying the
  per-callback failure count with the first exception chained. Recorded-and-
  refused rather than raised at the failing node for a measured reason: 17 broad
  `except Exception` handlers sit between the callback gate and the function
  head, so an exception raised at the site can be swallowed a second time — the
  guard would look installed while measuring nothing. `cut_callback` and
  `node_callback` are deliberately untouched and still fail soft: a cut is a
  strengthening, so losing it can only loosen the bound, never invalidate it
  (measured bit-identical over 22 raising invocations).

- **#1437 (`ro`): two mathematically identical spellings of an uncertain row
  gave different answers, and one crashed on every route.** In
  `ro/formulations/box.py`'s `_robustify_expr`, a parameter that does **not**
  occur in the expression still took the bilinear branch — the coefficient is a
  finite difference `g(p+1) - g(p)`, which for an absent `p` is identically zero
  but still *syntactically* variable-bearing — adding a spurious aux variable,
  two degenerate rows and a penalty to the **objective** of a model whose
  uncertain parameter appeared only in a constraint. Compounding it, a vector
  parameter got one scalar aux multiplied by the whole delta vector, which is
  shape-wrong (`Output had shape: (2,)`) and wrong in principle: the box
  counterpart of `sum_j coeff_j(x)·xi_j` needs **one aux per component**. Absent
  parameters are now skipped and the coefficient extracted per component. All
  three spellings of the same row now return the true robust optimum **16.2**
  (from enumerating the box's 4 vertices) with a worst-case row residual of
  exactly `0.0`.

- **#1435 (heuristics): the root feasibility pump's outcome was a function of
  `time_limit`.** The fix-and-solve round pins the integers, minimizes the model
  objective over the continuous variables, and tested **only that solve's
  terminal iterate** for feasibility. Feasibility is incidental to what that
  solve optimizes, so whether the pump returned anything was decided by where
  the solve happened to stop — which is derived from the caller's remaining
  wall. That is #1153's monotonicity gate directly: on `heatexch_gen2` a 10 s
  budget returned a worse answer than a 5 s one. Sweeping the per-solve cap on
  that instance's second root pump, the terminal iterate is feasible at 0.1 s
  and at no other cap tried; on the deterministic axis it is feasible at
  `max_iter=100` alone. A feasible point is *on the projection path* and was
  thrown away because only the endpoint was ever checked. The pump now has a
  clock-independent projection; a fixed probe iteration count would have been
  tuning to that knife-edge (CLAUDE.md §2) and was not done.

- **#1442 (`mo`): an unanswered sweep cell was treated as a proof of
  infeasibility.** `epsilon_constraint` abandoned **every remaining ε cell** the
  moment one subproblem returned no solution vector. That shortcut is licensed
  only by a *proven* `"infeasible"`; `error`, `time_limit`, `node_limit`,
  `iteration_limit` and an uncertified incumbent prove nothing about the tighter
  cells that follow. The front came back short, still tagged `augmecon2`, with
  nothing to distinguish it from a complete one — while `discopt/mo/__init__.py`
  advertises the method as "complete for general (including nonconvex) fronts".
  Measured on a 2-objective pure-integer model small enough to enumerate
  exhaustively (25 feasible points, 7 true Pareto vectors): the **default**
  `payoff="lexicographic"` returned 5, missing `(2,2)` and `(3,5)`, because one
  `'error'` cell at ε ≈ 7.99999937 ended the sweep and the 6 tighter cells —
  which contain both missing vectors — were never attempted. Only a proven
  infeasibility now truncates the sweep.

- **#1446 (`mpec`): a Scholtes homotopy over a pre-lowered relation certified
  the unregularized problem.** `solve_mpec(method="scholtes")` ran its full
  10-stage continuation, marked every stage `optimal`/`accepted`/`certified`,
  and returned a point violating complementarity by **2.0**. The hypothesis
  recorded on the issue — a stale compiled evaluator — is falsified and recorded
  as such. The actual cause: `Model.complementarity()` lowers the pair on the
  spot (`gdp`/`sos1`), so `reformulate_scholtes` skips it (`_pending()` treats an
  already-lowered relation as done, which is right for an idempotent re-lower and
  fatal for the homotopy). The `f·g <= t` row is never emitted, **nothing in the
  model depends on `t`**, and each stage genuinely converges — on the
  unregularized problem. On `min (x0-2)² + (x1-1)²` s.t. `0 <= x0 ⊥ x1 >= 0`,
  optimum **1.0**: the eager-lowering route returned 1.67e-09 with `x0·x1 = 2.0`,
  the pure factory returned **1.0** with `x0·x1 = 2.0e-08`. The first is not an
  approximation of the second; it is the answer to a different problem. The
  homotopy now refuses a pair already lowered by another method, naming the
  relation, the method that lowered it, and the call that fixes it.

- **#1447 (`ml`): tree split separation in the ensemble encoding.** Fixed in
  `ml/formulations/tree_ensemble.py` alongside #1446, with its own test.

- **#1454 (LP, correctness): a pure LP was answered by an interior-point method
  and the wrong objective reported `gap_certified=True`.** `_solve_lp`
  documented its order as "Rust simplex → POUNCE, or POUNCE → simplex when
  `prefer_pounce` is set", but its single call site computed that flag as
  `nlp_solver == "pounce"` against a parameter whose **default is `"pounce"`** —
  so it was true for every caller, the order was always inverted, and the exact
  simplex was never consulted. An IPM converging in variable space is doing
  exactly what it should; the defect was asking it to certify an LP. On
  `min C*x + (1/C)*y  s.t. x + y >= 1, x,y in [0,1]` (optimum `1/C` at `x=0,
  y=1`, so the error is purely the solver's), the objective error crossed the
  documented `abs=1e-6` tolerance between `C=1e4` and `C=1e6` and reached
  7.518e-05 — every cell carrying `gap_certified=True`. At `C=1e12` it reported
  a certified **-1.331e-05** for an objective provably non-negative on the
  feasible box. All 24 cells are now exact, 0 certified-but-wrong. **#1454
  blamed the Rust simplex; that was wrong**, and the correction matters because
  it changes the risk — the simplex returns `x=0.0, y=1.0` exactly on every cell.

  **Reachability.** This defect was not on the default path. Since #1229 the entry
  classifier routes a pure LP or MILP to the HiGHS route, which was exact on every
  cell of the table above; `_solve_lp` has a single call site behind the
  `DISCOPT_LP_MILP_BACKEND=rust` opt-out, so the false certificate was reachable
  only by opting out. It is recorded at full weight anyway: the opt-out exists so a
  default can be A/B'd, and a route that answers wrongly when selected is exactly
  what that comparison would have been built on.

- **#1456 (pre-solve): a `time_limit` could not reach a pass that runs before
  branch and bound starts.** Three mechanisms were measured blowing one, fixed
  across three PRs. (1) `distribute_products` expands `(a+b)*c` exponentially in
  how deeply sums nest inside products with **nothing bounding it** — MINLPLib
  `johnall` asks that path for **3,187,671,040 terms**, taking 44+ minutes at
  `time_limit=20` without ever reaching B&B; distribution now runs under a term
  budget and returns with the offending product left intact, which is
  *algebraically identical* (pinned at 5 random points, `rtol=1e-9`) and loses
  only pattern recognition — a weaker bound, never a wrong one. (2)
  `is_homogeneous_psd_quadratic` ran a whole-model `eigvalsh` per `sqrt` node
  because `_quadratic_data` returns `Q` as a full `n_total x n_total` dense
  matrix, so a quadratic touching two variables cost `O(n_total**3)`: on
  `glider400`, 20 calls totalling **119.47 s**, 97.6% of a solve given
  `time_limit=20`, now a largest matrix of **2x2** in 0.01 s. The support
  restriction is exact — omitted rows and columns are all-zero and contribute
  exactly-zero eigenvalues, which cannot flip a `min >= -1e-10` sign test — and
  both call sites now share `_support_restricted()` so they cannot drift apart
  again, which is how this one was missed after #814 fixed its neighbour. (3)
  `binary_multilinear_reform._poly_add` did 200,000 adds copying 2.0e10 entries
  over 154 s on `hadamard_9`, now aborting in 4.6 s with the same answer.
  Finally, `_relax/presolve_deadline.py` gives the pre-solve structure passes a
  deadline they can *see*, wired in at five pass entries with per-constraint
  abandonment inside `factorable`'s two entry points, and abstention logged
  rather than silent. Measured at `time_limit=5` before the gate, the
  reformulation block alone took `densitymod` 27.0 s (49% of the solve),
  `pb302095` 33.0 s, `truck` 26.1 s (81%), `telecomsp_metro` 13.2 s (79%).

- **Post-solve dual recovery densified a 0.02%-dense Jacobian and ran a dense
  bounded least squares on it** (#1460). Found while attributing `arki0014`'s
  overrun during the #1456 work, where it turned out not to be a pre-solve
  problem at all: all five pre-solve passes finished at t+19.10 s, well inside
  `time_limit=20`, and the remaining ~580 s were a single `numpy.linalg.lstsq`
  in `_duals_against_declared_box`. The chain allocated **~9.4 GB of dense
  arrays to carry 75,329 nonzeros** — the assembled `A` is (19305, 16676) at
  0.017% density, roughly 0.7 MB as CSR — and two `faulthandler` dumps 60 s
  apart showed the identical `lstsq` frame; the call was killed at 600 s having
  never returned. Both evaluators already hold the sparse matrix and throw the
  structure away to honour a dense `(m, n)` return contract, so
  `TapeNLPEvaluator` gains `evaluate_sparse_jacobian` (the tape is natively COO,
  and `coo_matrix` sums duplicate entries exactly as `np.add.at` does, so the
  result is *exactly* the dense matrix), and a shared
  `_dual_recovery.jacobian_for_recovery` asks for it above the same
  `m * n > _DENSE_JACOBIAN_COMPILE_LIMIT` **shape** threshold the evaluator
  already uses — a shape evaluated once, no clock. `arki0014` at
  `time_limit=20`: **>600 s killed → 75.77 s**, Jacobian 0.33 s sparse.
  Representation follows the input, not the size: `lsq_linear` factorises a
  dense system exactly and runs LSMR on a sparse one, and they do **not** agree
  bit for bit (measured on a 200x120 system at 1.7% density, costs agree to
  1.2e-13 relative but the arguments differ by 1.1e-06), so a dense `jac` keeps
  exactly the old path and every model that reports duals today reports
  bit-identical duals. Two CLAUDE.md traps were hit in the process:
  `np.asarray()` on a scipy sparse matrix returns a 0-d **object** array rather
  than raising, and `.size` on a sparse matrix is `nnz`, not rows x columns — the
  idiom `np.zeros(jac.shape[0]) if jac.size else np.zeros(0)` silently returns a
  length-zero `mu_full` for a structurally empty sparse Jacobian.

## [0.8.0] - 2026-08-16

### Changed

- **feral bumped to `0.16.0`; the sparse LU now pivots with threshold Markowitz**
  (`deps`, #1008). `0.16.0` is a breaking release, and its one breaking item is
  the reason to take it: `SparseLu::factor` chooses its column order *during*
  factorization (feral #171/#172) instead of consuming an AMD-on-AᵀA ordering and
  factoring with Gilbert–Peierls. discopt keeps the new default at both call
  sites; `LuPivoting::GilbertPeierls` would restore the old rule.

  Why: #1008 attributed 72.6% of LP wall to `LuNumeric` and named **fill** as the
  lever. Markowitz attacks fill directly — upstream's 16-basis corpus reports
  `factor_nnz/nnz(B)` geomean **2.77x → 1.06x**, never worse on any basis, faster
  on 15 of 16, best case 1066.64 ms → 10.98 ms.

  The upgrade is safe on the release's silent-substitution hazard: Markowitz
  ignores the `symbolic` argument, so a caller that passes a deliberately chosen
  ordering has it discarded without warning. discopt passes a throwaway
  `SparseLuSymbolic::analyze` at both sites, asserts nothing on `reach_visits()`
  or `used_dense_bump()`, and pins no pivot row or permutation; `FeralLU::params()`
  builds with `..LuParams::default()`, so the new `LuParams::pivoting` field is
  not a build break. The audit is `docs/dev/performance-plan.md` §18i.

### Added

- **LP refactorization attribution, and the measurement it settled** (`perf(lp)`,
  #1008). Three counters — `DualRefactorizations`, `DualRefacCap`,
  `DualRefacFtFail` — plus `DISCOPT_LP_REFAC_INTERVAL`, which exposes the update
  cap both simplex loops previously hardcoded as a literal `48`. Unset is **48**,
  so every solve is byte-identical to the previous engine; an unparseable value is
  refused loudly rather than read as the default (an A/B arm that silently reads
  as the baseline makes a harness measure it twice).

  The dual loop's refactorizations were previously invisible: the existing
  `Refactorizations`/`Refac*` counters are incremented only by the primal, so an
  LP the dual solved outright reported 100+ `LuSparseFactorizations` against zero
  refactorization events.

  What they measured, over captured relaxation LPs: **`LuNumeric` is 72.6% of LP
  wall and pricing is 1.5%** (`PriceSweep` alone 0.1%), so #1008's cost is the LU
  and not the PRICE loop. And raising the interval — the fix that attribution most
  obviously suggests — is a **regression**: 48 → 100+ gives +19% factorizations
  and **+312% factor nonzeros** (fill 5.32x → 13.7x), because above ~100 the cap
  stops firing and the product-form update runs to its own stability limit
  instead, landing the search on denser bases. The 48-update cap is load-bearing.
  No default moved. Details and the falsification record in
  `docs/dev/performance-plan.md` §18f.

### Measured (no behaviour change)

- **Recovering the dropped vertical-tangent facet is sound but not helpful**
  (#1111, `DISCOPT_SINGULAR_TANGENT`, default **off**). Where `f` is finite at a box
  endpoint but `f'` diverges there, `_emit_1d` silently dropped the tangent facet,
  leaving the envelope one-sided. Re-anchoring it at an interior ladder point only
  ever *adds* a row, so the flag-ON polytope is a subset of the flag-OFF one and the
  node LP bound can only improve. The §5 panel is **cert-clean** and **fails
  net-positive: the eager anchor is measured harmful.** On `tspn08` — the only
  instance that terminates inside a deterministic node budget and moves at all —
  the tree grows 135 → **191 nodes (+41.5 %)** to buy a bound gain in the 11th digit
  (290.56592504129753 → 290.56599569540646). `mathopt5_6` is flat at 5 → 5 with a
  bit-identical bound and `kriging_peaks-full010` is flat to 14 digits. Soundness
  held throughout: 0 violations, no bound above its `.solu` reference, no
  certification regression, incumbents identical.

  The subset property is not contradicted — each node's ON bound *is* ≥ its OFF
  counterpart — but a different LP vertex changes the branching choice, so a tighter
  relaxation can still grow the tree. Nor does the root win survive branching:
  `kriging_peaks` gains 13–40× at the root (`full200` −74356.93 → −5596.46), yet
  after a few hundred nodes the arms agree to 14 digits. B&B was already recovering
  that bound cheaply.

  The `DISCOPT_CUT_INHERIT` outcome. Note that the two #581 precedents in
  `solver_tuning.py` *removed* such flags rather than leaving them in default-OFF
  limbo; this one is retained by owner decision as a measurement lever for **#1115** —
  whether any formulation of the singular-endpoint tangent pays for itself — with the
  failing panel written into the field's docstring.

  **#1115 resolved this, and its own definition of done turned out to be a false
  dichotomy** (§4 — the measurement wins over the plan). #1115 offered two endings:
  graduate the flag, or record that *no* formulation pays for itself and remove it.
  Neither happened. Lazy placement is sound (gate 1: 0 violations), never loses the
  bound anywhere on the corpus, and *does* pay for itself on `kriging_peaks` — a
  tighter bound at an identical node count and identical incumbent for +4.0–4.5 %
  wall — while costing +25.6 % (`eq6_1`) and +54.2 % (`maxmin`) where it tightens
  nothing. So gate 2 fails and the flag cannot graduate, but the removal branch's
  premise is false: the mechanism does pay for itself, on a class too narrow to
  justify a corpus-wide default. `singular_tangent` therefore **stays default-OFF and
  stays in the tree**, with `singular_tangent_lazy` as its placement and the eager
  anchor retained as the live A/B control. What is missing is not a mechanism but a
  *trigger* — a gate keyed on whether the facet binds often enough to pay for its
  rows, rather than on the operator being `sqrt`/`asin`/`acos`. Building that on the
  present evidence would repeat the #727 RLT mistake (§2: a benefit confined to one
  family), so it is tracked separately rather than attempted here.
  Flag-OFF is byte-identical to the pre-#1111 relaxation.

  **Double retraction (§11) — a retraction that was itself wrong.** An earlier
  revision of this entry, of the field docstring, and of PR #1113 *withdrew* the
  `tspn08` 135 → 191 result and recorded the flag as "sound, and neutral", on the
  strength of a panel showing 135 → 135 with bit-identical bounds. **That withdrawal
  is itself withdrawn and the +41 % is reinstated**, as measured above. The panel
  behind it never fired.

  The instrument defect, measured not inferred: `solve()` is wrapped by a decorator
  (`solver.py:6274-6280`) that begins `_set_tuning(kwargs.pop("tuning", None))`, and
  `solver_tuning.set_current(None)` publishes a **fresh, env-resolved**
  `SolverTuning()`. A probe that installs a tuning with `set_current(...)` and then
  calls `m.solve()` without `tuning=` therefore has that context **silently
  discarded at the solve boundary**. Counting `_interior_tangent_point` calls inside
  a full solve of `kriging_peaks-full010`: off 0 calls / 311 nodes; `set_current`
  **0 calls** / 311 nodes; `m.solve(tuning=...)` 2671 / 313; `DISCOPT_SINGULAR_TANGENT=1`
  2671 / 313. `tuning=` and the environment variable agree bit-for-bit, and
  `set_current` is inert — so "both arms bit-identical" was never a neutrality
  result, it is the signature of a probe that never fired, which is also exactly why
  the arms agreed to the last digit. That panel carried no drops counter, so nothing
  caught it (§6). The root-relaxation measurements below are unaffected: they drive
  `build_uniform_relaxation` directly, where `set_current` does reach (instrumented
  10/10).

  The reinstated number was re-measured on a corrected instrument — `tuning=`
  delivery, the ON arm asserted to have fired, a `max_nodes` budget with **no**
  `time_limit` (a wall limit changes the kernel path and makes the run
  non-reproducible; `max_nodes` alone is bit-reproducible over 3 repetitions per
  arm), both arms in one process on one binary — and reproduces at 135 → 191 on
  every run since.

  Still retracted, for reasons unrelated to that defect: the first panel's
  time-limited rows (`kriging_peaks-full100` −1.144, `tspn12` −0.520, …), taken at a
  60 s wall limit under load 37–87 on 14 cores, fail the §9 load gate outright; and
  the harness's printed tally `better 10 worse 2 unchanged 1`, whose classifier
  scored `nodes_on < nodes_off` as "better" — correct for a terminating run,
  backwards for a time-limited one, where fewer nodes means the arm did *less* work
  in the same budget. And #1111's own motivating hypothesis is falsified — on the
  adiabatic LVC MECP model the facet is recovered but the root bound and node count
  are unchanged (1 node either way).

  **Follow-up measurement: the anchor is not the problem, the mechanism is.** Two
  more of #1111's premises were tested and failed, and a candidate replacement was
  built and rejected on measurement rather than on argument:

  * *Corpus scope.* Across all 1610 MINLPLib `.nl` instances, `sqrt` appears in 63
    and `asin`/`acos`/`acosh` in **zero** — the opposite of the issue's expectation
    that the inverse-trig rows carry the weight.
  * *The first panel was ~36 % diluted* (see the retraction above). The targeted
    successor panel was rebuilt by screening every corpus instance for an
    actually-dropped facet,
    using two complementary instruments — a cheap root screen and a full-solve
    census — because the root screen alone is structurally blind to the `elec*`
    family, whose singular boxes only appear after branching.
  * *A fixed-offset anchor is strictly worse.* `delta = width/8` was implemented and
    measured against the shipped κ-capped ladder: about **half** the root-bound gain
    on every instance where the bound moves (`kriging_peaks-full010` +1513 vs +2975,
    `full200` +34967 vs +68769). It was discarded. The argument that motivated it —
    that `width/8` minimises *mean envelope slack* over the box, by 3.31× — is
    retracted: mean slack does not predict bound tightness, because only slack where
    the relaxation binds matters, and on this family the LP optimum sits at the
    singular endpoint.
  * *No constant is right.* Sweeping the offset over eight orders on the three
    `kriging_peaks-full` instances that move the root bound, the gain rises toward
    the endpoint, peaks near `delta ~ 1e-5`, then **collapses to zero** by `1e-12`;
    on an isolated `min 3x - sqrt(x)` atom the peak is orders of magnitude further
    out. Both ends of the range are degenerate and the optimum is problem-dependent,
    so a static geometric anchor cannot be right for every box.

  This does give `singular_tangent_kappa` the measured justification it previously
  lacked — the cap's stated rationale (outward-rounding slack growing with slope) is
  real in direction but ~1e-14 in magnitude against a ~0.35 cut depth, and is
  retracted; what the cap actually does is keep the ladder off the degenerate end,
  adaptively per box. A regression test now pins that: an effectively uncapped κ
  still emits the facet but buys < 1e-6 of root bound, where κ=100 buys > 1e-3.

  The direction the evidence points is to stop placing the tangent geometrically and
  place it *where the LP binds* — lazily at the incumbent LP point, as
  `MccormickLPRelaxer._separate_convex`'s Kelley loop already does for composite
  convex/concave lifts — which also stops the solver paying for an eager extra row at
  every node whether or not that node's LP is near the singular endpoint. That cost
  is exactly what the reinstated `tspn08` regression charges, so it is evidence, not
  merely an argument. Built and measured as #1115, below.

- **Placing the vertical-tangent facet where the LP binds removes the eager
  anchor's regression and tightens the bound on part of the corpus — but costs
  25-54 % where it tightens nothing, so it stays default-OFF** (#1115,
  `DISCOPT_SINGULAR_TANGENT_LAZY`, default **on**, consulted only when
  `singular_tangent` is on — so the shipped default path is unchanged).
  `MccormickLPRelaxer._separate_singular_tangent` adds the supporting tangent at the
  current LP point, and only when that point violates it, instead of emitting one row
  per node at a fixed geometric anchor. Where the LP vertex sits *on* the singularity
  — the case the facet exists for, and where no finite-slope tangent is available —
  the touch point falls back to #1111's conditioning-capped ladder while the
  violation test still decides whether the row goes in, so the separator does not
  degrade to a no-op precisely where it is needed.

  On isolated atoms the mechanism does what it was designed to do: on
  `min 2x - sqrt(x)` over `[0,4]` the root LP bound goes −0.7071 → **−0.12503**
  against a true optimum of −0.125 (>99 % of the gap closed), where the eager anchor
  reaches only −0.6557; the same holds on boxes nine orders of magnitude apart
  (`[0,1e-3]`, `[0,1e6]`, the latter recovering −353.55 → −125 exactly).

  **On the corpus lazy never loses the bound, and that is not enough.** Three-arm
  panel (off / eager / lazy), one binary, `max_nodes` budget with **no** `time_limit`,
  each arm's firing mechanism separately instrumented and asserted. 12 instances
  produced a scorable three-arm row:

  | instance | off | eager | lazy | lazy rows |
  |---|---|---|---|---|
  | `kriging_peaks-full050` | −142.657069 | flat | **−139.917835 (BETTER, +1.9 %)** | 7860 |
  | `kriging_peaks-full100` | −348.053602 | flat | **−342.588463 (BETTER, +1.6 %)** | 13214 |
  | `tspn15` | 269.3529936 | **269.8773406 (BETTER)** | 269.3558802 (BETTER, marginal) | 85 |
  | `tspn08` | 135 nodes | **191 nodes (WORSE, +41.5 %)** | 135 nodes | 25 |
  | `tspn10` | 177.43065803 | **177.39907299 (WORSE)** | 177.43065803 | 1 |
  | `mathopt5_6`, `eq6_1`, `maxmin`, `full010/020/030`, `tspn12` | — | flat | flat | 0–35585 |

  `eager vs off: BETTER 1, WORSE 2, flat 9`. `lazy vs off: BETTER 3, flat 9, worse 0`.
  Soundness checked on every arm of every run against `minlplib.solu` — **0 violations**,
  including per-repetition asserts in the reproducibility and timing panels. Each lazy
  gain occurs at an *identical node count and identical incumbent*: a strictly better
  bound for the same tree.

  **The timing panel is what decides it, and it decides against graduation.**
  Interleaved off/lazy, 3 repetitions, per-arm standard deviation and a pooled sd,
  load gate recorded at every instance start (2.5–5.2 on 14 cores), both arms verified
  to explore identical trees so the wall delta is attributable to separation alone:

  | instance | off | lazy | Δ | lazy rows | bound gain |
  |---|---|---|---|---|---|
  | `eq6_1` | 10.82 ± 0.12 s | 13.59 ± 0.09 s | **+25.6 %** | 31 614 | none |
  | `maxmin` | 33.52 ± 0.13 s | 51.68 ± 0.04 s | **+54.2 %** | 35 585 | none |
  | `kriging_peaks-full050` | 42.21 ± 0.21 s | 44.09 ± 0.12 s | +4.5 % | 7 860 | +1.9 % of gap |
  | `kriging_peaks-full100` | 101.21 ± 0.21 s | 105.22 ± 0.22 s | +4.0 % | 12 498 | +1.6 % of gap |

  Every delta is 12–200 pooled standard deviations; none is noise. The shape is the
  disqualifying part: **lazy is cheap where it helps and expensive where it does not.**
  The two instances it charges +25.6 % and +54.2 % are exactly the two that gain
  nothing, because they are the ones that draw the most rows. A corpus-wide default-ON
  would pay the `maxmin` bill everywhere to collect the `full050` gain occasionally.
  Gate 1 (cert-clean) passes; **gate 2 (net-positive) fails**, so the flag stays
  default-OFF — the `DISCOPT_CUT_INHERIT` disposition, reached by a different route
  (there: neutral-or-harmful; here: helpful on a narrow class, unaffordable off it).

  Three corrections to earlier statements in this entry (§11):

  * **`kriging_peaks-full200` is withdrawn from the gains table.** It was reported at
    −746.566175 → −734.495407 (+1.6 %). Over three repetitions on a quiet machine the
    instance is nondeterministic *in both arms* — off returns nodes {301, 303} with two
    distinct bounds and **zero** separated rows; lazy returns {301, 303} with rows
    {32451, 32472, 32583}. Two single runs of a nondeterministic instance are not a
    comparison. This is pre-existing solver behaviour at that size, unrelated to this
    flag, and is filed separately.
  * **An intermediate claim that lazy *caused* that nondeterminism is also withdrawn.**
    It rested on two repetitions in which the off arm agreed; the third falsified it.
  * **The quoted bounds are load-dependent to ~3 significant figures.** Quiet, `full100`
    gives off −350.768042 → lazy −345.634363 over 12 498 rows; under the contention of
    the original panel, −348.053602 → −342.588463 over 13 214. Separation is wall-bounded
    (`_separate_*` all break on a shared `_deadline`; the node LP re-solve takes
    `time_limit=_remaining()`), so row counts — and the bounds they produce — shift with
    machine load. The *direction* (lazy better by ~1.5 % of gap) reproduces; the digits
    do not, and should not be read as properties of the instance alone.

  Remaining gaps, recorded rather than glossed:

  * **Lazy has a coverage hole eager does not.** The separation chain is gated on
    `if separate:` (`mccormick_lp.py:1641`), forced off on yield rounds and pool-free
    re-solves. On all three `elec*` instances the lazy arm registered thousands of
    specs (19 236 on `elec100`) and the separator ran **zero** times, while eager
    fired at build time throughout. Lazy trades "emit a geometric guess wherever a
    relaxation is built" for "emit an exact tangent only where a separation round
    runs" — it is not a coverage superset.
  * **5 of 17 screened instances produced no scorable row:** `elec*` and `full500`
    return no dual bound at all (1 node, or 0 for `full500`), and `full200` is
    nondeterministic in both arms (above). `full030` and `tspn15` were initially lost
    to a per-instance wall kill set too low — a biased loss, since lazy runs third and
    every truncation cut it preferentially — and were recovered by a per-arm re-run.

  Consequently the #1111 finding "the root win does not survive branching" is scoped
  to the **eager** anchor. Where the dropped facet dominates the root relaxation,
  lazy placement does retain part of it; elsewhere it is inert, and on `elec*` it
  cannot act at all.

### Removed

- **The inert `superposition` knob** (`fix(relax)`, #1046, closes #1035).
  `build_milp_relaxation` accepted a `superposition` parameter and never read
  it — the #632 uniform-factorable cutover stopped consuming it — so
  `relaxation_arithmetic="superposition"` quietly returned the plain McCormick
  relaxation. The generator behind it, `discopt._relax.superposition`, was
  reachable only from its own tests. Per `CLAUDE.md` §3 (*no dead flags*) the
  switch is deleted rather than re-wired: an accepted-and-ignored knob is worse
  than no knob, because a measurement taken with it set reads as a measurement
  of the feature. `relaxation_arithmetic` itself is unaffected — its live values
  (`mccormick`, `chebyshev`, `taylor`, `ellipsoidal`, `alphabb`) never included
  `superposition`. One consequence recorded in `docs/dev/performance-plan.md`
  §6: the `superposition cuts` row of the ex1252 lever table measured the
  baseline and is retracted.

### Fixed

- **A GDP disjunction could be declared `infeasible` when it was not**
  (`fix(gdp)`, #1044, closes part of #1043). The hull reformulation's perspective
  function was not exact at both integer faces, so a disjunct that admitted a
  feasible point could have it cut away and the root node returned
  `infeasible` in a single node. A false `infeasible` is a hard-gate violation
  under `CLAUDE.md` §1 — the certificate is wrong, not merely loose — and this
  was the most serious defect fixed in this release.

- **The solver reported multipliers of the presolved model, not the declared
  one** (`fix(duals)`, #1042, closes #1037). Bound and row multipliers were
  handed back in the presolved space, so a user reading `result` got duals that
  did not correspond to the model they wrote. Row activity is now judged
  relative to row scale as well. This took `python/tests/test_minlptests.py`
  from **79 failed / 46 passed to 4 failed / 121 passed**.

- **The reported incumbent could be a barrier-interior point rather than a
  stationary one** (`fix(correctness)`, #1045, closes #1043). Two causes, both
  in the terminal incumbent polish: the polish ran in the *reduced*
  (FBBT/OBBT/root) box, where a reduction can place a bound exactly on the
  optimum; and an interior-point method stops a distance `~ mu/lambda` inside a
  *weakly* active bound, which the periodicity reduction creates systematically
  (it maps a doubly-infinite periodic-only variable to exactly `[-pi, pi]`, and
  a periodic function attains its extrema at the period boundary). The polish
  now runs over the declared box for free columns and crosses over onto weakly
  active bounds, guarded by feasibility, objective-not-worse, and a dual-bound
  floor so the `bound <= incumbent` invariant binds the polish too. Measured:
  stationarity 1.331e-06 -> 7.84e-10 on `nlp_008_010`, and 2.037e-04 -> 1.22e-16
  on `nlp_001_010`. With #1042 and #1044 this brings `test_minlptests.py` to
  **125/125**.

- **The primal simplex could return a false `Unbounded` on a bounded LP**
  (`fix(lp)`, #1008). The ratio test now certifies the primal ray before the
  verdict is issued: `A d = 0`, `cᵀd < 0` under the cost the phase is actually
  minimizing, and box recession on every coordinate `d` moves. A ray that fails
  any of the three is a numerical breakdown, not an unbounded LP, so the status
  becomes `Numerical` — an honest refusal, and the one that routes into
  `dense_retry`'s dense-LU path, which a false `Unbounded` bypassed entirely.

  `Infeasible` has never been taken on faith (`farkas_ray_certifies_cols`);
  `Unbounded` was, and the asymmetry was not justified. "No basic variable
  blocks" is a statement *about* `α = B⁻¹A_q`, so a silently broken ftran
  produces it verbatim. On the captured QPLIB_2170 root relaxation it did: every
  basic `α` came back zero for a column that is not zero, giving a ray with a
  single nonzero, `|A d| = 1.0` and `cᵀd = 0`, against an LP HiGHS certifies
  optimal at 0 in 81 pivots.

  What that cost depends on the driver. `spatial_tree::verdict_for` already
  lumps `Unbounded` with `Numerical` into `Undecided`, so there the damage was
  the bypassed `dense_retry`, not a bad bound. `milp_driver` is the serious one:
  a node LP returning `Unbounded` sets `out.unbounded`, which breaks the search
  (`hit_unbounded`) and short-circuits `decide_status` ahead of every other
  branch — so a single false node verdict returns `MilpStatus::Unbounded` for a
  bounded MILP, discarding any incumbent. That is a false certificate, which is
  the one output §1 gives no slack at all.

  The stall-bail flip below does not subsume this. End to end on QPLIB_2170's
  root relaxation with `DISCOPT_LP_DUAL_STALL_BAIL=0` — the shipped default —
  and `time_limit=None`, `UnboundedRejectRowResidual` is 2: the false verdict was
  reachable without the bail ever firing. The externally visible outcome on that
  cell is unchanged (no solution either way); what changed is that the engine no
  longer *claims* a certificate it cannot support. The remaining loss on that
  cell is a separate defect (the unstable-pivot recovery is gated on
  `bank_deadline_duals`, so a caller passing no `time_limit` loses it — the same
  LP solves to `optimal 0` with `time_limit=40.0`); it is not addressed here.

  The margins are built from accumulation magnitudes, not from the result
  (#1017); the relative slack is `1e-7` rather than `gamma(nnz)` because the
  residual carries the LU solve's error, not just summation rounding. Regression
  test `cold_primal_does_not_claim_unbounded_on_a_bounded_lp` returns
  `Unbounded` (obj 351) without the certifier and `Numerical` with it, and
  asserts a rejection counter fired so the fixture is proven to reach the guard.

- **The dual simplex's unstable-pivot recovery was gated on the caller passing a
  `time_limit`** (`fix(lp)`, #1008). `SimplexOptions::bank_deadline_duals` is set
  as `deadline.is_some()` and was doing double duty: besides banking the dual
  loop's anytime floor (#928, its actual job), it also switched on the recovery
  that re-tries a near-zero pivot instead of abandoning the re-solve. The two have
  nothing to do with each other, so a caller who passed no `time_limit` silently
  lost a numerical safeguard.

  Measured on the captured QPLIB_2170 root relaxation, by counter rather than by
  reading control flow:

  | call | `DualUnstablePivotRecoveries` | `DualUnstablePivotBails` | result |
  |---|---|---|---|
  | `time_limit=None` | 0 | **1** | no solution |
  | `time_limit=40.0` | **1** | 0 | **optimal 0** |

  Exactly one unstable pivot separates a certified optimum from nothing, decided
  solely by whether the caller bounded the LP in time. The recovery now has its
  own gate, `SimplexOptions::recover_unstable_pivot`
  (`DISCOPT_LP_UNSTABLE_PIVOT_RECOVERY`), and `bank_deadline_duals` is back to
  banking duals only.

  **Default-OFF for deadline-free callers, per §5**: the recovery changes which
  pivot the dual loop takes, so it is bound-changing and stays behind the flag
  until a corpus differential panel clears both the cert-clean and net-positive
  bars. The deadline path keeps the recovery unconditionally
  (`deadline.is_some() || …`), so it is bit-identical to what its own panel already
  judged. Two counters (`DualUnstablePivotRecoveries` / `DualUnstablePivotBails`)
  make the mechanism measurable instead of inferred, and
  `unstable_pivot_recovery_is_not_gated_on_a_deadline` pins the split (bails 1 /
  not optimal with the flag off, recoveries 1 / optimal 0 with it on, and asserts
  no deadline is set in either arm).

- **A NaN variable bound reached the simplex and was read two contradictory
  ways** (`fix(lp)`, #1008). The modeling layer spells "no bound" as **NaN**
  (`Model.continuous(ub=None)` stores `array(nan)`); the LP layer spells it as
  the sentinel `±1e20`. Nothing translated between them, and an untranslated NaN
  does not fail loudly — every comparison against it is false, so each guard
  reads it as whichever answer its comparison happens to be written for. The
  ratio test asks `ub < INF` ("does this bound block?") and calls a NaN bound
  **open**, stepping to `t = INF`; the ray certifier above asks `ub >= INF` ("is
  this side open?") and calls the same bound **closed**. This is the
  `INF`-is-`1e20` hazard already documented in `CLAUDE.md`, in its other guise:
  there the sentinel silently survives a multiplication, here it is silently
  absent.

  Found by the certifier: a Benders recourse LP (`min -w` over `w ∈ [0, NaN]`,
  `-w ≤ 0`) had been reported `unbounded` on the strength of a box no guard could
  certify as recessive. That verdict was correct — the LP *is* unbounded below —
  but it was correct by luck, resting on which of the two readings the ratio test
  happened to use, over a box the engine could not derive it from.

  Both halves are fixed: `lp_simplex._finite_box` translates the box (NaN and
  `±inf`, and any magnitude past the sentinel, onto `±1e20`) so the simplex sees
  one convention, and the PyO3 LP/MILP entry points refuse a NaN bound with a
  `ValueError` naming the index, so a caller that skips the translation gets a
  loud error instead of a verdict derived from two incompatible readings of the
  same number. `±inf` is deliberately *not* refused: it satisfies `>= INF` and
  fails `< INF`, so both readings already agree it is open. Regression tests in
  `python/tests/test_1008_nan_lp_bound.py` fail without the translation
  (`ValueError: ub[0] is NaN`) and pass with it.
  The pre-existing `unbounded_detected` / `unbounded_emits_a_valid_primal_ray`
  tests confirm a genuine unbounded ray still certifies untouched.
  `cargo test -p discopt-core` → 610 passed.

- **The #1013 degeneracy-stall bail could turn a certified optimum into no bound,
  and shipped default-ON** (`fix(lp)`, #1008). `DISCOPT_LP_DUAL_STALL_BAIL` is now
  **default-OFF**; `=1`/`true`/`on` opts in, and the mechanism itself is unchanged.

  The entry below justified the default-ON graduation with "it can change only
  *which* engine finishes a solve, never the value". That holds only if the cold
  two-phase primal the bail hands off to actually finishes, which all three
  bailing cells of the 100-LP panel happened to do. On an LP where it does not,
  the bail abandons a warm loop that was converging and the caller gets nothing.
  Measured on two QPLIB root relaxations outside that panel, at
  `time_limit=None`: `QPLIB_2738` goes from `optimal −5.0587686` (9.6 s) to no
  solution, and `QPLIB_2170` from `optimal 0` (1.7 s, with a deadline) to no
  solution — in the latter case the cold path does not refuse but returns
  `Unbounded`, against an optimum HiGHS certifies as 0 in 81 pivots. The
  detector cannot separate "stalled" from "converging slowly": QPLIB_2170 reaches
  its optimum after ~22 800 degenerate pivots driven by Bland's rule, well past
  the 2048-pivot patience.

  Regressed against the panel's own measured benefit — inert on 97 of 100 LPs,
  1.34x and 1.13x on two cells — this is not a trade §1 permits. #1013's PR body
  had already withdrawn the "broadly net-positive" claim and named flipping the
  default to OFF as the alternative; this does that. Vendored fixture
  `qplib2170_cold_fail_lp.json` (1755×3193) and the regression test
  `dual_stall_bail_can_cost_a_bound_when_the_cold_solve_fails` pin it: the test
  returns `Unbounded` on the previous default and `optimal 0` on this one.
  `cargo test -p discopt-core` → 609 passed.

- **A stalled warm dual re-solve had no escape, and the two that were supposed to
  cover it were unreachable** (`fix(lp)`, #1013). The warm dual simplex escalates
  to Bland's rule after `2·(n+1)` consecutive degenerate pivots, and the F2 stall
  guard trips at the size-derived pivot cap `20·(m+n)+500`. On a lifted
  relaxation those are 58 194 and ~10⁶ pivots: measured over a 100-LP panel of
  in-repo root relaxations (all 9 vendored QPLIB instances and all 68 vendored
  MINLPLib `.nl` instances, `rlt_lineq` off and on), `DualBlandActivations` and
  `DualStallTrips` are **0 on every single LP** — including cells where 98.7 % of
  pivots are degenerate and the solve exhausts its budget. A degenerate stall
  therefore ran to the iteration cap, and one LP (`QPLIB_3814_rlt1`) ended it by
  returning `infeasible` on an LP that SciPy/HiGHS, every perturbed arm of our own
  engine, and an elastic `min t` feasibility LP all agree is feasible.

  `SimplexOptions::dual_stall_patience` (default 2048 as shipped here; **flipped
  to OFF by #1008 — see the entry above**) now hands such a solve to the caller's
  cold two-phase primal — the action every other difficulty in the dual loop
  already takes, and one that self-verifies its own verdict, so it can change only
  *which* engine finishes a solve, never the value. (**That last clause is
  withdrawn**: it assumes the cold solve finishes.) The threshold
  separates two non-overlapping measured populations: every warm loop that
  converges peaks at a 902-pivot degenerate run, every one that does not runs
  ≥ 1274. `DISCOPT_LP_DUAL_STALL_BAIL=<n≥2>` overrides it; `=0` restores the
  previous loop (`1`/`true`/`on` mean "enabled at the default patience", not a
  patience of one pivot).

  Graduation panel (2 reps, default vs off), re-run on the post-#1017 base:
  **99 of 100 LPs identical in status *and* iteration count**, 0 status
  regressions, **0 status improvements**, objective drift 0.00e+00 across 97
  optimal/optimal pairs, and 1.34x / 1.13x / neutral on the three cells where it
  fires. (An earlier revision credited this change with an `infeasible` →
  `optimal` improvement on `QPLIB_3814_rlt1`; #1019's Farkas margin fix for
  #1017 landed on `main` in the meantime and that LP is now `optimal` with the
  bail off as well as on, so the improvement is #1017's, not this one's. This is
  a **tail guard** — inert on 97 of 100 — not a throughput change.) A
  tree-level panel over every vendored `.nl` with a recorded optimum (16
  instances) is bit-identical in objective, bound and node count on all 16, with
  96 soundness assertions and 0 issues.
  Measurement, falsified alternatives (including #1008's dual Harris pass
  re-tested scoped to the stall, and Bland at a reachable threshold — both
  regress a status elsewhere) and the reproduction harnesses:
  `docs/dev/performance-plan.md` §18, `scratchpad/i1013/FINDINGS.md`.

  The `QPLIB_3814_rlt1` certificate itself is a **separate** defect — its
  Neumaier–Shcherbina margin is built from result magnitudes rather than
  accumulation magnitudes, so a `bᵀy` of 3.0e-8 against a term magnitude of 600
  passes as a proof of infeasibility — and is filed separately; this change only
  stops a stalled warm loop from being the thing that decides it.

### Added

- **Degeneracy-stall instrumentation for the warm dual simplex** (#1013).
  `DualDegenerateRunMax` (longest run of consecutive degenerate pivots — a
  maximum, not a sum), `DualDegenerateRunArms` (episodes crossing the 32-pivot
  arming threshold), `DualDegenerateStallBails` (warm solves handed to the cold
  path by the stall bail), plus `profile::record_max`. `DISCOPT_LP_DUAL_TRACE=1`
  emits one `DUALTRACE` line per dual pivot (chosen pivot magnitude, primal and
  dual step lengths, degeneracy, ratio-test state) — the instrument that showed
  the stall on this corpus is *not* the hypothesized tiny-pivot mechanism: on the
  worst cell the chosen pivot magnitude is exactly 1.0 at the median with none
  below 1e-4.

- **`solver="direct"` — derivative-free global search (DIRECT).** A new backend
  in `discopt.solvers.direct` for models whose objective or constraints contain
  an opaque `dm.custom` (`CustomCall`) body outside the reduced-space `MCBox`
  scope. Such a model previously degraded to a single local NLP with no global
  search at all, or raised outright when integer variables were also present
  (sound-or-refuse); it now has a systematic search over the box.

  Implements Jones/Perttunen/Stuckman (1993) with the modifications
  Jones & Martins (JOGO 2021) conclude are generally beneficial, all default-on:
  trisect one long side (Jones 2001, choosing the dimension split fewest times so
  far), select one rectangle among ties, an `epsilon` floor, and hybridization
  with a local solve. Also implemented: Jones 2001 integer centres, DIRECT-GLce
  constraint handling, and an evaluation cache. DIRECT-GL's two-step selection is
  available as `direct_variant="gl"` but is **not** the default — measured,
  evaluations to 1% accuracy: `hartman_6` classic 105 / gl 277, `shubert` classic
  2269 / gl 181, reproducing both directions of the survey's trade-off.

  `local_refine_method` selects the gradient NLP, Powell, or `"auto"` (NLP with a
  Powell fallback). The fallback matters because a `dm.custom` body is
  JAX-*traceable* by construction but not necessarily usefully *differentiable*:
  on a staircase objective the NLP stalls at 0.0312790 while Powell reaches
  0.0312500. Refinement launches from the best of {caller's start, DIRECT's
  incumbent}, so the backend cannot lose to the local-only path.

  `n_jobs` evaluates each iteration's independent sample points concurrently
  (threads; a `dm.custom` model is not picklable so a process pool cannot carry
  the evaluator). Measured: a 200-evaluation run on a 50 ms objective drops from
  10.0 s to 1.9 s on 8 threads, and a 900-evaluation JAX objective from 1.55 s to
  0.51 s on 4. The result is **identical**, not merely equivalent — pinned by
  differential tests against the pre-batching implementation across 44
  function/variant configurations.

  **Returns no certificate**, and the contract is enforced at the single
  `SolveResult` construction site: `bound` and `gap` are `None`, `gap_certified`
  is `False`, the status is never `"optimal"`, and an exhausted budget is a limit
  status — never `"infeasible"`, since DIRECT cannot prove infeasibility. A
  non-finite box and a missing objective raise rather than being approximated.

  Entry experiment and its falsification record:
  `docs/dev/direct-entry-2026-08-12.md`; reproduction
  `scripts/direct_entry_experiment.py --self-check`. Notebook:
  `docs/notebooks/direct_global.md`, which states plainly that this is a baseline
  rather than the state of the art and names the alternatives.

- **`solver="surrogate"` — model-based search for expensive black boxes.** A new
  backend in `discopt.solvers.surrogate` serving the same class as
  `solver="direct"` (an opaque `dm.custom` body with no algebraic relaxation) but
  the other cost regime: it spends real computation between evaluations — a
  linear solve and a global optimization of the acquisition — so that each
  evaluation counts. Use it when an evaluation costs minutes; use `"direct"` when
  it costs milliseconds.

  Two families behind one interface. **RBF is the default** (`surrogate="rbf"`):
  a cubic / thin-plate / linear kernel with a linear tail, fitted by one symmetric
  solve, chosen over a GP because integer variables work natively (discopt is a
  MINLP solver), fitting has no failure mode of its own, and it degrades better
  with dimension. **Kriging + expected improvement** (`surrogate="kriging"`) is
  the alternative for smooth, low-dimensional, very expensive objectives, with a
  nugget so a noisy objective is not forced through its own measurement error.
  Trust-region restriction and batch proposals are left as seams, not built.

  The acquisition subproblem is an ordinary algebraic model and is solved by
  discopt's own spatial branch-and-bound. **This is the one place a certificate
  appears, and it certifies where to sample next — not the answer.** Two
  measurements bound the claim, and both contradict what was originally planned:

  - *Certified EI does not work.* Built with the division lifted away via
    `EI(x) = max_u [d(x)Φ(u) + s(x)φ(u)]` and the dense `rᵀR⁻¹r` whitened to
    `Σvᵢ²`, B&B finds the true acquisition maximum to 5 significant figures, but
    the dual bound never closes: on branin the bound runs 3.82 / 23.1 / 597 /
    4871 against optima 0.60 / 0.26 / 0.42 / 1.51 at m = 8/12/20/30. discopt is
    an excellent *primal* acquisition optimizer here, not a certifying one.
  - *Certified CORS does work, and the kernel decides it.* Relative gap on branin
    at m = 6/8/12/20: linear 6.5e-5 / 4.2e-5 / 6.7e-6 / 2.6e-8 (all certified);
    cubic 6.6e-8 / 0.19 / 6.0 / 27.7, as `max|λ|` grows 10 → 164 faster than a
    McCormick relaxation can bound. `rbf_kernel` stays `"cubic"` for optimization
    quality; `"linear"` is documented as the choice when the certificate matters.

  Sample efficiency is real but **not an order of magnitude**. Evaluations to
  1e-2 relative accuracy versus DIRECT: six_hump_camel 32 vs 137, branin 38 vs
  69, hartman_3 46 vs 79, ackley_2 48 vs 67 — and goldstein_price 96 vs 75, a
  **loss**, caused by objective dynamic range (3 → ~1e6); RBFOpt's monotone
  objective transformation is the named remedy and is documented as a follow-up
  rather than implemented. DIRECT is a stronger baseline than the surrogate
  literature's framing suggests.

  Cost model, worth knowing before choosing this backend: nearly all the wall
  clock is the acquisition solve, not the objective. On branin with a free
  objective and `max_evals=30`, the 15-point initial design costs 0.8 s total and
  every subsequent evaluation costs almost exactly `acquisition_time_limit`
  (20 s). That is the intended trade when one evaluation dwarfs 20 s of solver
  time, and the wrong one otherwise — on a cheap objective `solver="direct"` is
  far faster for a better answer. Shortening `acquisition_time_limit` is a trap:
  with the default cubic kernel the acquisition never certifies, so the budget
  *looks* wasted, but it is buying primal quality — relative error at 20 s vs 2 s
  is branin 0.2156/0.2029, six_hump_camel 0.0164/**0.8063**, hartman_3
  0.0098/0.0103. The default stays at 20 s.

  **Returns no certificate** for the original problem: `bound` and `gap` are
  `None`, `gap_certified` is `False`, the status is never `"optimal"`, and an
  exhausted budget is a limit — never `"infeasible"`. `on_evaluation` is a
  progress hook, present because a run whose objective takes minutes is otherwise
  indistinguishable from a hung one, and because evaluations-to-target is not
  recoverable from a `SolveResult`.

- **DIRECT as a governed root primal heuristic** (`DISCOPT_DIRECT_HEURISTIC`,
  **default-OFF**). A bounded-budget DIRECT run (300 evaluations, `epsilon=1e-2`)
  over the root box, registered as a governed source in `heuristic_governor.py`
  alongside `rens`, so the existing hit-rate throttle can disable it if it spends
  without improving. Every point it proposes goes through the same
  feasibility verification and incumbent path as the other heuristics; the dual
  bound is never touched, so this is CLAUDE.md §5's heuristic-policy regime and
  can only ever cost nodes.

  Soundness spot-check across 16 in-repo `.nl` instances at 10 s: 12 probe
  invocations, 0 violations — no bound rose, no objective degraded, no
  `gap_certified` lost. Note the dual bound is *not* bit-identical in every case:
  on `st_e13` it moved 1.4e-15 **tighter**, because an earlier incumbent prunes a
  different node set and the surviving frontier minimum shifts in the last ulps.
  The bound is never computed differently.

  **Known limitation:** the #764 native Rust spatial kernel (default-ON) bypasses
  this wiring for its covered subset (scalar variables; bilinear / monomial /
  affine-square / sqrt), because `solve_model` hands the tree to `discopt-core`
  before the Python spatial loop and that path seeds itself. Everything outside
  that subset — trig, exp, log, division, i.e. the multimodal class DIRECT exists
  for — still routes through the heuristic.

### Measured (no behaviour change)

- **#966 coupled graduation panel, re-run on top of #990: the three deadline
  flags do NOT graduate. They stay default-OFF.** 19 instances x 3 arms x 3 reps
  x 3 budgets (10/15/20 s) = 9 artifacts, 513 solves
  (`discopt_benchmarks/results/issue966_postfix{10,15,20}_rep{1,2,3}.json`).

  *Bar 1 (cert-clean): PASS.* 9/9 artifacts with 0 unsound, 0 cert_regressions,
  0 lost_incumbents, 0 lost_bound, 0 incumbent_verification_failed, each over 48
  executed oracle comparisons (432 total, non-vacuous). The pre-#990 panel failed
  this on an `nvs05` cert regression, which did not recur.

  *Bar 2 (net-positive): FAIL*, for three reasons, the first decisive:

  1. The gain is confined to two named instances, which CLAUDE.md §2 rejects. At
     15 s, `hda` + `contvar` account for **107.5%** of the total cand-vs-base
     overrun reduction — the other 17 instances are net negative (`bchoco07`
     −0.46 s). At 10 s `contvar` alone is 55.9%.
  2. #966's own two flags (`DISCOPT_NODE_ROUND_BUDGET`,
     `DISCOPT_HESS_COMPILE_GATE`) are neutral at 10 s and *worse than base* at
     15 s (9.43 vs 8.56 s). All of the candidate arm's benefit arrives with
     #928's `DISCOPT_LP_WARM_DEADLINE`.
  3. At 20 s the flags are unmeasurable (−0.47 ± 0.96 s, mean inside its own rep
     spread, sign flip across reps) — consistent with 0/19 instances exhibiting
     the deficiency at that budget once #990 landed.

  This is the `DISCOPT_CUT_INHERIT` outcome: sound but not helpful.

- **#966 deficiency (2) — coarse global-deadline compliance — is fixed in
  default behaviour by #990.** Worst single cell as a multiple of its budget,
  across panel generations: 10.50x (`issue966_yield_binding20`, `heatexch_gen3`
  ~210 s against 20 s) → 1.37x → 1.23x (pre-#990) → **1.06x** (post-#990), with
  zero cells above 1.5x since the second generation. The multi-hundred-second
  blowup class the issue was opened about no longer occurs.

- **The #966 graduation scorer's `cert_gains > 0` conjunct is not a measurement**
  and is recorded here rather than silently dropped. Across 190 cells in 10
  artifacts, certification differed between arms in exactly 2 cells — both
  `nvs05`, both times the flags *losing* it. `nvs05` is the panel's only
  certification-boundary instance (it certifies only when it closes the gap a
  hair under budget: walls 19.98 / 20.05 / 19.89 s); the other four certifying
  instances certify in all three arms every time. The conjunct is therefore a
  coin flip on one instance, and is stricter than §5, whose net-positive metrics
  are "node count / wall / bound". It was left in place: relaxing a criterion
  after seeing it fail is what §5 exists to prevent. Both readings are reported
  on #966. **The flags fail §5's literal reading too**, on reason 1 above.

### Changed

- **`feral` 0.14 → 0.15.1 and `pounce-solver` `>=0.9` → `>=0.10`**
  (`chore(deps)`). Two pins that move together: POUNCE 0.10.0's own workspace
  pins feral 0.15.1, so holding both here keeps a single LU implementation
  behind the simplex node engine and the NLP evaluator rather than two.

  feral 0.15.0 is a **breaking** release, but only in its diagnostic API
  (`SupernodeTiming` `us` → `ns`, `BucketStats::sum_us`/`avg_us` → `*_ns`,
  `ProfileReport::loop_us` → `loop_ns`). discopt consumes only the LU layer —
  `SparseLu`/`DenseLu`/`SparseColMatrix`/`SparseLuSymbolic`/`LuParams`/
  `RefactorCause`/`FeralError` in `linsolve.rs` — and none of the multifrontal
  or profiler surface, so no discopt source changes. What it does buy the node
  engine: the packed BLAS-3 trailing update is now an explicit pulp SIMD kernel
  (upstream reports byte-exact output at every SIMD width, pinned by golden
  bit-digests), and four tuning-knob `env::var` lookups leave the per-panel
  dispatch path for a `OnceLock`. That second one is per-front *fixed* cost, so
  it lands hardest on many-small-front bases — the per-node simplex regime.

  POUNCE 0.10.0 carries #477/#478 (`NlProblem` is sendable), so on an
  in-contract install the tape evaluator shares one problem and the per-thread
  fallback no longer runs. The fallback is **retained**, not deleted: the
  capability is probed rather than inferred from a version string, and a build
  whose probe says "not sendable" must still solve.
  `test_75_tape_nlp_evaluator.py` keeps it covered by forcing the probe false.

  **Verified bound-neutral (CLAUDE.md §5).** 49-instance cert panel, both arms
  built on one machine from the same source and told apart by the `feral-<ver>`
  string cargo bakes into the `_rust` extension: **49/49 rows bit-identical in
  status, `node_count` and `objective`**. A same-build repeat ran first as the
  determinism control — also 49/49 bit-identical — so node equality is a real
  gate here and not an artifact of a panel that never varies. Also green:
  `cargo test -p discopt-core` (597+4+1), `pytest -m smoke` (943 passed, 1
  skipped, 2 xpassed), the adversarial suite (10 passed), and
  `pytest -m requires_pounce` (127 passed, 1 skipped) apart from one failure
  reproduced identically on the pre-bump control (see below).

  Note on method: the arms were diffed against *each other*, not against
  `docs/dev/data/cert-baseline.jsonl`, because at the time that reference was
  stale (18 violations on an *unmodified* tree). It has since been regenerated
  in this same series — see the next entry — so a future re-run of this check
  can use the committed reference directly.

- **`docs/dev/data/cert-baseline.jsonl` regenerated, 49 → 52 rows**
  (`chore(cert)`). The §0.2.5 bound-neutrality reference had drifted out of
  reproducibility against its own tree: `check_cert_neutrality.py` on an
  *unmodified* checkout reported **18 violations** — objective drift past
  `_OBJ_TOL` (`cvxnonsep_nsig30` 1.5e-6, `cvxnonsep_psig40r` 2.9e-6, `m3`
  5.9e-7) and node swings (`nvs13` 23 → 637, `dispatch` 3 → 23, `tls2`
  343 → 255, `tspn05` 51 → 39). All 49 still certified `optimal`, so this was a
  drifted reference and not a soundness bug — but it left the neutrality guard
  unable to detect a real regression while still reading as a guard, which is
  worse than having none.

  Regenerated with `gen_cert_baseline.py --time-limit 60`; the generator's
  determinism filter still gates admission (3 solves per instance, bit-identical
  `node_count` and `objective`, certifying within 0.6 of budget), so the
  reference is reproducible by construction. 56 panel rows, `incorrect_count`
  **0** against 58 oracles, **52 admitted** (`nvs05`, `nvs17`, `tanksize` newly
  qualify; nothing previously present was dropped), 4 excluded as non-optimal
  (`carton7`/`hda` time-limited 3/3, `casctanks`/`ex1252` feasible-not-optimal
  3/3). **Acceptance:** `check_cert_neutrality.py` against the fresh file
  returns NEUTRAL, 52/52, exit 0. Nothing in `.github/workflows/` consumes this
  file — it is a local guard, also used by `graduation_gate.py`.

  The `_KNOWN_PERF_GATED` exemption for `nvs17` is left in place though its
  rationale ("~45s/60s wall") is now stale — it certifies in 15.7s. The
  exemption only relaxes node-count strictness while soundness is still checked;
  tightening it is a separate change needing its own measurement.

- **#966's three coupled flags stay default-OFF** — graduation panel scored and
  **failed both §5 bars**. `DISCOPT_LP_WARM_DEADLINE`,
  `DISCOPT_NODE_ROUND_BUDGET` and `DISCOPT_HESS_COMPILE_GATE` were measured over
  2 budgets × 3 reps × 19 instances (artifacts and scorer committed under
  `discopt_benchmarks/`). *Cert-clean* fails on one certification regression
  (`nvs05`, bench20 rep2): at a 20s budget that instance sits on its own
  certification deadline — the fresh baseline puts it at 20.5s — and base
  certifies it 1/3 while the candidate certifies 0/3. *Net-positive* fails
  because the benefit is budget-dependent: overrun drops −5.00 ± 0.61 s at a 15s
  budget but only −0.17 ± 0.72 s at 20s, where the mean is inside its own rep
  spread and the sign flips between reps; node totals rise slightly at both
  budgets and `cert_gains` is 0 in all six reps. Bounds are net favorable (28
  tighter vs 12 looser) and objectives 7 better / 0 worse, so this is *not
  broadly helpful* rather than harmful — the `DISCOPT_CUT_INHERIT` shape, and
  per §5 such a flag stays OFF with the measurement recorded.

### Fixed

- **Opaque `dm.custom` models reported a fabricated (invalid) dual bound**
  (`fix(correctness)`, C-42, closes #998). A `CustomCall` body that is not
  MCBox-reducible falls back to a single local NLP; that caller cleared
  `gap_certified` but left the *local* objective in `bound` / `gap` /
  `root_bound` / `root_gap`. On a nonconvex body the local optimum is routinely
  above the true global minimum, so the reported "dual bound" was not a bound at
  all — 2-D Ackley behind `dm.custom` on `[-25.768, 39.768]` returned
  `bound=15.06, gap=0.0` against a true global minimum of `0.0`, while the
  algebraic twin of the same mathematics correctly returned `bound=None`. This is
  the C-33/SC-1 defect, whose strip was never applied to this caller; an opaque
  body cannot be inspected at all, so convexity can never be established for it
  and the strip applies a fortiori. The fix keeps the feasible incumbent and
  strips the bound/gap on any non-`infeasible` result — it only ever removes a
  claim, so it can neither introduce a false optimum nor loosen a valid bound.
  Rigorous `status="infeasible"` and the MCBox-reducible (global reduced-space)
  `CustomCall` path are unaffected. Regression tests:
  `python/tests/test_customcall_local_bound.py`.

  **Behaviour change (both uncertified local-NLP paths).** `_solve_continuous`
  reported `status="optimal"` on the same basis it reported the bound — the NLP
  converged — which on an unproven-convex model is the same unearned claim. Both
  the opaque-`CustomCall` path and the pure-continuous convexity-unknown path
  (`skip_convex_check`, or the convexity classifier abstained) now report
  `status="feasible"`: a feasible point was found, global optimality was not
  proved. This is already the convention the spatial path uses when its gap does
  not close. `"unknown"` is reported when the incumbent itself was withheld. Code
  that gated on `status == "optimal"` from these paths should check for
  `"feasible"` too — or, better, read `gap_certified`. The convex fast path,
  MCBox-relaxable `CustomCall` models, and every certified path are unchanged.

- **`solve(time_limit=T)` overran `T` because heuristic sub-NLPs were polled but
  never capped** (`fix(heuristics)`, contributes to #966). Every deadline guard in
  `_relax/primal_heuristics.py` gated whether a sub-NLP *starts*; none bounded how
  long the started solve *runs*. Polling therefore caps the **number** of
  overshooting solves at one and says nothing about its duration — and
  `feasibility_pump`'s round 0 was not polled at all. `_HEURISTIC_NLP_MAX_ITER`
  does not cover this: an iteration cap is not a time cap, and on the
  no-relaxation flowsheet class a single IPM iteration carrying an exact Hessian
  is itself seconds long.

  **Attribution (measured, not assumed).** A post-deadline stack sampler put
  **100 % of its 73 post-deadline samples** inside one `nlp_pounce.solve_nlp`
  call — 91.8 % reached from `feasibility_pump`, 8.2 % from
  `integer_local_search`. The overrun reproduced with all three coupled #966 flags
  ON and OFF alike, within ~0.5 s of each other, which is what makes it a
  **default-configuration** defect rather than a flag effect. (It is also what was
  masking the flags' benefit in the #966 graduation panel; the flags themselves
  remain default-OFF, and #966 stays open.)

  **The fix.** `_deadline_wall_cap()` derives a per-solve `max_wall_time` as
  `max(0.1, min(3.0, deadline - now))` — the same clamp `solver.py` already
  applies to the root relaxation — and it is now applied in `feasibility_pump`,
  `integer_local_search` (both `subnlp` repairs and its relaxation seed) and
  `diving`, whose own comment already recorded `heatexch_gen3` running "tens of
  seconds past the deadline" after it gained an entry poll. A caller that passes
  no deadline gets `None` and is unchanged bit-for-bit; an explicit caller
  `max_wall_time` still wins.

  `feasibility_pump` now also accepts a `TIME_LIMIT` result: a cap that discards
  its own truncated points merely trades an overrun for a lost incumbent, which is
  a different regression, not a fix. The status was **verified, not assumed** —
  `nlp_ipopt._IPOPT_STATUS_MAP` maps Ipopt −5 `Maximum_WallTime_Exceeded` to
  exactly this status. This widening is deliberately **not** folded into the
  shared `_is_nlp_feasible` (used at sites with no re-verification behind it): the
  pump re-verifies the point independently of its status via
  `_is_integer_feasible` + `_check_constraint_feasibility`, with `inject_incumbent`
  enforcing strict improvement — the same footing that already licenses `subnlp`'s
  `ITERATION_LIMIT`. Two tests pin that soundness: a time-limited but *infeasible*
  point is still rejected, and `_is_nlp_feasible` itself still refuses
  `TIME_LIMIT`.

  **Measured.** Interleaved A/B (never blocked), 3 reps, arm asserted inside each
  child process by a version marker — present for fixed, **absent** for base — so
  a stale `.pyc` crashes instead of reporting the wrong arm's number:
  `bchoco07` **+1.65 ± 0.18 s → +0.22 ± 0.04 s**, `bchoco08`
  **+1.05 ± 0.12 s → +0.25 ± 0.00 s** on a 20 s budget. `heatexch_gen3` overran
  neither arm in this run (+0.16 s both), so it is neither confirmed nor refuted
  here. **Bound-neutral (CLAUDE.md §5):** the 52-instance cert panel is
  **52/52 identical in `node_count`, all 52 `optimal`, max |Δobj| = 0.00e+00**,
  with a real objective comparison on every row (zero `nan`s). Note the panel
  shows *no regression* rather than stressing the cap — those instances certify
  well inside their budgets, so the cap never binds; the binding behaviour is
  covered by `test_966_heuristic_deadline_wall_cap.py` (7 of its 11 tests fail
  before the change).

  **Not a hard guarantee**, and recorded as such in the code: POUNCE tests
  `max_wall_time` between IPM iterations, so one expensive iteration still
  overruns it (`test_f4_root_budget_gate` records the same observation). This
  converts an *unbounded* overrun into roughly a one-iteration one; F4's entry
  gating and this duration cap are complementary, not alternatives.

- **Vectorized models silently got no relaxation at all** (#981). A `Constraint`
  body may be array-valued — `k * x - b == 0` on a 3-vector is *one* `Constraint`
  object standing for *three* scalar rows, the same one-object-many-rows
  distinction that #908 fixed in the incumbent verifiers. The relaxation engine
  assumed one scalar row per `Constraint`, so its interval walk hit a numpy array
  where it expected a float, raised `TypeError: only 0-dimensional arrays can be
  converted to Python scalars`, and the caller degraded to building *no*
  relaxation. The dual bound then fell back to the trivial objective floor —
  exactly `0.0` for a sum of squares — and the relative gap against zero can
  never close, so no time limit could certify. Sound, but useless: every DAE
  collocation model, every `nn` layer formulation, and every numpy-style user
  model was affected.

  `_relax/scalarize.py` is new: `static_shape()` recomputes an expression's shape
  bottom-up (the cached `_known_shape` is `None` above a matmul, so it cannot be
  trusted) and `scalar_elements()` rewrites an array-valued body into one scalar
  expression per flat element. `canonicalize()` now emits one canonical node per
  scalar row, with a `constraint_index` row map back to the originating
  `Constraint`; `uniform_relax` and `term_classifier` consume the expansion. An
  expression the rewrite cannot expand returns `None` and the caller keeps its
  previous behaviour — never `[]`, which would drop rows silently.

  Measured on `tutorial_dae`'s parameter-estimation cell: `feasible`,
  `bound=0.0`, 493 s → `optimal`, `bound=0.00155799`, gap 2.1e-07, certified,
  9.7 s, with the same estimate `k=0.4836`. A vectorized bilinear model now
  produces the same objective, bound, bilinear terms, and partition candidates as
  its scalar transcription. Bound-neutral for scalar models by construction: over
  all 66 in-repo `.nl` instances the canonical DAG is identical object-for-object
  (`scalar_elements` returns the body itself), pinned by a regression test.

### Changed

- **`tutorial_oa` documented an API that no longer selects OA** (`docs`). Every
  solve cell used `gdp_method="oa"`, which was deprecated in favour of
  `solver="mip-nlp", mip_nlp_method="oa"`: it now emits a `DeprecationWarning`
  and is reinterpreted as `gdp_method="big-m"`, a *GDP reformulation*. So the
  notebook ran spatial branch & bound throughout — its "Comparing OA with Branch
  & Bound" cell was comparing B&B against B&B, and its ECP cell never entered ECP
  mode. All five solve cells now use the current spelling, with a note explaining
  that `gdp_method=` and `solver=` are orthogonal axes.

  Two further corrections. The primary example (`example_simple_minlp`) closes
  the gap on its first master/subproblem pair, so it illustrates nothing about
  the alternation; the notebook now also builds `synthes1` (Duran & Grossmann
  1986, test problem 1), which gives a genuine four-iteration loop, and prints
  the per-iteration `mip_nlp_trace` — LB 1.411895 → 6.009759 against UB 7.092732
  → 6.009759 — plus the OA/ECP counter contrast (OA: 4 masters, 4 NLPs, 35 cuts;
  ECP: 8 masters, 0 NLPs, 20 cuts). The Limitations section claimed single-tree
  LP/NLP B&B and level-method regularization were "not yet implemented"; both
  exist (`mip_nlp_method="lp_nlp_bb"`, which needs `milp_solver="gurobi"`, and
  `add_regularization`/`level_coef`), and the section now says so.

- **The manuscript's "hybrid Rust/JAX/Python" framing retracted and rewritten**
  (`docs`, #1049). `manuscript/discopt.org` reported that JAX numerical
  computation was 92–99.9% of solve wall time. Re-measured on this tree — ten
  `.nl` corpus instances, three repeats, subprocess-isolated, `discopt.__file__`
  and `__version__` asserted in every child, interleaved arms, spreads reported:

  | | JAX share of wall | Rust | Python |
  |---|---|---|---|
  | default path | **0.00% on all ten** | 1.5–98.5% | 1.0–84.0% |
  | `DISCOPT_NLP_EVAL=jax` | 3.4–12.9% | — | — |

  Even with JAX deliberately switched on it never exceeds 12.9%, so the retired
  figure was not merely stale — it was wrong about where the work happens. The
  Rust/Python split tracks how much search an instance needs, not a language
  boundary: `alan` (21 nodes) is 84.0% Python because import, `.nl` parse and
  model build dominate a 0.2 s solve; `tanksize` (17,095 nodes) is 98.5% Rust.
  Node counts matched between arms on 9 of 10.

  The paper is retitled to "hybrid Rust/Python", §5 is rewritten around the
  uniform factorable pass and the AD tape that actually run, contributions 2 and
  3 are recast (batched node evaluation is POUNCE's Rust `solve_nlp_batch`, not
  `jax.vmap`; the pure-JAX IPM is reported as retired, with the measurement that
  retired it), and the αBB section now leads with the *rigorous* interval-Hessian
  Gershgorin bound rather than the sampled `jax.hessian` estimator — a soundness
  distinction, since sampling cannot certify a bound over a box.

  The same stale claim was corrected in `README.md`, `docs/intro.md` and
  `CLAUDE.md`. README additionally asserted that the relaxation layer "still uses
  JAX for envelope evaluation and cut separation"; measured over eight nonlinear
  instances, both of those run (`uniform_relax`, `mccormick_lp`,
  `incremental_mccormick`; `cutting_planes`, `multilinear_separation`,
  `psd_cuts`) and zero `jax` modules are imported.

  `ROADMAP.md` gets a note rather than an edit. Its phase tables record each task
  as completed at the time — "T8 NLP evaluator … via JAX", "T17 GPU-batched IPM:
  Pure-JAX IPM solver", "T7 HiGHS LP wrapper", "T5 … 19 relaxation functions" —
  and four of those no longer describe the tree (the tape evaluator, the retired
  IPM, the in-house Rust simplex, and 28 relaxation functions). Back-editing a
  historical record would erase what actually happened, so the rows stand and a
  header block states which ones are superseded and that the tree wins.

  A re-audit of `manuscript/fact_check_report.md` (headed "Status: ALL ERRORS
  FIXED", 2026-02-15) found four of its six items still unfixed, including a
  McCormick relaxation count that was wrong in both the report and the
  manuscript (`mccormick.py` defines 28 `relax_*` functions). All are fixed and
  the report's header now records what it actually asserted versus verified.

- **All 62 documentation notebooks re-executed** (`docs`). Their committed
  outputs dated from 2026-04-25 and `docs/_config.yml` has
  `execute_notebooks: "off"`, so nothing had re-run them in three and a half
  months. All 62 execute cleanly. Across 372 paired objective/bound comparisons
  no objective moved by more than 1e-4 relative; the diff is dominated by
  wall-clock numbers. Three visible improvements: the "POUNCE LP returned an
  infeasible point labeled optimal" fallback no longer fires anywhere (it
  appeared six times across three notebooks), `tutorial_milp` now reports a real
  gap where it printed `Gap: None`, and the debugger's `iter_start` checkpoint
  now carries a root bound instead of `-inf`.

  The sweep also surfaced #981: `tutorial_dae`'s parameter-estimation cell had
  been running 493 s to report `feasible`, because collocation models got a dual
  bound of exactly 0.0 and the relative gap can never close. That cell was
  capped with an explicit `time_limit` as a stopgap; the cap and the note
  explaining it are gone now that #981 is fixed and the cell certifies. Its
  prose was also corrected —
  it still described `least_squares` as matching measurements to the nearest
  node, which stopped being true in #101.

- **`discopt._jax` is now `discopt._relax`** (`refactor`). The package was named
  for JAX when JAX built the relaxations. It no longer does: the 128 modules
  under it are numpy, and JAX does not enter `sys.modules` at any point during a
  solve. A package whose name describes none of its contents is a standing
  source of wrong conclusions — anyone grepping for JAX on the solve path found
  1818 import lines and could reasonably believe it was still there.

  `_relax` names what the modules actually are: McCormick/alphaBB envelopes,
  cutting planes, factorable reformulation, convexity detection, the DAG
  compiler and the relaxation compiler.

  The rewrite was restricted to the exact tokens `discopt._jax` and
  `discopt/_jax`, so identifiers that merely look similar (`t_jax_start`,
  `self._eval_jax`, `eval_jaxpr`, and the many `test_*_jax_free_*` names) are
  untouched. All 126 submodules import under the new name; `discopt._jax` now
  raises `ModuleNotFoundError` rather than resolving to a shim, so a stale
  reference fails loudly instead of silently working. A new
  `python/tests/test_relax_package_name.py` guards against reintroduction —
  every other branch still spells it `discopt._jax`, and a merge that brings one
  of those lines back would otherwise only surface on whichever test happened to
  touch that module.

### Fixed

- **`docs/notebooks/benchmark_dashboard.ipynb` crashed on a clean clone**
  (`docs`, #1049). `results/` is gitignored, so a fresh checkout has none, and
  the dashboard's third code cell built `pd.DataFrame([])` — a frame with *no
  columns* — then immediately indexed `df["status"]`, raising `KeyError`. Every
  other cell already degraded gracefully; this one line sat upstream of all of
  them, so `make notebooks` failed at 2 of 9 cells. Passing `columns=`
  explicitly yields an empty-but-typed frame: 9 of 9 cells now execute on an
  empty `results/`, and 9 of 9 on a populated one, still loading the same 5
  categories / 107 rows / four solvers as before.

- **The benchmark layer profile could not report a measured zero** (`fix`). Both
  producers of the Rust/JAX/Python time fractions —
  `benchmarks/runner.py` and `benchmarks/_subprocess_worker.py` — computed the
  share as `x / wall if x else None`, so a layer measured at exactly `0.0`
  became `None`. `layer_profiling_summary` filters `None` out, so
  `mean_jax_fraction` then came back `nan`, which reads as *"this was never
  instrumented"*.

  This inverted the instrument on the one case it exists for. On the `global50`
  panel `jax_time_fraction` was `None` on **50 of 50** instances — not because
  the profile failed, but because JAX genuinely no longer runs on the solve path
  — and `rust_time_fraction` on 7 of 50 fast instances for the same reason. The
  field would have read identically if JAX had been running throughout.

  Fractions are now computed by a shared `metrics.time_fraction()` that branches
  on `is None`, so a measured `0.0` records as `0.0` and `None` is reserved for a
  solver that does not report the field at all. Verified end-to-end: on `main`
  the smoke suite now reports a JAX fraction up to 0.93, on the JAX-removal
  branch it reports 0.0 — two states the old encoding could not tell apart.

  Also adds the missing **`pounce_time_fraction`**. POUNCE is where the NLP cost
  went once it left JAX (78% of a `tspn08` solve per `discopt._timing`), and the
  benchmark record had no field for it, so the dominant layer was invisible. It
  reads `None` until the `_timing`/`pounce_time` work merges, then populates.
  `layer_profiling_summary` gains `n_profiled` so callers can distinguish
  "0.0 across 50 runs" from "0 runs reported it", and the generated report
  renders an unreported layer as `not reported` rather than `nan%`.

- **The POUNCE-native NLP path now requires — and verifies — a cross-thread-safe
  `NlProblem`** (`fix`, #932). #932 reported the pyo3 panic
  `_pounce::nl_problem::PyNlProblem is unsendable, but sent to another thread`
  and asked for one of two outcomes: pin the object to one thread, or establish
  that it is safe to send and drop the marker. **POUNCE took the second route** —
  pounce#477 ("Let one NlProblem serve a whole worker pool") removed the
  `unsendable` marker after establishing that `NlTnlp` is `Send` and that every
  `&self` method evaluates under the GIL, citing the same reasoning #932 did:
  `PanicException` derives from `BaseException`, so a cross-thread access slips
  past every `except Exception` in a host and surfaces as a wrong answer rather
  than an error, and the *drop* path tripped even for code that never used an
  instance cross-thread. There is therefore no discopt-side thread-affinity bug,
  and the model-level base cache — one `NlProblem` shared by every thread that
  solves a node — is correct as written.

  What changed here is the requirement being made explicit instead of assumed.
  POUNCE's version string cannot express it (pounce#477 landed inside an
  unreleased `0.9.0`, so a pre- and post-fix build are both "0.9.0"), so
  `nlp_native` now *measures* the guarantee once per process on the first base
  built — a real second thread touching the problem, catching `BaseException`
  because a pyo3 panic is one — and disables the native path with a warning
  naming pounce#477 when it does not hold, falling back to the JAX callback
  bridge rather than letting an uncatchable panic abort a solve. The stale
  "enable explicitly once PyNlProblem is made Send-safe" note in `solver.py` is
  corrected; `DISCOPT_NLP_NATIVE` stays default-OFF on its remaining grounds
  (neutral-to-modest speedup, MIQP-batch certification perturbation), which is a
  §5 graduation-panel decision rather than a bug fix.
  Tests: `test_932_native_base_thread_sharing.py`.

### Added

- **`docs/notebooks/tutorial_gbd.ipynb`** — a tutorial for Generalized Benders
  Decomposition (`docs`). `solve_gbd` had shipped with no notebook of its own;
  `tutorial_benders` covers only the classical linear-recourse case. The new
  notebook derives the Lagrangian cut, then runs the master/subproblem loop by
  hand on a model whose value function and multiplier are closed form
  (`v(y) = (3 - 2y₁ - y₂)₊²`, `μ = 2(3 - 2y₁ - y₂)₊`), so the mechanics are
  visible without a solver in the loop — it converges in two iterations, LB
  4 → 5 against UB 9 → 5, and `solve_gbd` reproduces the same optimum. A
  capacity-expansion model with convex-quadratic congestion cost then shows the
  three entry points (`solve_gbd`, `solve_benders` dispatch, and
  `Model.solve(decomposition="benders")`) and a GBD/OA/spatial-B&B comparison, all
  three agreeing on 20.8000. Covers the dominance hierarchy `z_OA ≥ z_GBD ≥ z_LP`
  (Grossmann 2002), the convexity requirement for a rigorous bound, and the #946
  degenerate-recourse failure mode with its integer L-shaped fallback (Laporte &
  Louveaux 1993). New BibTeX entries: `Grossmann2002`, `Laporte1993`.

- **Anytime dual bound: root seeding + one unified report** (`fix`, #933).
  27% of a 200-instance MINLPLib sweep reported **no dual bound at all** at
  `time_limit=8`, for two architectural reasons #933 measured: (a) the root
  relaxation bound proved during setup was never installed into the tree, so
  `global_lower_bound` stayed `-inf` until the first fully-processed batch; and
  (b) the reported bound was re-derived independently in five solve exit paths,
  four of which had no recovery when the tree bound was unusable — including
  silently discarding a perfectly *valid* finite tree bound on every
  no-incumbent limit exit by conflating "the exit is not certified" with "the
  tree bound is invalid".

  Part (a): `TreeManager::seed_root_bound` (new PyO3 entry point) floors node
  0's `local_lower_bound` — and permanently the reported global bound — at a
  root-box bound proved by the *same trusted engine* that bounds the path's
  nodes (the spatial path's McCormick root probe behind the #930 box-equality
  gate; the MILP path's structured-node root LP; the #781 HiGHS root-cut bound
  is deliberately not seeded). Children inherit the floor, so the dual bound is
  anytime and monotone by construction. The native spatial kernel gets the
  kernel-side mirror of the #844 policy: its deadline is shortened by the
  root-fallback reserve, reclaimed once (`bound_time_extension`) the moment its
  own bound is finite, so only a bound-less kernel forfeits the slice — which
  the caller then spends on the rigorous root-relaxation fallback. Seeding and
  the kernel reserve are **bound-changing** and gated by
  `DISCOPT_ROOT_BOUND_SEED` — graduated **default ON** through the Regime-2
  panel (`discopt_benchmarks/scripts/issue933_seed_graduation_panel.py`,
  66 in-repo instances at TL=8, paired OFF/ON: 31 oracle checks with 0
  crossings, 0 certification regressions, 0 objective drift; bound coverage
  61→62, ON tighter on 6 / looser on 0 paired bounds, one
  feasible→certified-optimal upgrade, wall mean −0.55 s; raw log in
  `discopt_benchmarks/results/issue933/`). `=0` opts out and restores the
  legacy unseeded tree.

  Part (b) (unconditional, reporting-only): `_finalize_reported_bound` is the
  one chokepoint for an uncertified exit's reported bound — taint rule applied
  once (valid+finite+sub-sentinel at the 1e19 threshold, closing the #930
  `np.isfinite(1e20)` hole for every path), independent-root-bound fallback
  applied once (root LP / untainted root-batch snapshot; tightest wins), the
  `bound <= incumbent` certificate invariant enforced, sense mapped once. The
  NLP-BB/MILP-BB/MIQP-BB paths now capture the taint flag *before* the
  exit-status logic overwrites it, so a valid tree bound survives no-incumbent
  time/node-limit exits, and the MILP path reports its live frontier bound
  instead of the stale root LP value on budget-limited exits.

- **Deterministic work budgets for the root primal heuristics** (`fix`, #912).
  The search tree was a function of *machine speed*: the root
  `integer_local_search` bounded its own extent with a wall clock
  (`time_budget = min(5.0, 0.15·time_limit)`), its descent routinely never
  converges, so the incumbent it handed the tree — and therefore `node_count` —
  depended on how fast the box was. #912 measured `gear2` closing in 3 nodes at a
  5 s budget and 91 at 3 s, with the default sitting exactly on that cliff. This
  invalidates the repo's bound-neutral verification regime at the root: "node
  counts exactly unchanged" is only meaningful for a function of the input.

  New `discopt._work_budget.WorkBudget` counts *operations* instead of seconds,
  per kind: constraint/objective evaluations and continuous-repair sub-NLP
  solves, each with its own cap (`SolverTuning.ils_eval_budget` /
  `ils_solve_budget`, `DISCOPT_ILS_EVAL_BUDGET` / `DISCOPT_ILS_SOLVE_BUDGET`,
  defaults 20 000 / 128; both `0` restores the legacy wall gate). Two counters
  rather than one converted currency because the conversion was tried first and
  measurably failed — a sub-NLP costs 2 933-77 964 evaluations depending on the
  instance, and at the geomean `nvs09` regressed 5 -> 29 nodes while `syn05hfsg`
  got 3x its legacy wall time. The clock stays only as a **backstop**: the
  caller's solve deadline is passed down so `time_limit` is still honoured, and
  `WorkBudget.stopped_on` records whether a search was decided by work
  (reproducible) or by the clock (not).

  The other three extent gates in that layer follow the same conversion:
  `integer_box_search` (cell enumeration), `one_hot_swap_search` (swap descent)
  and `local_branching` — the last being the purest form of the bug in the repo,
  since it predicted a round's cost as `C(n, r) x measured_mean_subnlp_seconds`
  against `deadline - now`, making the enumeration radius a ratio of two machine
  measurements. Each takes a share of the ILS budget matching the wall slice it
  used to get (0.8 / 0.2 / 0.4); handing all four the ILS number was measured
  interleaved at 1.38x wall on syn05hfsg and 1.18x on fac2 for identical node
  counts, and did not ship.

  A **global deterministic work clock** for the remaining ~20 wall budgets
  (OBBT, nonlinear bound tightening, root cuts, PSD separation, convexity
  classification, …) was built twice and **falsified twice**, and the second
  result is the load-bearing one. Charging the four primitives at their proper
  boundaries — the NLP *backend* rather than one call site, which profiling fac2
  showed was seeing 5 of its 80 solves — lifted coverage only from 0.13 to 0.19
  of wall (fac2: 1.59 deterministic seconds against 20 s). The arithmetic says
  why: fac2's NLP solves cost ~86 ms each against a 15 ms nominal price, drawn
  from a 1.9-104 ms distribution, so **no fixed pricing can track wall time when
  the per-operation cost varies 55x across instances** — even with perfect
  coverage. A seconds-valued budget therefore cannot be re-denominated in
  deterministic units without being re-tuned, and each remaining gate needs its
  own natural unit, its own calibration and (for the bound-changing ones) its own
  differential-bound panel. Both attempts reverted; measurements in the
  calibration doc §9. The gates are enumerated and ratcheted by
  `python/tests/test_912_wall_budget_inventory.py`, which fails on any new
  unrecorded one.

  #912 is closed **not planned** for those 20: after the conversion the
  clock-scale panel is 18 in-scope comparisons with 0 mismatches, and no residual
  gate was ever observed moving a tree. That evidence is bounded by corpus
  coverage — these budgets bind mainly on large models and the in-repo corpus is
  66 small ones — so the trigger to revisit is a large-instance panel showing one
  of them move a tree inside its `time_limit`. See the calibration doc §11.

  Measured on the in-repo corpus (`item912_clock_determinism_probe.py`): under
  the old gate 7 of the 22 ILS-firing instances had their extent cut by the clock
  (nvs09, ex1224, st_e29, ex1225, tspn05, syn05hfsg, fac2) — the gear2 mechanism,
  in-repo — and two returned different node counts across two identical sweeps on
  the same machine. With the fix, clock-scale panel at `time_limit=60`:
  **18 in-scope comparisons, 0 mismatches** at 1x vs 2x (the 4 out-of-scope rows
  are whole-solve budget starvation, reported with their numbers). Flag ON vs OFF:
  **88 field comparisons over 22 instances, 0 differences** in status, node count,
  objective and bound, at +1.6 % total wall. See
  `docs/dev/work-budget-calibration-2026-08-01.md`.

- **Perspective terms in the convex-kernel producer** (`feat`, #865, inside the
  default-off `DISCOPT_CONVEX_KERNEL` path). Hull-reformulated (`*hfsg`) models
  write their disjunctive nonlinearities as the perspective `s·f(a/s)` with the
  smoothed indicator `s = 0.001 + 0.999·y` — e.g. `syn05hfsg`'s
  `(x2/ε − log(x0/ε + 1))·ε ≤ 0`. Syntactically that is a product of two
  non-constant subexpressions, so the gate rejected the whole family as a
  "bilinear product"; mathematically the perspective of a convex `f` is *jointly
  convex* in `(a, s)` on `s > 0`, so admitting it **recognises convexity the
  syntactic gate missed rather than loosening the gate**. `_decompose` now
  recognises the shape, lifts `s·h(·/s)` to affine terms plus perspective terms
  (an algebraic identity), and `CompositeTerm` carries an optional affine `scale`
  whose value/gradient feed the existing OA-tangent machinery unchanged
  (`∂/∂a = coeff·f'(t)`, `∂/∂s = coeff·(f(t) − t·f'(t))`, `t = a/s`).

  Three hard gates gate admission, each a refusal rather than an approximation:
  the existing `sign(coeff)·curvature(func) ≥ 0` curvature rule; `s > 0` **proven
  by interval arithmetic over the variable box** (the convexity precondition —
  the smoothing floor is exactly what makes it hold); and `a/s` inside `func`'s
  domain over the box. A genuine bilinear product, a mismatched denominator, and
  a scale that touches 0 all still fall back to the (always-correct) default path.

  Measured: `syn05hfsg` goes from *declined* to **certified optimal 837.7324009
  in 2 nodes / 0.00 s**, matching the BARON reference and the value the
  already-trusted path gets on its sibling `syn05m`. Verified over the box —
  marshaled rows equal the pristine model's pointwise (worst relative error
  1.0e-15, so the lift is exact) and every routed row satisfies the midpoint
  convexity inequality (worst violation 0.0). Bound-neutral for everything routed
  before: `syn05m` and `cvxnonsep_psig40r` marshal and solve identically
  (node counts 3→3, 1→1; objectives bit-identical). Corpus-wide over the 147
  in-repo `.nl` instances the only routing change is `syn05hfsg` being admitted;
  nothing previously routed was lost.

- **Quadratic inner function (`** 2` → `sqr`) for the convex kernel** (`feat`,
  #879, same default-off `DISCOPT_CONVEX_KERNEL` path). `clay*hfsg`'s hull rows are
  `ε·((x/ε)² − c·x/ε + …)`, i.e. the quadratic perspective `x²/ε`
  (quadratic-over-linear, jointly convex on `ε > 0`), so they declined only because
  `_FUNC`/`ConvexFunc` had no `sqr` entry. Adds `ConvexFunc::Sqr` and `_pow_as_sqr`,
  which composes with the perspective machinery unchanged — a plain `x² ≤ c` row is
  routable too. **Only the exponent 2 is admitted**; every other power (odd,
  fractional, negative, or variable) is nonconvex, domain-restricted, or signomial,
  and keeps falling back, as does a non-affine base such as `(log x)²`.

  This class was withdrawn once (evidence recorded in #879) on the reading that its
  `a²/s` tangents produced an invalid (too-tight) relaxation. **That reading is falsified** — see
  the *Fixed* entry below. Re-admitted here together with the three guards that let
  it certify: the dominated-column bound, a per-node relaxation size cap, and a cold
  retry of a numerically broken warm re-optimize.

  Measured: `clay0303hfsg` goes from *declined* to **certified optimal
  `26669.1096` in 211 nodes** end-to-end through `Model.solve()` (39.2 s on an idle
  machine, single run — the node count is the deterministic figure), matching
  its MINLPLib reference (`26669.10955143`, now recorded in
  `python/tests/data/known_optima.toml`) and incumbent-verified against the pristine
  model. Bound-neutral for everything routed before: `syn05m` (3 nodes), `syn05hfsg`
  (2 nodes) and `cvxnonsep_psig40r` (1 node) are bit-identical in status, objective
  and node count. Over the 149 in-repo `.nl` instances `clay0303hfsg` is the only
  routing change.

- **Dominated-cost-column upper bound for the convex kernel** (`feat`, #871/#879,
  default-ON inside the default-off kernel, opt out with
  `DISCOPT_CVX_DOMINATED_COLS=0`). FBBT cannot close a column the constraints only
  bound from *below*; `clay0303hfsg` has six (its fixed-charge cost variables
  `x81..x86`, objective coefficients 300/240/100/…), and an infinite `ub` is what
  makes the node LP break down and the Neumaier–Shcherbina safe bound decline.
  `tighten_dominated_columns` gives such a column the finite bound
  `U_j = max(lo_j, max_i (maxact_rest_i − rhs_i)/(−a_ij))`.

  This is an **optimality** argument, not FBBT: it qualifies a column only when its
  minimized-objective coefficient is `> 0`, it appears in no equality and no
  nonlinear row, and every `≤` row containing it has `a_ij < 0`. Lowering `x_j` to
  `U_j` from any feasible point then keeps every row satisfied and strictly lowers
  the objective, so the node's optimal *value* is unchanged and the dual bound stays
  valid — but unlike FBBT the box no longer contains every feasible point, which is
  why it keeps its own switch. Measured: turning it off takes `clay0303hfsg` from
  `optimal` back to `exhausted`, and it is a bit-identical no-op on every other
  routed instance.

### Changed

- **CI no longer runs a nightly, and the three failure reporters can now reach
  GitHub** (`ci`). Two coupled corrections to `23fff2a6`:
  1. **The nightly schedule is removed.** A daily ~2 h runner job against a SHA
     that has usually not moved is not worth the CI minutes — the same judgement
     `143bd1e9` made on 2026-05-28 when it deleted the previous nightly
     ("duplicate work and the source of false-alarm emails"). The lane survives
     as `python-correctness-slow`, `workflow_dispatch`-only. **Stated cost:** its
     153 `slow`+`correctness` tests now have no continuous watch; running them is
     a deliberate act before a release or after a change to the certificate path.
     Two tests in `test_ci_changes_gate.py` pin the decision so a third re-add of
     a `schedule:` trigger is a red check rather than a silent line.
  2. **All three `report-failure` jobs died on their first `gh` call.** They skip
     `actions/checkout` by design, so `gh` — which resolves the repo from the git
     remote — exited `fatal: not a git repository`. The three reporters titled
     "repair three signals that had stopped signalling" had therefore never
     signalled: the `ci-signal` label does not exist and no issue was ever filed.
     A real solver defect (#977) sat unrecorded for two days behind a red nightly
     because of it. Fixed with `GH_REPO: ${{ github.repository }}`, which needs no
     checkout. The `ci.yml` reporter also loses its now-unreachable
     `github.event_name == 'schedule'` gate.

- **The #843 QUBO/Ising local-search primal is now default-ON** (`perf`, #843,
  graduating the #846 seed; opt out with `DISCOPT_QUBO_PRIMAL=0`). An
  unconstrained all-binary quadratic model (the `chimera_k64ising` /Max-Cut
  structure) used to return **no incumbent**; the greedy-1opt + tabu seed now
  fires by default and lands a sound one. Graduated on the §5 differential
  panel (`docs/dev/data/issue843-qubo-primal-graduation.md`): structural
  no-fire proven on all 67 vendored instances, byte-identical ON-vs-OFF on the
  fast corpus subset, brute-force-exact on small QUBOs, and strictly better on
  every structure-carrying case (generated chimera-topology Ising: C8 512-var
  none→846, C12 1152-var none→1770; 0 soundness violations). At graduation the
  heuristic moved to the JAX-free `discopt/qubo_primal.py` (structural gate +
  MIQP classification gate + the `extract_qp_data` ladder instead of the JAX
  Hessian), so the default-ON gate keeps the pure LP/MILP cold-start path
  JAX-free; a linear objective is now explicitly left to the exact simplex
  MILP path and a degree>2 objective is refused (the #846 code did not enforce
  the degree cap its docstring claimed). The in-pass deadline poll (every 256
  tabu iterations) bounds the seed's cost on any budget.

- **`gap_certified` now requires BOTH ends of a gap** (`fix`, #875). A limit exit
  with a valid dual bound but *no incumbent* used to report
  `status="time_limit", objective=None, gap=None, gap_certified=True` — a certified
  gap where no gap was ever formed. `SolveResult.__post_init__` already required a
  finite bound; it now also requires an objective, for every status except
  `infeasible` (whose certificate is not a gap). The downgrade is True → False only,
  so it cannot manufacture a certificate, and the dual `bound` is left in place
  because a bound with no incumbent is still a valid bound.

### Fixed

- **Two CI signals that reported without measuring** (`ci`). Both were found while
  driving #960 to green, and both share a shape: a check that answers confidently
  from something other than the thing it claims to be testing.

  1. **The `changes` gate answered from a guessed diff on all three event
     arms.** It resolves a base commit and diffs against it; every arm had a
     path where the base is unavailable and the code substituted
     `HEAD~1..HEAD` — the tip commit's file list — instead of recognising that
     it did not know. When that guess lands on a docs-only commit the gate says
     `code=false` and every solver job below it reports `skipped`, which renders
     as *not red*. That is the #953 failure mode: a wrong `false` here is not a
     missing test, it is a green-looking wall of nothing.

     * `workflow_dispatch`: `github.event.before` exists only on `push`, so it
       expands to the empty string, the first `git diff` fails, and the fallback
       fires. Dispatching CI on #960, whose tip touched `CHANGELOG.md` and
       `docs/dev/data/claim-baseline.jsonl`, produced `code=false` and left
       Rust, `Python fast`, `Python claim-boundary`, `Python correctness` and
       AMP all `skipped` — nine checks that executed nothing. Now `code=true`
       unconditionally: pressing the button means "run everything", and there is
       no base to diff against anyway.
     * `pull_request` — the trigger that fires on nearly every change here —
       used `${base:-HEAD~1}`, reachable two ways: the `git fetch` above it is
       `|| true`, so a fetch failure is silent, and the `--depth=200` fetch
       installed a shallow boundary that hides the merge base of a branch forked
       further back than that. Either way a PR that changes the solver behind a
       docs-only tip commit skipped every solver job. The depth cap is gone (the
       checkout is already `fetch-depth: 0`) and an unresolvable base is now
       treated as uncertain.
     * `push`: an all-zero `before` (a branch's first push), a non-existent
       object (force-push, shallow clone), or an empty one is likewise the
       *uncertainty* case the job's own comment already promised to resolve as
       `true`.

     New `python/tests/test_ci_changes_gate.py` extracts the gate's real shell
     script out of `ci.yml` — not a copy, so it cannot drift — renders the
     `${{ github.* }}` expressions, and runs it against throwaway git repos, one
     case per event type. 12 tests; 6 fail on the pre-change workflow (one per
     defective arm plus the four `push` base shapes) and the 6 pinning behaviour
     that must not change (docs-only PRs and pushes still skip, a code file
     runs, `schedule` still skips the PR matrix, a resolvable merge base is still
     used in preference to the tip) pass both ways. `pyyaml` moves into the `dev`
     extra so that file is a skip rather than a collection error where it is
     absent.

  2. **Two `ex1252` quality bars measured the runner, not the relaxation.**
     `compute_disjunctive_config_bound` stops on whichever of `max_leaf_solves`
     and `deadline` comes first, and reported no indication of which. The leaf
     budget is reproducible; the clock is not. The nightly lane read 33498
     (42/120 leaves) and 31567 (32/48) on a runner ~3x slower than the reference
     machine and failed both bars as if the bound had regressed. It had not: at
     the full budget the bound is **bit-identical** across the #957 boundary —
     37945.427865923564 at 48 leaves and 63080.286987442756 at 120, matching the
     values the tests' own docstrings record, with the same leaf and prune counts
     in both arms.

     `DisjunctiveConfigResult` gains `stopped_on` (`"budget"` / `"deadline"` /
     `"exhausted"`), mirroring `WorkBudget.stopped_on` from #912 — the same
     distinction between a search decided by work and one decided by the clock.
     The two bars now assert `stopped_on != "deadline"` *before* the bound
     comparison, so a slow machine and a bound regression produce different
     failures with different instructions, and the clock-bound message says
     explicitly not to lower the bar. Deadlines are re-sized as backstops at ~2x
     the measured runner rate (0.175 leaf solves/s → 600 s for 48 leaves, 1500 s
     for 120), and the nightly lane's `--timeout` goes 900 s → 1800 s so the
     harness timeout is never what decides a quality bar. The 120-minute job
     timeout remains the backstop against a hang.

- **Outward rounding no longer turns an exact zero into a subnormal** (`fix`, #957).
  `interval.py`'s `_round_down`/`_round_up` are `np.nextafter(x, ∓inf)`, and
  `nextafter(0.0, ±inf)` is `±5e-324`. At every other magnitude "one ULP" is a
  negligible *relative* widening; at zero it crosses into the subnormal range and
  manufactures a coefficient ~300 orders of magnitude below everything else in
  the model. Measured on the in-repo corpus, **384 of 730 relaxation LPs carried
  such a value**, and in 67 of them the coefficient-spread guard at
  `milp_relaxation.py:548` — `nz.max() / nz.min() > TRIGGER` — *overflowed to
  `inf`* while making its decision (with a `RuntimeWarning` as the tell), so
  equilibration fired unconditionally regardless of how benign the matrix was.

  **The obvious fix — leave every exact zero alone — is unsound, and was not
  taken.** The nudge at zero is load-bearing wherever the producing operation can
  underflow: `fl(exp(-800))` is `0.0` while the exact value is `3.6e-348`, so a
  blanket special-case would give `exp` an upper endpoint *below* its own image.
  What ships instead is an opt-in pair, `_round_down_exact0` / `_round_up_exact0`,
  applied only where `fl(result) == 0 ⟹ result == 0` is provable: `+`, `-` and
  `width` (every double is a multiple of `2**-1074`, so a float sum is zero only
  when the exact sum is — fuzz-checked against `longdouble` over 14 268 cancelling
  pairs), `abs`, `sqrt`, `log`, the reciprocal, and `*` / `**2` behind an explicit
  no-underflow guard on the corner factors. The generic monotone wrapper keeps the
  unconditional helpers, so a future atom inherits the safe behaviour by default.

  Second, independent half: `_coefficient_spread_exceeds()` replaces the open-coded
  spread test at both conditioning seams. It uses the overflow-free cross-multiplied
  form (already applied at the false-infeasible seam by #732 Stage 1-B) *and* drops
  entries below the smallest normal double, so the guard measures the conditioning
  of the model rather than of an underflow artifact. Both halves were needed: the
  interval fix clears `A_ub` on 14 of the 15 affected instances, and `st_e11`'s
  subnormals — which come from a different producer — are neutralised by the floor
  (19 overflowing LPs → 0).

  Corpus panel (66 instances, 10 s budget, arms interleaved): **0 soundness
  violations** against the 16 oracle-checked instances, total node count identical
  (3298 → 3298), subnormal-carrying LPs 384/730 → 28/782, spread-test overflows
  67 → 0. Every status/bound/node difference the panel reported was on an instance
  sitting within ~1 s of the deadline; re-measured unloaded with the arms
  interleaved, the two decisive ones (`cvxnonsep_nsig30`, `st_e36`) are bit-identical
  between arms.

  Found while fixing the above: `psd_2x2_sufficient` had the same bug pointing the
  other way. It skipped its upward round when `fl(off**2) == 0.0`, which is *not*
  an exact zero when `off` is around `1e-200` — the exact `off**2` is ~1e-400, so
  a matrix with a (barely) negative determinant could pass the PSD test. The zero
  test now reads the *factors*, not the flushed product. `gershgorin_lambda_min`
  /`_max` gain the same treatment, so a linear function's all-zero Hessian bounds
  come back as exactly `0.0` instead of `∓5e-324` and no longer miss a boundary
  `λ_min ≥ 0` test.

  **Claim-boundary baseline regenerated, attributed against a `main` control.**
  This is a bound-changing change, so `docs/dev/data/claim-baseline.jsonl` moves —
  but `claim_differential`'s contract is that every changed instance be
  independently attributed, not merely re-recorded. A naive regeneration is
  *not* attributable here: the committed baseline was stamped at `605d29b` and
  its `root_lp_bound` column had gone stale, so regenerating on this branch
  showed 56 bound moves and looked like this PR had done all of them.

  Three-way measurement, with the control arm asserted to lack the marker
  (`_round_down_exact0` absent in the `main` tree, checked before generating):

  - **committed `605d29b` → `main` `d5f6eff6`** (62 instances): `SHAPE_MOVED=0`,
    `ROOT_LP_MOVED=52`. All 52 predate this branch, including every one that
    looked alarming — `nvs13` −4843.01 → −751.12, and `beuster`/`casctanks`/
    `st_miqp2`/`st_miqp3`/`st_miqp4` dropping to no recorded root bound. The
    *shape* column was never stale, which is why the gate — shape-only — has been
    passing on `main` throughout.
  - **`main` → this branch** (66 instances): `SHAPE_MOVED=7`, `ROOT_LP_MOVED=18`.
    That is this PR's actual footprint.

  The 7 shape movers are rows-only — column and integer-column counts unchanged
  everywhere, the signature of extra cuts rather than a different formulation —
  and they are the claim-boundary job's list instance for instance: `bchoco06`
  832→848, `bchoco07` 1081→1163, `bchoco08` 1604→1898, `fac2` 54→66, `tspn08`
  604→609, `tspn10` 935→940, `tspn12` 1340→1345. An independent two-arm probe in
  a single tree (OFF = the opt-in helpers rebound to the unconditional
  `_round_down`/`_round_up` in both modules plus the pre-#960 `psd_2x2_sufficient`
  at both its import sites) reproduces exactly that set, and its OFF arm
  reproduces the committed baseline shape for all 62 rows
  (`CONTROL_MATCHED_BASELINE=62 MISMATCHED=[]`).

  Of the 18 bound moves, 12 are last-digit (≤1e-10 relative: `bchoco06/07/08`,
  `hda`, `heatexch_gen1/2`, `nvs12`, `nvs13`, `nvs21`, `st_e36`, `st_miqp1`,
  `tspn05`). The 6 substantive ones are all tightenings that stay below their
  reference optimum — every one of these instances minimizes (`O0 0`), so a valid
  dual bound may rise but never past the optimum:

  | instance | `main` | this branch | reference optimum |
  | --- | --- | --- | --- |
  | `fac2` | none | 303 398.521 | 331 837 498.2 |
  | `tspn08` | none | 231.983 | 290.567 |
  | `tspn10` | none | 161.161 | 225.126 |
  | `tspn12` | none | 183.326 | 262.647 |
  | `chance` | 26.350 | 28.943 | 29.894 |
  | `nvs04` | −5e-322 | 0.0 | 0.72 |

  `nvs04` is the bug itself in the baseline: the recorded root bound *was* the
  subnormal artifact, and it is now an exact zero. Solving the relaxation MILP
  rather than the root LP tells the same story — `fac2` no usable bound →
  2 132 258.914, and `tspn08/10/12` go from **unbounded** to a finite valid bound
  (246.211 / 183.117 / 203.126), all below their optima, `UNSOUND=0`.

  The 52 pre-existing `root_lp_bound` drifts are carried in by this regeneration
  because the file is generated wholesale; they are recorded here as measured on
  `main`, not claimed as this PR's doing.
- **The MILP/MIQP B&B incumbents are verified against every declared row and
  bound before they are returned** (`fix`, #952). `_solve_miqp_bb`'s only
  feasibility gate was `_check_lp_solution_feasibility(A_eq_full, b_eq, x_full)`
  — an equality residual at `tol=1e-4`, 100x the declared `abs=1e-6`, with no
  inequality-row check, no bound check, and no verification of the point whose
  objective is returned as `objective` **and**, on `optimal`, as the dual `bound`.

  That gate was a **tautology** on the path that runs.
  `_pounce_qp_relaxation_nodes` solves only the structural columns and then
  *reconstructs* the slacks as `z = S⁺(b_eq − A_struct x_s)`, so
  `A_eq_full [x_s, z] == b_eq` holds to machine precision for **any** `x_s`: a
  violated inequality row comes back as a negative slack, and the gate never
  looked at slack bounds. Measured over the issue's 40-seed family: 212 gate
  invocations, worst equality residual **8.9e-16**, while every returned
  incumbent sat ~9e-9 outside a declared inequality row. Those excursions are
  inside `abs=1e-6`, so this was never a live false certificate — the defect is
  that *nothing bounded them*; their size was set by whatever the QP IPM
  converged to.

  Node points are now gated on the decomposed `A_ub`/`A_eq` rows plus the node's
  own box (`_matrix_solution_feasible`, the repo's single arbiter, at
  `abs=1e-6`), matching what the MILP path's `_solve_node_lp_pounce` already did;
  a snapped incumbent is verified before `tree.inject_incumbent`; and every
  incumbent leaving the function is verified against every declared row and the
  declared box (captured before FBBT), raising rather than silently repairing or
  downgrading the status — the same loud refusal as the Gurobi QCP path. The gate
  covers `feasible` as well as `optimal`: `objective` is a primal claim in both.
  `_check_lp_solution_feasibility` had no callers left and is **deleted**, which
  closes its unexplained 1e-4 rather than restating it.

  A survey of the five solve exit paths found the same omission on
  `_solve_milp_bb`, whose incumbent exit was structurally identical (round,
  unpack, return); it gets the same gate, since fixing only the reported path
  would be a single-instance fix of a per-path defect. `solve_model` (#779) and
  `_try_native_spatial_kernel` (#789) already verify. `_solve_nlp_bb` is left
  open in #954: its rows are nonlinear, so the check needs the evaluator rather
  than the matrix arbiter, with different tolerance semantics that #952 never
  measured. This is the primal-side twin of #933, which tracks the same per-path
  duplication on the dual bound.

  The MILP gate immediately refused
  `test_nn_equivalence::test_tree_ensemble_fixed_input`, and the producer was not
  the solve: the incumbent satisfies its equalities to **4.4e-16** and the
  *snapped* point misses one by **1.55e-6**, from per-coordinate snaps of at most
  3.9e-7 over a 5-term row. The C-3 call site's comment claimed the snap "cannot
  move a linear row by more than the integrality tol" — wrong, a row takes one
  snap per term — and `_round_incumbent_integers`'s `feasible` flag, documented
  as the caller's guard against exactly this, is vacuous at both B&B call sites
  because neither passes it an evaluator. Both now use the matrix arbiter as that
  checker and report the unrounded point when snapping would leave the rows; the
  unrounded point satisfies *both* declared tolerances, so this is a correction,
  not a tolerance concession.

  The MILP gate then refused the `vub=1e3`/`vub=1e6` arms of
  `test_benders_soundness`, and again the producer was upstream of the exit.
  `_pounce_snap_incumbent` fixes the integers and takes the POUNCE IPM's
  continuous completion, which honours the slack bounds standing in for
  inequality rows only to ~1e-8 *relative*; on `v <= 1e6*y` that is a **1e-2**
  absolute excursion. The point comes back exactly integral, so nothing
  downstream re-examines it — the tree took it as the incumbent and reported it
  `optimal`. Traced with a spy on the injection funnel: all 4 node-relaxation
  points were inside the rows, and the offending `[y=1.0, eta=-1.00000001e+06]`
  arrived through this funnel, not a node LP. `_solve_milp_bb`'s
  `_maybe_inject_snapped` now verifies the candidate against the same rows and
  node box the node solves are held to, which is the check the MIQP twin of that
  funnel already ran (`_node_point_feasible`). Declining costs nothing:
  injection is a heuristic accelerator, the subtree stays open, and a genuinely
  feasible point is re-found from a node relaxation.

  A side effect worth naming, and attributed by measurement rather than by
  assumption: `test_946_gbd_degenerate_multiplier`'s non-binary arm used to exit
  `iteration_limit` with bound -2.0, because the master promoted an incumbent
  whose integer snap had left its own rows and the optimality cut added there
  carried no usable `eta` information. It is the C-3 correction above — report
  the unrounded point when snapping leaves the rows — and not the funnel check,
  that changes this: on `origin/main`'s `solver.py` the arm still stalls, and on
  this branch with the funnel check reverted it already certifies. It now
  reaches `optimal` at bound -1.0000000149881925 against an optimum of -1, in 4
  recourse solves. That test pins both arms: the explanation on the uncertified
  exit (reached deterministically with `max_iterations=1`) and the newly
  certified full-budget outcome.

  Verified bound-neutral per CLAUDE.md §5 over a 106-instance panel (the 40-seed
  family plus every in-repo `minlplib_nl` instance), 49 of them through
  `_solve_miqp_bb`: **0 drifts** in status/objective/bound/node_count/
  gap_certified across the 88 self-terminating instances, and byte-identical
  worst violation (9.973171e-09) on both arms. The single apparent drift
  (`tls2`) was falsified as a wall-clock artifact — it dispatches to
  `_solve_nlp_bb`, which this change does not touch, and an interleaved A/B on a
  quiet machine returned bit-identical results (389 nodes, 3/3 rounds per arm).

- **The NLP-BB incumbent is verified against every declared row and bound before
  it is returned** (`fix`, #954). `_solve_nlp_bb` was the last of the five solve
  exit paths with nothing checking the point it returns (#779/#789 closed
  `solve_model` and `_try_native_spatial_kernel`; #952 closed `_solve_milp_bb` and
  `_solve_miqp_bb`). Its exit was the same three steps those two had — snap the
  integers, unpack, return — with no verification of the point whose objective is
  reported as `objective` and, on `optimal`, as the dual `bound` too.

  Two things kept this from being "apply the #952 gate here". Its rows are
  nonlinear, so the arbiter cannot be `_matrix_solution_feasible`; the new
  `_nonlinear_point_excess` applies the repo's nonlinear convention instead
  (`viol <= tol + rtol*term_scale` at `abs=1e-6`, `rtol=1e-9` — the same test
  `_jax.primal_heuristics._check_constraint_feasibility` applies whenever a primal
  heuristic accepts an incumbent), and returns the excess it measured so the
  refusal names a magnitude and the reported number cannot drift from the decision.
  And the terminal refine re-solve can *replace* the reported point after every
  gate the search ran, so the check is the last thing before the return. The rows
  judged are the ones the model declares — root cuts (#781) are appended to the
  model before the evaluator is compiled and are excluded — and the box is the
  declared one, captured before FBBT overwrites it.

  The rounding guard at this call site (#954 item 3) ran at
  `_round_incumbent_integers`'s default `feas_tol=1e-4`, 100x the declared
  `abs=1e-6`. It now takes the exit's own arbiter, so a snap can no longer be
  admitted at 1e-4 and then refused by the exit at 1e-6; a rejected snap keeps the
  unrounded incumbent, which is C-3's documented fallback.

  Entry experiment before the gate was written (CLAUDE.md §4), over a 106-item
  panel — a 40-seed convex-MINLP family plus every in-repo `minlplib_nl` instance
  driven through this path with `nlp_bb=True`: 100 entered `_solve_nlp_bb`, 69
  returned a point, 2638 comparisons; worst raw violation 9.36e-11 (`tls2`), worst
  tolerance that would be needed to admit any returned point 3.93e-14, and **0**
  instances a 1e-6 gate would newly refuse. As with #952 this was never a live
  false certificate — the defect is that nothing bounded the excursion, whose size
  was set by whatever the NLP backend converged to, and the exit would equally
  have returned 1e-2. Bound-neutral per CLAUDE.md §5: the gated arm reproduces the
  baseline's `node_count`, `objective`, status and `gap_certified` on every
  self-terminating instance; the 7 apparent drifts in the contended panel run were
  all on wall-truncated (`gap_certified=False`) searches and vanished on
  uncontended reruns of both arms.

- **Three CI signals that had stopped signalling** (`ci`). An audit of why #927
  (an unsound `ex1252` dual bound, asserted by a test in the tree) could sit open
  found that the lanes meant to catch it were all dark:

  1. **No lane ran `slow` + `correctness` — 153 tests, including every
     end-to-end certificate assertion.** `python-correctness` runs `not slow`;
     its comment said the rest was "the nightly `python-coverage` job's
     responsibility", but that job runs `-m "not slow and not correctness ..."`
     and `ci.yml` had no `schedule:` trigger at all, so there was no nightly. New
     `python-correctness-nightly` job (serial, `--timeout=900`, 06:20 UTC) runs
     exactly that set. `changes` now reports `code=false` on a schedule event so
     the nightly trigger does not re-run the whole PR matrix.
  2. **The weekly flag-graduation gate had been exiting 2 before gating
     anything since 2026-07-13.** The workflow passed a hardcoded
     `--flags root_fixpoint,node_reduce,...`; `node_reduce` was deprecated out of
     `GRADUATION_ARMS` in #581, so every scheduled run died on
     `unknown flag(s): ['node_reduce']` — four consecutive Mondays where the
     cert-neutrality guard proved nothing. The `--flags` argument is now omitted
     entirely so the gated set tracks the registry (7 arms, not the copy's 5),
     and the workflow gained a `pull_request` trigger on its own path so an edit
     to it is validated by the PR that makes it, not a week later.
  3. **The AMP integration suite had failed on every push to `main` since
     2026-07-27** — 40+ consecutive red runs, no tracking issue — on
     `test_amp_time_limit_with_incumbent_returns_feasible`. The solver contract
     is intact; the test was the broken part. It drove the timeout by *read
     ordinal* (`chain([0.0, 0.0], repeat(1.5))`, "the first two reads are before
     the deadline"), and `monkeypatch.setattr(amp_mod.time, ...)` patches the
     **global** `time` module, so a burst of ~26 reads inside
     `nonlinear_bound_tightening`'s budget polling consumed the pre-deadline
     values. The deadline then blew before any incumbent was stored and
     `solve_amp` returned through the "no feasible solution found" arm — so the
     assertion described a path the test no longer executed, and reported it as
     `assert 'time_limit' == 'feasible'`, which reads as a solver bug. The
     timeout is now driven by *state* (pre-deadline until an incumbent exists),
     which no read count can perturb, plus a callback counter so the test cannot
     pass while measuring nothing (CLAUDE.md §6).

  All three scheduled/main lanes now file-or-refresh a single `ci-signal`-labelled
  issue on failure. Each of these was red or absent for weeks; none of them
  reached anyone.

- **A clock seam for the primal-heuristic deadlines, ending a CI flake**
  (`test`, #950). `TestLocalBranchingBudget::test_deadline_expiring_mid_round_truncates`
  failed intermittently on the parallel lane as `assert 0 >= 2`. The mechanism is
  scheduling, not solver behaviour: `local_branching` stamps
  `slice_deadline = perf_counter() + submip_time_limit` *before* its first budget
  poll, and since #912 no sub-NLP may start past that deadline — so any stall
  longer than the test's 250 ms slice (an xdist worker descheduled on a loaded
  runner) correctly retires the budget before sub-NLP #1, and the test's
  wall-clock-dependent assertion could not tell that apart from broken truncation
  logic. Reproduced deterministically by injecting a 0.30 s stall and changing
  nothing else: `calls` 2 → 0.

  `primal_heuristics._now()` is now the module's single clock read — every
  heuristic's deadline stamp and poll goes through it, and every `WorkBudget`
  built there is handed it via the new `WorkBudget(clock=...)` parameter (default
  `time.perf_counter`; production passes nothing else). The test drives the
  deadline from a clock the backend advances, so it pins the truncation
  *schedule* — radius 0 whole, radius 1 cut after its first sub-NLP — as an exact
  count rather than racing the machine. Verified by re-running the old and new
  test bodies under a 0.5 s injected stall: old `calls=0` (the reported failure),
  new `calls=2` with and without the stall; with the injected clock frozen the
  enumeration runs all `C(3,1)=3` flips (`calls=4`), which is what proves the
  seam — and not something else — is what fires the gate. `submip_time_limit`
  was **not** widened: that would have made the race rarer without removing it,
  and the budget edge is the test's subject. Production behaviour is unchanged;
  the #912 wall-budget inventory scanner was taught to see through the seam so a
  new gate cannot leave the ratchet by routing through `_now()`.

- **A non-zero `Constraint.rhs` was a silent wrong answer through the public API**
  (`fix(correctness)`, #909). `Constraint` is exported in
  `discopt.modeling.__all__`, and `m.subject_to(Constraint(w, ">=", 5.0))` solved
  to `w = 0` while the equivalent `m.subject_to(w >= 5.0)` solved to `w = 5`. The
  cause is a split in the tree over what an unnormalized row means: **26 modules
  read `Constraint.body` and never read `.rhs`** — the entire relaxation/branching
  stack, whose seam is `_relax/dag_compiler.compile_constraint` — while
  `validation/feasibility` computes `signed = body - rhs`. The row was therefore
  *solved* as `body sense 0` but *verified* as `body - rhs sense 0`, so the solver
  returned a point its own verifier called feasible and the user called wrong.

  The fix **refuses loudly** rather than teaching the solve path to honour `rhs`
  (CLAUDE.md §3). Threading it through would mean correcting all 26 modules, each
  of which encodes the `body sense 0` form structurally rather than
  arithmetically, and a partial job is strictly *worse* than the status quo: today
  the relaxation stack is uniformly rhs-blind, so its McCormick envelope relaxes
  the same row the verifier checks; half-honoured, the envelope would be built for
  a *different* row than the one verified — a soundness hazard replacing a
  wrong-answer hazard. The refusal fires at `subject_to` (both the scalar and the
  list arm, so the error lands on the offending line) and at `Model.validate` (so
  a direct `_constraints.append` cannot slip past, since `solve` always
  validates), and the message names both rewrites. Array `rhs` is tested with
  `np.any`, not `float()`, which would raise a confusing `TypeError` on a vector
  row.

  Entry experiment (CLAUDE.md §4) established that refusing breaks nothing:
  **66 models / 3,705 executed rhs comparisons / 0 violations**, with a planted
  control arm proving the probe can see a non-zero `rhs`; a dynamic arm over the
  suite found 58 non-zero constructions, **all from test fixtures — zero
  production producers**.

  `Model.validate` gains `for_solve=True`. Writers that represent a row faithfully
  rather than solving it pass `False`: **`.nl`** (folds the constant into the
  r-section bound) and **GAMS** (emits `rhs` verbatim) export such a row correctly
  and must not be refused. **`.lp` and `.mps` keep the refusal** — and this
  corrects issue #909's own text, which listed them as honouring `rhs`: measured,
  both rebuild the right-hand side from the *body* alone, so `Constraint(w, ">=",
  5.0)` emitted `c0: w >= 0` (LP) and an empty `RHS` section (MPS). For those two
  the refusal converts a silently wrong export into a loud error.

- **The convex kernel's `clay0303hfsg` "false optimum" was a false CERTIFICATE, not
  an invalid relaxation** (`fix(correctness)`, #879). #879 recorded three
  mutually-inconsistent `optimal` results on `clay0303hfsg` (28351.42 / 36397.83 /
  55092.52), each strictly worse than a point the default path attains, and read
  them as a dual bound sitting *above* the true optimum — an invalid, too-tight
  `a²/s` relaxation. Re-measured with the #871 certificate fix in place, **that
  hypothesis is falsified and is retracted here**:

  * every one of those numbers is an **incumbent**, published as certified because
    the tree had silently discarded a `numerical` node and then let `bound` fall
    back to the incumbent's own objective. `28351.41943619983` is reproduced exactly
    as the incumbent of an *uncertified* run;
  * the relaxation is not too tight anywhere. `clay0303hfsg`'s root safe bound is
    `0.0` at every separation setting (0/1/2/4/12) against an optimum of `26669.11`
    — valid, and in fact trivially weak, the opposite failure. Pinned by
    `test_clay0303hfsg_root_relaxation_is_sound_not_too_tight`.

  What actually blocked certification was the node LP breaking down (`numerical`) on
  12 of 453 nodes, correctly poisoning the certificate. Three causes, each fixed and
  each measured to be necessary — removing any one alone takes the instance back to
  `exhausted`: the six infinite structural upper bounds (dominated-column bound,
  above); an unbounded per-node OA tangent pool (`appended_row_cap`, `max(8·n, 500)`
  — one node reached 307 OA rounds / 2042 tangents on 99 columns before the
  factorization broke); and a warm re-optimize whose carried basis, extended once per
  appended row across the whole OA chain, is exactly what is in doubt after a
  breakdown (now re-solved once **cold**, mirroring the LP layer's own
  `dense_retry`). All three are refusals or robust re-solves — a capped node returns
  a valid, merely weaker bound, and a vertex reached without OA convergence still
  violates a nonlinear row so it cannot be mistaken for an incumbent.

  The methodological lesson from #879 stands and is now enforced: exactness and
  convexity of the marshaled rows both **passed** while the false certificate was
  live, so they are not sufficient to admit a term class. A routed instance's
  certified objective must be checked against a known optimum —
  `test_clay0303hfsg_certifies_against_its_known_optimum` does exactly that, against
  the shared `known_optima.toml` registry.

- **Root setup no longer scales with `n_vars × n_constraints`, and no longer runs
  unbudgeted** (`fix(performance)`, #875, successor to #863/#868). After #868,
  `watercontamination0202` (106,711 vars / 107,209 rows) returned instead of hanging
  but still took 579 s against a 30 s `time_limit` with `nodes=0`. Two distinct
  defects, both entirely before the first branch-and-bound node:
  - *Cost.* `_fix_single_var_equalities` was `O(n_constraints × n_vars)` — the affine
    linearizer it calls allocated and zeroed a dense `n_vars` array per constraint,
    and the caller then walked all `n_vars` entries in Python to find the single
    nonzero — for bodies with **one leaf each**. That was ~460 s of the 579 s (23 of
    29 stack samples). Adds `_linearize_affine_expr_sparse` as the core, with the
    dense `_linearize_affine_expr` as a view of it, and routes every per-constraint
    scan through the sparse form (`_fix_single_var_equalities`, the one-hot group
    scan, the monomial-factor fallback, the affine bound helpers). A new
    `_any_linear_constraint_form` short-circuits the RLT-applicability probe, which
    previously built and kept one dense row vector per constraint — 91 GB on that
    instance — to evaluate a boolean. Measured on a synthetic probe at a fixed
    constraint count: 0.85 s → 0.001 s at `n_vars=32,000`, and flat in `n_vars`
    (18.8× → 1.0× across a 16× variable increase) instead of exactly linear.
  - *Budget.* `tighten_nonlinear_bounds` (80.9 s over three root calls) had no
    `deadline` parameter at all; it now takes one and polls at three granularities —
    between rounds, between rules, and inside a rule's constraint scan — because a
    single rule's sweep over 107k rows already exceeds a tight budget (#868's
    `probing` lesson: a poll at the wrong granularity is not a poll). Rules declare
    `row_scan_is_anytime`; the default is `False`, so a rule whose conclusion rests
    on a row being *absent* (`PeriodicVariableBoundRule`) is skipped whole rather
    than truncated. The convexity classifier's budget is a fraction of `time_limit`
    recomputed per *model object*, so a reformulation restarted it and the fractions
    added up (14.7 s over two runs); it is now additionally clamped to the absolute
    `model._solve_deadline`. Every early exit does strictly less work — a looser box,
    fewer rules, `convexity-unknown` routing to sound spatial branch-and-bound —
    never a wrong one.
- **The QCP probe extractor's Hessian may be sparse** (`fix`, #875).
  `_extract_quadratic_coefficients_from_values` still swept all `O(n²)` variable
  pairs into a dense `(n, n)` array, per constraint — the one extractor #863/#868
  left dense. It now restricts off-diagonal probing to the evaluator's support (free:
  the `O(n)` diagonal probes already identify it) and materialises through
  `_materialise_Q`, matching the QP path. `_quadratic_row_has_terms` and the Gurobi
  QCP entry point are made sparse-aware in step, so a sparse `Q` cannot reach a
  consumer as the 0-d object array `np.asarray` silently produces.
- **Two false-certificate paths in the convex kernel tree** (`fix(correctness)`,
  #871). Both are latent on today's default path (the kernel is default-off and
  `try_convex_solve` seeds no incumbent), and both are removed.

  1. **A silently discarded subtree could still certify.** `solve_tree` skips any
     node whose LP does not return `Optimal`. For a *proven-infeasible* node that
     is a legitimate fathom; for `numerical` / `unbounded` / iteration-limit the
     subtree is simply never explored — yet the tree upgraded `Exhausted →
     Optimal` on the drained frontier, or exited `Optimal` on a closed frontier
     gap. The reported `bound` then fell back to the **incumbent's own objective**
     (reading as a closed gap) and the incumbent was clamped against an infinite
     dual to `±inf`. An uncertified drop now poisons the certificate: neither
     `Optimal` exit can fire, the bound reports `±inf` ("no bound"), and the
     incumbent is clamped only against a *finite* dual.

  2. **A seeded incumbent was certified as the optimum on a MINIMIZATION.** The
     root node's trivial dual bound was written `sense * INFINITY`, which is `−∞`
     for a min — the *best* value in the loop's "maximize `sense·bound`"
     convention — so the root looked already fathomed against any seeded incumbent
     and the gap check fired on node 0. Measured: seeding `9.0` on a spec whose
     true optimum is `2.5` returned `Optimal, bound=9, nodes=0`. Maximization was
     correct by accident. The trivial bound is `+∞` in the convention for both
     senses.

  The guards are exact: `syn05hfsg` (2 nodes), `syn05m` (3 nodes) and
  `cvxnonsep_psig40r` (1 node) are bit-identical, statuses and objectives
  unchanged.


## [0.7.0] - 2026-07-24

### Added

- **SGO integer signomial MINLPs + exact single-negative-monomial transform**
  (`feat`, #741 Task 2, inside the default-off `DISCOPT_SGO` path). The signomial
  global optimizer now admits the `cvxnonsep_nsig*` family — positive-bounded
  **integer** variables — via integer spatial branching that wraps the same
  continuous node relaxation (which relaxes integers to the continuous log-box,
  so every node bound stays a valid lower bound on the integer optimum). Adds:
  certified integer bound rounding (an empty enclosed-integer range prunes a node
  as integer-infeasible), most-fractional integer branch selection with an
  integer-domain-split fallback, and integer-feasible incumbent recovery (fix
  each integer to an enclosed integer, solve the continuous remainder, and
  verify every true constraint — so a reported incumbent is genuinely integer-
  feasible). A fully pruned integer tree yields a rigorous `status="infeasible"`
  certificate. Enabling this required the **exact convex reformulation of
  single-negative-monomial constraint rows** (issue #741 Task 1 lever 2 / the
  Lundell–Westerlund single-sign power transform): a row `Pplus(u) − c·exp(a·u) ≤
  0` with one negative monomial is exactly convex-representable as the posynomial
  `Σ exp(log_cₖ − log c + (bₖ − a)·u) ≤ 1` (identical feasible set — the divisor
  is positive), so that row's node relaxation becomes *exact* instead of the
  loose DC secant. Measured: `cvxnonsep_nsig30` (15 continuous + 15 integer vars)
  is admitted and its integer-feasible incumbent reaches the known optimum
  130.6287 with a sound dual bound (full certification of the 30-var box is not
  in-budget — the same wide-box certification frontier as ex7_2_3); small
  integer MINLPs and box-only integer programs certify to their brute-force
  optima in a handful of nodes. The exact transform also makes the Task-1 4-var
  probe certify at the root (0 branch nodes). Classifier still abstains on binary
  / zero-lower-bound variables (the log lift needs `x > 0`). The pre-#741
  reference path (`obbt=False`) keeps the all-DC-secant relaxation; `DISCOPT_SGO`
  stays default-OFF (graduation is Task 3, pending the corpus panel). Falsified
  in passing (recorded in `docs/dev/performance-plan.md` §6): using the corner
  certificate to tighten single-monomial secant *argument* ranges is a dead end.
  Reproduction: `discopt_benchmarks/scripts/sgo_741_tightening_probe.py nsig`.

- **SGO constrained node tightening** (`feat`, #741, inside the default-off
  `DISCOPT_SGO` path). The signomial global optimizer's constrained node
  relaxation — previously sound but too loose to certify anything beyond 2-var
  probes (#736's measured blocker) — gains a stack of certified devices:
  iterated log-domain OBBT with the incumbent objective cut (every coordinate
  bound proven by the Lagrangian corner mechanism, never by trusting the convex
  subsolver), rigorous interval floors on the objective and the fitted
  Lagrangian, monotone parent-bound inheritance, certified
  infeasibility/objective-cut pruning (a fully pruned tree now returns a
  rigorous `status="infeasible"` certificate), DC-secant-gap-guided branching,
  phase-1 feasibility restoration for incumbent recovery, and per-node
  frozen-pack evaluation (~13× node rate). Measured: a 4-var wide-box class
  instance certifies (562 nodes at 1e-2) where the old relaxation's bound sits
  at −327 vs opt 10.90 at the same node budget; ex3_1_2's tree bound moves
  −1.1e10 → −30701 (opt −30665.5) and ex7_2_3's −3e5 → +3233 with the optimal
  incumbent found (was: none). The pre-#741 node relaxation is preserved behind
  `solve_signomial_global(..., obbt=False)` as the differential-test reference;
  box-only solves are untouched. `DISCOPT_SGO` itself stays default-OFF
  (graduation is #741 Task 3, pending the corpus panel). Falsified in passing
  (recorded in `docs/dev/performance-plan.md` §6): certified ξ-argument-range
  tightening via the same corner machinery returns ranges wider than
  box-implied — not the lever. Reproduction:
  `discopt_benchmarks/scripts/sgo_741_tightening_probe.py`.

- **Flow-aware integer-multilinear envelope** (`feat`, #707, default-off behind
  `DISCOPT_INTEGER_MULTILINEAR_REFORM`). Generalizes the integer-*bilinear* exact
  reformulation to products of ≥3 variable factors where every factor but at most
  one is integer- or binary-valued (declared or *implied*) — e.g. ex1252's
  objective `(6329.03 + 1800·x15)·x0·x3·x18` with integer flow factors
  `x0,x3 ∈ {0..3}` and a 0/1 indicator `x18`. Each integer factor is
  binary-expanded (`x = lo + Σ 2ᵏ eₖ`), the product distributed into binary
  monomials (`e² = e`), and each monomial lifted to its **exact** hull: an n-ary
  AND (`z ≤ eᵢ`, `z ≥ Σ eᵢ − (n−1)`, `z` binary) for the pure-integer part plus one
  big-M product for the lone continuous factor. The rewrite is a value-preserving
  algebraic identity (verified to ~1e-9 over sampled points), so it can only
  tighten — never invalidate — the dual bound; it replaces the loose term-wise
  trilinear McCormick envelope over the continuous box with the per-integer-level
  exact envelope. Unlike the bilinear pass (adopted only when it yields a pure
  MILP), this pass is **kept on the spatial B&B path** when residual *continuous*
  nonlinearity remains, since the integer-term tightening is a strict gain there.
  On ex1252 this lifts the global dual bound off its structural **5134** floor
  (the plateau the term-wise envelope and SOS1-selector branching both stall at)
  to ~32k in 45 s and climbing; the structure is general (present in 8 of the 81
  in-repo MINLPLib instances: ex1252/ex1252a, nvs01/05/16/22, st_e36/e40). A
  spatial-path **blowup guard** keeps a non-pure-MILP reform only when the column
  count stays within a modest factor of the original, so an already-tractable
  instance the spatial solve certifies fast (nvs01: 3 → ~200 columns) is left on
  its original path rather than regressed. Differential panel over the eight
  in-repo integer-multilinear instances (flag off vs on): **cert-clean** (every
  bound ≤ its reference optimum, every incumbent feasible, both regimes) and
  **net non-negative** (large gain on ex1252/ex1252a, neutral elsewhere). The flag
  is default-off pending a corpus-wide §5 graduation; the default (flag-off) path
  is byte-identical (the bilinear reform and its blowup guard are untouched — the
  new aux-sharing cache is scoped to the multilinear path). Full end-to-end
  certification of ex1252 additionally requires closing a *separate* residual
  barrier — the continuous cubic cost rows `x15 = f(x6, x12)` — which spatial
  branching, not this envelope, must tighten; recorded in the issue.

- **GP-structured MINLP: y-space node relaxations + integer branch-and-bound**
  (`feat`, #116). A MINLP whose *continuous relaxation* is a geometric program
  (posynomial objective, `posynomial ≤ monomial` / `monomial == monomial`
  constraints) but which also carries integer variables is now solved by integer
  branch-and-bound in which every node relaxation is the **exact convex
  log-space NLP**: per node the box `xᵢ ∈ [lᵢ, uᵢ]` maps to
  `yᵢ ∈ [log lᵢ, log uᵢ]` (`lᵢ > 0` required), branching is on the discrete
  variables in `x`-space, and incumbents recover via `x = exp(y)`. Because each
  node bound is a rigorous convex-GP bound and integer branching is exhaustive, a
  closed tree returns a **certified** global optimum (`gap_certified=True`,
  `gap == 0`); a certifiably-infeasible model is reported as such. New surface:
  `discopt.gp.classify_gp_minlp` / `is_gp_minlp` / `solve_gp_minlp`, and the
  `solver="gp-minlp"` selector. The continuation of #113 (which shipped the pure
  continuous GP auto-route); it does **not** auto-fire from a plain `solve()`
  unless `DISCOPT_GP_MINLP` is set (default off, pending a corpus-wide
  differential-panel graduation), so default behaviour is unchanged. Verified
  against the independent classic spatial B&B over a differential panel.
- **Continuous stratified multistart at the root** (`feat`, #188). Pure-continuous
  nonconvex models had zero basin diversification on the spatial McCormick-LP
  path: the integer-centric primal heuristics (pump/ILS/diving/RINS/RENS) all
  no-op without integers, the root multistart NLP is skipped there, and the
  strided node NLP warm-starts from the parent point — so the incumbent stayed
  locked in the first LP-vertex basin (kall_congruentcircles_c51: parked at the
  1.5371 two-row packing vs the 1.0730 global). `solve_model` now runs a
  budgeted, deadline-gated stratified multistart
  (`primal_heuristics.continuous_multistart`) once at the root for nonconvex
  models with no integer variables; the c51-class reconstruction reaches the
  1.07301 global on the default path (siblings and the C-38 `kall_circles_c8a`
  soundness lock unregressed). Primal-only (heuristic-policy regime): every
  point is constraint-re-verified and `inject_incumbent` enforces strict
  improvement, so dual bounds and certificates are untouched.
  `DISCOPT_CONTINUOUS_MULTISTART=0` / `SolverTuning.continuous_multistart=False`
  restores the prior behavior.

- **Reduced-space global optimization of hidden-function (`CustomCall`) models**
  (`feat`, #713). A model term written as opaque JAX code and wrapped with
  `dm.custom(...)` is now solved to a **certified global optimum** by relaxing the
  opaque body through the reduced-space McCormick type (`MCBox`) and branching
  **only on the true degrees of freedom** — the hidden internal intermediates never
  become optimization or branching variables (the signature capability of MAiNGO,
  {cite:t}`Bongartz2018`). Continuous *and* integer-DOF models are supported (P3.1,
  P3.2); the `MCBox` intrinsic namespace covers arithmetic plus `exp`/`log`/`sqrt`
  and **even, odd, and fractional/signomial powers** `x**a`, each with a tight
  monomial hull (P1.3, P1.4). The contract is **sound-or-refuse**: a body that does
  not trace soundly through `MCBox` (raw `jnp` intrinsic, non-affine hidden
  division, unbounded box) falls back to the local NLP path — a valid solution but
  no global certificate — never a partial or invalid global bound. Non-affine
  reciprocal lifting was investigated and **falsified** (the refusal stands). New
  worked example: `docs/notebooks/reduced_space_customcall.md` (a reactor cascade of
  nested `CustomCall` units), complementing the `m.implicit(...)` recycle-loop
  notebook.

- **Root disjunctive configuration bound** (`feat`, #732, default-off behind
  `DISCOPT_DISJUNCTIVE_CONFIG_BOUND`). For reforms carrying configuration structure
  (range-{0,1} indicator and span≥2 count factors of exact-linearized products,
  e.g. ex1252's pump counts), a root pass **partitions** on the configuration
  variables instead of relaxing across them: it enumerates the 2^k indicator
  patterns (a valid partition — every feasible point has integral indicators),
  bounds each configuration box by per-box interval FBBT → budgeted OBBT → node LP,
  and takes the min across boxes as a rigorous root dual bound. On ex1252 this lifts
  the root dual from 0 → 42725. Default-off pending a corpus-wide graduation panel.

- **Convex LP-OA branch-and-cut kernel** (`feat`, #798/#799, default-off behind
  `DISCOPT_CONVEX_KERNEL`). An in-house LP-relaxation-per-node branch-and-cut path
  for the convex MINLP family (Quesada–Grossmann OA + GMI/cover/MIR separation,
  best-bound tree, pseudocost branching, Neumaier–Shcherbina safe bounds, #779
  incumbent verification). Certifies the convex `rsyn*`/`syn*` family cert-clean
  and decisively faster than the NLP-BB path (panel certifies in ~24 s vs NLP-BB
  timing out uncertified at 482 s). Larger-instance SCIP-parity and default-ON
  graduation remain open (#800).

- **Native spatial branch-and-bound kernel** (`feat`, #764, default-off). An
  in-house spatial B&B with FBBT propagation, finite-slack certification, and
  driver-side incumbent seeding; certifies `tanksize` natively with a verified
  incumbent. (A false-certificate bug found and fixed as part of the FBBT pass.)

- **Native-warm-LP node solve** (`feat`, #807, default-off behind
  `DISCOPT_CVX_NATIVELP`). A shared persistent-LP warm-restart path (bounds-in-place
  dual reoptimize + node-local cuts). Built and **sound** (cert-clean, flag-OFF
  bit-identical), but a durable measurement shows it does not net out on the full
  cut-driven certifying panel; it stays default-off with the finding recorded.

- **Big-M coefficient tightening, re-implemented** (`feat`, #774/#780, default-off
  behind `DISCOPT_COEF_TIGHTEN`).

- **NLP-BB root cutting-plane stage** (`feat`, #781/#784, default-off behind
  `DISCOPT_NLPBB_ROOT_CUTS`): GMI cuts + efficacy×orthogonality selection at the
  root, with a root-cut quality gate and model-row safety margin (#781/#785).

### Changed

- **`pounce-solver` minimum raised to `>=0.9`** (`chore(deps)`). Bumps the core
  dependency (and the back-compat `[pounce]` alias extra) from `>=0.8`; discopt's
  usage is unaffected.

- **CI: fast-correctness PR lane** (`ci`, #813). Every PR now runs a dedicated
  `python-correctness` lane so the `incorrect_count == 0` gate is enforced before
  merge, not only nightly.

- **OBBT-on-auxiliaries reverse-FBBT cascade graduated default-ON** (`perf`, #208).
  The root branch-and-reduce fixpoint now propagates OBBT-tightened auxiliary
  (product/ratio) column bounds back onto the original variables through the
  nonlinear term definitions — the hyperbolic/root bounds the linear McCormick rows
  cannot express (`w=a·b ⟹ a∈[w]/[b]`, `w=aᵖ ⟹` p-th-root box, plus the
  trilinear/multilinear and ratio-of-products generalizations). The extra aux
  min/max LPs are budgeted to the reverse-FBBT-*reachable* columns
  (`obbt.cascade_reachable_aux`), which is bound-neutral vs a blanket cascade but
  drops ~87% of the aux probes, and the cascade runs root-only (no per-node cost).
  Graduation gate (`design/ab_cascade_aux.py`, 65-instance corpus, fair 30 s
  budget): cert-clean — 0 differential soundness violations, 0 optimum mismatches,
  0 cert regressions, +1 cert gain (`tls2` F→T) — and net-positive with 0
  regression: node-neutral on the convergent integer-heavy majority (converged-only
  2228 vs 2228) and helpful on the continuous spatial-branch class (`tspn08/10/12`
  prune to 1 node, `heatexch_gen3` 208→31 s wall; all-instances node_count −2.5%).
  An earlier too-tight 8 s A/B had read as net-negative; that was time-limited noise
  (`fac2`/`cvxnonsep_nsig30` converge bit-identically at a fair budget).
  `DISCOPT_OBBT_CASCADE_AUX=0` restores the prior default-OFF behavior.

### Removed

- **Untrained GNN branching scaffold** (`chore`, #236, closed not-planned).
  `branching_policy="gnn"` had always been inert — `solver.py` called
  `select_branch_variable_gnn(graph, params=None)`, which falls back to
  most-fractional, and no trained weights were ever shipped — so the option
  silently behaved identically to the default. The Stage-4 entry experiment
  (`docs/dev/performance-plan.md` §6, 2026-06-24) showed branching — including
  real strong branching — is not the lever for the slow tail (bound/
  range-reduction limited), so a learned imitation of strong branching cannot
  pay off there and would fail the net-positive graduation gate. Removed
  `_relax/gnn_policy.py`, `_relax/gnn_branching.py`, `_relax/problem_graph.py`
  (`INTEGRALITY_TOL` moved into `_relax/strong_branching.py`), the
  `branching_policy` parameter from `Model.solve()`/`solve_model()`/the CLI
  (it had exactly one functional value), and the `gnn_branching` notebook.
  The `gnn`/`learned` extras remain — equinox/optax still power the ICNN
  learned-relaxations path. Default branching is unchanged: reliability
  (pseudocost + priority + strong branching) in the Rust `TreeManager`.

### Fixed

- **Convex single-NLP certificate soundness hardening** (`fix(correctness)`,
  #849 / #850 / #853). Three related false-certificate classes on the convex /
  pure-LP fast paths, each of which certified a dual bound that crossed the true
  optimum, are closed. **#849**: the convexity-certified single-NLP path trusted the
  backend's *scaled* `optimal`; under a large objective/constraint coefficient the
  returned point satisfied the scaled stopping test yet grossly violated the
  *unscaled* KKT conditions (`min -x s.t. x²≤1e18` certified ~20× short of the
  optimum). It now recomputes the unscaled KKT residuals and withholds the
  certificate when they are not met. **#850**: the pure-LP fast path returned
  contradictory certificates depending only on the LP engine — POUNCE deferred to
  `unbounded` on the default box where the exact simplex returns `optimal` at the
  corner, and accepted a super-optimal constraint-infeasible incumbent on a general
  inequality row; a per-row term-scaled feasibility tolerance and a relaxed-bound
  guard restore cross-backend consistency. **#853**: a convex objective whose
  gradient asymptotically vanishes (`min -log(x)`) was certified `optimal` at an
  interior stall whose stationarity residual is small only because the Hessian
  flattens, while the true optimum sits at a distant box bound (including the
  default ~9.999e19 box). The fast path now runs a Frank–Wolfe better-point
  refutation over the box and withholds the certificate when it exhibits a
  strictly-better feasible point. All three only ever *downgrade* a certificate, so
  they cannot introduce a false optimum or a wrong bound.

- **nvs16 garbage dual-bound guard restored** (`fix(correctness)`, #812 / #248).
  The uniform relaxer again rejects a non-finite / garbage bound, fixing an unsound
  dual bound on nvs16.

- **`solve()` no longer crashes with `RecursionError` on deeply-nested
  expressions** (`fix`, #810/#811). `_expression_degree` (the incumbent-verification
  fast-family guard, on the default solve path) recursed on the expression tree
  with no depth guard, so a long left-associated sum overflowed the Python stack.
  Rewritten as an iterative post-order over the expression DAG with memoization by
  node identity. Surfaced by the MINLPLib benchmark (`autocorr_bern*`); those
  instances now solve. Not a correctness bug — a hard crash on a valid model.

- **Native spatial kernel robustness** (`fix`, #764/#788/#789/#790): honor the
  outer wall-clock budget (#788/#795); feature-safe routing + final-incumbent
  verification (#789/#794); a full warm-startable simplex basis on slackless
  equality LPs, P1.0 (#790/#793, default-off gated).

## [0.6.0] - 2026-07-12

### Removed

- **AC-OPF and pooling application builders extracted to the `discopt-apps`
  plugin** (`refactor`, #431). `python/discopt/opf.py` (rectangular AC-OPF:
  `build_ac_opf_rectangular`, `ACOPF`, `Bus`, `Line`, `admittance_matrix`,
  `two_bus_example`) and `python/discopt/pooling.py` (pq-formulation:
  `build_pq_formulation`, `PoolingProblem`, `Input`, `Pool`, `Output`,
  `haverly_hpp1`), their tests, and the `ac_opf`/`pooling_pq` doc notebooks now
  live in the standalone
  [discopt-apps](https://github.com/jkitchin/discopt-apps) package, mirroring
  the course extraction (#430). Because discopt is a namespace package,
  `pip install discopt-apps` restores `discopt.opf` and `discopt.pooling`
  imports unchanged. These are pure builders over `discopt.modeling.core`; no
  core solver behavior changes. (The in-core
  `discopt.modeling.examples.example_pooling_haverly` example stays.)
- **DOE module extracted to the `discopt-doe` plugin** (`refactor!`, #389).
  `python/discopt/doe/` (design, screening, FIM, identifiability,
  discrimination, workbook CLI, Streamlit GUI), its 19 test files, 11 doc
  notebooks, notebook build scripts, and the doe skill/agents now live in the
  standalone [discopt-doe](https://github.com/jkitchin/discopt-doe) package.
  Because discopt is a namespace package, `pip install discopt-doe` restores
  `discopt.doe` imports and the `discopt doe` subcommand unchanged. The
  `doe`/`doe-gui` extras are gone — use `discopt-doe[gui,ml]`. discopt ≤0.5.x
  is the last line with DOE built in.

### Added

- **Public parametric-compilation API** (`feat(api)`, #389). New
  `discopt.parametric` module — the stable contract for external plugins
  (discopt-doe, discopt-mkm, ...) that compile model expressions into
  JAX-differentiable functions of `(x_flat, p_flat)`: `compile_expression`,
  `compile_response_function`, `extract_x_flat`, `flatten_params`,
  `param_total_size`, `variable_total_size`, `variable_slices`. The in-tree
  DOE module and `discopt.estimate` now consume this API instead of reaching
  into `discopt._relax` internals.
- **Generic CLI plugin subcommands** (`feat(cli)`, #389). External packages
  can register subcommands via the `"discopt.cli"` entry-point group (name =
  subcommand; value = module exposing `add_subparser(subparsers)` and
  `run(args)`). Plugin modules load lazily — only for their own subcommand or
  full help — and built-in names cannot be shadowed. The in-tree `discopt doe`
  subcommand now registers through this mechanism, ahead of its extraction to
  the standalone `discopt-doe` package (#389).
- **Reduced-space McCormick relaxation (MAiNGO-parity, opt-in)** (`feat(mcbox)`,
  #574, #575, #576, #577, #579, #580, #583). A propagating McCormick type with
  rule-based subgradients that relaxes in the original variable space (no
  auxiliary lifting), plus a jitted Kelley-cut LP on the in-house simplex,
  S-shaped intrinsics with per-regime subgradients, and sign-definite reciprocal
  division. Selected with `DISCOPT_RELAX_SPACE=reduced` (**default-OFF**); sound
  where it engages, pursued for generality/robustness parity with MAiNGO rather
  than as a speed lever. See `docs/dev/maingo-parity-plan.md`.
- **Hybrid physics + ML: trainable surrogates and simultaneous neural-DAE
  training** (`feat(nn)`, #595). Surrogate weights become decision variables so a
  neural rate law can be trained jointly with a physics model (e.g. inside a
  collocation DAE); see `discopt.nn.trainable` / `discopt.nn.surrogate` and the
  multi-experiment fitting glue in `discopt.dae.fit`.
- **Entropy-family relaxation: centropy tangent-plane underestimator**
  (`feat(relax)`, #597). Linearizes the `x·log(x)` / entropy atom so entropy-style
  objectives become certifiable rather than local-NLP-only.
- **Exact 1-D univariate-composite and positive-product envelopes (opt-in)**
  (`cert:LR-2`, #627). `DISCOPT_UNIVARIATE_ENVELOPE` (H-UNI) and
  `DISCOPT_LOG_MONOMIAL` (H-LOG) add exact convex/concave hulls for
  single-variable composites and log-space positive products (root-certifies
  nvs09). Both **default-OFF**; graduation to default-ON is tracked in #632
  (canonical factorable normal form). OFF is byte-identical to prior main.
- **Binary (`b`) `.nl` parsing** (`cert:TAIL-1b`, #593). Binary-format AMPL `.nl`
  files are transcoded to text and read (e.g. `st_miqp5`).

### Changed

- **`pounce-solver` minimum raised to `>=0.8`** (`chore(deps)`, #633). pounce 0.8
  makes `Problem` a compiled object; discopt's usage is unaffected (method
  dispatch behind `hasattr`).
- **`feral` LP engine bumped to crates.io `0.14.0`** (`chore(deps)`, #628),
  retiring the git-rev pin from #112.
- **Default-ON graduation of three per-node levers** (`graduate`, #616): the
  density-aware LU route (`lu_density_route`), objective-branch-priority
  (`obj_branch_priority`), and loose-product lifting (`lift_loose_products`) are
  now on by default, validated soundness-neutral (`incorrect_count = 0`).
- **Density-aware dense/sparse LU route for wide-McCormick node bases**
  (`perf(lp)`, #573, #591) with a failure-triggered dense retry that cures the
  nvs21 certificate loss; plus zero-pivot / refactorization-breakdown fixes in
  the LP engine (#570, #571).
- **Documentation build is now zero-warning** (`docs`, #605; 132 → 0).

### Fixed

- **AMP false-feasible from per-iteration MILP-budget starvation** (`fix(amp)`,
  #621). The per-iteration MILP time budget was sized off the `max_iter` cap, so
  a large `max_iter` starved each MILP on cold runs; it is now sized by an
  expected iteration horizon.
- **Gap-closed solves are now certified soundly** (`fix(cert)`, #604, #603,
  #613). A node-LP failure no longer poisons certification when the bound
  accounting stays rigorous (per-node sound accounting, #604); tainted trees now
  report the strongest rigorous dual bound instead of the taint-dropped one
  (#603); spatial gap-closed solves certify over soundly-floored sentinel
  removals (#613).
- **`nvs22` false-optimal on the reduced-space and cut-inheritance paths**
  (`fix`, #582, #568). The reduced-space evaluator now refuses non-finite boxes;
  column-identity-safe cut inheritance fixes the cut-inherit false-optimal.
- **H-UNI no longer builds a hull over effectively-unbounded boxes** (`cert:LR-3`,
  #631) — was a false-infeasible on the opt-in envelope path; guarded by a
  solver-sense finiteness check.
- **AMP integration suite de-flaked** (`ci(amp)`, #607, #608) via pytest-xdist
  process distribution and isolation of the slow trig/abs certification tests.

## [0.5.0] - 2026-07-01

### Added

- **Implicit-function expression node** (`feat(modeling)`, #379). `m.implicit(
  residual, u_inputs, n_unknowns, x0=)` defines a vector `v` by a square system
  `g(u, v) = 0`, compiled to a differentiable JAX inner solve (Newton forward;
  implicit-function-theorem derivatives via `jax.lax.custom_root`, which supports
  the higher-order AD the NLP Hessian needs). Rides on `CustomCall`, so it is
  **local-NLP-only** (no global certificate) and rejects integers. The core-side
  primitive for implicit variable-aggregation of irreducible cyclic blocks;
  documented in `docs/notebooks/implicit_function_node.ipynb`.
- **Hardened pure-Rust LP engine** (`feat(lp)`, #368). Numeric-focus LU with
  in-engine iterative refinement and condition/growth signals (via `feral`
  0.12.0), primal + dual refined recovery on a drifted-Optimal, dual-simplex
  anti-cycling (Bland + stall counter), and **EXPAND anti-degeneracy** (Gill et
  al.) in the Harris ratio test — ~15× fewer degenerate pivots on the
  lifted-relaxation corpus, validated soundness-neutral against the gauntlet and
  a BARON head-to-head.
- **Namespace-package support** (`feat(packaging)`). `discopt` now extends its
  `__path__` via `pkgutil.extend_path`, so external distributions (e.g. a
  `discopt-aggregation` plugin) can contribute submodules under the `discopt.*`
  namespace from a separate location on `sys.path` without modifying the core.
- **Set & index abstractions** (`feat(modeling)`). A Pyomo/JuMP-style named-set
  layer for sparse models, implemented as a pure-Python desugaring over the
  existing flat model (no solver/backend changes). Completes the Phase 7
  roadmap item. New public API:
  - `discopt.Set` / `discopt.RangeSet` (+ `ProductSet`) and `Model.set(...)`:
    arbitrary hashable members with inferred/declared `dimen`, set algebra
    (`|`, `&`, `-`, `*`), and filtering (`Set.where`, `with_first`,
    `with_last`). Product sets are lazy and accept flat or nested keys.
  - `Model.continuous/binary/integer/parameter(..., over=SET)` returning
    `IndexedVar` / `IndexedParam` backed by a single flat variable/parameter;
    per-key bounds/values via scalar, `dict`, or callable.
  - `Model.constraint(SET, rule, name=)` generating one constraint per member
    (named `name[key]`), with a `Skip` sentinel; `subject_to` now accepts
    generators of constraints. `dm.sum`/`dm.prod` aggregate over sets.
  - A transparent **linear fast path**: single-variable-affine, uniform-sense
    families are emitted as one sparse-matrix builder call (`fast=True`
    default) with identical results, falling back automatically otherwise.
  Documented in `docs/notebooks/sets_and_indexing.ipynb`; design in
  `docs/design/sets-and-indexing.md`; examples
  `example_transportation` / `example_assignment` /
  `example_multicommodity_flow`.
- **Decomposition benchmark instances** (`test(decomposition)`). Block-structured
  / two-stage MILP instances with known optima (`decomposition_problems.py`,
  registered in the `milp` suite) plus a consolidated correctness gate
  (`test_decomposition_benchmarks.py`) that checks Benders and Lagrangian
  against the known optima and the monolithic solver.
- **Generalized Benders Decomposition** (`feat(decomposition)`, Geoffrion 1972).
  `solve_benders` now handles a **convex nonlinear recourse** subproblem, not
  just a linear LP: when the model has a nonlinear objective or constraints it
  dispatches to `solve_gbd` (`discopt.solve_gbd`). Each optimality cut is the
  **Lagrangian dual value** as an affine function of the first-stage variables —
  `eta >= [L(x̂,ŷ) + m_y] + ∇_x L^T (x − x̂)` with sign-projected (dual-feasible)
  multipliers and the closed-form recourse-box correction `m_y` — which is a
  valid lower bound for *any* recourse point by the joint-subgradient inequality,
  so it stays sound even if the recourse NLP returns an inexact primal (the
  analogue of classical Benders' complete-dual cut). Recourse infeasibility at a
  0/1 first-stage point is excluded with a no-good cut. The reported lower bound
  is rigorous when the model is convex (gated on `classify_oa_cut_convexity`); on
  a nonconvex model GBD runs heuristically and reports `bound=None` so the
  `incorrect_count <= 0` gate is never threatened. POUNCE-only (no HiGHS).
- **Lagrangian B&B node-bound hook** (`feat(decomposition)`). `model.solve(
  lagrangian_bound=True)` fixes Lagrangian multipliers at the root and, at each
  MILP branch-and-bound node, combines a valid Lagrangian dual lower bound with
  the node's LP relaxation bound (`max()`), tightening pruning when the block
  subproblems lack the integrality property. Opt-in (default off), applies to
  linear minimization models with coupling structure, and no-ops cleanly
  otherwise; bounds are verified sound against brute-force enumeration.
- **Lagrangian relaxation solver** (`feat(decomposition)`). Dualizes coupling
  constraints (annotate with `model.mark_coupling(...)`) to produce a rigorous
  dual lower bound via `model.solve(decomposition="lagrangian")` /
  `discopt.solve_lagrangian`. The dual is maximized by a subgradient method
  (Polyak step) or a bundle / cutting-plane method, and a Lagrangian heuristic
  recovers a feasible primal incumbent. Documented in
  `docs/notebooks/tutorial_lagrangian.ipynb`.
- **Benders decomposition solver** (`feat(decomposition)`). Classical Benders
  for two-stage / block-angular (mixed-integer) linear programs via
  `model.solve(decomposition="benders")` / `discopt.solve_benders`. The master
  holds the complicating variables; the recourse-LP duals generate optimality
  cuts and a slack-penalized feasibility LP generates feasibility cuts. Cuts are
  **anchored at the primal recourse value** with a row-dual slope, so they stay
  sound even when the recourse optimum is set by variable bounds and with
  POUNCE's interior-point duals — **no HiGHS dependency** (runs on the POUNCE
  LP/MILP stack). Every cut is a global under-estimator, so the master objective
  is a rigorous lower bound (gap certified on convergence). Documented in
  `docs/notebooks/tutorial_benders.ipynb`.
- **Decomposition structure layer** (`feat(decomposition)`). Foundation for the
  upcoming Benders / Lagrangian solvers: a `Model` annotation API
  (`first_stage`/`second_stage`/`set_stage`/`set_block`/`mark_coupling`) and
  `discopt.detect_decomposition(model)`, which resolves annotations and
  auto-detects block structure (complicating variables default to integers;
  coupling constraints via a bridge heuristic reusing the separability scan).
  Exposed as `discopt.detect_decomposition` / `DecompositionStructure`.
- **Irreducible Infeasible Subsystem (IIS)** (`feat(infeasibility)`, #227). New
  `compute_iis(model)` returns a minimal infeasible subset of constraints/bounds
  via deletion filtering — exact for LP/MILP/convex, best-effort for nonconvex.
  Exposed as `discopt.compute_iis` / `IISResult`; documented in
  `docs/notebooks/infeasibility_iis.ipynb`.
- **Complementarity constraints via GDP disjunction** (`feat(modeling)`, #231).
  `Model.complementarity(x, y)` now reformulates through a GDP disjunction by
  default (`method="gdp"`), alongside the existing Scholtes regularization and
  SOS1/disjunctive paths, all unified behind one front-end and the
  `discopt.mpec` reformulation module. Documented in
  `docs/notebooks/complementarity_mpec.ipynb`.
- **RLT as a first-class solve option** (`feat(rlt)`, #223, #212). Level-1
  Reformulation-Linearization-Technique cuts are now a first-class solver choice
  (`rlt_cuts=True`) with per-node targeted RLT cut separation.
- **PSD / SOC cuts for QCQP + AC optimal power flow** (`feat(cuts)`, #203, #209).
  Dense-moment (PSD) eigenvalue cut separator and second-order-cone cuts for
  QCQP structure, plus a rectangular AC-OPF builder (`discopt.opf`:
  `build_ac_opf_rectangular`, `Bus`, `Line`, `ACOPF`) as the capstone target.
- **Differentiable MILP / MIQP** (`feat(diff)`, #221). Fix-and-differentiate
  framework propagates parameter sensitivities through integer programs via
  implicit (KKT) differentiation of the fixed continuous subproblem.
- **Conflict analysis / no-good cuts** (`feat(conflict)`). FBBT-driven conflict
  analysis derives no-good cuts from infeasible nodes.
- **Standard pooling problem + pq-formulation** (`feat(pooling)`). Bilinear
  quality-blending model builder with pq-cuts that tighten the McCormick
  relaxation; documented in `docs/notebooks/pooling_pq.ipynb`.
- **Geometric programming detection + log-space reformulation** (`feat(gp)`).
  `discopt.gp` recognizes posynomial structure (`classify_gp`) and solves via the
  convex log-space transformation (`as_geometric_program`, `solve_gp`).
- **Primal improvement heuristics** (`feat(heuristics)`). Diving, RINS, and
  local-branching heuristics added to the B&B primal-side search.
- **Public FBBT bound-tightening API** (`feat(tightening)`, #198). `discopt.tightening`
  exposes feasibility-based bound tightening for manual use; documented in
  `docs/notebooks/bound_tightening.ipynb`.
- **Integrality-aware FBBT bound snapping** (`feat(fbbt)`). Binary-indicator
  propagation snaps tightened bounds to integer values for sharper inference.
- **Periodic-variable bound reduction** (`feat(presolve)`, #215). Presolve pass
  reduces bounds of variables that only enter through periodic functions
  (`sin`/`cos`), unblocking otherwise-free angular variables.
- **`cuts='auto'` is the solver default** (`feat(cuts)`, #217). Auto cut
  selection balances bound tightening against node-count reduction.
- **Best-estimate node selection** (`feat(bnb)`) and **objective-gating priority
  branching** (`feat(bnb)`, #184) B&B search strategies.
- **Transcendental relaxation coverage** (`feat(relax)`, #216, #218). LP relaxer
  engaged for general transcendental nonlinearity; `asin`/`acos`/`acosh` gaps
  closed; non-smooth `abs`/`min`/`max` fixed; relaxation coverage audit added.
- **Run discopt as a GAMS solver** (`feat(gams)`, #119). GMO/GEV control-file
  link lets GAMS call discopt as an external solver; see `docs/gams_solver_link.md`.
- **Batched / multiple-RHS LP solving** (`feat(simplex)`). Shared-matrix batched
  ftran/btran for solving many RHS over one factorization, used by node-relaxation
  and DoE batches.
- **Per-node lifted-LP FBBT** (`feat(relaxation)`, #184). Opt-in
  (`DISCOPT_LIFTED_FBBT=1`) feasibility-based bound tightening that propagates
  the McCormick relaxation's *own* rows (`A_ub·z ≤ b_ub`, spanning the lifted
  product/monomial columns), recovering the bilinear-implied factor bounds that
  purely linear FBBT misses, then rebuilds the relaxation on the tightened box.
  This lifts `ex1252`'s structurally-zero node bound off 0 (a branched node goes
  `bound 0 → ~18987`, sound) so the B&B can certify optimality. Implemented in
  `discopt._relax.mccormick_lp` (vectorised over the sparse matrix); pinned
  multilinear factors are un-pinned by a hair so the build keeps the term at
  full arity and never drops `objective_bound_valid`. Sound by construction —
  only valid rows tighten, and the un-pin only enlarges the box. Regression
  locks in `test_bucket2_sound_bounds.py`.

- **Lifted-relaxation LP equilibration** (`feat(relaxation)`, #184). The lifted
  McCormick rows of a product over a wide variable box mix tiny constants (~1e-9)
  with large bound-derived coefficients (~1e7), giving a >1e15 coefficient spread
  on ex1252's boundary sub-boxes. HiGHS stalls on it (a 452×96 LP hits its time
  limit; the per-node soundness re-verifications then dominate the solve) while
  the pure-Rust simplex, which equilibrates internally, solves it in ~0.03s.
  `equilibrate_relaxation_lp` (`discopt._relax.milp_relaxation`) applies
  geometric-mean (Ruiz) row/column scaling, snapped to powers of two, before the
  external (HiGHS/POUNCE) backend solve when the spread exceeds 1e6 — turning
  previously timing-out boundary boxes into ~3-4s converged solves (e.g. the
  `x36=1,x37=1` box: time-out → 4.5s). The rescaling is exact (bound/feasibility
  unchanged, integer columns never scaled, solution mapped back through the
  column scale), so it only ever conditions — never alters — the result.
  Regression-locked in `test_bucket2_sound_bounds.py`.

- **Objective-gating priority branching** (`feat(bnb)`, #184). Opt-in
  (`DISCOPT_OBJ_BRANCH_PRIORITY=1`) branching-order heuristic that branches the
  integer variables gating the objective's nonlinear terms (those appearing in,
  or equality-linked to, a lifted product/monomial — e.g. ex1252's line-selection
  binaries `x36/x37/x38`) before other integers. The global dual bound is the
  minimum over the open frontier, so on problems whose bound is structurally 0
  until a *set* of binaries is jointly fixed it stays pinned at 0 under
  most-fractional branching (no single-variable score sees the joint jump);
  branching the gating binaries first reaches the depth where the per-node
  relaxation lifts each leaf off 0. Implemented via the existing `set_branch_hints`
  path in `solve_model` (`discopt.solver`) — pure search reordering over already
  fractional integer candidates, so it can never affect a bound or feasibility
  verdict. Detector locked by `test_bucket2_sound_bounds.py`.

- **POUNCE NLP backend declared as a dependency** (`feat(solvers)`). New
  `pounce` optional extra (`pip install discopt[pounce]`, dist `pounce-solver`)
  and a `requires_pounce` test marker. POUNCE is a standalone pure-Rust port of
  Ipopt (https://github.com/jkitchin/pounce). Added `solve_nlp_from_model` to
  `discopt.solvers.nlp_pounce` for parity with the cyipopt wrapper, plus
  `python/tests/test_nlp_pounce.py`.

### Changed

- **`feral` pinned to the crates.io 0.12.0 release** (`chore(deps)`, #375),
  carrying the LU-hardening APIs (element-growth getters, unsymmetric-LU
  condition estimate, richer `update()` instability signal) the numeric-focus
  simplex consumes; replaces the temporary git-rev pin.
- **Minimum `pounce-solver` bumped to 0.7** (`chore(deps)`). The interior-point
  KKT solve (`solve_lp_kkt`) the differentiable LP/QP layers and crossover use
  after the JAX LP-IPM retirement requires POUNCE ≥ 0.7.
- **POUNCE is now the default single-solve NLP backend** (`feat(solvers)`).
  For single continuous solves the `ipm` default is promoted to a KKT-valid
  backend via `_default_nlp_solver()`, resolving to POUNCE when installed and
  falling back to cyipopt. B&B convex-polish / dual-recovery passes likewise
  prefer POUNCE through the new `_solve_node_nlp_kkt` wrapper.
- **LP / MILP / QP / MIQP solves stay JAX-free** (`perf(solver)`, #224, #225).
  Linear and quadratic solve paths no longer import JAX, removing the cold-start
  compile tax on fresh solves; node QP relaxations now route through POUNCE.
- **Faster simplex** (`perf(simplex)`, #178, #180). Dual Devex pricing and a
  bound-flipping ratio test; one LU factorization is reused across a node's
  strong-branch probes, and one equilibration is shared across each batch of
  node solves.

### Removed

- **BREAKING: the JAX LP interior-point method is retired** (`refactor(lp)!`,
  #368, #371, #373). The MILP/MINLP node LP relaxations and the standalone LP
  path now use the pure-Rust simplex (degrading to POUNCE); `nlp_solver` governs
  only the NLP subproblem solver. `discopt._relax.lp_ipm` was deleted. This
  completes retirement of the LP fallback chain (`Rust simplex → HiGHS → POUNCE
  → JAX-IPM`).
- **HiGHS removed from the LP/MILP path** (`feat(solvers)`, #356) and the QP path
  (`qp_highs`, #359) — the pure-Rust core is the sole LP/MILP engine.
- **BREAKING: removed the deprecated `ripopt` aliases** (`feat(solvers)!`). The
  old in-repo Rust IPM crate `ripopt` was already superseded by POUNCE; the
  remaining compatibility shims are gone: the `discopt.solvers.nlp_ripopt`
  module, `nlp_solver="ripopt"` (now raises `ValueError`),
  `DISCOPT_MCCORMICK_BACKEND=ripopt`, `sipopt.ripopt_sensitivity`, and the
  `discopt_ripopt` benchmark key. Use `pounce` / `pounce_sensitivity` instead.

### Fixed

- **Sound lower bounds for `log²`/`exp²` objectives** (`fix(relax)`, #372, closes
  #369). The objective linearizer now registers squares of *any* lifted
  univariate call (not just trig), so a mixed objective like nvs09's
  `Σ log(·)² − (∏x)^0.2` produces a sound lower bound instead of falling back to
  a feasibility objective with no bound.
- **Pytest virtual-address cap raised 16 → 32 GB** (`ci`, #360) so JAX/XLA
  compilation no longer aborts with `std::bad_alloc` / exit 134 in CI.
- **Decomposition stage annotation on indexed variables** (`fix(decomposition)`).
  `model.first_stage(y[i])` / `set_stage` / `set_block` on an indexed element
  (`y[i]`) stringified to a stray key (`"y[3][0]"`) that never matched the
  variable name, so the annotated variable silently fell into the recourse
  subproblem and tripped the "integer in recourse" guard. The annotation now
  resolves an indexed reference (or single-variable expression) to its base
  variable name. Surfaced by the new curated adversarial example suite
  (`test_decomposition_adversarial.py`), which carries hand-crafted Benders/GBD
  instances with analytically known optima for each correctness hazard.
- **`.nl` export of builder constraints and objectives** (`fix(export)`). Linear
  constraints built directly into the Rust builder — via the fast-construction
  `add_linear_constraints` API and the indexed-constraint fast path — were
  silently omitted from `to_nl`, which reads `model._constraints`; likewise an
  objective set via `add_linear_objective` / `add_quadratic_objective` was
  exported as a zero placeholder. The model now records each emitted block
  (constraints and the `0.5 x'Qx + c'x + constant` objective) and the `.nl`
  writer reconstructs them — the quadratic part as an n-ary `SUMLIST` nonlinear
  objective term — so a fast-construction model round-trips through `.nl` with
  all constraints and the correct linear/quadratic objective (including a
  constant offset and `maximize` sense) intact.
- **MILP B&B node bound soundness** (`fix(solver)`). The per-node LP soundness
  gate now also rejects a relaxation point that violates the node's variable
  bounds, not only its constraint rows. The pure-Rust simplex adapter (and the
  POUNCE IPM) could return a basic point that violated the variable box on mixed
  equality/inequality nodes; such a point can be integral but off-bound (e.g. a
  binary at -1), pass the row check, and be accepted by the tree as a spurious
  integer incumbent — returning a wrong (too-low) optimum on some
  generalized-assignment-style MILPs. Regression covered in
  `python/tests/test_milp_node_bound_soundness.py`.
- **Clean errors for unsupported decomposition models** (`fix(decomposition)`).
  `solve_benders` / `solve_lagrangian` (and the B&B hook) now raise a clear
  `NotImplementedError` on models the linear extractor cannot handle — e.g.
  multi-dimensional indexed variables — instead of a stray internal `TypeError`.
- **Simplex equilibration over-scaling on noise entries** (`fix(simplex)`). The
  root cause of the MILP wrong-optimum bug below: the geometric-mean
  equilibration treated a numerically-negligible matrix entry (e.g. a ~1e-16 cut
  coefficient that is float noise, not structure) as a genuine nonzero, so a
  column's scale factor blew up to ~1e8. That pinned the variable's *scaled*
  bounds to ~0; the scaled simplex returned a within-tolerance value that
  unscaled into a gross original-space bound violation (a `[0,1]` variable at
  -1), accepted as a spurious integer incumbent. The equilibration now ignores
  entries more than ten orders of magnitude below a line's maximum when forming
  the factor, bounding the per-line dynamic range. The simplex now returns the
  correct vertex (verified against brute-force enumeration and HiGHS). Rust
  regression in `scaling::tests::noise_entry_does_not_overscale_column`.
- **MILP B&B node bound soundness** (`fix(solver)`). Defense in depth for the
  above: the per-node LP soundness gate now also rejects a relaxation point that
  violates the node's variable bounds, not only its constraint rows, so a
  bound-violating point can never seed a spurious integer incumbent. Regression
  covered in `python/tests/test_milp_node_bound_soundness.py`.
- **Relaxation soundness hardening** across the global-opt loop: reject a
  fabricated finite bound on an unbounded McCormick relaxation (`himmel16`,
  `fix(soundness)`); never trust an unconverged simplex objective as an LP lower
  bound (`gear4`, `fix(soundness)`); tangent-separate lifted univariate squares
  (#199); pre-reform interval bound + even-power FBBT (`rbrock` 43s→1.3s, #204);
  fold variable-free product factors and emit sound feasible-exit certificates
  (#179); reject denominator clearing that fabricates a false infeasibility;
  certify `du-opt` globally via epigraph relaxation + rank-1 Hessian (#182).
- **Bound convexity classification can no longer blow the time limit**
  (`fix(solver)`, #228).
- **Preserve integrality for discrete vars in nonlinear `.nl` export**
  (`fix(export)`, #214).
- **`from_gams` correctness on real GAMS files** (`fix(gams)`, #176): 1-D
  parameters and embedded objective variables now translate correctly.
- **Keep wrongly-omitted constraints in the AMP MILP relaxation** (`fix(amp)`, #200).
- **Corrected 9 wrong known-optima** in the benchmark set against MINLPLib
  `minlplib.solu` (`fix(benchmarks)`).

## [0.4.0] - 2026-05-17

### Added

- **AMP global MINLP solver, hardened end-to-end** (`feat(amp)`, #86, #15, #71). Adaptive Multivariate Partitioning gets the contributor build from #44 promoted to first-class status: lifted fractional powers to MILP aux variables (`d8ebffa`); piecewise secants + cover for every nonlinear term (`cc8f741`); piecewise secants for concave fractional powers (`9248fa1`); β-driven piecewise McCormick on bilinear-with-fp (`6cd81e3`); opt-in OBBT-on-relaxation (`e595a11`); cutoff-OBBT now honors `obbt_with_cutoff` and uses live `disc_state` (#71). New README section + worked tutorial at `docs/notebooks/amp_global_minlp.ipynb`.
- **Structural presolve pipeline (#53)** (`feat(presolve)`, #77). Orchestrator wiring 22 structural passes; M4+M5, M9, M10 wired into the root presolve pipeline; presolve roadmap grounded in the literature with B4/D6 prioritization (`fc268a1`, `cfe5b4f`, `22c6298`, `b23c0e7`).
- **Convexification roadmap M1–M11** (`feat(relaxation)`, #51, #75, #79). Permutation-symmetric trilinear McCormick (`70008ef`); M2/M3 relaxation arithmetics + M6 eigenvalue bound (#79); rank-1 certificate path for `x^2/y` on wide boxes (#74).
- **Examiner / KKT validator + solver-dual plumbing** (`feat(examiner)`, `feat(validation)`, #55, #65, #83). New `Model.solve(validate=True)`; `SolveResult` now carries solver duals; Examiner-style KKT validator with independent dual recovery; `minlptests` validator re-validates the primal at the returned `x`.
- **30-lesson optimization course + `discopt tutor` CLI** (`feat(course)`, #85). Full tutorial curriculum and interactive tutor CLI.
- **Deadline-aware JAX IPM** (`feat(deadline)`, #80). Wall-clock `time_limit` honored inside JAX-compiled IPM `while_loop`s.
- **Slice indexing on `IndexExpression`** (`feat(modeling)`, #61). `IndexExpression` now supports Python slice syntax.
- **Tiered Python test suite + ripopt 0.8** (`test`, #69). Fast PR-tier markers separated from full and integration tiers; ripopt bumped to 0.8.
- `discopt-dev` script splits developer commands out of the main `discopt` CLI (`a003ac3`).

### Changed

- **CI Python tests parallelized; coverage moved off PR path** (`ci`, #68, #72). `pytest-xdist` parallel execution by default; coverage job runs nightly + on push-to-main + on `coverage`-labeled PRs to keep PR turnaround fast.
- **Coverage floor temporarily lowered 85% → 70%** (`ci`, #88, tracking #87). AMP merge added ~7k statements without proportional smoke-test coverage; 85% target restored once the AMP test surface is expanded.
- `make test` now matches CI's parallel xdist invocation (`chore(test)`, #68, #84).

### Fixed

- **LOA/OA gap computation near-zero objective** (`fix(loa,oa)`, `9838fdb`). Relative gap was undefined when the objective was near zero; now uses a safe denominator.
- **Serial Ipopt B&B incumbent injection + NaN guards** (`fix(solver)`, #34, #73). `inject_incumbent` now wired into the serial Ipopt B&B path; starting points are clipped before evaluation to suppress NaNs.
- **Convexity certificate for `x^2/y` on wide boxes** (`fix(convexity)`, #42, #74). Rank-1 certificate path correctly identifies convexity over wide variable boxes.
- **LP-data extraction for vector-valued constraint bodies** (`fix(classifier)`, #67). `extract_lp_data` no longer drops vector-valued constraint bodies.
- **Latent mypy + clippy after #53** (`fix(ci)`, `32eb334`). Cleared lint failures introduced by the presolve merge.
- **Large-bound conservatism** (carried forward from `[Unreleased]`). Large-bound warnings remain conservative when nonlinear tightening can infer a smaller box but that tightened box is not applied to every solve path.

## [0.3.0] - 2026-04-24

This release skips the never-tagged `0.2.6` and folds its draft entries into `0.3.0` along with the post-`0.2.6` feature and infrastructure work.

### Added

- **`discopt.mo` -- multi-objective optimization** (`feat(mo): multi-objective optimization via scalarization`). Weighted-sum, AUGMECON2 ε-constraint, weighted-Tchebycheff, NBI, and NNC scalarizations; ideal/nadir payoff-table utilities; `ParetoFront` container; hypervolume / IGD / spread / ε-indicator quality metrics under `discopt.mo.indicators`.
- **`discopt.doe` -- model-based design of experiments**. Identifiability + estimability + profile-likelihood analysis (`feat(doe): identifiability + estimability + profile likelihood`, #48); model discrimination criteria + selection + sequential-design loop (`feat(doe): model discrimination`, #49, #50); batch / parallel experimental design (`feat(doe): batch / parallel experimental design`).
- **AMP -- Adaptive Multivariate Partitioning global MINLP solver** (`feat(amp)`, #44). Iterates MILP relaxation -> NLP subproblem -> partition refinement with the soundness guarantee `LB_k <= global_opt <= UB_k` at every iteration.
- **SUSPECT-style convexity detector** with sound certificates (#46). Structural convexity / concavity / monotonicity proofs for use by the convex NLP fast path and `discopt.mo` reformulations.
- **Claude Code skills + CLI installer** (`feat(cli): ship Claude Code skills in package + discopt install-skills`, `feat(skills): 20 discopt feature / algorithm expert agents`). 20 expert agents shipped in the package and installable into a user's `~/.claude/skills/` via `discopt install-skills`.
- **Crucible knowledge base** tracked in git (`feat(crucible): track wiki, bib, and 3 new articles in git`).
- **Zenodo metadata** and refined manuscript sections (#47).
- `RELEASE.md` -- authoritative release checklist documenting the procedure for cutting a discopt release.
- `CHANGELOG.md` -- this file, in Keep a Changelog format.
- Local `cargo-fmt` pre-commit hook so Rust formatting is enforced alongside `ruff` and `mypy`.

### Changed

- **`ripopt` workspace dependency `0.6.1` -> `0.7.0`** (via `0.6.2`; `Cargo.toml`, `Cargo.lock`). The `0.6.2` step transitively updated `rmumps` `0.1.0` -> `0.1.1`; the `0.7.0` step adapted `crates/discopt-python/src/ripopt_bindings.rs` to the new `NlpProblem` trait signatures: evaluation methods (`objective`, `gradient`, `constraints`, `jacobian_values`, `hessian_values`) now take an explicit `new_x: bool` flag and return `bool` (success / evaluation-failure), matching Ipopt's TNLP contract. Added match arms for the new `SolveStatus::Acceptable`, `SolveStatus::EvaluationError`, and `SolveStatus::UserRequestedStop` variants, surfaced as `"acceptable"` / `"evaluation_error"` / `"user_requested_stop"` on the Python side; `acceptable` maps to `SolveStatus.OPTIMAL` (KKT residuals within Ipopt's relaxed-acceptable-level tolerances).
- `_solve_continuous` (pure-continuous NLP fast path) now promotes the default `nlp_solver="ipm"` to `"ipopt"` for single-problem solves. The pure-JAX IPM's acceptable-tolerance check only covers variable-bound complementarity, so on problems with unbounded variables plus inequality constraints it could terminate at a non-KKT point and report OPTIMAL. Ipopt is more reliable for single solves; the JAX IPM remains the default for B&B subproblems.
- `differentiable_solve` and `differentiable_solve_l3` default backend changed from `"ipm"` to `"ipopt"` for the same reason.
- `solver` now routes pure-MILP problems through HiGHS MIP with a B&B fallback (`fix(solver): route MILP through HiGHS MIP with B&B fallback`).
- **DAE collocation perf** (`perf(dae): vectorize collocation and fix sparse Jacobian for NMPC warm solves`). Vectorized collocation residuals; sparse Jacobian assembly fixed so NMPC warm-start solves don't densify.
- `manuscript/discopt.tex` is no longer tracked -- it is generated from `manuscript/discopt.org`.

### Fixed

- **Jupyter Book docs build with zero warnings**. Cleaned up RST-formatting issues in module docstrings for `benchmarks/problems/gas_network_minlp.py`, `modeling/core.py`, `ro/formulations/box.py`, `solvers/qp_highs.py`, `solvers/sipopt.py`, `doe/discrimination.py`, `doe/discrimination_sequential.py`, `doe/selection.py`, `mo/indicators.py`, `mo/scalarization.py`, `mo/utils.py`, and `solvers/amp.py`; suppressed autoapi import-resolution warnings for the compiled `discopt._rust` extension; escaped `**kwargs` parameter entries to keep Sphinx from parsing the leading `**` as inline strong.
- **HiGHS LP/QP false optimality on wide bounds**: `solvers/qp_highs.py` and `solvers/lp_highs.py` now clip any bound with magnitude `>= 1e15` to `highspy.kHighsInf` before passing to HiGHS. Bounds like discopt's default `+/-9.999e19` fall just below HiGHS's internal infinity threshold (`1e20`) and caused HiGHS to return false-optimal solutions on convex QPs with unbounded variables.
- **Single-solve starting point**: `_solve_continuous` now clips the default starting point to `+/-10` (respecting actual bounds) instead of the previous `+/-100`, preventing ipopt from exploding on exp/log NLPs with one-sided large bounds.
- **Stationary-point starting point**: Fully unbounded variables (`|lb| > 1e15` and `|ub| > 1e15`) now start at `0.5` instead of the midpoint of `0`. Zero is a stationary point of periodic functions (sin, cos) and even functions generally; starting at `0.5` lets first-order NLP methods pick a descent direction and escape local maxima of the objective. Same fix applied in `_relax/differentiable.py::_safe_x0`.
- `_solve_qp_highs` and `_solve_qp_jax` now set `SolveResult.convex_fast_path = True` when solving a detected convex QP directly, matching the semantics of the convex NLP fast path.
- **Cutting planes with bilinear terms (#35)**: `_relax/cutting_planes.py::generate_rlt_cuts` no longer emits unsound inequalities when a bilinear term has no auxiliary `w_index`. The old no-auxiliary branch produced cuts purely in the original variable space that were not valid relaxations of the product (e.g. with `x, y in [0.1, 5]` it emitted `0.1*x + 0.1*y <= 0.01`, excluding every feasible point). Since `detect_bilinear_terms` always returns `w_index=None`, every RLT cut fed into `_AugmentedEvaluator` made the NLP infeasible at every B&B node, so no incumbent could be accepted on mixed convex/nonconvex MINLPs when `cutting_planes=True`. The function now returns `[]` in that case. Fixed in `383985e`.
- `fix(estimate)`: `discopt.estimate` now uses all array observations in residuals and Fisher information, instead of dropping all but the first row.
- `fix(ci)`: cleared a clippy `collapsible_match` and repaired the T24 `vmap` path after the MILP rerouting change.

## [0.2.5] and earlier

Historical releases (`v0.2.0` through `v0.2.5`) are not backfilled in this file.
For commit-level history of those releases, see:

```bash
git log v0.2.4..v0.2.5
git log v0.2.3..v0.2.4
git log v0.2.2..v0.2.3
git log v0.2.1..v0.2.2
git log v0.2.0..v0.2.1
```

Going forward, every release will have a section above with curated entries.

[Unreleased]: https://github.com/jkitchin/discopt/compare/v0.19.0...HEAD
[0.19.0]: https://github.com/jkitchin/discopt/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/jkitchin/discopt/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/jkitchin/discopt/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/jkitchin/discopt/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/jkitchin/discopt/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/jkitchin/discopt/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/jkitchin/discopt/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/jkitchin/discopt/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/jkitchin/discopt/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/jkitchin/discopt/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/jkitchin/discopt/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/jkitchin/discopt/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jkitchin/discopt/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/jkitchin/discopt/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/jkitchin/discopt/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jkitchin/discopt/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/jkitchin/discopt/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jkitchin/discopt/compare/v0.2.5...v0.3.0
