# MINLPLib models proved here that no listed solver has closed

A model counts when none of the dual bounds on its page at minlplib.org is within 1e-4 (relative) of the best known value, and
it is proved to that gap here. In every case the value is the one already listed: what is new is the proof. State of the pages:
2027-01-01. **53 models, 50 of them by discopt itself.**

| models | value | best listed bound | method, and its section in `performance-plan.md` or its record | time |
|---|---|---|---|---|
| `sporttournament40`, `42`, `44`, `46`, `48`, `50` | 746, 850, 922, 1034, 1154, 1198 | 756, 862, 932, 1048, 1170, 1218 | elimination in integers, 308 | 2.3 to 18 s; 59 and 107 s |
| `autocorr_bern35-35fix`, `40-40`, `45-45` | -41068, -68064, -112916 | -71356, -189737, -410399 | fixing signs, 309 | 1.4 s, 4 and 38 s with four threads |
| `autocorr_bern50-38`, `50-50` | -233432, -168296 | -1002170, -791904 | fixing signs, 309 | 244 and 551 s with four threads |
| `hadamard_6` | 9 | 9.75 | fixing signs, 309 | 5.5 s with two threads |
| `ex6_2_5`, `ex6_2_7`, `ex6_2_13` | -70.75208, -0.1608476, -0.2162094 | -111.42, -1.067, -0.2162312 | faces and linked phases, 311 | under 1 s |
| `powerflow0030p`, `0039p`, `0118p` | 576.893, 41869.05, 129657.09 | 572.840, 41818.28, 127641.12 | semidefinite relaxation, 312 | 0.5, 0.4, 6.5 s |
| `powerflow0039r`, `0118r` | 41869.05, 129657.09 | 41804.88, 126250.18 | Shor relaxation, 239 and 240 | 0.2, 2.8 s with `relaxation=shor` |
| `transswitch0014r`, `0014p` | 8082.58 | 0, 7622.89 | tree over switches, 312 | 2.7, 4.4 s with four threads |
| `transswitch0030r`, `0030p` | 573.918 | 0, 0 | tree over switches, 312 | 22, 43 s with four threads |
| `transswitch0039r`, `0039p` | 41866.12 | 27081.57, 19029.24 | tree over switches, 312 | 6.5, 6.0 s with four threads |
| `etamac` | -15.294676 | -15.405671 | convex sides at their multipliers, 315 | 0.02 s |
| `arki0010`, `arki0009` | -187908.69, -207096.55 | -266287.17, -312225.76 | convex sides at their multipliers, 315 | 4, 13 s with four threads |
| `dtoc5` | 5.389672 | 0.002431 | convex sides at their multipliers, 315 | 17 to 20 s with four threads |
| `pricing050` | -1813.829078 (max) | -1534.3281 | every row priced, 316 | 0.3 s |
| `lnts100`, `lnts200`, `lnts400` | 0.5545954, 0.5545770, 0.5545724 | 0.5529904, 0.5521987, 0.5520440 | time step divided out, [time step](performance/3042-time-step.md) | 1.2, 2.2, 4.6 s |
| `catmix100`, `200`, `400`, `800` | -0.04806939, -0.04805912, -0.04805652, -0.04805584 | -0.06655801, -0.07254639, -0.65810523, -1.48896963 | stages by dynamic programming, [stages](performance/3042-stages.md) | 0.5, 0.9, 1.6, 6.2 s |
| `camshape200`, `400`, `800` | -4.27850023, -4.27569663, -4.27430687 | -4.63229055, -4.97265746, -5.12584096 | ratios of neighbours, [ratios](performance/3042-ratios.md) | 0.15, 0.25, 0.50 s |
| `pooling_digabel19` | -4539.912185 | -4540.616376 | flows through a pool (#3013), 317 | 2.7 s |
| `hvycrash` | -0.2185 | -218500000 | rows written shorter by an equation of two terms, [two-term rows](performance/3045-two-term-rows.md) | 0.8 s |
| `cont6-qq` | 1.3119965 | 1.30510367 | one local solve and every pair of variables at its least value, [pairs](performance/3045-pairs.md) | 15.5 s |
| `optcdeg2` | 293.8762 | 292.4171 | ends of states from the rows, and chords between them, [reach](performance/3045-reach.md) | 35 s |
| `pindyck` | -1170.486285 | -1437.941134 | second derivatives between two feasible points, in one matrix, [second order](performance/3045-second-order.md) | 0.04 s |
| `chain50`, `chain100`, `chain200`, `chain400` | 5.0722615, 5.0697846, 5.0689173, 5.0686217 | 0.1745, 0.0937, 0.0826, 0.0956 | table over the length so far, [running sums](performance/3045-running-sums.md) | 0.4, 0.9, 2.0, 4.3 s |
| `hadamard_7`, `8`, `9` | 32, 56, 144 | 582, 9373, 116413 | a separate row search with a bound on the Gram determinant, **not in discopt** | |

How each was checked, besides the solver's own proof:

- `sporttournament`, `autocorr_bern`: the listed point in integers. `40` and `42`, and all of `autocorr_bern`, also by a second
  program, for the latter with the polynomial compared term by term with the file.
- `ex6_2`: each phase bounded with outward rounding by a second program.
- `powerflow`: a second program bounds the Lagrange function by the smallest eigenvalue of its matrix, from the `.gms` text.
- `transswitch`: a second program with its own tree and another conic solver, from the `.gms` text; for `0030p` through `0030r`,
  whose rows are all rows of the other in rectangular coordinates.
- `etamac`, `arki`: a linear program from the `.gms` text (HiGHS). Every production function is replaced by what its unit
  cost function at the prices of the best point says about it (Shephard's duality), logarithms, roots and squares by tangents.
  Bounds -15.2946758, -187908.6905 and -207096.6232.
- `dtoc5`: the Lagrange function from the `.gms` text is a sum of quadratics of one variable each, minimised in exact
  rationals: 5.38967211918.
- `pricing050`: a second program from the `.gms` text, with multipliers by least squares and each variable over 400,000 cells,
  on which the second derivative bounds how far a function can go below its ends: at most -1813.82907843.
- `lnts`: a bound in closed form. With speeds over `h` and heights over `h^2` the ends of the path are three sums of cosines
  and sines of the angles, and at two multipliers each angle is chosen by itself. It is within 1e-8 of the value. That
  this formula is the model was checked with every row of the `.gms` text at random points (8,400 rows).
- `catmix`: a second program (Python) with the same recursion from the formula of the model, on a grid that does not adapt:
  -0.04807079, -0.04806192, -0.04805903 and -0.04805772, all within 1e-4 of the value. That the formula is the model was checked
  with every row of the `.gms` text at random points (18,024 rows).
- `pooling_digabel19`: no second program yet.
- `camshape`: a recursion in exact rationals from the `.gms` text, one step for each radius: -4.278500232993, -4.275688478926
  and -4.274274141954. The values listed for `400` and `800` are lower than these by 2e-6 and 8e-6 (relative), as their points
  miss some rows by the tolerance.
- `hvycrash`: the point in arithmetic with 40 digits from the text of the model (no row off by more than 3.3e-14), and by hand
  from two rows that every step adds exactly -0.00437, 50 times.
- `cont6-qq`: a second program (Python, double precision) from the `.gms` text, with multipliers by a linear solve at the listed
  point and the least value of each pair in closed form: 1.3119964795.
- `optcdeg2`: a second program (Python, double precision) from the `.gms` text, with multipliers and ends of states of its own: 293.870985.
- `pindyck`: a second program (Python, double precision) from the `.gms` text, with derivatives, ends and a choice of variables of its own, makes the
  same test, and it holds. None of 34,676 random feasible points is better.
- `chain`: a second program (numpy, double precision, without terms for the errors of its grid) for each part of the first
  slope: 5.0722036, 5.0696661, 5.0686805 and 5.0681845, and more than 6.49 for the other parts. Its formula was checked with every
  row of the `.gms` text at random points (3,790 rows).
- `hadamard`: one program; the values agree with the maximal determinants in OEIS A003432.

Not new to mathematics: the maximal determinants are known. That a planner's problem with concave production is convex,
and that prices prove its solution, is what such models are built on; the solvers on the list treat them as nonconvex.
The `ex6_2` models come from a handbook of test problems and were probably solved by special methods there. Shor's
relaxation is known to be exact for IEEE networks (Lavaei and Low 2012), and Kocuk, Dey and Sun (2017) report gaps of
0.01 to 0.03 % for switching on similar data. For the others no earlier proof is known to us, which is not a claim that
there is none.

`ex6_2_13` is a close call: the best listed bound is off by 1.01e-4. The best listed bound of `optcdeg2` is the value of another
listed point, which misses rows by 1e-6: to that tolerance Gurobi had closed it.

Not counted: `powerflow0300r` has no feasible point, by the second program, but its twin in polar coordinates is listed as
infeasible already. Looked at and not proved: `ex8_3_*`, section 313.

`polygon25`, `50`, `75` and `100` (the largest polygon in which no two corners are more than 1 apart) are settled by a theorem and not by
discopt, so they are not counted either. By Reinhardt (1922) the area is at most `n/2 cos(pi/n) tan(pi/(2n))`, and for odd `n` the regular
polygon has it. The points listed for them are not the best: the regular polygon has 0.780232079 and 0.784823993 for 25 and 75
corners (listed 0.779751048 and 0.784463757), and a regular one with a further corner 0.784069543 and 0.785070627 for 50 and 100
(listed 0.783875108 and 0.785056138), at most 4.7e-5 below the limit. All hold every row of the `.gms` text to 5e-16.
