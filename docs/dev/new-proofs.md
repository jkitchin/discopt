# MINLPLib models proved here that no listed solver has closed

A model counts when none of the dual bounds on its page at minlplib.org is within 1e-4 (relative) of the best known value, and
it is proved to that gap here. The value is the one already listed, but for four of the layouts (`faclay60` to `80`) and `tls12`,
where it is better too. State of the pages: 2027-01-02. **94 models, 86 of them by discopt itself.**

| models | value | best listed bound | method, and its section in `performance-plan.md` or its record | time |
|---|---|---|---|---|
| `sporttournament40`, `42`, `44`, `46`, `48`, `50` | 746, 850, 922, 1034, 1154, 1198 | 756, 862, 932, 1048, 1170, 1218 | elimination in integers, 308 | 2.3 to 18 s; 59 and 107 s |
| `autocorr_bern35-35fix`, `40-40`, `45-45` | -41068, -68064, -112916 | -71356, -78365, -142415 | fixing signs, 309 | 1.4 s, 4 and 38 s with four threads |
| `autocorr_bern50-38`, `50-50` | -233432, -168296 | -270364, -246094 | fixing signs, 309 | 244 and 551 s with four threads |
| `hadamard_6` | 9 | 9.75 | fixing signs, 309 | 5.5 s with two threads |
| `ex6_2_5`, `ex6_2_7`, `ex6_2_13` | -70.75208, -0.1608476, -0.2162094 | -111.42, -1.067, -0.2162312 | faces and linked phases, 311 | under 1 s |
| `powerflow0030p`, `0039p`, `0118p` | 576.893, 41869.05, 129657.09 | 572.840, 41818.28, 127641.12 | semidefinite relaxation, 312 | 0.5, 0.4, 6.5 s |
| `powerflow0039r`, `0118r` | 41869.05, 129657.09 | 41804.88, 126250.18 | Shor relaxation, 239 and 240 | 0.2, 2.8 s with `relaxation=shor` |
| `transswitch0014r`, `0014p` | 8082.58 | 0, 7622.89 | tree over switches, 312 | 2.7, 4.4 s with four threads |
| `transswitch0030r`, `0030p` | 573.918 | 0, 0 | tree over switches, 312 | 22, 43 s with four threads |
| `transswitch0039r`, `0039p` | 41866.12 | 27081.57, 19029.24 | tree over switches, 312 | 6.5, 6.0 s with four threads |
| `etamac` | -15.294676 | -15.405671 | convex sides at their multipliers, 315 | 0.04 s |
| `arki0010`, `arki0009` | -187908.69, -207096.55 | -266287.17, -312225.76 | convex sides at their multipliers, 315 | 4, 13 s with four threads |
| `dtoc5` | 5.389672 | 0.002431 | convex sides at their multipliers, 315 | 17 to 20 s with four threads |
| `pricing050` | -1813.829078 (max) | -1534.3281 | every row priced, 316 | 0.3 s |
| `lnts100`, `lnts200`, `lnts400` | 0.5545954, 0.5545770, 0.5545724 | 0.5529904, 0.5521987, 0.5520440 | time step divided out, [time step](performance/3042-time-step.md) | 1.2, 2.2, 4.6 s |
| `catmix100`, `200`, `400`, `800` | -0.04806939, -0.04805912, -0.04805652, -0.04805584 | -0.06655801, -0.07254639, -0.65810523, -1.48896963 | stages by dynamic programming, [stages](performance/3042-stages.md) | 0.5, 0.9, 1.6, 6.2 s |
| `camshape200`, `400`, `800` | -4.27850023, -4.27569663, -4.27430687 | -4.63229055, -4.97265746, -5.12584096 | ratios of neighbours, [ratios](performance/3042-ratios.md) | 0.3, 0.6, 0.5 s |
| `pooling_digabel19` | -4539.912185 | -4540.616376 | flows through a pool (#3013), 317 | 3.5 s |
| `hvycrash` | -0.2185 | -218500000 | rows written shorter by an equation of two terms, [two-term rows](performance/3049-two-term-rows.md) | 0.8 s |
| `cont6-qq` | 1.3119965 | 1.30510367 | one local solve and every pair of variables at its least value, [pairs](performance/3049-pairs.md) | 15.5 s |
| `optcdeg2` | 293.8762 | 292.4171 | ends of states from the rows, and chords between them, [reach](performance/3049-reach.md) | 35 s |
| `pindyck` | -1170.486285 | -1437.941134 | second derivatives between two feasible points, in one matrix, [second order](performance/3049-second-order.md) | 0.04 s |
| `chain50`, `chain100`, `chain200`, `chain400` | 5.0722615, 5.0697846, 5.0689173, 5.0686217 | 0.1745, 0.0937, 0.0826, 0.0956 | table over the length so far, [running sums](performance/3049-running-sums.md) | 0.4, 0.9, 2.0, 4.3 s |
| `knp3-12` | 1.10557281 (max) | 2.18181818 | polynomial that is positive on the sphere, [sphere](performance/3053-sphere.md) | 0.05 s |
| `ex8_3_2`, `3`, `4`, `5`, `9` | -0.41233, -0.41660, -3.57998, -0.06912, -0.76300 | -0.57894, -0.57979, -4.55691, -0.59710, -1 | best row of stirred tanks, [tanks](performance/3053-tanks.md) | 1 to 4 s |
| `eg_int_s`, `eg_disc_s`, `eg_disc2_s` | 6.45310, 5.76054, 5.64210 | 6.32630, 3.36596, 0 | every row as a whole, [whole rows](performance/3053-whole-rows.md) | 4, 23, 136 s |
| `sfacloc1_3_80`, `3_90`, `3_95` | 8.52307, 11.62199, 12.30251 | 6.13321, 8.47653, 7.45769 | grid of the kinks, [places](performance/3053-places.md) | 17, 3.4, 11 s |
| `sfacloc1_4_80`, `4_90`, `4_95` | 7.87910, 10.45746, 11.18412 | 1.80666, 2.39606, 2.10310 | the same | 249, 92, 32 s |
| `kan_r3_h1_n4`, `n5`, `n9` | 0.00278124, -0.01104266, 0.01296367 | 0.0003908, -0.01302849, 0.0081425 | tree over the inputs, [layers](performance/3053-layers.md) | 0.4 to 2.7 s |
| `kan_r5_h1_n3`, `n5`, `n8` | -262.86420, 0.27258429, 0.06932834 | -789.7402, 0.26787523, -45.004624 | the same | 0.4 to 2.7 s |
| `faclay33`, `35` | 60704, 69439 | 57704.9, 63843.3 | a small matrix for each thing, [orders](performance/3053-orders.md) | 2.0, 1.8 s with four threads |
| `faclay60`, `70`, `75`, `80` | 1477834, 1528537, 2393456, 2069097.5 (listed 1511914, 1579344, 2438884, 2161525.5) | 1082104, 1005369, 1466160, 1175994 | the same | 42, 103, 151, 364 s with four threads |
| `chimera_mgw-c16-2031-01`, `02` | 2006, 2004 (max) | 2068, 2037 | overlapping strips, [strips](performance/3053-strips.md) | 11, 12 s with four threads |
| `chimera_selby-c16-01`, `02` | 746.4, 743.9 (max) | 771.1, 769.4 | the same | 304, 245 s with four threads |
| `qap`, `qapw` | 388214 | 305681, 306621.7 | a small assignment problem for each choice, [assignments](performance/3053-assignments.md) | 4 s with two threads |
| `tln12`, `tls7` | 90.5, 15 | 87.6, 7.5 | list of cutting patterns, [lists](performance/3053-lists.md) | 21, 7 s with four threads |
| `tls12` | 93.8 (listed 96.8) | 23.5495 | the same | 103 s with four threads |
| `acopf_case1354pegase_qcqp` | 74069.35457 | 23037.69 | semidefinite relaxation over the cliques of the network, a separate program, **not in discopt** | |
| `ex8_3_7` | -1.23261917 | -3.01204864 | the best network for such a ratio is a row of tanks, a separate program, **not in discopt** | |
| `waterund25` | 410.6353929 | 410.5445 | tree over the concentrations at the outlets, a separate program, **not in discopt** | |
| `bayes2_20`, `bayes2_30` | 3.2608814e-4, 1.0751546e-4 | 3.2461e-4, 1.0741e-4 | a form in 10 variables and a tree of linear programs, a separate program, **not in discopt** | |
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
- `knp3-12`: the polynomial of the icosahedron in exact arithmetic.
- `ex8_3`: a second program for the row of tanks, with an exact recheck of its curves. `ex8_3_7`: the proof by hand, and the row of
  five tanks by SCIP and by a dynamic program.
- `eg`: a second program (C) with bounds of its own and a checker for its tree.
- `sfacloc1`: HiGHS on the program in integers written by hand, and a second program without an integer solver.
- `kan`: a second program (C++), and the points in every row and bound of the `.gms` text.
- `faclay`: a second program reads the `.gms` text in exact fractions, puts the order into every row, and checks the multipliers with
  Cholesky factors: 60701.9, 69438.98, 1477749.7, 1528389.8, 2393218.8 and 2068911.2.
- `chimera`: a second program reads the `.gms` text and adds up the strips in whole numbers, which leaves no point that is one unit better.
- `qap`, `qapw`: every cost in the `.gms` text is that of `tai15a` in QAPLIB (50,625 pairs), whose listed optimum is the value.
- `tln12`, `tls7`, `tls12`: a reader of its own of the `.gms` text finds the point right in every row, without any miss (73, 155
  and 385 rows). HiGHS, on a program over the patterns that an own script writes, proves the same values.
- `acopf_case1354pegase_qcqp`: exact fractions from the `.gms` text and Cholesky factors of every matrix: 74062.6568, which is 9.0e-5 below the value.
- `waterund25`: a checker rebuilds the 29,176 leaves of the tree from the `.nl` file and bounds each by duality: 410.598436.
- `bayes2`: the form in 10 variables against the `.gms` text at 600 random points; no second tree yet.
- `hadamard`: one program; the values agree with the maximal determinants in OEIS A003432.

Not new to mathematics: the maximal determinants are known. That a planner's problem with concave production is convex,
and that prices prove its solution, is what such models are built on; the solvers on the list treat them as nonconvex.
The `ex6_2` models come from a handbook of test problems and were probably solved by special methods there. Shor's
relaxation is known to be exact for IEEE networks (Lavaei and Low 2012), and Kocuk, Dey and Sun (2017) report gaps of
0.01 to 0.03 % for switching on similar data. The value of `knp3-12` is a theorem of Fejes Toth (1943). Layouts of up to 81 departments are solved by methods made for them
(Schwiddessen 2022), and those of 60 to 80 here were within 0.05 to 0.34 % in Hungerlaender and Rendl (2011). Juenger et al. (2021),
who made the `chimera` models, proved 2 of their 20 models of the kind `mgw-c16-2031` and none of the kind `selby-c16`. `qap` and `qapw` are `tai15a` of
QAPLIB, which lists it as solved. For the others
no earlier proof is known to us, which is not a claim that there is none.

`ex6_2_13` is a close call: the best listed bound is off by 1.01e-4. The best listed bound of `optcdeg2` is the value of another
listed point, which misses rows by 1e-6: to that tolerance Gurobi had closed it.

Not counted: `powerflow0300r` has no feasible point, by the second program, but its twin in polar coordinates is listed as
infeasible already. Nor are `ex8_4_7`, whose proof was in a step that was taken out again ([few shared](performance/3053-few-shared.md)), and
three `mpbp` models, which a paper of 2026 may have solved.

`polygon25`, `50`, `75` and `100` (the largest polygon in which no two corners are more than 1 apart) are settled by a theorem and not by
discopt, so they are not counted either. By Reinhardt (1922) the area is at most `n/2 cos(pi/n) tan(pi/(2n))`, and for odd `n` the regular
polygon has it. The points listed for them are not the best: the regular polygon has 0.780232079 and 0.784823993 for 25 and 75
corners (listed 0.779751048 and 0.784463757), and a regular one with a further corner 0.784069543 and 0.785070627 for 50 and 100
(listed 0.783875108 and 0.785056138), at most 4.7e-5 below the limit. All hold every row of the `.gms` text to 5e-16.
