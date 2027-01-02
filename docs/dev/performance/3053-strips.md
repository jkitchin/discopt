# Spins that meet only near ones: overlapping strips of the graph, each solved exactly (2027-01-02)

*Question*: `chimera_selby-c16-01`, `chimera_selby-c16-02`, `chimera_mgw-c16-2031-01` and `chimera_mgw-c16-2031-02` of MINLPLib are quadratic functions of 2,030 variables of 0/1, on the graph of a quantum annealer with 16 by 16 cells of 8 spins. Their best listed bounds are 1.7 to 3.4 % above the best known values.

*Structure*: each variable meets at most six others, all near it. Elimination of one variable after the other takes 2 to the power of the front that sweeps the graph, which is 2^64 here, but a strip a few cells wide has a front of 13 to 20. The function is a sum with one part for each strip, where the strips overlap, and for every way of writing it so the sum of the least values of the parts is a bound (Lagrangian decomposition, Guignard and Kim 1987; on graphs Wainwright, Jaakkola and Willsky 2005).

*Entry experiment*: a program outside the solver with strips by hand for this one graph, 17 spins wide: all four closed in some minutes, and a checker in whole numbers confirmed each bound. So it was worth building for any graph.

*Built*: `strips.rs`.

- The graph is cut into dense blocks. Distances between blocks give the corners and the sides, and the distance from a side gives the strips, in two directions. Nothing is told about the shape.
- What the strips trade is a cost for each state of a block, of the ends of an edge or of a short cycle. A quasi-Newton method climbs the smooth bound that a temperature gives, for one temperature after the other.
- Sweeps both ways say what each state of a cell costs at least in every strip. A state that no better point can have goes. What is settled that way makes the function smaller.
- Points come from the same strips, with all variables outside of one fixed (Selby 2014), and from a pool whose points trade connected parts.
- All costs of the proof are whole numbers, whose sums stay below 2^53, so the bound has no rounding but that of the scaling, which is counted.

*The order of work*: strips with a front of 13 take seconds and say whether wider ones can do it. Where their first bound is more than 5 % off they are given up, which takes 0.1 to 0.4 s. Where they end within 1 %, the tree gets 15 s or more, up to half of the time, and then the strips with fronts of 17 and 20 run. What is left open goes back to the tree with its bound.

*Measured* (4 threads):

| | value | best listed bound | time |
|---|---|---|---|
| `chimera_mgw-c16-2031-01` | 2006 | 2068 | 11 s |
| `chimera_mgw-c16-2031-02` | 2004 | 2037 | 12 s |
| `chimera_selby-c16-02` | 743.9 | 769.4 | 245 s |
| `chimera_selby-c16-01` | 746.4 | 771.1 | 304 s |

The 19 other unconstrained 0/1 models of the library, with and without the step at 30 s and 4 threads: 13 proved in 319 s with it and 6 in 468 s without, none lost. The seven that are gained take 3 to 19 s. The turn that the tree gets in between has its price: `chimera_selby-c8-onc8-01` closes in 6 s where the wide strips follow at once, and is open by 0.2 % at 30 s now, but `chimera_mis-02` would be lost without it.

*The literature*: Juenger et al. (2021), who made these models, proved 2 of their 20 models of the kind `mgw-c16-2031` and none of the 20 of the kind `selby-c16`. We found no later proof of the latter.

*Falsified on the way*:

- That the step may run until it is done, before the tree. On sparse graphs (`chimera_k64ising`, `chimera_k64maxcut`) the tree alone needs 9 to 30 s, and the strips used up 30 s and did not close. Their first bound is 25 % off there, and 0.2 to 1.5 % on the graphs that they do close. Hence the 5 %.
- That a best point may be handed to the tree like a start from the user. The MILP engine leaves out its presolve and its restarts then, and `chimera_mis-02` lost its proof. It goes in as a point that was found.
- A longer memory of the quasi-Newton method, or keeping it from one temperature to the next, and annealing for the points: no gain, and not in the code.

*Outside the library*: grids with 1,600 and 1,350 spins, grids with diagonals, graphs of near neighbours in the plane and the graph of the annealer with 12 by 12 cells, with couplings of three kinds. Seven models were used while the step was tuned. The 14 after that showed that the slower sides of a grid with diagonals gave no strips, which was mended, and a grid with diagonals and uneven sides was added to the list. Then 16 new ones were made. At 30 s and 4 threads:

| | proved | total time |
|---|---|---|
| with the step | 12 of 16 | 203 s |
| without | 6 of 16 | 354 s |

The four that stay open have a gap of 0.05 to 0.8 % with the step and of 6 to 29 % without. The point is better with it on seven of the 16 and never worse. Of QPLIB 20 of the 23 unconstrained 0/1 models were run with and without: 13 proved either way, and the same values.

*Checked*: a second program reads each of the four models from its `.gms` text and adds up the parts in whole numbers, for the multipliers of the entry experiment. The tests compare 16 made-up functions on four graphs (a grid, a grid with diagonals, cells, a closed grid) with elimination, every value of a strip with the best of all its points, and no point that is better than the best one known has a state that was ruled out.

*Limits*: at least 30 variables, each of which meets at most 48 others, and no constraint. A graph in three dimensions, such as `toroidal3g7_6666`, has no strips with a front of 20 and is left to the tree. A graph that is closed on itself has sides that are far too long, so it gets poor strips or none.

*Verdict*: on by default, `strips = 0` switches it off. Four new proofs.
