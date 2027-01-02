# Cutting patterns and other nonlinear parts in whole numbers: a list of their points (2027-01-02)

*Question*: in the trim loss models `tln12`, `tls7` and `tls12` of MINLPLib a cutter takes one pattern and runs it some times, and what it makes is the product of the two. `tls` writes the same with units of 0/1 and roots, `sqrt((m + 1)^2 (n + 1)^2) = m n + m + n + 1`. The best listed bounds are 87.6 for 90.5, 7.5 for 15 and 23.5 for 96.8.

*Structure*: the products join only what belongs to one cutter, and the cutters meet only in sums. A cutter has few points that differ in these sums: 63 patterns for `tln12`. So a column for each point of each part gives a linear model that is exact (the discretization of Dantzig and Wolfe; Vanderbeck 2000), without any product. Cutters that are alike share their columns, and their order, which a tree has to go through otherwise, is gone.

*Entry experiment*: patterns by hand, an integer program over them, HiGHS on one thread: `tln12` 90.5 in 17 s, `tls7` 15 in 17 s, and `tls12` 93.8 in 63 s, which is better than the best value listed (96.8). The MILP engine of this solver closes the same four programs in 30 to 113 s with two threads. So it was worth building, and for any model with such parts.

*Built*: `lists.rs`.

- A part is what nonlinear terms join, with the rows that read no other one. All its points in whole numbers are listed, with the rows cut off on the way. A column that an equation defines follows from the others, so how a product is written makes no difference.
- Of a point only what it adds to the rows between the parts and to the objective counts.
- *Lines*: points with even steps in all of these, such as a pattern that is run once, twice and so on, are two columns: how many parts take the line, and how many steps they go in all.
- *Parts that are alike* have one list. They may differ by a fixed cost of not being idle, which is what the trim loss models have. If one has fewer points than another it gets those of the other, which keeps the bound but may leave no point, and then the search goes on with the bound.
- A point is left out if another one costs no more and adds as much to every row, as far as the row can use it.

*Measured* (4 threads):

| | value | best listed bound | time |
|---|---|---|---|
| `tln12` | 90.5 | 87.6 | 21 s |
| `tls7` | 15 | 7.5 | 7 s |
| `tls12` | 93.8 (listed 96.8) | 23.5 | 103 s |

The step takes 16 models of the library. At 30 s 15 are proved with it in 77 s and 11 without in 192 s, none is lost. `tln7`, `tln12`, `tls6` and `tls7` are gained, and `tls12` is open at that limit, with a bound of 92.7 for 10.5. `tln5` takes longer, 3.8 s for 0.6.

*Falsified on the way*:

- That a list is better than a product wherever there is one. A scan of 1,540 library models found 40 with such parts. In 24 of them no two parts are alike, and there the step gained nothing and lost some: `ex1263` to `ex1266`, `tloss` and `tltr` took 1.5 to 3.5 s for 0.1 to 0.5 s, and `lop97icx` lost its proof at 30 s. So the step is left out where no two parts are alike.
- A row that is met whatever the parts do was taken to use nothing of them. Two parts could then both change to points that add less than any of their own, and the row was no longer met, so the linear model had no point although the model had one. Found by reading the code again, before any use. Random tests had not found it, so it has a test of its own.

*Outside the library*: 16 cutting problems with new numbers, with 4 to 12 products and written like `tln`, 20 s and one thread each. None was looked at while the step was built.

| | proved | total time |
|---|---|---|
| with the step | 5 of 16 | 224 s |
| without | 3 of 16 | 272 s |

Of the 11 that stay open either way the point is better on 10 with it and worse on one (35.8 for 31.8), and the bound is better on six, worse on four by less than 2.2 %, and the same on one. So what `tln12` and `tls12` show does not hold for every problem of their size.

*Checked*: a reader of its own of the `.gms` text finds the four points right in every row without any miss, for `tls12` in 385 rows. HiGHS proves the same values on programs that an own script writes. The tests compare 1,500 made-up models (products, roots and squares, equations, fixed costs, smaller parts) with a list of all their points, and cutting stock in both ways it is written with the search without the step.

*Limits*: every variable of a part is whole or follows from whole ones, and a part has at most 20,000 points. Rows that put the parts in an order, which is a common way to write such models, make them differ, and the step is left out then.

*Verdict*: on by default, `lists = 0` switches it off. Three new proofs.
