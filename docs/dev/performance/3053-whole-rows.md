# Models in few variables with many terms: each row as a whole (2027-01-02)

*Question*: `eg_int_s`, `eg_disc_s` and `eg_disc2_s` of MINLPLib have 7 true variables and four Gaussian process models of about 90 terms each. The best listed bounds are 2, 42 and 100 % below the best known values.

*Structure*: a trained surrogate is a sum of bells with weights of both signs that nearly cancel. A relaxation bounds each bell alone, so its bound is off by the sum of all weights until the boxes are tiny. The tree also splits columns that only follow from the 7 variables.

*Built*: `whole_rows.rs` splits the true variables alone, at most 8, and takes each row as its Taylor polynomial of degree 3 at the middle of the box with a bound for the rest (`taylor.rs`). The derivatives of all terms are added before anything is bounded. Columns that equations define are written out. On each box the rows cut the box by their linear parts. What no row closes may still fall by a sum of rows with the weights of a linear program; that sum is bounded as a whole again, so wrong weights make it weak and not false.

*Measured* (one thread, gap 1e-4): `eg_int_s` 4 s, `eg_disc_s` 23 s, `eg_disc2_s` 136 s.

*Falsified on the way*: that the step may simply run first. In its first form it took half of the time limit on small models that the tree closes at once: 42 proved with it and 43 without, 175 s against 138 s. Now a tree that would need more than 3e5 boxes at its rate so far is given up, and a model needs at least 10 terms for each variable. On the 28 other models of the library that it reads and that are not trivial: 21 proved with and without it, 108 s against 114 s.

*Outside the library*: generated surrogates, Gaussian processes in 3 and 5 variables and tanh networks in 4, one surrogate as objective and one as constraint. Twelve were used while the step was tuned. Twelve new ones were made after that: all proved in at most 3.2 s, and 5 of 12 in 20 s without the step.

*Checked*: a separate C program with bounds of its own and a checker for its tree has the same three values.

*Verdict*: on by default, `whole_rows = 0` switches it off. Three new proofs.
