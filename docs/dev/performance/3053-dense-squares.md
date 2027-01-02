# A dense convex square part as a sum of squares with a column each (2027-01-02)

*Question*: `watercontamination0202r` of MINLPLib has 195 columns, 7 of them 0/1, and a square part with 4,371 products of 94 columns. SCIP and BARON solve it in 30 s. This solver had a bound of -1093 then for an optimum of 97.9.

*Two findings*:

- The matrix is a product of a data matrix with itself, of rank 57, in rounded numbers. Its least eigenvalue is -1e-14, so it is not convex, and the proof of convexity allows for too little. So the model went to the search for nonconvex ones.
- Made convex by a tiny shift it was no better off. As `sum_k d_k z_k^2` with 57 columns `z_k = l_k x` it was proved in 4 s.

*Why*: a tangent of each of `r` squares says as much as many tangents of their sum. That is known for cones (Vielma, Dunning, Huchette and Lubin 2017) and is what `t_k >= z_k^2` with a sum of `t_k` gives for squares.

*Built*: `dense_squares.rs`. Elimination with the largest pivot first finds the squares. What is left, with the rounding of each step, is bounded on the box of the columns and comes off the bound: 1e-6 for the model above. It is used in models with integers where a body has more than twice as many products as columns, and only if the model with the squares is proven convex.

*Falsified on the way*: that it helps wherever a part is convex. With other rows that are not convex (`nvs17` to `nvs24`) the tree splits the columns anyhow. They had fewer nodes and took 4 to 11 s for 0.1 to 3 s. Hence the proof of the whole model first.

*Measured* (one thread, 30 s): `watercontamination0202r` is proved in 13 s, `du-opt` takes 1.0 s for 4.0 and `du-opt5` 0.6 s for 2.8. `meanvarx` and `fac3` take as long as before. Of `watercontamination0303r` the optimum is found, which it was not before, and the proof is open. No other of the 1,035 models with integers is touched.

*Outside the library*: 12 generated models with 10 to 60 columns: whole numbers closest to data, a few of many columns that explain data, and shares of a fund from a short history. At 20 s and one thread:

| | proved | total time |
|---|---|---|
| with the step | 11 of 12 | 42 s |
| without | 5 of 12 | 159 s |

In the first run with it, two with 60 columns were left alone, as the rounding that is allowed was set too low. It is ten times as much now, and both are solved, in 3 and 5 s.

Binary columns alone had a way of their own, a column for each product. 12 more models, 0/1 values closest to data with 15 to 50 columns, some with at most a quarter of them at 1: 12 of 12 proved with the step (at most 9.2 s) and 6 of 12 without, with the same value where both prove it.

*Verdict*: on by default, `dense_squares = 0` switches it off.
