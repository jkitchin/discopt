# Two findings of the random models (after #3054 and #3055)

`discopt_benchmarks/scripts/oximo_fuzz` had two hard findings on the branch of #3054 and #3055, and the same two on `main` before
it: `--family allops --seeds 54505..54506` and `--family tight --seeds 54497..54498`. "Before" is the commit `ce03db62`.

## `allops` 54505: a false bound

`x + 1.0000000000045521 = log1p(tanh(norm_cdf(6.82 x)))` with `x >= -1` holds at -1 but for the last digit of the number, 1.1e-16. The
right side is 4.6e-12 there, and its inverse turns that digit into `x >= -0.9999995`. In the box that is left the row misses everywhere
by 5.1e-7. Propagation calls a box empty from 1e-6 on, so it ended "converged". The tree allows a row 1e-8, called the box empty, and
with it all values near `x = -1`: `optimal` at -3.90885, and -3.93903 is right.

**Falsified first.** That an inverse function is not exact enough. Each one is, by itself.

The fix is in all three propagations (the sweeps, the queue and probing). A box in which a row misses everywhere by more than 1e-9
(`MISSED`) is derived again with rows that may miss by 1e-6, as is done for a box with a crossed interval.

Without that 1e-9, every miss counted, and a constant row of `hda` that misses by 1.7e-16 sent each box of it into the second run: no
node in 8 s and the bound -141,697, for 1 node and -6,965 before and now.

The solver had the better point before the proof, from another method, and lost it. Now a proof that a point on its rows refutes ends
the solve `unresolved`, and the next method starts from the better of two points. Neither is needed for this model any more.

| | before | after |
|---|---|---|
| `allops` 54505 | `optimal` -3.90885 | `optimal` -3.93903 |
| 185 `.nl` models of `python/tests/data`, 2 s, `deterministic=1` | 149 proofs, 28,810 nodes, 16.6 s | the same proofs and nodes, 16.7 s |
| `oximo_fuzz`, seeds 54400..55200 of all families | 2 hard findings | 0 |
| seeds 61000..61800 | not run | 0 |

The last two rows are 12,518 comparisons. 300 random models as in `3054-3055-far-out-and-open-ends.md`: none falsely closed.

## `tight` 54497: a false alarm

A row leaves `x1^2 = 5.1e-16`, so `-x1` is -2.25e-8 at best, and the bound -4.2e-8 is right. The fuzzer's point had `x1 = 3.0e-7`. It
misses the row by 9.5e-15 of its side, less than the 1e-14 that counts as feasible there, and that miss is worth 2.8e-7 of the
objective. Now a point disproves a bound only if it stays better where a move of at most 1e-6 in each variable brings it to the least
miss. The others are a soft finding. In the 12,518 comparisons that is this one alone, and with the solver from before the fix
`allops` 54505 is still a hard one.
