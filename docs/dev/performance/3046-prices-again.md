# Prices again from a better point, and factors that the LP does not see (2027-01-01)

Two weaknesses that trial runs of the strategy agent showed. Both are in the Rust solver.

## 1. Prices that go stale

*Question*: for blocks without a scale that linear rows hold together (phases in equilibrium), `linked.rs` prices the rows at the best point of the root and searches each block once (`performance-plan.md`, section 311). On a mixture of one gas and two liquids the bound was the same to all digits at 30 s and at 120 s. With the better point as the start the same binary proved the model in 2 s, but only with a limit of 16 s or more.

*Why*: two things.

- If a block costs less elsewhere at the multipliers of a point, that point is not the optimum (or the model has too few copies of the block), and no search of the blocks closes the gap at these multipliers. The step ended there.
- The step had a third of the time limit, a face of a block a share of half of that, and a face that was not done was not searched again.

*Entry experiment*: 120 random mixtures of 2 or 3 components in 2 or 3 phases (NRTL, UNIQUAC, Redlich-Kister; some with a gas) and `ex6_2_5` to `ex6_2_14`. Of the first 40, the old binary proved 18 within 6 s. Expected of the change: 30 or more; below 24 it would have been dropped.

*Built*, as the model is minimised:

1. *Look*: at most 30 nodes for each kind of block. If one costs less than at the point, by more than its part of the gap, go to 3.
2. *Search*: each kind of block to its part of the gap, until 85 % of the time. Nothing below: done. Otherwise go to 3.
3. *Step*: put `t` times the cheaper point of the block into the model, for `t = 1, 1/2, ...`, and let the others make room in the rows. Any size of a block without a scale costs the same by the multipliers, so the sizes change first, and then the values in proportion (least squares). For `t` small enough the model costs less. The cheapest of these points starts a local solve with the multipliers as they are and a small barrier.
4. New multipliers, and again from 1, at most 10 times.

`by_faces` gives each face an equal part of half of the time and of the nodes, and what is then open what is left until 85 %.

*Measured*, limit 6 s, three at a time on 4 cores:

| | old | new |
|---|---|---|
| 120 mixtures and 10 `ex6_2_*`, proved | 77 | 127 |
| the mixture of the question, limit 12 s | open at 12 s | 3.1 s |

- For four the old binary had a worse point after 6 s. For one of them it still had it after 3,000 nodes and 27 s: -0.23188, a local optimum, where the optimum is -0.23277. That one is proved in 1.6 s now.
- Four runs of builds just before the last one proved 128. Two models are at the limit of 6 s and are proved or not with the load of the machine.
- 780 comparisons of a bound of one run with the point of another: none is beyond it.
- Of the 74 models in `python/tests/data/minlplib_nl` at 5 s, 57 are proved by both. 54 of these are the same in value, bound and nodes, and the other three are the same when run again without load.
- `kriging_peaks-*`, `ann_peaks_*` and `pricing050`, which also have rows that are priced: the same nodes and bounds at the same node limit.

*What did not work*

- Starts that break the rows (the cheaper block put in, the rest as it was): the local solver took the block back to where it was, in 9 of 9 solves on each of three models.
- Starts that keep the rows, with the usual barrier: the start was better than the old point, and the solver left it for the old one.
- Room from all others in proportion, without changing sizes first: where two phases are the same and one is replaced, the third one got a part of it and no step was better.
- The own multipliers of the local solver at the point, in place of those by least squares: worse, as it is held at the point and a part of the force is then on the bounds.
- The barrier parameter as one more unknown of the least squares: no change. It was to close the model named next.

*Left*: one mixture (`uniquac010`) stays 0.06 % open at any limit. A large amount is next to its upper end, which its balance gives anyway, and the multiplier of that balance is off by 1.5e-5. The blocks of `uniquac026` need more than 6 s.

*Verdict*: on, as the step was before (option `faces`).

## 2. A factor that the LP does not see

*Question*: a convex model with 50 terms `x^2 / (y + 1e-6)` in one row, a linear objective and 0/1 variables searched 451 nodes and had no bound.

*Why*: `has_unscalable_tiny_entry` in `milp_driver.rs` (#1296) takes back every bound of a tree with an entry that is below 1e-10 beside the others of its row and column and can still move the row. One factor was 9.3e-11, on a term that goes to 1e6. The check is right: the LP works as if the entry were not there.

*Built* (`in_units_of_their_factors` in `convex_model.rs`): the column of such a term is the solver's own, so its unit is free. The factor goes into the term, as a power of 2, in rows where it is below 1e-9 beside the largest. A term that other rows read too gets a second column. There is also a line in the log if a bound is taken back for this reason.

*Measured*: the model has a bound from its first node on, and a gap of 1.0 % after 10 s. In a small model of the same form with factors of 1e-9 to 1e-12, all 8 variants are proved in 3 nodes; the old binary left the four smallest open after 10 s and 12,000 to 41,000 nodes. Models without such a factor are built as before (the 74 above).

*A wrong guess first*: tangents with slopes of 1e7 beside 1e-4 in one column. A print of the entry that failed the check showed the factor.
