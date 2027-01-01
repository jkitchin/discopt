# Ties on open columns: bounds in exact arithmetic (#3051)

**The defect.** Where a cost ties with the rows on a column without a bound, the reduced cost is 0 but for rounding. A
Neumaier-Shcherbina bound multiplies that rounding with infinity, so it is minus infinity, and neither other multipliers in
floating point nor costs next to these change that. It holds in every box of the *other* columns, so a search goes on for ever
with the bound of its root. Random models with coefficients such as 0.1 and 1/3 and with costs that are combinations of the rows
found it in three places.

**The LP.** `linear.rs` kept an optimal vertex only with a bound from the multipliers. It now asks `Program::exact_bound` after
those.

**The MILP tree.** `exact_bound` at the root was there already. The nodes now ask too, each for at most `SECOND_LOOK` (1/100 of the
root's work), once 100 node LPs and at least half of all have no proven bound. Two random models with 4 and 5 columns, 20 s, 1
thread:

| model | before | after |
|---|---|---|
| seed 66, one integer `>= -3` | 79,019 nodes, time limit | 105 nodes, 0.02 s, optimal |
| seed 7 | time limit | 226 nodes, 0.03 s, optimal |

Models with decimal data whose relaxation is only nearly flat along integers without bounds still end at the limit (seeds 134,
170, 100044): their bound is proven, and no split raises it.

**The spatial tree.** The same step after `bound_by_nudged_cost`, for 1/5 of that work. Three refusals in a row end it for the
search. Without that stop `prolog` of MINLPLib spent 1.45 s of 2 s on 102 calls without one proof; with it, it has the nodes it had
before. `min x - 0.2333333333333333 y + z^3 - z` over `3 x - 0.7 y >= 9.9`, `z` in `[-2, 2]`: 5 s without a bound before, one node
after.

**What came with it.** The local solves of that model ended at `y = 4e20`. There the row may miss by 50,000, as one step of `x` is
16,384 or more, and the objective was -16,387 for a true optimum of -2.7. It was never certified, but a proven bound would have
contradicted it. `PointCheck` refuses a point that misses a row by more than 1e-6 *and* whose objective is not known to 1e-4.

**No change elsewhere.** All 186 `.nl` models of `python/tests/data` with `time_limit=2 deterministic=1 threads=1`, before (`61e07fc3f`)
and after: the same status, objective, bound and nodes for every one that ends before the limit, 18.8 s and 18.7 s together.
