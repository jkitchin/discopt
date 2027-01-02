# A search over the few variables that blocks share: tried and taken out (2027-01-02)

*Idea*: in a model whose blocks share at most three variables, such as the parameters of a law that every measurement follows, bound each block by itself, with prices on the shared variables from the multipliers at the best point, and split the shared variables alone.

*Measured*: `ex8_4_7` was proved in 17 s on one thread (6.7 s on four); the best listed bound leaves 0.012 %. On 20 generated models of the same kind, 10 s and one thread: 3 proved with the step and 4 without, 183 s against 167 s, a narrower gap on 7 and a wider one on 10.

*Verdict*: it helps one model that is open by 0.012 % and is no help on models that it was not made for. The code was taken out again before it was merged (commit `d62275d51` has it). What would change that: a quick test of whether the prices close most of the gap at the root, which was the difference between `ex8_4_7` and the generated ones.
