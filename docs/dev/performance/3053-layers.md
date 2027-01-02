# Trained spline networks: a tree over the inputs with one price per unit (2027-01-02)

*Question*: `kan_r3_h1_n4`, `n5`, `n9` and `kan_r5_h1_n3`, `n5`, `n8` of MINLPLib minimise a trained Kolmogorov-Arnold network (Liu et al. 2024) over its 3 or 5 inputs. Each spline is written with 0/1 variables, so the models have some hundred binaries, and no listed solver closes them.

*Structure*: nothing but sums of functions of one variable, in layers. With a price on the equation of each unit the whole falls apart into minima over one number each, which can be had exactly however bent a spline is. The best price of a unit is the slope of the convex envelope, at the unit's value, of everything that reads it. All that such a bound misses falls with the ranges of the units, and those fall with the box of the inputs. So 3 to 5 numbers have to be split, not some hundred 0/1 variables.

*Entry experiment*: a program of its own, outside the solver, with splines on tables: all six proved in under a minute each. So it was worth building.

*Built*: `layers.rs`. It reads a group of 0/1 variables of which exactly one is 1, with the rows that hold a variable in a piece and the columns that follow, as a piecewise cubic, in rational numbers. Any other term of one variable becomes Taylor cubics on small cells with a bound for the rest. The tree splits inputs, at most eight. Ranges of the hidden units that the model gives are used too. The point is checked on the model as given.

*Measured* (one thread): the six are proved in 0.4 to 2.7 s. Reading took 6 to 28 s at first, as the rational arithmetic ran for each cell; now it runs once for each piece.

*Outside the library*: 14 generated networks with 2 or 3 inputs, one or two hidden layers of 2 to 5 units and splines of their own; the step was not changed after they were run. At 30 s and one thread:

| | proved | total time |
|---|---|---|
| with the step | 14 of 14 | 4.8 s |
| without | 1 of 14 | 398 s |

*Checked*: the tests compare the value with brute force over the inputs on 12 random networks, and 100,000 samples of functions against the bound for what lies between two samples. The program of the entry experiment had another value for `kan_r3_h1_n3` (-0.014779 for -0.013655): it did not use the ranges that the model gives to hidden units, and its point was 1.2e-6 outside of one. What it leaves out only makes a bound lower, so its bounds for the six stand.

*Limits*: a product of two units, or more than eight inputs, is left to the search.

*Verdict*: on by default, `layers = 0` switches it off. Six new proofs.
