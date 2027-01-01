# Ends of states from the rows, and chords between them (2027-01-01)

*Question*: `optcdeg2` (CUTEr, QPLIB 8803) is a spring with friction and a bounded control in 50,000 steps: 150,002 variables, 100,000 rows, `v_(k+1) = v_k + h (u_k - 0.02 y_k - 0.2 v_k^2)`, cost `sum y_k^2`. The best listed bound is 292.417 for a value of 293.876. That bound is the value of another listed point, which misses rows by 1e-6. The [pairs](3049-pairs.md) step reads the model, and had no bound: the states have open ends, and 5,800 of the squares have a negative multiplier.

*Structure*: once the first state and the controls have ends, the rows give ends to every later state. A square with a negative price then costs at most that price times `(v - l)(u - v)`. The multipliers of the model itself see only the point, and with them the whole of it is lost at one end. Those of the relaxation in which the square is its chord between `l` and `u` balance the two ends.

*Entry experiments* (Python, from the `.gms` text):

- 200 steps in place of 50,000, with a conic solver: 300.500 before a split and 300.502 after one, which is the optimum.
- All steps: 293.2514 with ends and the multipliers of the model (gap 2.1e-3), 293.87098 after one relaxation (1.7e-5). No tree is needed.

*Built*:

- `reach.rs`: interval propagation over the rows in the order of the model and back. `v - c v^2` is read as one function. With its two terms apart, the ends drift off at each of 50,000 steps. Every operation is rounded outwards.
- `pairs.rs`: where a gap is left after the local solves, the squares that the last multipliers bend downwards become chords, and that model is solved. Its multipliers are priced on the model as given, so the proof does not rest on the chords. At most four times, and only while each closes a tenth of the gap.

*Measured*, one thread: `optcdeg2` is proved in 35 s with a limit of 90 s, bound 293.87127 for 293.87620, no node. The 90 models of the library that the step reads and finishes in 2 s, before and after: 88 and 88 proved, no status and no value changed, total time 119 and 125 s. Of the larger ones `cont6-qq`, `dtoc5`, `camshape800` and `catmix800` are as they were. The bound of `parabol5_2_2` goes from -5.4e-4 to 3.9e-4 for a value of 5.13e-4, which leaves it open here.

*A second program* (the Python one, with multipliers and ends of its own): 293.870985.

*Falsified on the way*:

- Starting the relaxation from the multipliers of the first solve took 27 iterations for 40 in Python. In the solver it did not converge within 30 s, where a plain start takes 18 s.
- Splitting along the directions in which the Lagrange function of `parabol_p` bends down, after its states were written as functions of the controls, closed it in 55 nodes. But that took each state between its values for the least and the greatest control, and the boundary states have no ends in the model: `y^2 + 29.1 y = ...` has a second root near -15, and with it at the last step there are points of the model with a value of 2.3289 (the best listed one has 2.3163). A proof has to rule out that root at every step. `parabol_p` is still open.

*Also fixed*: the step for [stages](3042-stages.md) tried each of 50,000 starts of a chain without a look at the clock, so that `optcdeg2` ran on for more than 40 s after its limit.

*Verdict*: on by default as a part of `pairs`, `pairs = 0` switches both off. One new proof.
