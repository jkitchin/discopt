# The height of a chain times its length: one sum by the steps of the other (2027-01-01)

*Question*: `chain50`, `100`, `200` and `400` (the hanging chain of the COPS collection) have the best listed bounds 0.17, 0.09, 0.08 and 0.10 (ANTIGONE, on their pages at minlplib.org; those of the other solvers are between -33 and -862) for values near 5.07. The tree here had 0.79, 0.63, 0.40 and -1324 after 10 s, and the bounds get worse as the grid gets finer.

*Structure*: the cost is `sum_k w_k sqrt(1 + u_k^2) x_k`, with heights `x_k` that the slopes `u` add up, and a row says `sum_k w_k sqrt(1 + u_k^2) = 4`. The cost weighs one running sum by the steps of another one whose end is known. Summed by the steps of the height instead, the cost is `4 x_0` plus each step of the height times the length still to come. The heights are gone. The only number that goes from one slope to the next is the length so far, and where the height ends gets a price.

*Entry experiments* (Python, from the formula of the model):

- A table over two numbers, height and length: too slow, as the landscape is flat and needs a fine grid everywhere.
- One quadratic function for each stage as a certificate: what is left over the stages adds up to 14 to 52 times the value.
- A table over the length alone with a linear price on the end of the length: 82 % short for every size. With the price `1/2 (s - 4)^2` beside it: 1.1e-5 with 1,000 steps, 4.4e-7 with 4,000. With half of that square 38 % are left. The square has to outweigh what a step can gain, `r g(u) >= |d(u)|`, and that is how it is chosen now.

*Built*: `running.rs`. It reads models whose states are in a line, each the one before it plus functions of controls, and whose cost weighs them by functions that one row adds up. The rule for the sum does not matter (trapezoid, midpoint, left or right end), nor do other costs of states and controls. Up to 8 further rows over the controls get a price. Prices come from the condition that the cost is flat at the best point.

- For given controls the least cost minus the square is a linear function of the length so far, so the least over all controls is concave, and lines between the values of the table are below it. The table takes the concave hull of its values, which also says what is beyond its ends.
- Between two values of a control the cost is at most an eighth of the square of their distance times the largest second derivative below the lower end, in interval arithmetic.
- All tables have the same step. So for one value of a control the next table is read at a fixed distance, and the loop over the length is plain arithmetic.
- The box is split at a control where the best way by the tables is far from the point, and each part has its own prices.

*Falsified on the way*: that one set of prices is enough. The experiment had cut the slopes at 150. Over their whole range the first slope of `chain100` can take three quarters of the length at once: the rule counts that length at the height of its lower end, and a linear price for the end of the chain lets it pay for where it then is. The bound was 1.82. Three parts of that one control close it, with bounds 5.0695, 6.50 and 6.60.

*Measured* (one thread): `chain50` 0.4 s, `chain100` 0.9 s, `chain200` 2.0 s, `chain400` 4.3 s, each with 5 nodes. Of all 1,609 models of the library the step reads these four and no other. Where it does not apply it costs the reading of the model: 0.15 s for `optcdeg2` with 150,002 variables, 0.5 s for `trainf` with 40,000.

*Checked*: a second program (numpy, prices from the path of a Newton method, the whole range of the slopes, no terms for errors) has 5.0722036, 5.0696661, 5.0686805 and 5.0681845 for the first part and more than 6.49 for the others. Its formula is the `.gms` text at 20 random points (3,790 rows, off by 3e-15 at most).

*Limits, found in review*: values of a control that no point can have, as `g` is above what its row adds up to, were still refined to full accuracy and then thrown away, and the table was as long as the largest `g`. With `g = u^2 exp(-u)` on a wide box a solve with a limit of 5 s took 22 s (104 s on a still wider one), and another asked for 80 GB. Such values are now passed over in growing steps, kept ones have at most twice the sum of the row, all tries count, and the clock is looked at in between. The three models end in 5.0 s (at the limit), 2.3 s and 8 ms, the last two solved.

*Not done*: models in which the last state is a product too, or where two rows add up what weighs the states.

*Verdict*: on by default, `running_sums = 0` switches it off. Four new proofs.
