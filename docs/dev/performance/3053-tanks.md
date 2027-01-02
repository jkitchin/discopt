# Networks of stirred tanks by the best row of tanks (2027-01-01)

*Question*: `ex8_3_2`, `ex8_3_3`, `ex8_3_4`, `ex8_3_5` and `ex8_3_9` of MINLPLib look for the best network of up to five stirred tanks with any recycle and bypass. They have 110 to 126 variables, and the best listed bounds are 27 % or more away.

*Structure*: any place may send to any other, and a relaxation that takes each product of a flow and a composition alone lets a flow that goes round and round make anything. But the compositions of all places have an upper concave hull over the amount of a reactant that only falls. Each corner of it is a supply or a tank, and what goes into that tank lies under the hull to its right. So with `N` tanks, `N` steps of one function of one variable bound every network there can be. The attainable region (Glasser, Hildebrandt and Crowe 1987) is the same idea for any number of tanks, and its bound would leave a gap open here.

*Built*: `tanks.rs`. It reads the network off the rows in rational numbers and checks the balances. If one of them fails the model is left to the search. Where a row limits the sum of the volumes, the time spent in tanks is the state instead of a reactant. The bound then goes to the search as a row on the objective, so the search is over at a point as good as that.

*Measured* (one thread, gap 1e-4): all five in 1 to 4 s.

*Checked*: a separate program with an exact recheck of its curves has the same values. In the tests made-up networks never beat the bound, a searched row of tanks comes within 2e-4 of it, three ways to write the same network agree, and four look-alikes are left alone.

*Limits*: one product and rates of the form `p(s) - q(s) y - w(s) y^2`. `ex8_3_7` asks for a ratio; the row of tanks is the best network there too, but the step does not read it. `ex8_3_8` stays open.

*Verdict*: on by default, `tanks = 0` switches it off. Five new proofs.
