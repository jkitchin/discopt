# Facilities with rectangular distances are on a grid (2027-01-02)

*Question*: `sfacloc1_3_80`, `3_90`, `3_95`, `4_80`, `4_90` and `4_95` of MINLPLib place 3 or 4 facilities for 15 customers in the plane and decide which customers ask for more. Their best listed bounds (all from Gurobi) are 27 to 81 % below the best known values.

*Structure*: the cost is a share times a demand times `|x - a| + |y - b|`. For given shares and demands that is a sum of convex piecewise linear functions of one coordinate each, with weights that are not negative. So some best point has every coordinate at that of a customer (Wendell and Hurter 1973 for location models of this kind; Hanan 1966 for networks of lines). A tree that splits coordinates and shares never uses this.

*Entry experiment*: the median problem on the grid of 225 places, written by hand and given to HiGHS: optimal in 0.5 to 13.6 s for five of the six. Then the same problems by the MILP engine here, one thread: `3_95` in 7.6 s, `3_90` in 9.6 s, `4_95` in 28.6 s, and `4_80` open after 100 s at 3.4 %. So it was worth building.

*Built*: `places.rs`. It reads a model whose products are a continuous share times a distance, perhaps times a 0/1 variable, where the distance is the greatest of linear functions of one coordinate each, in one column or in several. The slopes to both sides may differ, and a distance may have a flat part. The kinks of these functions make the grid, with the end of a coordinate where a function goes on falling there. All facilities have to be alike, and then only their number at each place counts, so the program has no copies of one solution. An order of the facilities in the model is a choice of names and is met again in the point that goes back. The point is checked on the model as given.

*Measured* (one thread): `3_95` 11 s, `3_90` 3.4 s, `3_80` 17 s, `4_95` 32 s, `4_90` 92 s, `4_80` 249 s. All six are proved.

*Outside the library*: twelve generated models with 2 or 3 facilities, 6 to 12 customers, even and uneven slopes, with and without decisions on the demand; the step was not changed after they were run. At 30 s and one thread:

| | proved | total time |
|---|---|---|
| with the step | 12 of 12 | 7 s |
| without | 2 of 12 | 322 s |

Without the step the point was also worse for three of the ten that were left open. Of 1350 models of MINLPLib the step reads nine, all named `sfacloc1_*`; every other one is left as it was, at the cost of the look.

*Checked*: twelve random models in the tests against the best of all places, decisions and shares, found by enumeration. For the six models a second program of its own, and HiGHS on the program written by hand, have the same values.

*Limits*: facilities that differ (another capacity, another cost) are left to the search, as are shares that are 0/1 themselves. At most 4,096 places and 100,000 columns.

*Verdict*: on by default, `places = 0` switches it off. Six new proofs.
