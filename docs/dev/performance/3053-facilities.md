# Facilities whose customers share out what they want: a tree over the facilities alone (2027-01-02)

*Question*: the 28 `squfl` models of MINLPLib open some of 10 to 40 facilities, and each of 25 to 150 customers splits what it wants among the open ones at a cost that is the square of the share. SCIP solves `squfl020-150` with its 3,000 shares in 30 s. This solver did not close five of them then, `squfl020-150` with a bound 32 % off and `squfl040-080` with one 41 % off among them.

*Structure*: once the open facilities are known, every customer is alone. What it does best follows from one price, where it takes `(m - p) / 2 q` from each facility within the bounds, and the price is the root of a function with one kink for each bound. So up to 4,500 shares are a function of 40 variables. In the relaxed model, where a facility may count as a part, that function is the perspective relaxation (Frangioni and Gentile 2006; Guenluek and Linderoth 2010) without its columns. Fischetti, Ljubic and Sinnl (2017) cut the same function off with planes.

*Entry experiment*: 114 lines of Python with that function, its two derivatives and a barrier method: the 14 plain sizes were closed in 0.2 s or less each, with 1 to 19 nodes, and every value was the listed one.

*Built*: `facilities.rs`.

- The squares may be in the objective, in columns above them (`x^2 <= t`), or in cones with the facility (`x^2 <= t y`). Costs for each unit, factors, limits, "at least" for "equal", offers without a facility and rows on the facilities alone are read too.
- Any prices at all give a bound, whose rounding is counted. So the Newton steps that find the prices have nothing to prove. Rows on the facilities get prices from a penalty.
- What a facility costs or saves at these prices settles most facilities. The rest is a tree, best bound first, the same for any number of threads.
- Points come from rounding at three levels and from opening, closing and changing facilities.

*Measured* (one thread): all 28 models of the library in 0.004 to 0.16 s each, with 2 to 17 nodes, at the listed values. In a run at 30 s before, `squfl015-080persp` and `squfl040-080persp` took 29 s and five others were open.

*Outside the library*: 12 generated models showed that a limit on the number of facilities needs a price of its own, which was added: three of four such models were closed without it, with up to 7,257 nodes, and take at most 689 with it. Then 12 new ones were made: sites in clusters or anywhere, 12 by 40 to 40 by 120, demands, costs for each unit, limits on the number. At 20 s and one thread:

| | proved | total time |
|---|---|---|
| with the step | 11 of 12 | 22 s |
| without | 5 of 12 | 187 s |

*Limits*: where at most 5 of 40 facilities may open and each costs little, the relaxation is 27 % off at the root and the tree does not close it. Such a model stays open, with a much better point and bound than before. Facilities with a capacity for all customers together are another problem, as the customers are not alone then.

*Verdict*: on by default, `facilities = 0` switches it off.
