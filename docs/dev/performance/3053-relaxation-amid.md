# One semidefinite relaxation of a continuous quadratic model, without being asked (2027-01-02)

*Question*: `relaxation = shor` has closed `powerflow0009r`, `0014r`, `0030r` and `0039r` of MINLPLib in under half a second since sections 239 and 240 of the plan, but only for a caller who asks for it. By default they are open after 30 s.

*Entry experiment*: all 336 models of the library that are continuous, at most quadratic and not convex, at 10 s and one thread, with the relaxation first and without. 234 proved for 228: four power networks, one that has no point, `tricp` and two others gained, `wastewater14m1` and `dtoc5` lost. Of the models open either way the bound was worse on 20 and better on 6. So a quarter of the time is too much, and easy models should not wait for it.

*Built*: `relaxation::amid`. The search goes first, for 1/40 of the time. If it is not done then, the relaxation gets 1/20, and if that does not settle the model the search starts again with the better point and bound. It is left out of a deterministic solve, where a part of the time says nothing.

*Measured*: 332 of these models (without the four largest networks), 10 s, one thread:

| | proved | total time |
|---|---|---|
| with it | 235 | 1173 s |
| without | 228 | 1238 s |

None is lost. The bound is better on 14 of the models that stay open and worse on 5. `powerflow0057r` is proved to have no point in 1.7 s at a limit of 30 s. Some are faster only because all the shares of a short search are short, `ex8_3_3` for one (0.3 s for 3.0), and some pay for starting twice, such as `catmix200` (2.8 s for 0.9).

*Outside the library*: random networks, 15 s, one thread, three sets of 24. In the first two, demands and limits were drawn without a look at each other, and 20 and 20 of the 24 have no point. Both ways prove that, and it takes about 1.1 s longer with the relaxation. Of the other eight, 6 are proved with it and 3 without. The third set is drawn around an operating point, so that each network has one, with 8 to 28 buses:

| third set | proved | total time |
|---|---|---|
| with it | 18 of 24, all in 1.1 s or less | 101 s |
| without | 0 of 24 | 360 s |

No bound of one way is above a value of the other. On the six that stay open the bound is better with it.

*Falsified on the way*: the first version passed on the refusal of a short search that had not begun when its time was up. Nine models were lost that way, and the run over all models showed it.

*Verdict*: on by default, as part of `semidefinite`.
