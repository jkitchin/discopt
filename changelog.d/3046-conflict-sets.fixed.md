- **`compute_iis` finds smaller conflicts in nonlinear models, and sooner.** To see whether a bound is needed it solves the model
  without it. A point with values of 1e17 then passed as a solution although it missed a row by all of its size, and a bound that
  was not needed was reported as one that is. Such a point shows nothing now. Where there is no solution the Rust solver is asked
  for the proof first, as the search before it could take the whole time limit. On 45 small models of MINLPLib that were asked to
  be 5 % better than their optimum, with 6 s each, 44 have a conflict set (38 before) and 34 one that is known to be minimal (20
  before), in half of the time. `discopt report` uses it.
