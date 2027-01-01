- **Initial values no longer defeat the warm starts of a persistent oximo solver.** `oximo-discopt` gave them to the solver
  again on every solve. If any variable had one, a solve neither started from the last solution nor saw that the last answer
  still holds. They are now for the first solve, and for the next one after any of them is changed.
- **A start point no longer hides what the Rust solver knows from its last solve.** A model that is solved again begins at the
  better of the last point and the start it is given. If the last answer still holds, it is returned without a search, unless
  the start is a feasible point that contradicts it.
