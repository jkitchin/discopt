- **An `optimal` that was not checked to the last digit says so.** Where the costs of a linear model tie with its rows in too
  many places to decide in exact arithmetic whether the objective has an end, the answer is right up to rounding only, and
  nothing told you. Now `Model.solve()` warns, `discopt-solver` prints a line `warning:` and writes it to the `.sol` file, and
  the Rust library has it in `Outcome::warning`. Ties are also looked for before the check gives up because of the size: of
  4,771 models, 6 get the warning, and those are the ones with thousands of ties. Statuses and values are the same.
