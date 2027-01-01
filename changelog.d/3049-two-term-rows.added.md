- **An equation of two terms shortens other rows.** Where a model says that one term is minus another, the Rust solver writes
  terms of other rows by it if they get shorter, for the bound only. `hvycrash` of MINLPLib, which no solver listed there has
  closed, is proved in 0.8 s, and the bounds of six large `waterno2` models rise by 19 to 1,500 %.
  `DISCOPT_TWO_TERM_ROWS=0` leaves the rows as they are.
