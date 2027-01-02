- **Quadratic assignment problems are bounded by a small assignment problem for each choice.** The Rust solver splits the
  cost of each pair of choices between the two small problems that read it, works the bound out in whole numbers and
  searches a tree over the places. `qap` and `qapw` of MINLPLib (`tai15a` of QAPLIB) are proved in 4 s, and 26 of 35
  other problems of QAPLIB in 60 s, for 2 without it in 20 s. The option `assignments = 0` switches it off.
