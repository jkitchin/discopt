- **A polynomial that is only a number no longer takes 5 s.** If all variables of a model without constraints were fixed, or its
  0/1 variables cancelled as in `x^2 - x`, the Rust solver looked for a good point of a polynomial without variables until the
  time for that was over: 5 s, or a twentieth of the time limit. It now gives the exact value at once.
