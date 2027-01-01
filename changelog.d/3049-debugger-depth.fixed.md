- **The debugger stops at a condition on `depth`.** `break if depth>=3` was accepted and never held, as it was read before a
  node was chosen.
