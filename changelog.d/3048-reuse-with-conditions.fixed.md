- **A model with indicators, disjunctions or SOS constraints no longer forgets its last answer.** The Rust solver kept
  nothing from one solve to the next where such a condition has no finite bounds to be written as rows with, or where a `.nl`
  file has a strict inequality, and solved the same model in full each time. Where the conditions are written as rows, it
  lost the last answer as soon as a bound was tightened, since the rows change with the bounds. It now compares the conditions
  themselves. An earlier answer is used if each of them is still there, and its point has to keep those that are new.
- **`multipliers` and `sensitivity` work for a model with a condition that has no finite bounds.** They had refused it.
