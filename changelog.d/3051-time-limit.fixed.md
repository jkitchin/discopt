- **The time limit holds again for large models with an open objective variable.** For `min t` with `t >= f(x)`, the Rust solver
  solved the whole root relaxation a second time, without a time limit, to see whether the objective has an end. 23 large MINLPLib
  models, such as `arki0014`, `nuclear10a` and `eg_all_s`, were still running at 60 s with a limit of 30 s. The question now takes
  only the variables without bounds, and mostly no linear program at all. The looks for directions without an end skip rows whose
  variables all have bounds.
