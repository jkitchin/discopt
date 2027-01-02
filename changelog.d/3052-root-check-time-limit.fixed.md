- **Large nonlinear models keep their time limit.** The look for an objective without an end solved a linear relaxation before the
  first node and gave it no limit: with `time_limit=30` MINLPLib `nuclear49a` ended after 131 s. It now has a tenth of the time
  that is left, and is not done where the bounds of the variables already bound the objective.
