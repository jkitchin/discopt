- **Models whose cost weighs a running sum by what a row adds up are proved by a table over one number.** The height of a
  hanging chain times its length is such a cost. The Rust solver sums it by the steps of the height, which removes all
  heights from the model. `chain50`, `chain100`, `chain200` and `chain400` of MINLPLib, which no solver listed there has
  closed (the best bound for the last is -287 for a value of 5.07), take 0.4 to 4.3 s on one thread. The option
  `running_sums = 0` of the Rust solver switches it off.
