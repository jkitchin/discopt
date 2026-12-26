# discopt-core

The engine of [discopt](https://github.com/jkitchin/discopt), a global solver for
mixed-integer nonlinear programs: the expression representation, presolve and bound
propagation, the primal and dual simplex methods, the MILP and spatial branch-and-bound
searches, and a reader and writer of `.nl` files.

To solve models from Rust, use
[`discopt-solver`](https://crates.io/crates/discopt-solver). It has the model API and adds
the local NLP solver. The modules here are its parts and change more often.

EPL-2.0. Parts are translated from HiGHS (MIT); `THIRD_PARTY_NOTICES.md` has the notices.
