- **The agent `minlp-strategy-expert` works on one hard problem** that a default solve leaves open,
  or that has only a statement and data. It reads the structure, asks the debugger where the gap
  comes from, tries bounds, reformulations, starts from simpler problems and algorithms of its own,
  and checks what it finds. Ask it to explain, and it writes a tutorial on the choices it made. It
  keeps what it learns in a Crucible knowledge base, as general methods over sealed records of what
  was measured. The repository's `.crucible/` has some twenty such methods to start from.
  `discopt install-skills` installs it; `docs/strategy.md` describes it.
- **`discopt report` says what came of a solve**: the solution and the constraints without room
  left, or where the search is stuck, or which constraints and bounds contradict each other. It
  takes a model or a trace of the debugger, also one of a Rust program, and checks a point from
  elsewhere by `--point` and starts from it; `--save-point` writes one for the next run. With `--explain` it says what the words mean and why the solver did what it
  did. In Python: `discopt.solve_report.report_on`.
- **`discopt review` names the structure of a model** that a special method could use, such as
  products with two sides, a chain of stages, or rows that alone hold blocks together. In Python:
  `discopt.structure_review.review_structure`.
- `discopt about` lists SCIP's and Gurobi's Python packages and the solver programs on the path.
- The example `stuck` of `oximo-discopt` records a search that does not end, and repairs its model.
