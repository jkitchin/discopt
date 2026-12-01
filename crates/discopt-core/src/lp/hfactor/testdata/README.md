# `HFactor` replay fixtures

Each `<name>.txt` is a simplex basis in the `DISCOPT_LU_DUMP_DIR` format
(`lp/simplex/linsolve.rs`, `maybe_dump_basis`); `<name>.highs` holds every array
HiGHS 1.15.1's `HFactor::build` produced on it (`replay.rs` documents the format),
written by a C++ harness that links `libhighs.a`: one fresh `HFactor`, `setup(m, m,
...)` with the file's columns as the structural matrix and `basic_index = 0..m`, one
`build()`.

- `csched008_root`, `swath1_root`: bases the dual simplex factored on the MIPLIB 2017
  instances csched008 (m = 276, kernel 158) and swath1 (m = 482, kernel 82) during
  their root solves (Rust engine, 2026-12-01).
- `csched008_dup0..2`: one column replaced by a copy of another; `csched008_norow`: one
  row's entries removed from every column; `csched008_tiny`: one column scaled by
  1e-14. HiGHS reports rank deficiency 1 on each, so they cover
  `buildHandleRankDeficiency` / `buildMarkSingC`.

`<name>.spec` / `<name>.solves` (the two `_root` bases): 44 FTRAN/BTRAN right-hand
sides (unit vectors on both solve paths, basis columns, random sparse ones with and
without an index list; seeded from the file name) and HiGHS's
results from `HFactor::ftranCall` / `btranCall` after one build (`replay.rs`
documents both formats).

`csched008_root.uspec` / `.updates`: 40 Forrest-Tomlin updates (random sparse entering
columns; pivot row chosen by a seeded rule among rows with |aq_i| >= 0.1 max), with
HiGHS's pivot rows and its U / UR / row-eta arrays after the last update. The harness
also writes 12 check solves per update; they are stripped here for size (they are dense
after updates) and checked over the full corpus by `hfactor_update_replay`
(`replay.rs`: `run_update_spec`, `parse_update_output`).
