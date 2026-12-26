# Third-party notices

discopt is licensed under the Eclipse Public License 2.0 (see `LICENSE`). Parts of it are
derived from third-party software under the licenses reproduced below. Each derived file says
so in its header.

## Why discopt ports rather than links

discopt translates selected algorithms from other open-source solvers into Rust instead of
linking their native libraries. The reasons: deep integration with discopt's own LP, tree and
certificate machinery; behaviour compatible with the original (checked where possible by
bit-exact replay against the original program); and a pure-Rust build that needs no C, C++ or
Fortran compiler and ships no native solver library, which keeps installation and distribution
simple. Every translated or derived file says where it comes from and under which license.

## HiGHS (MIT License)

`crates/discopt-core/src/lp/highs_cutgen/` (`cdouble`, `random`, `integers`, `core`,
`sparse_vec`, `transformed_lp`, `separators`, `pool`, `vbound`, `domain`, `modk`, and the
pdqsort part of `stdalgo`), and the HiGHS-derived primal heuristics, child selection and
strong-branching budget in `crates/discopt-core/src/bnb/milp_driver.rs`, and the trivial
heuristics and Feasibility Jump solver in `crates/discopt-core/src/bnb/feas_jump.rs`
(from `highs/mip/HighsMipSolverData.cpp`, `HighsFeasibilityJump.cpp` and
`feasibilityjump.hh`), the LP-format reader in `crates/discopt-core/src/lp_file.rs`
(from HiGHS 1.16.0's `highs/io/LpReader.cpp` and the model checks of `passModel`), and the
dual steepest-edge to Devex switch in `crates/discopt-core/src/lp/simplex/dse_switch.rs`
(from HiGHS 1.15.1's `highs/simplex/HEkkControl.cpp` and `HEkkDual.cpp`), and the basis
factorization in `crates/discopt-core/src/lp/hfactor/` (from HiGHS 1.15.1's
`highs/util/HFactor.cpp` and `HFactor.h`), and the MILP and LP presolves in
`crates/discopt-core/src/bnb/milp_presolve.rs` and
`crates/discopt-core/src/lp/simplex/lp_presolve.rs` (from HiGHS's
`highs/presolve/HPresolve.cpp`, `HPresolveDependent.cpp` and `HighsPostsolveStack`;
`removeDependentEquations` from HiGHS 1.16), are
Rust translations
of, or are derived from, HiGHS (https://github.com/ERGO-Code/HiGHS), modified for discopt.
So are these modules, whose headers say so: the HiGHS-design search in
`crates/discopt-core/src/bnb/highs_search/` (`mod`, `search`, `node_queue`, `pseudocost`,
`heur_effort`), its node evaluation, branching,
environment and lurking root reduced-cost bounds in `crates/discopt-core/src/bnb/milp_driver/`
(`highs_env`, `highs_eval`, `highs_branch`, `lurking`, the last from
`highs/mip/HighsRedcostFixing.cpp`), the rest of `crates/discopt-core/src/lp/highs_cutgen/` (`mod`, `bridge`,
`clique`, `conflict_pool`, `objective`, `probing`) and the MPS reader in
`crates/discopt-core/src/mps.rs`.

discopt's own primal and dual simplex (`crates/discopt-core/src/lp/simplex/primal.rs`,
`dual.rs`) and the adapter of the `HFactor` port (`hfactor_lu.rs`) are not translations,
but parts of them are derived from HiGHS 1.15.1's `highs/simplex/` (`HEkk`, `HEkkDual`,
`HEkkPrimal`, `HEkkDualRHS`, `HEkkDualRow`) and `HighsSparseMatrix`: pricing switches,
dual steepest-edge weights, dual phase-1 bounds, the optimal clean-up, the bound-flipping
ratio test, pivot verification and the numerical-trouble response. Each file's header
lists those parts, and each is cited where it is implemented.

The HiGHS patches under `docs/dev/data/highs-parity/gap-plan-p3/` are diffs of HiGHS source.

The test fixture `python/tests/data/lp_2747_gas11.mps.gz` is HiGHS 1.15.1's
`check/instances/gas11.mps`, gzipped and otherwise unchanged.

```
MIT License

Copyright (c) 2026 HiGHS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## jax-go (MIT License)

`python/discopt/_relax/implicit_enclosure.py` is derived from jax-go's
`jaxglobal/implicit.py`: the Krawczyk existence/uniqueness test with a Hansen-Sengupta
Gauss-Seidel sweep for the state of an implicit block, and the interval linear solve for its
sensitivities. The algorithm was contributed to jax-go by Roberto X. Jiménez J. in
[jax-go PR #99](https://github.com/jkitchin/jax-go/pull/99). discopt's version reimplements it
over discopt's interval arithmetic and adds outward padding, a range-exclusion shave and an
epsilon-inflation retry. This is an altered version of the original software.

```
MIT License

Copyright (c) 2026 John R. Kitchin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## pdqsort (zlib License)

`crates/discopt-core/src/lp/highs_cutgen/stdalgo.rs` contains a Rust translation of Orson
Peters' pdqsort (as vendored by HiGHS in `extern/pdqsort`). This is an altered version of the
original software.

```
Copyright (c) 2021 Orson Peters <orsonpeters@gmail.com>

This software is provided 'as-is', without any express or implied warranty. In no event will the
authors be held liable for any damages arising from the use of this software.

Permission is granted to anyone to use this software for any purpose, including commercial
applications, and to alter it and redistribute it freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the
   original software. If you use this software in a product, an acknowledgment in the product
   documentation would be appreciated but is not required.

2. Altered source versions must be plainly marked as such, and must not be misrepresented as
   being the original software.

3. This notice may not be removed or altered from any source distribution.
```

## SCIP (Apache License 2.0)

`crates/discopt-core/src/lp/highs_cutgen/sym_orbital.rs` reimplements the orbital reduction
method of SCIP's `src/scip/symmetry_orbital.c`, and
`crates/discopt-core/src/lp/highs_cutgen/sym_orbitopal.rs` the dynamic orbitopal fixing of
`src/scip/symmetry_orbitopal.c` (SCIP Optimization Suite 10.0.2, Copyright (c) 2002-2026
Zuse Institute Berlin (ZIB)). They are derived works with changes, listed in each file's
header; no SCIP source is shipped. SCIP carries no NOTICE file.

`crates/discopt-core/src/bnb/linear_shift.rs` implements the idea of the repair in
`proposeFeasibleSolution` (`src/scip/cons_nonlinear.c`, the same release): shift a column that
enters a violated row linearly. It is an independent implementation written from that
description, not a translation of the source; its header says what it shares with and how it
differs from SCIP's.

`crates/discopt-core/src/bnb/dual_proof.rs` is a derived work of SCIP's dual-proof analysis
(`src/scip/conflict_general.c` `SCIPgetFarkasProof` and `src/scip/conflict_dualproofanalysis.c`
`tightenDualproof` / `createAndAddProofcons`, the same release): a certified Farkas ray's
global rows are aggregated into a propagate-only proof row, with SCIP's
`conflict/uselocalrows` and `conflict/maxvarsfac` defaults. Its header lists the changes.

`crates/discopt-core/src/presolve/substitute.rs` implements, from their documented rules,
two aggregations of SCIP's linear constraint handler (`src/scip/cons_linear.c`, the same
release): integer aggregation under implied integrality (`SCIPaggregateVars`) and the
multi-aggregation of a column singleton of a long equality (`convertLongEquality`, with its
`maxmultaggrquot` default). No SCIP source was translated; the module header says how it
differs.

`python/discopt/_relax/undercover.py` implements the published undercover method (Berthold
and Gleixner, Math. Program. 144, 2014) that SCIP's `src/scip/heur_undercover.c` also
implements: a covering MIP picks the variables to fix, then the sub-MIP left is solved. It is
written from the paper, not translated from SCIP's source; its module docstring lists how it
differs from SCIP's heuristic.

`crates/discopt-core/src/bnb/fix_propagate.rs` implements the fix-and-propagate dives of
SCIP's `clique` and `shiftandpropagate` heuristics (the latter published by Berthold and
Hendel, J. Heuristics 21, 2015) from their published descriptions; no SCIP source was
translated. Its bound propagation is the HiGHS-derived `Domain` above.

`python/discopt/_relax/nonconvex_pump.py` implements the published nonconvex feasibility
pump (D'Ambrosio, Frangioni, Liberti and Lodi, SEA 2010, LNCS 6049, pp. 350-360) from the
paper's description; its perturbation on a cycle is the flip rule of the MIP pump
(Fischetti, Glover and Lodi, Math. Program. 104, 2005). No source code was consulted or
translated; its module docstring lists how it differs from the paper.

`python/discopt/_relax/nlp_diving.py` is a derived work of SCIP's `src/scip/heur_nlpdiving.c`
(the same release): its dive loop, the double and fractional variable-selection scores, the
NLP re-solve rule, the one-level backtracking and SCIP's default parameter values are ported
from that file into discopt's own components (Rust FBBT for propagation, the McCormick LP for
the probing LP, discopt's NLP backend). Its module docstring lists the changes.

`python/discopt/_relax/lp_feasibility_pump.py`'s `_cycle_loop` is a derived work of SCIP's
`src/scip/heur_feaspump.c` (the same release): its pumping loop, the 1-cycle and longer-cycle
flip rules, the stall and integral-LP-solution exits and SCIP's default parameter values were
written in Python after reading that file, over discopt's McCormick LP; no code was copied.
Its docstring lists the changes. `crates/discopt-core/src/bnb/pump.rs` is the same loop in Rust.

`python/discopt/_relax/lns.py` is a derived work of SCIP's `src/scip/heur_dins.c`,
`heur_gins.c`, `heur_crossover.c`, `heur_alns.c`, `bandit_exp3ix.c`, `bandit_exp3.c`,
`bandit_ucb.c` and `bandit_epsgreedy.c` (the same release): the neighbourhood rules, the
node budgets and waiting rules, ALNS's fixing-rate control and reward, and the four bandit
updates, with SCIP's default parameter values, are ported into a sub-MINLP solved by
discopt's own tree. Its module docstring lists the changes.

`python/discopt/_relax/mpec_heuristic.py` is a derived work of SCIP's `src/scip/heur_mpec.c`
(the same release), which implements Schewe and Schmidt (Math. Program. Comput. 11, 2019): its
regularization loop (Scholtes's `z (1 - z) <= theta` with `theta` reduced after each feasible
NLP), the re-initialization and fixing steps, the sub-NLP trigger, the NLP cost estimate and
budget, the objective cutoff and SCIP's default parameter values are ported from that file
onto discopt's NLP backend and sub-NLP. Its module docstring lists the changes.

`python/discopt/_relax/consensus_multistart.py` is a derived work of SCIP's
`src/scip/heur_multistart.c` (the same release): its random sampling, the constraint-consensus
improvement loop with its stopping rules and gradient-cost limit, the geometric-mean filter,
the greedy clustering by relative distance and SCIP's default parameter values are ported from
that file onto discopt's NLP evaluator and sub-NLP heuristic. Its module docstring lists the
changes.

`python/discopt/_relax/locks_heuristic.py` and the `lock_fixings` loop in
`crates/discopt-core/src/presolve/nl_dive.rs` are a derived work of SCIP's
`src/scip/heur_locks.c` (the same release): the fixing order by total rounding locks, the
value rule (fewer locks, then the objective coefficient, then a draw with
`roundupprobability`), propagation only after a locked fixing, the one flip on a refuted
fixing, the minimum fixing rate and SCIP's default parameter values were written after
reading that file; no code was copied. The module docstring lists the changes.

```

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## Rust crates linked into the extension

`discopt._rust` is one binary that contains the crates below. The table is every crate of a
wheel build on any platform, written by `scripts/update_crate_notices.py`; CI runs it with
`--check`. A crate offered under a choice of licenses is used under MIT. The `pounce-*` crates
are under the Eclipse Public License 2.0, as discopt is; their source is at
https://github.com/jkitchin/pounce.

Two crates contain ports of other libraries:

- `feral`: `src/scaling/hungarian.rs` and `src/scaling/mc64.rs` are translated from SPRAL
  (BSD 3-Clause).
- `faer`: a port of Eigen's divide and conquer SVD, which is under the Mozilla Public License
  2.0 (https://www.mozilla.org/MPL/2.0/), and ports from LAPACK, AMD and COLAMD (BSD
  3-Clause). discopt links `faer` unmodified, through POUNCE. The source of that code is the
  `faer` package on https://crates.io/crates/faer, at the version `Cargo.lock` names.

| crate | license | copyright |
|---|---|---|
| `anstream` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `anstyle` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `anstyle-parse` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `anstyle-query` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `anstyle-wincon` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `bitflags` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `bytemuck` | Zlib OR Apache-2.0 OR MIT | Copyright (c) 2019 Daniel "Lokathor" Gee. |
| `byteorder` | Unlicense OR MIT | Copyright (c) 2015 Andrew Gallant |
| `cfg-if` | MIT OR Apache-2.0 | Copyright (c) 2014 Alex Crichton |
| `colorchoice` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `crossbeam-deque` | MIT OR Apache-2.0 | Copyright (c) 2019 The Crossbeam Project Developers |
| `crossbeam-epoch` | MIT OR Apache-2.0 | Copyright (c) 2019 The Crossbeam Project Developers |
| `crossbeam-utils` | MIT OR Apache-2.0 | Copyright (c) 2019 The Crossbeam Project Developers |
| `dyn-stack` | MIT | Copyright (c) 2022 sarah |
| `either` | MIT OR Apache-2.0 | Copyright (c) 2015 |
| `equator` | MIT | authors: sarah |
| `equator` | MIT | Copyright (c) 2023 sarah |
| `faer` | MIT | authors: sarah quiñones |
| `faer-traits` | MIT | authors: sarah quiñones |
| `feral` | MIT | Copyright (c) 2026 John Kitchin; Copyright (c) 2014-2025, The Science and Technology Facilities Council (STFC) |
| `feral-amd` | MIT | Copyright (c) 2026 John Kitchin |
| `feral-amf` | MIT | Copyright (c) 2026 John Kitchin |
| `feral-kahip` | MIT | Copyright (c) 2026 John Kitchin |
| `feral-metis` | MIT | Copyright (c) 2026 John Kitchin |
| `feral-ordering-core` | MIT | Copyright (c) 2026 John Kitchin |
| `feral-scotch` | MIT | Copyright (c) 2026 John Kitchin |
| `gemm` | MIT | Copyright (c) 2021 sarah |
| `gemm-c32` | MIT | Copyright (c) 2021 sarah |
| `gemm-c64` | MIT | Copyright (c) 2021 sarah |
| `gemm-common` | MIT | Copyright (c) 2021 sarah |
| `gemm-f32` | MIT | Copyright (c) 2021 sarah |
| `gemm-f64` | MIT | Copyright (c) 2021 sarah |
| `generativity` | MIT OR Apache-2.0 | Copyright (c) 2019, 2022 Christopher Durham (CAD97) |
| `hermit-abi` | MIT OR Apache-2.0 | no notice in the crate |
| `is_terminal_polyfill` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `itoa` | MIT OR Apache-2.0 | authors: David Tolnay |
| `lazy_static` | MIT OR Apache-2.0 | authors: Marvin Löbel |
| `libc` | MIT OR Apache-2.0 | Copyright (c) The Rust Project Developers |
| `libloading` | ISC | Copyright © 2015, Simonas Kazlauskas |
| `libm` | MIT | Copyright (c) 2018 Jorge Aparicio; Copyright © 2005-2020 Rich Felker, et al.; Copyright © 1993,2004 Sun Microsystems; Copyright © 2003-2011 David Schultz; Copyright © 2003-2009 Steven G. Kargl; Copyright © 2003-2009 Bruce D. Evans; Copyright © 2008 Stephen L. Moshier; Copyright © 2017-2018 Arm Limited |
| `log` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `matchers` | MIT | Copyright (c) 2019 Eliza Weisman |
| `matrixmultiply` | MIT/Apache-2.0 | Copyright (c) 2016 - 2023 Ulrik Sverdrup "bluss"; Copyright (c) 2021 DutchGhost [constparse.rs] |
| `memchr` | Unlicense OR MIT | Copyright (c) 2015 Andrew Gallant |
| `memoffset` | MIT | Copyright (c) 2017 Gilad Naaman |
| `nano-gemm` | MIT | no notice in the crate |
| `nano-gemm-c32` | MIT | authors: sarah |
| `nano-gemm-c64` | MIT | authors: sarah |
| `nano-gemm-core` | MIT | authors: sarah |
| `nano-gemm-f32` | MIT | authors: sarah |
| `nano-gemm-f64` | MIT | authors: sarah |
| `ndarray` | MIT OR Apache-2.0 | Copyright (c) 2015 - 2021 Ulrik Sverdrup "bluss", |
| `nu-ansi-term` | MIT | Copyright (c) 2014 Benjamin Sago; Copyright (c) 2021-2022 The Nushell Project Developers |
| `num-bigint` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `num-complex` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `num-integer` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `num-rational` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `num-traits` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `num_cpus` | MIT OR Apache-2.0 | Copyright (c) 2015-2025 Sean McArthur |
| `numpy` | BSD-2-Clause | Copyright (c) 2017, Toshiki Teramura |
| `once_cell` | MIT OR Apache-2.0 | authors: Aleksey Kladov |
| `once_cell_polyfill` | MIT OR Apache-2.0 | Copyright (c) Individual contributors |
| `pin-project-lite` | Apache-2.0 OR MIT | no notice in the crate |
| `portable-atomic` | Apache-2.0 OR MIT | no notice in the crate |
| `portable-atomic-util` | Apache-2.0 OR MIT | no notice in the crate |
| `pounce-algorithm` | EPL-2.0 | authors: John Kitchin |
| `pounce-common` | EPL-2.0 | authors: John Kitchin |
| `pounce-convex` | EPL-2.0 | authors: John Kitchin |
| `pounce-feral` | EPL-2.0 | authors: John Kitchin |
| `pounce-l1penalty` | EPL-2.0 | authors: John Kitchin |
| `pounce-linalg` | EPL-2.0 | authors: John Kitchin |
| `pounce-linsol` | EPL-2.0 | authors: John Kitchin |
| `pounce-nl` | EPL-2.0 | authors: John Kitchin |
| `pounce-nlp` | EPL-2.0 | authors: John Kitchin |
| `pounce-observability` | EPL-2.0 | authors: John Kitchin |
| `pounce-presolve` | EPL-2.0 | authors: John Kitchin |
| `pounce-qp` | EPL-2.0 | authors: John Kitchin |
| `pounce-restoration` | EPL-2.0 | authors: John Kitchin |
| `pounce-rs` | EPL-2.0 | authors: John Kitchin |
| `pounce-sens-core` | EPL-2.0 | authors: John Kitchin |
| `pounce-solve-report` | EPL-2.0 | authors: John Kitchin |
| `private-gemm-x86` | MIT | Copyright (c) 2025 sarah quiñones el kazdadi |
| `pulp` | MIT | Copyright (c) 2021 sarah |
| `pulp-wasm-simd-flag` | MIT | authors: sarah quiñones |
| `pyo3` | MIT OR Apache-2.0 | Copyright (c) 2023-present PyO3 Project and Contributors.  https://github.com/PyO3 |
| `pyo3-ffi` | MIT OR Apache-2.0 | Copyright (c) 2023-present PyO3 Project and Contributors.  https://github.com/PyO3 |
| `qd` | MIT | Copyright (c) 2025 sarah quiñones el kazdadi |
| `raw-cpuid` | MIT | Copyright (c) 2015 Gerd Zellweger |
| `rawpointer` | MIT/Apache-2.0 | Copyright (c) 2015 |
| `rayon` | MIT OR Apache-2.0 | Copyright (c) 2010 The Rust Project Developers |
| `rayon-core` | MIT OR Apache-2.0 | Copyright (c) 2010 The Rust Project Developers |
| `reborrow` | MIT | Copyright (c) 2022 sarah |
| `regex-automata` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `regex-syntax` | MIT OR Apache-2.0 | Copyright (c) 2014 The Rust Project Developers |
| `rustc-hash` | Apache-2.0 OR MIT | authors: The Rust Project Developers |
| `same-file` | Unlicense/MIT | Copyright (c) 2017 Andrew Gallant |
| `serde` | MIT OR Apache-2.0 | authors: Erick Tryzelaar, David Tolnay |
| `serde_core` | MIT OR Apache-2.0 | authors: Erick Tryzelaar, David Tolnay |
| `serde_json` | MIT OR Apache-2.0 | authors: Erick Tryzelaar, David Tolnay |
| `sharded-slab` | MIT | Copyright (c) 2019 Eliza Weisman |
| `smallvec` | MIT OR Apache-2.0 | Copyright (c) 2018 The Servo Project Developers |
| `sysctl` | MIT | Copyright (c) 2017 Johannes Lundberg |
| `thiserror` | MIT OR Apache-2.0 | authors: David Tolnay |
| `thread_local` | MIT OR Apache-2.0 | Copyright (c) 2016 The Rust Project Developers |
| `tracing` | MIT | Copyright (c) 2019 Tokio Contributors |
| `tracing-core` | MIT | Copyright (c) 2019 Tokio Contributors |
| `tracing-log` | MIT | Copyright (c) 2019 Tokio Contributors |
| `tracing-serde` | MIT | Copyright (c) 2019 Tokio Contributors |
| `tracing-subscriber` | MIT | Copyright (c) 2019 Tokio Contributors |
| `unindent` | MIT OR Apache-2.0 | authors: David Tolnay |
| `utf8parse` | Apache-2.0 OR MIT | Copyright (c) 2016 Joe Wilm |
| `walkdir` | Unlicense/MIT | Copyright (c) 2015 Andrew Gallant |
| `winapi-util` | Unlicense OR MIT | Copyright (c) 2017 Andrew Gallant |
| `windows-link` | MIT OR Apache-2.0 | Copyright (c) Microsoft Corporation. |
| `windows-sys` | MIT OR Apache-2.0 | Copyright (c) Microsoft Corporation. |
| `zmij` | MIT | authors: David Tolnay |

MIT License:

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

ISC License (`libloading`):

```
Permission to use, copy, modify, and/or distribute this software for any purpose with or without
fee is hereby granted, provided that the above copyright notice and this permission notice appear
in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE
AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

BSD 2-Clause License (`numpy`):

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

BSD 3-Clause License, SPRAL (in `feral`):

```
Copyright (c) 2014-2025, The Science and Technology Facilities Council (STFC)
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the STFC nor the names of its contributors may be
      used to endorse or promote products derived from this software without
      specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL STFC BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

BSD 3-Clause License, LAPACK (in `faer`):

```
Copyright (c) 1992-2025 The University of Tennessee and The University
                        of Tennessee Research Foundation.  All rights
                        reserved.
Copyright (c) 2000-2025 The University of California Berkeley. All
                        rights reserved.
Copyright (c) 2006-2025 The University of Colorado Denver.  All rights
                        reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

The copyright holders provide no reassurances that the source code
provided does not infringe any patent, copyright, or any other
intellectual property rights of third parties.  The copyright holders
disclaim any liability to any recipient for claims brought against
recipient by any third party for infringement of that parties
intellectual property rights.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

BSD 3-Clause License, AMD and COLAMD (in `faer`):

```
AMD, Copyright (c), 1996-2022, Timothy A. Davis,
Patrick R. Amestoy, and Iain S. Duff.  All Rights Reserved.
COLAMD, Copyright 1998-2022, Timothy A. Davis.  http://www.suitesparse.com

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the organizations to which the authors are
      affiliated, nor the names of its contributors may be used to endorse
      or promote products derived from this software without specific prior
      written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
```
