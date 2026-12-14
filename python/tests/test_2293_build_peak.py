"""#2293: what the arena lowering keeps alive while the tape evaluator is built.

The build peak of #2293's nonlinear reproducer was ~2x what the evaluator holds
afterwards. Two transients were measured and cut (with ``PYTHONMALLOC=malloc``,
so every allocation counts, at 229,376 rows):

* ``model_to_repr``'s intern table held an owned 72 B key per arena node; it now
  holds a hash and an id (``discopt_core::expr`` tests cover it).
* :func:`discopt._arena_tape._mark_needed` recorded every additive chain as a
  list of ``(sign, leaf)`` tuples in a dict, ~450 B a row, alive through the whole
  chunked build. It is now :class:`~discopt._arena_tape._Chains`, flat arrays.

These tests pin the compact form and check it answers exactly as the dict did.
"""

from __future__ import annotations

import gc
import tracemalloc

import discopt._arena_tape as at
import discopt.modeling as dm
import numpy as np

N_STEPS = 60
N_STATES = 7


def _nonlinear_model():
    """#2293's reproducer, kind=nonlinear, small: one additive chain per row."""
    m = dm.Model("m2293_peak")
    x = m.continuous("x", shape=(N_STEPS + 1, N_STATES), lb=-1, ub=2)
    p = m.continuous("p", shape=(3,), lb=-1, ub=1)
    for k in range(N_STEPS):
        y = x[k + 1]
        for s in range(N_STATES):
            rhs = (
                dm.exp(p[s % 3]) * y[s] * y[(s + 1) % N_STATES]
                - dm.exp(p[(s + 1) % 3]) * y[(s + 2) % N_STATES]
            )
            m.subject_to(y[s] - x[k, s] - 0.01 * rhs == 0)
    m.minimize(dm.sum([(x[N_STEPS, s] - 0.5) ** 2 for s in range(N_STATES)]))
    return m


def _prepared():
    prep = at.prepare_arena_tape(_nonlinear_model())
    assert prep is not None, "the arena lowering declined the reproducer"
    return prep


def test_chains_match_the_chain_leaves_of_every_root():
    prep = _prepared()
    needed, chains = prep.marked
    roots = chains.roots().tolist()
    n_rows = N_STEPS * N_STATES
    # One chain per row at least: each row body is a 4-leaf +/- chain.
    assert len(roots) >= n_rows
    assert len(set(roots)) == len(roots)
    checked = 0
    for r in roots:
        assert needed[r]
        assert list(chains.get(r)) == at._chain_leaves(prep.prog, r)
        checked += 1
    # A node that is not a chain root reads as none, as `dict.get` did.
    non_roots = np.setdiff1d(np.arange(prep.prog.n), chains.roots())
    assert all(chains.get(int(i)) is None for i in non_roots)
    assert chains.lengths().tolist() == [len(at._chain_leaves(prep.prog, r)) for r in roots]
    assert checked >= n_rows


def test_operand_csr_matches_the_per_chain_loop():
    # `_operand_csr` scatters every chain's leaves at once now; the loop it
    # replaced wrote one chain at a time.
    prep = _prepared()
    needed, chains = prep.marked
    ptr, idx = at._operand_csr(prep.prog, needed, chains)
    roots = chains.roots().tolist()
    assert roots
    for r in roots:
        assert idx[ptr[r] : ptr[r + 1]].tolist() == [leaf for _, leaf in chains.get(r)]


def test_chain_record_is_compact():
    # The dict of tuple lists cost ~450 B a row (~100 MiB on 229,376 rows), all
    # of it alive through the chunked build. Measured on this model (420 chains,
    # 3,694 arena nodes): 476 B a chain for the dict, 91 for the arrays, most of
    # that the int32 slot per arena node. The bound sits between the two.
    model = _nonlinear_model()
    prep = at.prepare_arena_tape(model)
    assert prep is not None
    prog, roots = prep.prog, [prep.obj_id, *prep.con_ids]
    gc.collect()
    tracemalloc.start()
    try:
        marked = at._mark_needed(prog, roots)
        gc.collect()
        live, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    needed, chains = marked
    live -= needed.nbytes
    assert len(chains) >= N_STEPS * N_STATES
    per_chain = live / len(chains)
    assert per_chain < 200, f"{per_chain:.0f} B per chain"
