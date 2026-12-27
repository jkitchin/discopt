"""Decomposition structure: annotation resolution + auto-detection.

Both Benders decomposition and Lagrangian relaxation key off problem
*structure*:

- **Benders** partitions variables into *complicating* (first-stage / master)
  and *subproblem* (recourse) sets. Fixing the complicating variables leaves a
  tractable subproblem whose dual yields cuts.
- **Lagrangian relaxation** dualizes *coupling* constraints — the linking rows
  whose removal separates the model into independent blocks that can be solved
  in parallel.

This module resolves explicit user annotations (set on the :class:`Model` via
``first_stage`` / ``second_stage`` / ``set_block`` / ``mark_coupling``) and
falls back to auto-detection when none are supplied:

- *Complicating variables* default to the integer/binary variables — the
  canonical Benders split for two-stage (mixed-)integer programs.
- *Coupling constraints* are auto-detected with a guarded **bridge-constraint**
  heuristic: a constraint is coupling when removing it alone disconnects the
  variable-incidence graph. Multi-constraint cuts are not auto-found in v1;
  annotate ``mark_coupling`` for those cases.

Block membership is computed from the **constraint** incidence graph only (the
objective is assumed separable across blocks, the standard Lagrangian setup).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from discopt.decomposition._linear import bulk_row_id
from discopt.decomposition.graph import kernels
from discopt.decomposition.graph.base import _BRIDGE_SCAN_BUDGET
from discopt.modeling.core import Model, VarType

# ``_BRIDGE_SCAN_BUDGET`` (the guard for the O(m·(V+E)) bridge scan) is defined
# once in ``graph.base`` and imported here so the two paths cannot drift.


@dataclass(frozen=True)
class DecompositionStructure:
    """Resolved decomposition structure consumed by the decomposition solvers.

    Attributes
    ----------
    blocks : list[list[str]]
        Variable names per block (connected components of the non-coupling
        constraint graph). Deterministic in declared variable order.
    block_of_var : dict[str, int]
        Maps each variable name to its block index.
    block_of_constraint : list[int]
        ``block_of_constraint[i]`` is the block of constraint ``i``, or ``-1``
        if the constraint is coupling or references no variables.
    complicating_vars : list[str]
        Variable names held in the Benders master (first-stage).
    coupling_constraints : list[int]
        The dualized coupling rows: indices into ``model._constraints``, and for a
        bulk row (``add_linear_constraints``, ``from_mps``) the negative number
        :func:`~discopt.decomposition._linear.bulk_row_id`.
    is_separable : bool
        True iff there are ≥2 blocks once coupling constraints are removed.
    source : str
        ``"annotated"``, ``"detected"``, or ``"mixed"`` — provenance of the
        partition, for diagnostics.
    master_columns : tuple[int, ...] | None
        Flat columns held in the Benders master, when the first stage is not a
        union of whole arrays (a separator may take ``I[0, 2, :]`` and leave the
        rest of ``I`` in the recourse). Overrides ``complicating_vars`` in
        ``solve_benders``; ``complicating_vars`` then names the arrays touched,
        for display. ``None``: the master is ``complicating_vars``, by name.
        ``solve_gbd`` refuses a structure that sets it.
    """

    blocks: list[list[str]]
    block_of_var: dict[str, int]
    block_of_constraint: list[int]
    complicating_vars: list[str]
    coupling_constraints: list[int]
    is_separable: bool
    source: str
    detection_truncated: bool = False
    master_columns: tuple[int, ...] | None = None

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    def summary(self) -> str:
        lines = [
            f"DecompositionStructure ({self.source})",
            f"  blocks: {self.num_blocks} (separable={self.is_separable})",
            f"  complicating vars: {len(self.complicating_vars)}",
            f"  coupling constraints: {len(self.coupling_constraints)}",
        ]
        return "\n".join(lines)


def _vars_in(expr, name_to_idx: dict[str, int]) -> list[int]:
    """Flat variable indices referenced by *expr* (deduplicated, ordered)."""
    from discopt.decomposition.graph.base import variable_names_in

    return [name_to_idx[nm] for nm in variable_names_in(expr) if nm in name_to_idx]


def _bulk_cliques(model: Model, name_to_idx: dict[str, int]) -> list[list[int]]:
    """:func:`_vars_in` for every bulk row, in builder order."""
    from discopt.export._common import iter_builder_linear_matrices

    if not getattr(model, "_builder_linear_blocks", None):
        return []
    # -1: a variable the caller leaves out (the master, in ``benders_view``).
    idx = [name_to_idx.get(v.name, -1) for v in model._variables]
    array_of_col = np.repeat(np.array(idx, dtype=np.int64), [int(v.size) for v in model._variables])
    out: list[list[int]] = []
    for M, _sense, _rhs, _names in iter_builder_linear_matrices(model, array_of_col.size):
        arrays = array_of_col[M.indices]
        for lo, hi in zip(M.indptr, M.indptr[1:]):
            out.append([int(k) for k in np.unique(arrays[lo:hi]) if k >= 0])
    return out


def _components(
    n: int,
    cliques: list[list[int]],
) -> tuple[list[int], int]:
    """Union-find connected components over variable-index *cliques*.

    Delegates to :func:`discopt.decomposition.graph.kernels.connected_components`
    (the shared, Rust-mirrored kernel). Returns
    ``(root_block_id_per_var, num_blocks)`` with block ids assigned in ascending
    variable order for determinism.
    """
    return kernels.connected_components(n, cliques)


def _annotated_coupling(model: Model) -> set[int]:
    """Resolve ``mark_coupling`` annotations to constraint indices."""
    keys: set = getattr(model, "_coupling_keys", set())
    if not keys:
        return set()
    out: set[int] = set()
    unknown = {k for k in keys if isinstance(k, str)}
    for i, c in enumerate(model._constraints):
        cname = getattr(c, "name", None)
        if id(c) in keys or (cname is not None and cname in keys):
            out.add(i)
            unknown.discard(cname)
    # A bulk block is marked by the ``name`` it was added with, or one row of it by
    # ``f"{name}_{r}"``.
    r = 0
    for block in getattr(model, "_builder_linear_blocks", None) or ():
        rows, name = int(block[0].shape[0]), block[4]
        if name:
            for k in range(rows):
                if name in keys or f"{name}_{k}" in keys:
                    out.add(bulk_row_id(r + k))
                    unknown -= {name, f"{name}_{k}"}
        r += rows
    if unknown:
        raise ValueError(
            f"mark_coupling: the model has no row named {', '.join(map(repr, sorted(unknown)))}. "
            "A list of rows added under one name is named '<name>_0', '<name>_1', ..."
        )
    return out


def _bearing_blocks(n: int, cliques: list[list[int]]) -> int:
    """Number of connected components that contain at least one constraint.

    Delegates to :func:`discopt.decomposition.graph.kernels.bearing_blocks`.
    Counting *constraint-bearing* components (rather than raw variable
    components) avoids spurious singletons: a variable that appears in only one
    constraint becomes isolated when that constraint is dropped, which must not
    be mistaken for a genuine block split.
    """
    return kernels.bearing_blocks(n, cliques)


def _detect_bridge_coupling(
    model: Model,
    constraint_cliques: list[list[int]],
    n: int,
) -> tuple[set[int], bool]:
    """Bridge-constraint heuristic: a constraint whose sole removal disconnects.

    A constraint is coupling when dropping it raises the number of
    constraint-bearing components. Delegates the graph scan to
    :func:`discopt.decomposition.graph.kernels.bridge_cliques_status`, guarded by
    ``_BRIDGE_SCAN_BUDGET``. Returns ``(coupling_indices, truncated)``; a
    ``truncated`` scan (too large) logs a WARNING so "no coupling" is never
    silently confused with "gave up" (S3).
    """
    return kernels.bridge_cliques_status(constraint_cliques, n, _BRIDGE_SCAN_BUDGET)


def detect_decomposition(
    model: Model,
    *,
    complicating: list[str] | None = None,
    coupling: list[int] | None = None,
    dec_file: str | None = None,
) -> DecompositionStructure:
    """Resolve the decomposition structure of *model*.

    Annotations on the model take precedence; explicit ``complicating`` /
    ``coupling`` arguments override both. ``dec_file`` short-circuits to a GCG
    ``.dec`` file (its ``MASTERCONSS`` become the coupling rows). See the module
    docstring for the auto-detection rules.
    """
    if dec_file is not None:
        from discopt.decomposition.graph.export import read_dec

        return read_dec(dec_file, model)

    var_names = [v.name for v in model._variables]
    name_to_idx = {nm: i for i, nm in enumerate(var_names)}
    n = len(var_names)
    staged = set(getattr(model, "_decomp_stages", ())) | set(getattr(model, "_decomp_blocks", ()))
    if staged - set(var_names):
        raise ValueError(
            "a stage or block is set for a variable the model does not have: "
            f"{', '.join(map(repr, sorted(staged - set(var_names))))}."
        )

    constraint_cliques = [
        _vars_in(getattr(c, "body", None), name_to_idx) for c in model._constraints
    ]

    bulk_cliques = _bulk_cliques(model, name_to_idx)

    # ── coupling constraints ──
    src_parts = []
    detection_truncated = False
    if coupling is not None:
        coupling_set = set(coupling)
        src_parts.append("annotated")
    else:
        coupling_set = _annotated_coupling(model)
        if coupling_set:
            src_parts.append("annotated")
        else:
            found, detection_truncated = _detect_bridge_coupling(
                model, constraint_cliques + bulk_cliques, n
            )
            m = len(constraint_cliques)
            coupling_set = {i if i < m else bulk_row_id(i - m) for i in found}
            if coupling_set:
                src_parts.append("detected")

    # ── blocks from non-coupling constraints ──
    block_cliques = [clique for i, clique in enumerate(constraint_cliques) if i not in coupling_set]
    block_cliques += [c for r, c in enumerate(bulk_cliques) if bulk_row_id(r) not in coupling_set]
    block_of, num_blocks = _components(n, block_cliques)

    blocks: list[list[str]] = [[] for _ in range(num_blocks)]
    for i, nm in enumerate(var_names):
        blocks[block_of[i]].append(nm)
    block_of_var = {nm: block_of[i] for i, nm in enumerate(var_names)}

    def _block_of_constraint(i: int) -> int:
        if i in coupling_set:
            return -1
        clique = constraint_cliques[i]
        return block_of[clique[0]] if clique else -1

    block_of_constraint = [_block_of_constraint(i) for i in range(len(model._constraints))]

    # ── complicating variables ──
    if complicating is not None:
        complicating_vars = list(complicating)
        src_parts.append("annotated")
    else:
        stages = getattr(model, "_decomp_stages", {})
        annotated = [nm for nm, st in stages.items() if st == 1]
        if annotated:
            complicating_vars = annotated
            src_parts.append("annotated")
        else:
            complicating_vars = [
                v.name for v in model._variables if v.var_type in (VarType.BINARY, VarType.INTEGER)
            ]
            if complicating_vars:
                src_parts.append("detected")

    if not src_parts:
        source = "detected"
    elif len(set(src_parts)) == 1:
        source = src_parts[0]
    else:
        source = "mixed"

    return DecompositionStructure(
        blocks=blocks,
        block_of_var=block_of_var,
        block_of_constraint=block_of_constraint,
        complicating_vars=complicating_vars,
        coupling_constraints=sorted(coupling_set),
        is_separable=num_blocks >= 2,
        source=source,
        detection_truncated=detection_truncated,
    )


def benders_view(model: Model, structure: DecompositionStructure) -> DecompositionStructure:
    """The partition a Benders solve actually uses: recourse blocks with the master removed.

    :func:`detect_decomposition` forms blocks as connected components of the
    non-coupling constraint graph *including* the complicating variables, which
    is the Lagrangian view.  In a two-stage model every recourse row touches a
    first-stage variable, so that graph is one component and the structure reads
    "1 block, not separable" although fixing the first stage splits the recourse
    per scenario -- which is exactly what ``solve_benders`` does (#1618 X-29a).

    Here the complicating variables are removed before the components are taken.
    Blocks contain only recourse variables; ``block_of_var`` maps each
    complicating variable to ``-1`` (the master), as does ``block_of_constraint``
    for a row touching no recourse variable.  ``is_separable`` is ``True`` iff the
    recourse splits into >= 2 independent blocks.
    """
    var_names = [v.name for v in model._variables]
    master = set(structure.complicating_vars)
    sub_names = [nm for nm in var_names if nm not in master]
    sub_idx = {nm: i for i, nm in enumerate(sub_names)}
    coupling_set = set(structure.coupling_constraints)
    cliques = [
        _vars_in(getattr(c, "body", None), sub_idx) if i not in coupling_set else []
        for i, c in enumerate(model._constraints)
    ]
    bulk = [
        c for r, c in enumerate(_bulk_cliques(model, sub_idx)) if bulk_row_id(r) not in coupling_set
    ]
    block_of, num_blocks = _components(len(sub_names), [c for c in cliques + bulk if c])
    blocks: list[list[str]] = [[] for _ in range(num_blocks)]
    for i, nm in enumerate(sub_names):
        blocks[block_of[i]].append(nm)
    block_of_var = {nm: -1 for nm in master if nm in set(var_names)}
    block_of_var.update({nm: block_of[i] for i, nm in enumerate(sub_names)})
    block_of_constraint = [block_of[c[0]] if c else -1 for c in cliques]
    return DecompositionStructure(
        blocks=blocks,
        block_of_var=block_of_var,
        block_of_constraint=block_of_constraint,
        complicating_vars=list(structure.complicating_vars),
        coupling_constraints=list(structure.coupling_constraints),
        is_separable=num_blocks >= 2,
        source=structure.source,
        detection_truncated=structure.detection_truncated,
    )


def flat_bounds(model: Model) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lb, ub)`` of the flat variable vector in declared order."""
    lbs, ubs = [], []
    for v in model._variables:
        lbs.append(np.asarray(v.lb, dtype=np.float64).reshape(-1))
        ubs.append(np.asarray(v.ub, dtype=np.float64).reshape(-1))
    if not lbs:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(lbs), np.concatenate(ubs)


def restricted_bounds(
    model: Model,
    fixed: dict[str, float | np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Flat ``(lb, ub)`` with the named variables pinned to *fixed* values.

    Used to form Benders subproblems: pinning ``lb == ub`` fixes a variable so
    the relaxation/presolve treats it as a constant. Indices follow the flat
    vector implied by declared variable order (the convention used by the
    evaluators and the Rust B&B tree).
    """
    lb, ub = flat_bounds(model)
    offset = 0
    for v in model._variables:
        size = int(np.prod(v.shape)) if v.shape else 1
        if v.name in fixed:
            val = np.asarray(fixed[v.name], dtype=np.float64).reshape(-1)
            if val.size == 1:
                val = np.full(size, val.item())
            if val.size != size:
                raise ValueError(f"fixed value for {v.name!r} has size {val.size}, expected {size}")
            lb[offset : offset + size] = val
            ub[offset : offset + size] = val
        offset += size
    return lb, ub


__all__ = [
    "DecompositionStructure",
    "detect_decomposition",
    "flat_bounds",
    "restricted_bounds",
]
