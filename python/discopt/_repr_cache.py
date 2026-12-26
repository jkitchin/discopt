"""A read-only memo of ``model_to_repr`` for the passes that only query the repr.

THE COST.  ``model_to_repr`` marshals the whole Python expression DAG into the
Rust IR.  On ``telecomsp_nor_sun`` (21,270 rows, 13.2 M tree nodes) one call is
~12 s, and a single ``solve(time_limit=60)`` made six of them on the *same,
unchanged* model: the convex kernel's linearity pre-check, the arena-tape build,
the scaling diagnostics and three problem classifications -- 74 s of marshalling,
more than the whole time limit, before any search.

THE CONTRACT.  :func:`readonly_model_repr` returns a repr that callers may
*query* and must not *mutate* (``tighten_var_bounds``, ``add_variable``,
``add_linear_constraints``, ``set_*_objective``).  Every call site using it was
audited for that; the root presolve, which does mutate, keeps calling
``model_to_repr`` directly.  A shared repr mutated by one caller would leak into
the next, so a site that ever needs to mutate must not use this.

THE KEY is everything ``model_to_repr`` reads from Python, by value where the
object is mutable in place and by identity where it is not (expression nodes are
never mutated in place; every rewrite builds new nodes):

* variables: identity, order, ``name``, ``var_type`` (implied-integer detection
  rewrites it in place), ``shape``, the ``lb``/``ub`` *values* (B&B rebinds them),
  ``_is_placeholder``, ``_builder_idx``;
* parameters: identity, order, the ``value`` (written through in place);
* constraints: identity, order, and each one's ``body`` identity, ``sense``,
  ``rhs`` value and ``name``;
* the objective: identity, ``expression`` identity, ``sense``.

* the Rust builder, for a model built with the fast API: its identity and its
  ``generation``, a counter every builder method bumps before it changes
  anything (#2684: a 1M-column fast-API LP paid two 0.8 s conversions of an
  unchanged model before its ``time_limit`` reached the LP solver).

A model whose fast-API blocks have lost their builder, or with any constraint
that is not a plain :class:`Constraint` (indicator, disjunction, logical), is
never cached: those carry state outside this key.  A miss costs exactly what the call cost
before, so the only risk is a false hit, and the key is what rules that out.
The entry pins every object whose ``id`` is in the key, so an id cannot be
recycled onto a different object while the entry lives.

The memo lives on the model as ``_readonly_repr_cache``, which ``copy`` and
``pickle`` drop like every other ``*_cache`` attribute.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import numpy as np

from discopt._evaluator_cache import _value_bytes, id_column
from discopt.modeling.core import Constraint, Model

__all__ = ["box_query_model_repr", "readonly_model_repr"]

_ATTR = "_readonly_repr_cache"


def _state_key(model: Model) -> tuple[tuple, tuple] | None:
    """``(key, pins)`` for *model*, or ``None`` when it must not be cached."""
    builder = getattr(model, "_builder", None)
    if builder is None and getattr(model, "_builder_linear_blocks", None):
        return None  # blocks without their builder: not a state this key describes
    constraints = tuple(model._constraints)
    if not all(type(c) is Constraint for c in constraints):
        return None
    variables = tuple(model._variables)
    parameters = tuple(model._parameters)
    objective = model._objective
    # Column-wise, not one small tuple per variable/row: on
    # ``acopf_caseactivsg25k_qcqp`` (328k variables, 365k rows) the per-object
    # tuples cost 4.4 s -- each is a GC-tracked allocation, and every collection
    # rescans a heap holding the whole expression graph -- against ~1 s for this.
    # Bounds are compared as one float64 vector (``+ 0.0`` folds ``-0.0`` onto
    # ``+0.0``, as ``_value_bytes`` does); the shapes column makes the
    # concatenation unambiguous.
    if variables:
        lb = np.concatenate([np.ravel(np.asarray(v.lb, dtype=np.float64)) for v in variables])
        ub = np.concatenate([np.ravel(np.asarray(v.ub, dtype=np.float64)) for v in variables])
        bounds = ((lb + 0.0).tobytes(), (ub + 0.0).tobytes())
    else:
        bounds = (b"", b"")
    bodies = tuple(c.body for c in constraints)
    # The id columns are packed bytes (`id_column`, #2293); `pins` keeps every
    # object they name alive, exactly as it did when they were tuples of ints.
    key = (
        id_column(variables),
        tuple(v.name for v in variables),
        tuple(v.var_type for v in variables),
        tuple(v.shape for v in variables),
        tuple(getattr(v, "_is_placeholder", None) for v in variables),
        tuple(getattr(v, "_builder_idx", None) for v in variables),
        bounds,
        tuple((id(p), _value_bytes(p.value)) for p in parameters),
        id_column(constraints),
        id_column(bodies),
        tuple(c.sense for c in constraints),
        # A scalar rhs compares by value (``-0.0 == 0.0``; a NaN only ever
        # misses); an array rhs by its bytes, so tuple equality never meets an
        # array's ambiguous truth value.
        tuple(
            r if type(r) in (float, int) else _value_bytes(r) for r in (c.rhs for c in constraints)
        ),
        tuple(c.name for c in constraints),
        None
        if objective is None
        else (
            id(objective),
            id(objective.expression),
            str(objective.sense),
            getattr(objective, "_is_placeholder", None),
        ),
        # #2684: a builder model's fast-API rows and objective live in the Rust
        # builder, outside every column above. Its identity and its mutation
        # counter (bumped by each builder method before it changes anything)
        # describe that state; the pin keeps the id from being recycled.
        None if builder is None else (id(builder), int(builder.generation)),
    )
    pins = (
        variables,
        parameters,
        constraints,
        bodies,
        objective,
        None if objective is None else objective.expression,
        builder,
    )
    return key, pins


def readonly_model_repr(model: Model) -> Any:
    """``model_to_repr(model, model._builder)``, memoised on the model's state.

    The returned repr is shared: query it, never mutate it (see the module
    docstring).  Exceptions from ``model_to_repr`` propagate unchanged and are
    never cached.
    """
    from discopt._rust import model_to_repr

    state = _state_key(model)
    if state is None:
        return model_to_repr(model, getattr(model, "_builder", None))
    key, pins = state
    entry = getattr(model, _ATTR, None)
    if entry is not None and entry[0] == key:
        return entry[2]
    repr_ = model_to_repr(model, getattr(model, "_builder", None))
    setattr(model, _ATTR, (key, pins, repr_))
    return repr_


_BOX_ATTR = "_box_query_repr_cache"


def box_query_model_repr(model: Model) -> Any:
    """A read-only repr of *model* for queries that take their box explicitly, or
    ``None`` when *model* is not cacheable (see :func:`_state_key`).

    The key is :func:`readonly_model_repr`'s without the variable bounds, so a
    caller that sets bounds per node (a sub-NLP fixing integers, a B&B node box)
    reuses one repr instead of marshalling the model again on every call. Only a
    query that reads no bound from the repr may use it: ``propagate_box(lb, ub, ms)``
    takes its whole box as arguments (``crates/discopt-python/src/expr_bindings.rs``).
    The same contract as :func:`readonly_model_repr` holds: query it, never mutate it.
    """
    from discopt._rust import model_to_repr

    state = _state_key(model)
    if state is None:
        return None
    key, pins = state
    key = key[:6] + key[7:]  # index 6 is the bounds column
    entry = getattr(model, _BOX_ATTR, None)
    if entry is not None and entry[0] == key:
        return entry[2]
    repr_ = model_to_repr(model, getattr(model, "_builder", None))
    setattr(model, _BOX_ATTR, (key, pins, repr_))
    return repr_


def rounds_a_factor(model: Model, repr_: Any) -> bool:
    """Whether adding up the like terms of ``model`` in floating point makes another model
    of it: ``1e16*x + x`` over an integer ``x``. ``repr_`` is its repr. ``False`` too, with
    a warning, for an extension without the Rust solver, which is what knows
    (``exact_sums.rs``)."""
    from discopt.modeling.core import VarType

    # The module that ``model_to_repr`` is taken from, so that it knows its reprs.
    rust = importlib.import_module("discopt._rust")
    if all(v.var_type == VarType.CONTINUOUS for v in model._variables):
        return False  # a column with room makes up for the rounding of its factor
    if not hasattr(rust, "is_rounded_py"):
        warnings.warn(
            "The discopt extension is built without the Rust solver, or is older than this "
            "package: a certificate is not checked for factors that were rounded. Rebuild it "
            "with `maturin develop --release`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    return bool(rust.is_rounded_py(repr_))


def repr_in_model_space(model: Model, repr_: Any) -> bool:
    """Whether ``repr_``'s variables are ``model._variables``: the same blocks, in
    the same order, of the same total size. A consumer that indexes the repr's
    columns by the model's flat columns checks this first and declines on a
    mismatch (#2593, #2594 review), rather than reading rows onto the wrong
    columns."""
    blocks = list(model._variables)
    if int(repr_.n_var_blocks) != len(blocks):
        return False
    if list(repr_.var_names()) != [blk.name for blk in blocks]:
        return False
    return int(repr_.n_vars) == sum(int(blk.size) for blk in blocks)
