"""Evaluator fingerprinting and the per-model LRU, with no JAX import.

Lives outside ``_relax/`` deliberately. ``_relax/nlp_evaluator.py`` imports jax at
module scope, so anything that must run *before* the choice of evaluator backend
— which is exactly this — cannot live there without pulling JAX in and defeating
the point of having a JAX-free backend at all (issue #75).

Both backends share this module so their cache-validity rules cannot drift apart:
a fingerprint that means one thing for the JAX evaluator and another for the tape
would be worse than two separate implementations, because it would look shared.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from discopt.modeling.core import Model


class Fingerprint:
    """A structural fingerprint that keeps alive every object it identifies.

    ``id()`` is unique only among *live* objects: CPython reuses a freed
    object's address, so a fingerprint built from bare ``id()`` ints can match
    a model it was never built from. That is #1329 — replacing an objective
    twice in a row let the second ``Objective`` land on the first one's freed
    address, the cache served the *first* objective's evaluator, and the solve
    returned the old objective's optimum as ``optimal`` with a matching bound.
    Holding a strong reference to every object whose id is in ``key`` makes
    that impossible: while this fingerprint is alive none of those objects can
    be freed, so nothing new can take their addresses, and two fingerprints
    with equal keys are therefore fingerprints of the same objects.

    Equality and hashing are the key's, so this drops in anywhere the bare
    tuple went — a dict key, an ``==`` against another fingerprint. The pins
    are deliberately NOT part of equality; they are a lifetime guarantee, not
    a value.
    """

    __slots__ = ("key", "_pins")

    def __init__(self, key: tuple, pins: tuple) -> None:
        self.key = key
        self._pins = pins

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Fingerprint):
            # A DEAD fingerprint (one that came back from pickle) identifies
            # nothing and must not match anything, including another dead one.
            if self.key is None or other.key is None:
                return False
            return self.key == other.key
        return NotImplemented

    # ── Pickling: a fingerprint does not survive a process boundary ──
    #
    # It identifies LIVE objects by address in THIS process, and the pins are
    # what make those addresses trustworthy. Carrying the pins through pickle
    # would drag the whole object graph -- objective, constraints, variables and
    # so the Model -- into every pickled ``SolveResult``, which is exactly the
    # ``TypeError: cannot pickle 'module' object`` that #1316 documents for a
    # solved model (the Rust ``PyModelRepr`` it leaves behind). Carrying the
    # KEY without them would be worse: bare ids from a dead process, which is
    # #1329 itself.
    #
    # So it comes back DEAD -- equal to nothing. A restored ``SolveResult``
    # then reports its reference as stale, which is the honest answer: the
    # objects it described do not exist here.
    def __getstate__(self) -> tuple:
        return (None, ())

    def __setstate__(self, state: tuple) -> None:
        self.key, self._pins = state

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Fingerprint({self.key!r})"


def id_column(objs: Any) -> bytes:
    """``id()`` of every object in the sequence *objs*, packed as native ``uintp`` bytes.

    Use it for the per-row and per-variable columns of a structural key, in place
    of ``tuple(map(id, objs))``. The two are equal for exactly the same id
    sequences, because the width is fixed and so the byte length encodes the
    count. Only the cost differs, and it matters (#2293): a tuple stores each
    ``id`` as its own boxed ``int`` (an 8-byte slot plus a 32-byte object), while
    this stores 8 bytes. Measured on a 229,376-row ODE model, the four such
    columns in the evaluator fingerprint and the read-only repr key took
    160 B/row of live heap as tuples, against 32 B/row packed.

    This changes only how the ids are stored. Pinning still has to be done by the
    caller: an id identifies an object only while that object is alive (#1329).
    """
    return np.fromiter(map(id, objs), dtype=np.uintp, count=len(objs)).tobytes()


_object_getattribute = object.__getattribute__


def built_body(c: Any) -> Any:
    """``c.body`` if it has been built, else ``None``. Never builds a lazy body.

    A lazy builder row (#1712) has no ``body`` until something first reads it.
    Its ``Constraint.__getattr__`` hook then builds one, so a plain ``c.body``
    would force the build. ``object.__getattribute__`` skips that hook. It is
    used instead of ``c.__dict__.get("body")``, which gives the same answer but,
    on CPython 3.12+, allocates a dict for an object whose attributes are stored
    inline, and keeps it for the object's lifetime: 72 B/row, measured, on every
    row of every model fingerprinted (#2293).

    The fast path is taken only for an exact :class:`Constraint`, which has no
    class-level ``body`` (checked by ``test_2293_fingerprint_memory.py``), so
    instance lookup is all it can find. Any other type keeps the ``__dict__``
    read, because a subclass or a non-``Constraint`` row could define ``body``
    as a property.
    """
    from discopt.modeling.core import Constraint

    if type(c) is Constraint:
        try:
            return _object_getattribute(c, "body")
        except AttributeError:
            return None
    return getattr(c, "__dict__", {}).get("body")


def built_bodies(constraints: Any) -> tuple:
    """``tuple(map(built_body, constraints))``, with the per-row work hoisted (#2723).

    The same answer row for row (``test_2723_phase_tail.py`` checks it); the
    import and the global lookups ran once per row there, which was 21 ms of the
    37 ms fingerprint on a 107,209-row model, and the solve fingerprints the model
    some ten times after the search.
    """
    from discopt.modeling.core import Constraint

    get = _object_getattribute
    out: list[Any] = []
    append = out.append
    for c in constraints:
        if type(c) is Constraint:
            try:
                append(get(c, "body"))
            except AttributeError:
                append(None)
        else:
            append(getattr(c, "__dict__", {}).get("body"))
    return tuple(out)


def evaluator_fingerprint(model: "Model") -> Fingerprint:
    """Structural fingerprint of a model for evaluator-cache validity.

    Captures the object identity of the objective, constraints, their bodies (and
    the objective's expression), variables, and parameters — as a
    :class:`Fingerprint`, which pins those objects so an ``id()`` in it can never
    be recycled onto a different object (#1329) —
    plus the Gauss-Newton flag — but NOT mutable variable bounds or
    ``Parameter.value``. Two models with the same fingerprint can therefore share
    one compiled evaluator across bound changes (every B&B node) and parameter
    re-binds.

    **``Parameter.value`` is excluded on purpose, and that is a live hazard for
    any value-baking backend.** The JAX evaluator reads parameter values on every
    call, so a re-bind needs no rebuild. A tape bakes them in as constants, so a
    tape cached under this fingerprint would serve derivatives for the OLD value
    with no error and no exception. ``TapeNLPEvaluator`` closes that itself by
    snapshotting values and rebuilding when they move; do not "fix" it here by
    adding values to the fingerprint, which would instead defeat the JAX
    evaluator's whole reason for excluding them.
    """
    _blocks = getattr(model, "_builder_linear_blocks", None) or ()
    objective = model._objective
    constraints = tuple(model._constraints)
    block_arrays = tuple(A for A, _x, _sense, _b, _name in _blocks)
    variables = tuple(model._variables)
    parameters = tuple(model._parameters)
    # #2099: the *bodies*, not only the row and objective objects. A body can be
    # replaced in place -- the solve door's exact like-term pass (#2090) does it to
    # a row whose like terms binary64 would add inexactly -- and an evaluator built
    # before that (``verify_point`` before ``solve``) then kept evaluating the old,
    # rounded objective: the solve reported an objective no feasible point has.
    # `built_body` does not force a lazy builder row's unbuilt body; building it
    # later changes the key once, which correctly triggers a rebuild.
    bodies = built_bodies(constraints)
    objective_expr = None if objective is None else objective.expression
    key = (
        id(objective),
        id(objective_expr),
        # Packed rather than tuples of ints (#2293); pinned below like before.
        id_column(constraints),
        id_column(bodies),
        # #840: the fast-path builder rows are part of the evaluator's constraint
        # set, so they must be in the fingerprint — else a model that gains a fast
        # family (or has its builder rows materialized into ``_constraints``)
        # would reuse a stale evaluator built without them.
        tuple((id(A), int(A.shape[0]), sense) for A, _x, sense, _b, _name in _blocks),
        id_column(variables),
        id_column(parameters),
        bool(getattr(model, "_gauss_newton_hessian", False)),
        # "auto" builds the same evaluator but decides how a GN decline is logged
        # at construction, so an explicit True after an "auto" build still warns.
        bool(getattr(model, "_gauss_newton_auto", False)),
    )
    # Every object whose id() is in `key` is pinned, so no id in it can be
    # recycled onto a different object while this fingerprint lives (#1329).
    return Fingerprint(
        key,
        (objective, objective_expr, constraints, bodies, block_arrays, variables, parameters),
    )


def solution_state_fingerprint(model: "Model") -> tuple:
    """Everything that decides WHICH point a solve of *model* returns.

    :func:`evaluator_fingerprint` plus the two things it deliberately leaves
    out -- variable bounds and ``Parameter.value`` -- because for an evaluator
    they are inputs, while for a *solution* they are part of the problem. A
    recorded result is about this fingerprint's problem and no other.

    Used by ``Model.sensitivity()`` to tell a live reference solution from a
    stale one (#1322): the reference is what decides which basin the derivatives
    describe, and a parameter change alone can move the global optimum to
    another well while the old point remains a perfectly good KKT point with a
    perfectly matching objective value.

    Values, not identities, for bounds and parameters: a bound is rebound with a
    fresh array on every B&B node and a parameter is written through in place,
    so identity would report change where there is none and miss change where
    there is. `tobytes()` gives exact equality -- the right test here, since the
    question is "is this the same problem", not "is it close".
    """
    return (
        evaluator_fingerprint(model),
        _bounds_bytes(model._variables),
        tuple(_value_bytes(p.value) for p in model._parameters),
        None if model._objective is None else str(model._objective.sense),
    )


def _bounds_bytes(variables) -> tuple:
    """Every variable's ``(lb, ub)`` bit pattern, as :func:`_value_bytes` gives it.

    Equal for two models exactly when the per-variable pairs
    ``(_value_bytes(v.lb), _value_bytes(v.ub))`` are equal: the element counts say
    where each variable's bytes start, and the concatenations are the same bytes
    in the same order. One concatenation instead of 2n ``tobytes`` calls (#2723):
    the per-variable tuple cost 0.4 s a call on watercontamination0202's 106,711
    variables, and a solve takes it twice after its search.
    """
    from discopt._relax.model_utils import _all_scalar, flat_bounds_of

    variables = variables if isinstance(variables, (list, tuple)) else list(variables)
    if not variables:
        return (b"", b"", b"", b"")
    if _all_scalar(variables):
        # One element per variable (a bound is stored at its variable's shape).
        lb, ub = flat_bounds_of(variables)
        counts = np.ones(len(variables), dtype=np.int64).tobytes()
        return (counts, counts, (lb + 0.0).tobytes(), (ub + 0.0).tobytes())
    lbs = [np.asarray(v.lb, dtype=np.float64).reshape(-1) for v in variables]
    ubs = [np.asarray(v.ub, dtype=np.float64).reshape(-1) for v in variables]
    lb_counts = np.fromiter((a.size for a in lbs), dtype=np.int64, count=len(lbs))
    ub_counts = np.fromiter((a.size for a in ubs), dtype=np.int64, count=len(ubs))
    return (
        lb_counts.tobytes(),
        ub_counts.tobytes(),
        (np.concatenate(lbs) + 0.0).tobytes(),
        (np.concatenate(ubs) + 0.0).tobytes(),
    )


def _value_bytes(value: Any) -> bytes:
    """Bit pattern of ``value`` as float64, with ``-0.0`` folded onto ``+0.0``.

    ``tobytes()`` is exact equality, which is what "is this the same problem"
    wants — except for signed zero, where it splits a value from itself.
    ``x.lb = -0.0`` after a solve at ``0.0`` made ``sensitivity()`` report a
    DIFFERENT problem and drop a perfectly live reference (#1329). Adding
    ``0.0`` maps ``-0.0`` to ``+0.0`` under round-to-nearest and leaves every
    other value — NaN and the infinities included — untouched.
    """
    return bytes(np.asarray(np.asarray(value, dtype=np.float64) + 0.0).tobytes())


# Number of distinct-fingerprint evaluators kept per model. A single slot was
# enough for the plain B&B loop (one structural fingerprint for the whole solve),
# but the primal heuristics *temporarily* add a structural row (RENS /
# local-branching sub-solves append a constraint, solve, then remove it) and then
# re-solve the *base* model. That oscillation thrashes a one-slot cache: measured
# on clay0303hfsg, the base evaluator rebuilt 3x per solve (#723).
EVALUATOR_CACHE_MAXSIZE = 8


def cached_by_fingerprint(
    model: "Model",
    cache_attr: str,
    factory: Callable[["Model"], Any],
    maxsize: int = EVALUATOR_CACHE_MAXSIZE,
) -> Any:
    """Return a per-model LRU-cached object built by ``factory``.

    ``cache_attr`` names the attribute the LRU hangs off, so different backends
    keep separate caches on the same model and a backend switch mid-process
    cannot hand one backend's evaluator to the other.
    """
    fp = evaluator_fingerprint(model)
    cache: "OrderedDict[Fingerprint, Any] | None" = getattr(model, cache_attr, None)
    if cache is None:
        cache = OrderedDict()
        setattr(model, cache_attr, cache)
    hit = cache.get(fp)
    if hit is not None:
        cache.move_to_end(fp)
        return hit
    built = factory(model)
    cache[fp] = built
    cache.move_to_end(fp)
    while len(cache) > maxsize:
        cache.popitem(last=False)  # evict least-recently-used
    return built
