"""A size budget does not bound work: the multilinear expansion needs a work one.

``binary_multilinear_reform`` bounded the *size* of what it produced
(``_MAX_MONOMIALS``) and the *work* of one product (``_MAX_PRODUCT_OPS``), but
nothing bounded the cumulative work of the ``flat = _poly_add(flat, ...)``
accumulate loop.  ``_poly_add`` starts with ``out = dict(p)``, so accumulating a
polynomial that sits just *under* the monomial budget is quadratic in the number
of addends — and every individual call passes every existing check.

Measured on MINLPLib's ``hadamard_9`` with the work budget lifted out of the way:
200,000 adds copying 2.0e10 entries over 154 s, ending in
``_Unsupported("monomial budget exceeded")``.  It never had a reformulation to
deliver — the whole 154 s was spent arriving at "unchanged".  It is a pre-solve
pass, so a ``time_limit`` cannot reach it (issue #1456).

Charging adds to the same running total as products (``_MAX_EXPAND_OPS``) reached
that same answer in 4.6 s.

#2487 removed the quadratic copy itself: a sum is accumulated in place
(``_poly_accumulate``), charging the size of each addend, and every node the
expansion visits is charged too. The copy had also been what refused large models
early, so the budget was re-measured: over the 308 MINLPLib instances whose
nonlinear terms involve binaries only, the 188 the pass fires on charge at most
1,279,832 (``telecomsp_metro``), and the budget is 2,000,000. These tests read the
charged total (``ctx.ops``) rather than re-deriving it.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import time  # noqa: E402

import discopt.modeling as dm  # noqa: E402
import pytest  # noqa: E402
from discopt._relax import binary_multilinear_reform as bml  # noqa: E402
from discopt.modeling.core import SumOverExpression  # noqa: E402

pytestmark = pytest.mark.unit


def _accumulate_model(n_addends: int, n_factors: int = 3, width: int = 8):
    """A constraint body that is a long sum of products of sums over binaries.

    Each addend expands to ``width ** n_factors`` monomials over its own
    variable block, so the addends contribute *distinct* monomials and the
    accumulator ``flat`` grows linearly in ``n_addends`` — making the accumulate
    loop quadratic.  This is ``hadamard_9``'s shape, not a contrived one.
    """
    m = dm.Model("accumulate")
    per = n_factors * width
    b = m.binary("b", shape=(n_addends * per,))
    body = None
    for j in range(n_addends):
        prod = None
        for f in range(n_factors):
            s = None
            for w in range(width):
                v = b[j * per + f * width + w]
                s = v if s is None else s + v
            prod = s if prod is None else prod * s
        body = prod if body is None else body + prod
    m.subject_to(body <= float(n_addends))
    # Built as a term-by-term sum on purpose: it is the many-small-adds accumulate
    # these tests measure. ``dm.sum`` may fold it into ``dm.sum(C * b)`` (#1712),
    # which the pass reads in one O(n) step -- no accumulate left to measure.
    m.minimize(SumOverExpression([b[i] for i in range(n_addends * per)]))
    return m


class _Ops:
    """Record the work each ``_ExpandCtx`` was charged (``ctx.ops``).

    Every test that uses it asserts a context was seen (CLAUDE.md §6): an
    instrument that silently measures nothing reads as a pass.
    """

    def __enter__(self) -> "_Ops":
        self.ctxs: list = []
        self._init = bml._ExpandCtx.__init__
        ctxs, init = self.ctxs, self._init

        def wrapped(ctx, *args, **kwargs):
            init(ctx, *args, **kwargs)
            ctxs.append(ctx)

        bml._ExpandCtx.__init__ = wrapped
        return self

    def __exit__(self, *exc) -> None:
        bml._ExpandCtx.__init__ = self._init

    @property
    def work(self) -> int:
        assert self.ctxs, "the instrument never fired"
        return max(c.ops for c in self.ctxs)


def _repeated_block_model(n_addends: int):
    """A long sum whose addends all expand to the SAME 512 monomials.

    The accumulator never holds more than 512 entries, so no size budget can
    trip, while the work grows with every addend: only a running total bounds it.
    """
    m = dm.Model("repeated")
    b = m.binary("b", shape=(24,))
    body = None
    for _ in range(n_addends):
        s1 = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + b[7]
        s2 = b[8] + b[9] + b[10] + b[11] + b[12] + b[13] + b[14] + b[15]
        s3 = b[16] + b[17] + b[18] + b[19] + b[20] + b[21] + b[22] + b[23]
        prod = s1 * s2 * s3
        body = prod if body is None else body + prod
    m.subject_to(body <= float(n_addends))
    m.minimize(SumOverExpression([b[i] for i in range(24)]))
    return m


def test_the_accumulate_is_linear_in_the_addends():
    """THE #2487 FIX. Twice the addends cost twice the work, not four times.

    The copy-per-add made this ratio ~4 (a sum of ``N`` addends cost ``O(N**2)``),
    and ``pedigree_ex485``'s one row of ~7,000 products ran out of budget on it.
    """
    with _Ops() as small:
        bml.reformulate_binary_multilinear(_accumulate_model(50))
    with _Ops() as large:
        bml.reformulate_binary_multilinear(_accumulate_model(100))
    assert small.work > 0
    ratio = large.work / small.work
    assert 1.8 < ratio < 2.5, f"work ratio {ratio:.2f} for twice the addends"


def test_an_oversized_expansion_is_refused_quickly():
    """THE #1456 REGRESSION. ``hadamard_9`` spent 154 s to reach "unchanged"."""
    m = _accumulate_model(400)
    t0 = time.perf_counter()
    out = bml.reformulate_binary_multilinear(m)
    dt = time.perf_counter() - t0
    assert out is m, "an oversized model was reformulated"
    assert dt < 10.0, f"refusal took {dt:.1f}s"


def test_aborting_returns_the_model_unchanged():
    """SOUNDNESS. A budget abort must fall back, never emit a partial rewrite.

    ``_reformulate`` raises; the public entry point is what the solver calls and
    it must hand back the *same object*, so every existing path still applies.
    """
    m = _repeated_block_model(5000)
    assert bml.has_binary_multilinear_work(m), "premise gone: the pass would not fire"
    with pytest.raises(bml._Unsupported, match="expansion work budget"):
        bml._reformulate(m)
    assert bml.reformulate_binary_multilinear(m) is m


def test_the_budget_is_a_running_total_not_a_per_call_limit():
    """Bounding each call bounds nothing: every addend here is small and the
    accumulator never exceeds 512 monomials, yet the total is over budget."""
    with _Ops() as one:
        bml.reformulate_binary_multilinear(_repeated_block_model(1))
    per_addend = one.work
    assert per_addend * 100 < bml._MAX_EXPAND_OPS, (
        f"one addend costs {per_addend:,}, not small relative to the "
        f"{bml._MAX_EXPAND_OPS:,} budget: this fixture cannot tell a per-call "
        "bound from a running total"
    )
    n = 2 * bml._MAX_EXPAND_OPS // per_addend
    with pytest.raises(bml._Unsupported, match="expansion work budget"):
        bml._reformulate(_repeated_block_model(n))


def test_a_reformulated_model_is_nowhere_near_the_budget():
    """BOUND-NEUTRAL (CLAUDE.md §5). A model the pass reformulates must stay so.

    The corpus-wide version is the 308-instance survey in the module docstring;
    this pins the margin locally so a future budget cut cannot quietly start
    truncating instances that were being served.
    """
    n, n_lags, degree = 20, 6, 3
    m = dm.Model("reformulable")
    b = m.binary("b", shape=(n,))
    terms = []
    for lag in range(1, n_lags + 1):
        s = None
        for i in range(n - degree * lag):
            t = b[i]
            for d in range(1, degree):
                t = t * b[i + d * lag]
            s = t if s is None else s + t
        if s is not None:
            terms.append(s * s)
    assert terms, "fixture built no terms"
    obj = terms[0]
    for t in terms[1:]:
        obj = obj + t
    m.minimize(obj)

    with _Ops() as c:
        out = bml.reformulate_binary_multilinear(m)
    assert out is not m, "premise gone: the pass no longer reformulates this model"
    assert c.work * 100 < bml._MAX_EXPAND_OPS, (
        f"a reformulated model costs {c.work:,}, uncomfortably close to the "
        f"{bml._MAX_EXPAND_OPS:,} budget"
    )


@pytest.mark.slow
def test_an_accumulate_blowup_model_honours_its_time_limit():
    """END TO END: the defect as the user met it — a pre-solve pass a
    ``time_limit`` cannot reach."""
    m = _accumulate_model(400)
    t0 = time.perf_counter()
    m.solve(time_limit=5.0)
    dt = time.perf_counter() - t0
    assert dt < 120.0, f"solve ran {dt:.1f}s against a 5s time_limit"
