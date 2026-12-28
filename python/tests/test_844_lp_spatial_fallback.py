"""#844: no-incumbent fallback to the LP-per-node spatial engine.

The fallback itself was deleted with the automatic Python routes (a default solve
returns the crate's answer); what is left here tests the engine's scope gate and its
clocks, which the explicit routes still use. The history below is kept for the record.

A class of pure-integer MINLPs returns NO incumbent from the default NLP-per-node
path while the LP-per-node engine finds one. #826 concluded "no tractable general
primal cracks this family" after testing the NLP-based `round_and_fix`, `rens`
and `diving`; the LP-based variants inside `lp_spatial_bb` were never tried because
they sat behind an opt-in flag.

Graduation panel — load-gated idle machine, 60 s budget, interleaved off/on, 2 reps
(byte-identical across reps), fallback off -> on:

    tln4         no incumbent -> 19.6  (opt 8.3)     1.00x
    tln5         no incumbent -> 32.8  (opt 10.3)    1.00x
    tln6         no incumbent -> 50.4  (opt 15.3)    1.00x
    ball_mk2_30  no incumbent -> no incumbent        0.65x  (engine declines)
    nvs04/nvs06/nvs09/nvs15   byte-identical, still certified

gains=3, lost_incumbents=0, cert_regressions=0, overshoots=0, unsound=0.

It is a FALLBACK, not a route, and that ordering is the whole safety argument.
Routing in-scope models *instead of* the default path was built and panelled first
(72 instances) and FAILED: 3 gains but 4 certification regressions (nvs04
0.72 -> 6.3e8, nvs06, nvs09, nvs15). The panel split exactly along one line -- every
gain was an instance the default path leaves empty, every regression one it already
certifies -- so as a fallback the gains are kept and the regressions cannot occur.

The wall overshoot that kept this opt-in (1.38-1.67x) was a stale
``model._solve_deadline`` from the primary solve making `IncrementalMcCormickLP`
decline to build, which degraded the engine to the per-node cold build. See
`_lp_spatial_fallback_enabled` and `test_844_lp_spatial_deadline.py`.
"""

from __future__ import annotations

import discopt.modeling as dm

#: The seconds that may pass between the solve reading its clock and a test reading its own,
#: which counts as an overrun here. 1.09 to 1.39 ms on CI's coverage lane, against a tolerance
#: of 1 ms before, and more where the process is not running. The overruns tested are 0.5 s
#: and longer.
_BETWEEN = 0.1


def _pure_integer_min() -> dm.Model:
    """In scope for the #844 fallback: all-integer, MINIMIZE, and NONLINEAR -- an
    integer product, the class the fallback branches on. (A linear pure-integer model
    takes no reserve: the MILP engine is the primary, see
    ``test_linear_pure_integer_model_keeps_the_whole_budget``.) Optimum 6 at x=2, y=0."""
    m = dm.Model("pure_int_min")
    x = m.integer("x", lb=0, ub=5)
    y = m.integer("y", lb=0, ub=5)
    m.minimize(3 * x + 5 * y)
    m.subject_to(x * y + x + y >= 2)
    return m


def _mixed() -> dm.Model:
    """Has a continuous variable: out of the fallback's scope while the #860 mixed
    flag is off (its default), in scope when it is on."""
    m = dm.Model("mixed")
    x = m.integer("x", lb=0, ub=5)
    c = m.continuous("c", lb=0, ub=5)
    m.minimize(3 * x + c)
    m.subject_to(x + c >= 2)
    return m


def test_the_mixed_widening_is_declined_by_default_and_available_on_request():
    """The #860 widening reaches the default path only through this flag, which is off
    until its graduation panel.

    Narrowed with the flag's retirement, not loosened. The history: this originally
    asserted ``_is_in_scope(m) is True`` ("engine: widened unconditionally"), because
    #860's flag then governed only the fallback's 35% reserve while the engine gate was
    always widened. The #860 review moved the engine gate behind the same flag, and
    #1357 then **retired the flag** — its §5 panel failed bar (2). The substantive
    assertions, that ``mixed=False`` declines a mixed model and ``mixed=True`` admits
    it, are unchanged; what is gone is the env var that used to choose between them.

    Flag-default coverage now lives in ``test_1357_lp_spatial_mixed_retired``.
    """
    from discopt._relax.lp_spatial_bb import _is_in_scope

    m = _mixed()
    assert _is_in_scope(m, mixed=True) is True  # capability, on request
    assert _is_in_scope(m, mixed=False) is False  # pre-#860 gate
    assert _is_in_scope(m) is False  # the default, and now the only production gate


def test_nested_unwrapped_solve_starts_its_own_clock():
    """The entry clock is adopted once: a body reached without the decorator gets a
    fresh clock, not a value left over from an enclosing solve."""
    import time

    import discopt.modeling.core as core_mod

    token = core_mod._SOLVE_ENTRY_T0.set(time.perf_counter() - 100.0)
    try:
        first = core_mod._adopt_solve_entry_clock()
        second = core_mod._adopt_solve_entry_clock()
    finally:
        core_mod._SOLVE_ENTRY_T0.reset(token)
    assert time.perf_counter() - first >= 100.0
    assert time.perf_counter() - second < 1.0


def test_engine_budget_clock_starts_at_entry(monkeypatch):
    """#1757: ``solve_lp_spatial_bb`` started its clock AFTER classifying the
    model's terms (~1.6 s on QPLIB_3709), so a fallback granted 5.60 s at T+24.40
    built until T+31.60 -- past the caller's 30 s. Its deadline now counts from
    entry: here a 0.5 s classification inside a 2.0 s grant must leave the
    engine's incremental structure a deadline no later than entry + 2.0 s."""
    import time

    import discopt._relax.incremental_mccormick as im
    import discopt._relax.lp_spatial_bb as lsb
    import discopt._relax.term_classifier as tc

    real_classify = tc.classify_nonlinear_terms

    def slow_classify(*args, **kwargs):
        time.sleep(0.5)
        return real_classify(*args, **kwargs)

    seen = []
    real_inc = im.IncrementalMcCormickLP

    def recording_inc(*args, **kwargs):
        seen.append(kwargs.get("deadline"))
        return real_inc(*args, **kwargs)

    monkeypatch.setattr(tc, "classify_nonlinear_terms", slow_classify)
    monkeypatch.setattr(im, "IncrementalMcCormickLP", recording_inc)
    # Build before reading the clock (see the test above): the engine's clock starts
    # at its entry, and the coverage lane failed this by 13 us with the build inside
    # the window (CI run 39708905524: 531.446953901 <= 531.446940685).
    model = _pure_integer_min()
    t_entry = time.perf_counter()
    lsb.solve_lp_spatial_bb(model, time_limit=2.0)
    assert len(seen) == 1 and seen[0] is not None, "the engine never built: nothing measured"
    assert seen[0] <= t_entry + 2.0 + _BETWEEN
