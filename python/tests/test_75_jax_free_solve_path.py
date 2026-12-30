"""The acceptance criterion for #75: solving must not import JAX.

Stage 4. The goal of the whole effort is **zero ``import jax`` reachable from
``Model.solve()`` on the equation-oriented path**. This makes that executable
rather than documented.

Two rules govern how it is checked, both learned the hard way:

* **Assert on ``sys.modules``, never on a source grep.** ``dag_compiler.py:225``
  reaches JAX via ``__import__("jax")``, a string that contains no ``import jax``
  substring. A grep-based check passes while JAX loads.
* **Run in a subprocess.** The test suite imports JAX for other reasons, so an
  in-process check can only ever report "already imported" and would be a
  guaranteed false negative.

Scoped to the equation-oriented path, per the owner's 2026-08-03 scope decision:
``dm.custom``/``CustomCall`` keeps JAX by contract (relaxing an opaque callable
needs AD *through* it), so a CustomCall model is excluded here by construction
and asserted separately to still work.
"""

import subprocess
import sys
import textwrap

import pytest
from conftest import PYTHON_ROUTES_PRELUDE

pytest.importorskip("pounce")

# Both backends are DEFAULT ON since the §5 panel, so the tape arm sets nothing:
# these tests must exercise what a user actually gets. Stage 3 removed the
# NLP-derivative trigger (nlp_evaluator.py:22) and Stage 2 the separation-tangent
# one (uniform_relax.py:813); either alone leaves the other importing JAX.
TAPE_ENV: dict = {}
# The Rust crate (#2610) takes the nonconvex models by default and has no JAX arm, so an
# opt-out is asked for on the route that reads it.
# The Python routes in a child process: ``_run`` reads this key and puts
# ``PYTHON_ROUTES_PRELUDE`` in front of the script (no switch of the environment steps the
# crate aside since #2972 made it honour ``deterministic``).
PYTHON_ROUTE = {"_PYTHON_ROUTES": "1"}
JAX_ENV = {"DISCOPT_NLP_EVAL": "jax", "DISCOPT_SEPGRAD": "jax", **PYTHON_ROUTE}

# The plan asks for "a set spanning all 10 ProblemClass values". The original
# four covered NLP/MINLP/QCQP only; a review sweep found the other six pass too,
# so the gap was coverage, not behavior. They are cheap (each is one subprocess
# solve) and they are what stops a leak reappearing on, say, the MILP-only path.
LINEAR_AND_QUADRATIC = {
    "lp": """
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        m.subject_to(x + 2 * y <= 8)
        m.subject_to(3 * x + y <= 9)
        m.minimize(-x - y)
    """,
    "qp": """
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=5)
        m.subject_to(x + y >= 1)
        m.minimize(x * x + 2 * y * y + x * y - x)
    """,
    "qcp": """
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=5)
        m.subject_to(x * x + y * y <= 4.0)
        m.minimize(-x - y)
    """,
    "milp": """
        a = m.integer("a", lb=0, ub=10)
        b = m.integer("b", lb=0, ub=10)
        m.subject_to(a + 2 * b <= 7)
        m.subject_to(3 * a + b <= 9)
        m.minimize(-5 * a - 4 * b)
    """,
    "miqp": """
        x = m.continuous("x", lb=-5, ub=5)
        k = m.integer("k", lb=-3, ub=3)
        m.subject_to(x + k >= 1)
        m.minimize(x * x + 2.0 * k * k - 3 * x)
    """,
    "miqcp": """
        x = m.continuous("x", lb=-5, ub=5)
        k = m.integer("k", lb=0, ub=4)
        m.subject_to(x * x + k <= 9.0)
        m.minimize(-x - 2.0 * k)
    """,
}

MODELS = {
    # (builder body, expected status) spanning the nonlinear ProblemClass values.
    "nlp_exp_log": """
        x = m.continuous("x", lb=0.2, ub=4.0)
        y = m.continuous("y", lb=0.2, ub=4.0)
        m.subject_to(dm.exp(x) + y * y <= 20.0)
        m.subject_to(x * y >= 1.0)
        m.minimize(x * x + y + dm.log(x))
    """,
    "minlp_binary": """
        x = m.continuous("x", lb=0.2, ub=4.0)
        y = m.continuous("y", lb=0.2, ub=4.0)
        b = m.binary("b")
        m.subject_to(dm.exp(x) + y * y <= 20.0)
        m.subject_to(x + y + b >= 2.0)
        m.minimize(x * x + y + dm.log(x) + 2.0 * b)
    """,
    "minlp_integer_trig": """
        x = m.continuous("x", lb=0.3, ub=3.0)
        k = m.integer("k", lb=0, ub=3)
        m.subject_to(dm.sin(x) + dm.sqrt(x) <= 2.0)
        m.subject_to(x + k >= 1.5)
        m.minimize(dm.cos(x) + x * x + 0.5 * k)
    """,
    "bilinear_qcqp": """
        x = m.continuous("x", lb=0.1, ub=5.0)
        y = m.continuous("y", lb=0.1, ub=5.0)
        z = m.continuous("z", lb=0.1, ub=5.0)
        m.subject_to(x * y + y * z <= 12.0)
        m.subject_to(x * z >= 0.6)
        m.minimize(x * x + y * y + z * z - x * y)
    """,
}

MODELS.update(LINEAR_AND_QUADRATIC)

SCRIPT = """\
import sys
from discopt import Model
import discopt.modeling as dm

m = Model()
{body}
r = m.solve()

leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("STATUS:" + str(r.status))
print("OBJ:" + repr(None if r.objective is None else float(r.objective)))
print("JAXMODS:" + str(len(leaked)))
if leaked:
    print("LEAKED:" + ",".join(leaked[:8]))
"""


def _run(body: str, env_extra: dict) -> dict:
    import os

    env = dict(os.environ)
    env.update(env_extra)
    src = SCRIPT.format(body=textwrap.dedent(body).strip())
    if env.pop("_PYTHON_ROUTES", None) == "1":
        src = PYTHON_ROUTES_PRELUDE + src
    out = subprocess.run(
        [sys.executable, "-c", src], capture_output=True, text=True, env=env, timeout=600
    )
    assert out.returncode == 0, f"solve failed\nstdout={out.stdout}\nstderr={out.stderr[-3000:]}"
    parsed = {}
    for line in out.stdout.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            parsed[k] = v
    return parsed


@pytest.mark.slow
@pytest.mark.parametrize("env", [TAPE_ENV, PYTHON_ROUTE], ids=["default", "python-route"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_solve_never_imports_jax(name, env):
    """A solve under both tape backends must leave ``sys.modules`` JAX-free."""
    res = _run(MODELS[name], env)
    assert res.get("STATUS") is not None, f"no status parsed: {res}"
    assert res["JAXMODS"] == "0", (
        f"{name}: solve imported {res['JAXMODS']} jax modules "
        f"({res.get('LEAKED', '?')}) -- the #75 goal is not met"
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(MODELS))
def test_tape_backend_agrees_with_jax_on_the_objective(name):
    """JAX-free must not mean different answers.

    Not a bound-neutrality proof — the tape is bound-CHANGING and the §5 panel is
    the real gate — but a wrong objective here would make that panel pointless.
    """
    jax_res = _run(MODELS[name], JAX_ENV)
    tape_res = _run(MODELS[name], PYTHON_ROUTE)

    assert jax_res["STATUS"] == tape_res["STATUS"], (
        f"{name}: status {jax_res['STATUS']} (jax) vs {tape_res['STATUS']} (tape)"
    )
    jo, to = eval(jax_res["OBJ"]), eval(tape_res["OBJ"])  # noqa: S307 - repr of a float or None
    if jo is None or to is None:
        assert jo == to, f"{name}: one arm found an incumbent and the other did not"
        return
    assert abs(jo - to) / max(1.0, abs(jo)) <= 1e-6, f"{name}: objective {jo} (jax) vs {to} (tape)"


@pytest.mark.unit
@pytest.mark.parametrize(
    "module,symbol",
    [
        # Each of these is JAX-FREE code that used to live in a JAX-importing
        # module, so merely importing the symbol pulled the whole stack onto an
        # otherwise JAX-free solve. Each was found by a corpus sweep, never by
        # reading the code, and each is one `import` away from coming back.
        ("discopt._alphabb_rigorous", "rigorous_alpha"),
        ("discopt._hessian_cost_model", "estimate_dense_obj_hessian_compile_s"),
        ("discopt._evaluator_cache", "evaluator_fingerprint"),
        ("discopt._nl_expr_compiler", "compile_to_nl_expr"),
        ("discopt._tape_nlp_evaluator", "TapeNLPEvaluator"),
    ],
)
def test_jax_free_helper_modules_do_not_import_jax(module, symbol):
    """These modules must stay importable without loading JAX.

    Subprocess, because the suite has already imported JAX by this point and an
    in-process check could only ever report "already loaded".
    """
    import subprocess
    import sys

    src = (
        f"import sys; from {module} import {symbol}; "
        f"assert '{symbol}' in dir(); "
        "leaked = sorted(k for k in sys.modules if k == 'jax' or k.startswith('jax.')); "
        "print('LEAKED' + str(len(leaked))); "
        "assert not leaked, leaked[:6]"
    )
    out = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, (
        f"{module}.{symbol} imports JAX\nstdout={out.stdout}\nstderr={out.stderr[-1500:]}"
    )
    assert "LEAKED0" in out.stdout


@pytest.mark.slow
@pytest.mark.parametrize(
    "env,label",
    [
        (JAX_ENV, "both opt-outs"),
        ({"DISCOPT_NLP_EVAL": "jax", **PYTHON_ROUTE}, "NLP opt-out only"),
        ({"DISCOPT_SEPGRAD": "jax", **PYTHON_ROUTE}, "sepgrad opt-out only"),
    ],
)
def test_opt_outs_still_reach_the_legacy_jax_path(env, label):
    """§5 graduation keeps the opt-out and the legacy path intact.

    Each opt-out must still route to JAX — otherwise the escape hatch is
    decorative. Asserting jax IS imported also proves these solves do real
    nonlinear work, so the JAX-free assertions above cannot be passing because
    nothing ran (CLAUDE.md §6).
    """
    res = _run(MODELS["nlp_exp_log"], env)
    assert int(res["JAXMODS"]) > 0, f"{label}: opt-out did not reach the JAX path"


@pytest.mark.slow
def test_eager_imports_stay_jax_free():
    """``DISCOPT_EAGER_IMPORTS=1`` must not reintroduce JAX.

    Found by review, not by the tests above: every other test here runs with the
    eager path OFF (its default), so none of them touches this list. It named
    ``jax.numpy`` as its first entry -- a documented, supported configuration in
    which the #75 result was simply false. Measured on the merged tree before the
    fix: **210** JAX modules on the same solve that imports 0 by default.

    The list is *by name*, so no amount of removing ``import jax`` statements from
    the solve path can fix it and no import-site grep would find it. That makes it
    exactly the class of leak this file exists to catch, and it is pinned here
    rather than in the ``__init__`` unit tests so it lives beside the assertion it
    protects.
    """
    res = _run(MODELS["nlp_exp_log"], {"DISCOPT_EAGER_IMPORTS": "1"})
    assert res["JAXMODS"] == "0", (
        f"DISCOPT_EAGER_IMPORTS=1 imported {res['JAXMODS']} jax modules "
        f"({res.get('LEAKED', '?')}) -- the eager list has reacquired a jax entry"
    )


@pytest.mark.unit
def test_cut_augmented_wrapper_over_a_tape_stays_jax_free():
    """`_AugmentedEvaluator` must not import JAX when it wraps a tape evaluator.

    Found by review, not by the tests above, and they *structurally* could not
    have found it: this wrapper is built on a live solve path (the cut-augmented
    node NLP, `solver.py`) but its `_cons_fn` has no in-tree consumer, so no
    end-to-end solve ever reads it. It used to `import jax.numpy` unconditionally
    -- measured at 210 JAX modules and a `jaxlib` return value on an otherwise
    JAX-free solve. "No consumer today" is one attribute access away from false,
    so the property is pinned directly rather than through `solve()`.
    """
    src = textwrap.dedent("""
        import sys
        import numpy as np
        from discopt import Model
        import discopt.modeling as dm
        from discopt import solver as S
        from discopt._relax.cutting_planes import CutPool, LinearCut
        from discopt._tape_nlp_evaluator import try_build

        m = Model()
        x = m.continuous("x", lb=0.1, ub=5.0)
        y = m.continuous("y", lb=0.1, ub=5.0)
        m.subject_to(x * y <= 12.0)
        m.minimize(x * x - 2.0 * y)
        tape = try_build(m)
        assert tape is not None, "fixture must lower to a tape or this proves nothing"

        pool = CutPool(max_cuts=10)
        pool.add(LinearCut(coeffs=np.array([1.0, 1.0]), rhs=9.0, sense="<="))
        aug = S._AugmentedEvaluator(tape, pool)

        fn = aug._cons_fn                      # the property that used to leak
        got = fn(np.array([1.0, 2.0]))
        base = np.asarray(tape.evaluate_constraints(np.array([1.0, 2.0])))
        assert got.shape[0] == base.shape[0] + 1, (got.shape, base.shape)
        assert np.allclose(got[:-1], base), (got, base)
        assert np.isclose(got[-1], 1.0 + 2.0 - 9.0), got[-1]
        assert isinstance(got, np.ndarray), type(got)

        leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
        print("JAXMODS:" + str(len(leaked)))
        print("LEAKED:" + ",".join(leaked[:8]))
    """)
    out = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, f"probe failed\nstdout={out.stdout}\nstderr={out.stderr[-2000:]}"
    assert "JAXMODS:0" in out.stdout, (
        f"the cut-augmented wrapper imported JAX over a tape evaluator: {out.stdout}"
    )


@pytest.mark.slow
def test_jax_arm_of_the_same_check_does_import_jax():
    """The control: with the opt-outs, JAX *is* imported.

    Without this, a bug that silently stopped the solve from doing any nonlinear
    work would make every assertion above pass for the wrong reason (CLAUDE.md §6
    — prove the probe fires).
    """
    res = _run(MODELS["nlp_exp_log"], JAX_ENV)
    assert int(res["JAXMODS"]) > 0, (
        "the JAX arm imported no jax modules; this check cannot distinguish "
        "'tape works' from 'nothing ran'"
    )


# --------------------------------------------------------------------------
# QP standard-form extraction (#75): ``extract_qp_data`` falls through to the
# autodiff extractor when the rungs above it decline. That fallback imported
# ``jax`` unconditionally, so an ordinary MIQP with no nonlinear constraint
# anywhere pulled in 210 jax modules on an all-defaults solve (found on
# ``chimera_mis-01`` via ``qubo_local_search`` -> ``extract_qp_data``, where the
# numeric probe that used to head the ladder could not reproduce the objective).
# The probe is deleted and the symbolic walk answers that class outright, so the
# fallback is reached far less often -- which makes pinning it MORE important,
# not less: a rung that rarely runs is a rung whose JAX import nobody notices.
# These pin the JAX-free route and its numeric agreement with the JAX one.
# --------------------------------------------------------------------------

# f(x, y) = 2x^2 + 3y^2 + xy - 4x + 1  ->  Q = [[4, 1], [1, 6]], c = (-4, 0), d = 1
_QP_MODEL = """
m = Model()
x = m.continuous("x", lb=-5.0, ub=5.0)
y = m.continuous("y", lb=-5.0, ub=5.0)
m.minimize(2.0 * x * x + 3.0 * y * y + x * y - 4.0 * x + 1.0)
m.subject_to(x + y >= 1.0)
"""

_QP_FALLBACK_DRIVER = (
    """
import sys
import numpy as np
from discopt import Model
import discopt._relax.problem_classifier as pc

# extract_qp_data is a ladder: symbolic -> algebraic -> autodiff. Only the last
# rung is under test, so BOTH earlier rungs must refuse -- the first draft
# patched only one, the other answered, and the fallback never ran. The per-rung
# counters below are what caught that (CLAUDE.md §6: prove the probe fired).
#
# Forcing both is synthetic here, which it has to be: the whole point of the
# symbolic walk is that it does not decline on this class. It declines for real
# on constructs it cannot represent -- see test_symbolic_quadratic_form.py's
# decline cases -- and that is when this rung runs in production.
_reached = {"sym": 0, "alg": 0}


def _refuse_sym(model):
    _reached["sym"] += 1
    raise pc._NotQuadraticError("test: forcing the autodiff fallback")


def _refuse_alg(model):
    _reached["alg"] += 1
    # #1520: the ladder absorbs only its documented declines; any other
    # exception from a rung is a defect and propagates.
    raise pc._NotQuadraticError("test: forcing the autodiff fallback")


pc._extract_qp_data_symbolic = _refuse_sym
pc.extract_qp_data_algebraic = _refuse_alg
"""
    + _QP_MODEL
    + """
qp = pc.extract_qp_data(m)
Q = pc.dense_Q(qp.Q)
c = np.asarray(qp.c, dtype=float)
print("REFUSALS_SYM:" + str(_reached["sym"]))
print("REFUSALS_ALG:" + str(_reached["alg"]))
print("Q00:" + repr(float(Q[0, 0])))
print("Q01:" + repr(float(Q[0, 1])))
print("Q11:" + repr(float(Q[1, 1])))
print("C0:" + repr(float(c[0])))
print("D:" + repr(float(qp.obj_const)))
leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("JAXMODS:" + str(len(leaked)))
if leaked:
    print("LEAKED:" + ",".join(leaked[:8]))
"""
)

_QP_AGREEMENT_DRIVER = (
    """
import sys
import numpy as np
from discopt import Model
import discopt._relax.problem_classifier as pc
"""
    + _QP_MODEL
    + """
n = sum(v.size for v in m._variables)

# Tape arm FIRST, so "tape works" cannot be jax quietly doing the work.
tape = pc._qp_terms_tape(m, n)
print("TAPE_NONE:" + str(tape is None))
mid = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("JAXMODS_AFTER_TAPE:" + str(len(mid)))

Qt, ct, dt = tape
Qj, cj, dj = pc._qp_terms_jax(m, n)
_after = [k for k in sys.modules if k == "jax" or k.startswith("jax.")]
print("JAXMODS_AFTER_JAX:" + str(len(_after)))
print("DQ:" + repr(float(np.max(np.abs(np.asarray(Qt) - np.asarray(Qj))))))
print("DC:" + repr(float(np.max(np.abs(np.asarray(ct) - np.asarray(cj))))))
print("DD:" + repr(abs(float(dt) - float(dj))))
"""
)


def _run_raw(src: str) -> dict:
    import os

    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(src)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=600,
    )
    assert out.returncode == 0, f"driver failed\nstdout={out.stdout}\nstderr={out.stderr[-3000:]}"
    parsed = {}
    for line in out.stdout.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            parsed[k] = v
    return parsed


# Marked ``correctness`` and NOT ``slow`` on purpose. Every CI lane's ``-m``
# expression carries ``not slow``, except the nightly one which needs
# ``correctness and slow`` -- so the 25 ``slow``-only tests above are selected by
# NO lane. These two run in ~1.7 s, so ``correctness`` puts them in the
# "Python correctness (fast subset)" lane, where a reintroduced jax import
# actually fails a build instead of waiting for someone to run pytest by hand.
@pytest.mark.correctness
def test_qp_extraction_fallback_stays_jax_free():
    """``extract_qp_data``'s autodiff fallback must not import JAX."""
    res = _run_raw(_QP_FALLBACK_DRIVER)
    # Vacuity control: the forced refusal must actually have fired, or the
    # assertions below say nothing about the fallback.
    assert res["REFUSALS_ALG"] == "1", f"the algebraic extractor was not reached: {res}"
    assert res["REFUSALS_SYM"] != "0", f"the symbolic extractor was not reached: {res}"
    assert res["JAXMODS"] == "0", (
        f"QP autodiff fallback imported {res['JAXMODS']} jax modules "
        f"({res.get('LEAKED', '?')}) -- #75 regression"
    )
    # The fallback must still be *right*, not merely JAX-free.
    assert float(res["Q00"]) == pytest.approx(4.0)
    assert float(res["Q01"]) == pytest.approx(1.0)
    assert float(res["Q11"]) == pytest.approx(6.0)
    assert float(res["C0"]) == pytest.approx(-4.0)
    assert float(res["D"]) == pytest.approx(1.0)


@pytest.mark.correctness
def test_qp_extraction_tape_matches_jax():
    """The tape and JAX differentiators must agree on ``(Q, c, d)``."""
    res = _run_raw(_QP_AGREEMENT_DRIVER)
    assert res["TAPE_NONE"] == "False", "tape could not represent a plain QP"
    assert res["JAXMODS_AFTER_TAPE"] == "0", (
        f"the tape arm imported jax ({res['JAXMODS_AFTER_TAPE']} modules) -- "
        "it is not a JAX-free route"
    )
    # Control: the JAX arm must really run, else the agreement is vacuous.
    assert int(res["JAXMODS_AFTER_JAX"]) > 0, "the JAX arm imported no jax modules"
    assert float(res["DQ"]) == pytest.approx(0.0, abs=1e-9)
    assert float(res["DC"]) == pytest.approx(0.0, abs=1e-9)
    assert float(res["DD"]) == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------
# Structure cuts (#75): the symbolic constraint-cut derivation used JAX twice --
# ``jax.grad`` for a *univariate* tangent slope and ``lambdify(modules="jax")``
# for a 200-sample Jensen convexity check. Neither needed autodiff, and together
# they pulled 211 jax modules onto a default gas-network solve, where
# ``structure_cuts`` was ON by default (retired in #1965; the recognizer is now an
# explicit opt-in). Both now go through SymPy + numpy.
# --------------------------------------------------------------------------

_STRUCTURE_CUT_DRIVER = """
import sys
import numpy as np
from discopt._relax.symbolic import cut_recognizer as R
from discopt.benchmarks.problems.gas_network_minlp import build_gas_network_minlp

m = build_gas_network_minlp()

# Exercise the derivation directly so the measurement below is about the cut
# machinery, not merely about a solve that might never have recognized anything.
cuts = R.recognize_and_derive_cuts(build_gas_network_minlp())
print("CUTS:" + str(len(cuts)))
tangents = 0
for c in cuts:
    lo, hi = c.domain
    v, g = c.underestimator.tangent_cut(0.5 * (lo + hi))
    tangents += 1
    print("TANGENT_V:" + repr(float(v)))
    print("TANGENT_G:" + repr(float(g)))
    print("CONVEX:" + str(bool(c.underestimator.is_convex)))
print("TANGENTS:" + str(tangents))

# The explicit opt-in (#1965): inject on a box where the cut is provable, then solve.
w = next(v for v in m._variables if v.name == "w_cs")
w.ub = np.full(w.shape, 74.0)
print("INJECTED:" + str(R.recognize_and_inject(m)))
r = m.solve(time_limit=90, gap_tolerance=1e-4)
print("STATUS:" + str(r.status))
print("NODES:" + str(r.node_count))
print("BOUND:" + repr(float(r.bound)) if r.bound is not None else "BOUND:None")

leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("JAXMODS:" + str(len(leaked)))
print("LEAKED:" + ",".join(leaked[:6]))
"""


@pytest.mark.correctness
def test_structure_cuts_stay_jax_free():
    """Deriving and applying structure cuts must not import JAX.

    Both JAX uses in ``constraint_cuts`` were removed for #75: the tangent slope
    now comes from ``sp.diff`` (exact, since ``h`` is univariate) and the Jensen
    check runs on numpy arrays. Measured on this model before the swap: 211 jax
    modules; after: 0, with ``node_count`` unchanged.

    NOTE: this skips on CI today. ``sympy`` is the optional ``discopt[sympy]``
    extra and no CI lane installs it, so the structure-cut recognizer (an
    explicit opt-in since #1965) goes untested there, this guard included. The
    skip is the honest state, not a fix for it; the guard is scoped to this test
    rather than the module so it cannot take the rest of the #75 acceptance suite
    down with it.
    """
    pytest.importorskip("sympy")
    res = _run_raw(_STRUCTURE_CUT_DRIVER)
    # Vacuity controls first: a recognizer that matched nothing, or a cut whose
    # tangent generator was never called, would make the JAXMODS assertion below
    # pass while proving nothing about the code that used to import jax.
    assert int(res["CUTS"]) == 2, f"the gas-network recognizer did not fire: {res}"
    assert int(res["TANGENTS"]) == 2, f"tangent_cut was never exercised: {res}"
    # The Jensen check ran (numpy) and its verdict is False -- correctly. Since the
    # #1952-#1958 sweep it is checked on the flow variable's model box [0, 100]
    # instead of a hardcoded (0, sqrt(5600)); the derived ``y_lower(w)`` is real
    # only for ``w**2 < 8750``, so ``h`` is NaN near the top of the box and is not
    # proven convex, and ``inject_cuts`` declines the cut.
    assert res["CONVEX"] == "False", f"convexity verdict on the model box changed: {res}"
    assert res["JAXMODS"] == "0", (
        f"structure-cut derivation imported {res['JAXMODS']} jax modules "
        f"({res.get('LEAKED', '?')}) -- #75 regression"
    )
    # Still correct, not merely JAX-free: the injected cuts must still certify.
    assert int(res["INJECTED"]) == 2, f"the explicit opt-in injected nothing: {res}"
    assert res["STATUS"] == "optimal", f"structure cuts stopped certifying: {res}"


def test_tangent_slope_matches_the_jax_reference():
    """``dh_fn`` must reproduce the slope the ``jax.grad`` arm produced.

    Reference values are the shipped JAX numbers, captured on the real
    gas-network cut at the domain midpoint before the swap. Symbolic
    differentiation agreed to 2.2e-16 (one ulp) over 401 points; the tolerance
    here is loose enough for that and far tighter than any tolerance that would
    let a genuinely different derivative through.

    Skips without the optional ``sympy`` extra, which no CI lane installs.
    """
    pytest.importorskip("sympy")
    from discopt._relax.symbolic import cut_recognizer as R
    from discopt.benchmarks.problems.gas_network_minlp import build_gas_network_minlp

    cuts = R.recognize_and_derive_cuts(build_gas_network_minlp())
    assert cuts, "recognizer produced no cuts -- nothing to compare"
    under = cuts[0].underestimator
    v, g = under.tangent_cut(37.0)
    assert v == pytest.approx(1.1938449576366978, rel=1e-12)
    assert g == pytest.approx(0.1022698440660875, rel=1e-12)


# --------------------------------------------------------------------------
# The last JAX route on a default solve (#75). When the tape cannot lower a
# node's expression, that node now ABSTAINS from the composite-convex lift and
# keeps its ordinary term-by-term decomposition. It used to fall through to JAX,
# silently, which is how a "JAX-free" default solve could still import 211
# modules.
#
# Abstaining is sound by the argument already in `_lift`: the lift only ADDS
# outer-approximation rows to the decomposition, so it can tighten but never
# loosen, and two sibling guards there (non-finite bounds, the #358 conditioning
# magnitude) already decline it for exactly this reason. An unlowerable node now
# behaves like an ill-conditioned one -- possibly looser, always valid.
#
# `DISCOPT_SEPGRAD=jax` still reaches the JAX arm; that is the graduated flag's
# opt-out, which CLAUDE.md §5 requires stay intact, and it is not a default path.
# --------------------------------------------------------------------------

_UNLOWERABLE_DRIVER = """
import logging, sys
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
import discopt._nl_expr_compiler as nlc
import discopt.modeling as dm
from discopt._relax import uniform_relax as ur
import discopt.solver as _S
# The Python routes (the python_routes fixture, in the child process).
_S._crate_declines = lambda options: "a test of the Python routes"

refusals = []
def _refuse(*a, **k):
    refusals.append(1)
    return None
nlc.try_compile = _refuse

# `dispatch` actually reaches the separation path (2 tape compiles); most
# instances never call it at all, which would make the measurement vacuous.
# It is also chosen because it still solves to `optimal` with every node
# abstaining, so the bound assertion below runs for real rather than being
# skipped by a `bound is None` guard (`beuster`, the other candidate, hits the
# time limit with no bound and would make that check dead code).
m = dm.from_nl("python/tests/data/minlplib_nl/dispatch.nl")
r = m.solve(time_limit=60)

print("REFUSALS:" + str(len(refusals)))
print("COUNTED:" + str(ur._tape_unlowerable_nodes))
print("WARNED:" + str(ur._tape_unlowerable_warned))
print("STATUS:" + str(r.status))
print("BOUND:" + (repr(float(r.bound)) if r.bound is not None else "None"))
leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("JAXMODS:" + str(len(leaked)))
print("LEAKED:" + ",".join(leaked[:6]))
"""


@pytest.mark.usefixtures("no_shor_step")
@pytest.mark.correctness
def test_unlowerable_node_abstains_instead_of_importing_jax():
    """A node the tape cannot lower must abstain, not fall through to JAX.

    Forces the path by making `try_compile` refuse every node -- the only way to
    reach it, since the tape lowered 100% of nodes on everything measured (66
    in-repo + 139 off-corpus MINLPLib instances, 734 lift-node compiles), so
    there is no natural trigger to test against.

    Runs in a subprocess because the headline assertion is about `sys.modules`,
    which any earlier test in the session could have already polluted with jax.
    """
    res = _run_raw(_UNLOWERABLE_DRIVER)
    # Vacuity control: if the separation path was never reached, everything
    # below is trivially satisfiable and proves nothing.
    assert int(res["REFUSALS"]) > 0, f"the tape compile path was never reached: {res}"
    assert res["COUNTED"] == res["REFUSALS"], (
        f"counted {res['COUNTED']} unlowerable nodes but forced {res['REFUSALS']}"
    )
    assert res["WARNED"] == "True", f"the abstention was silent: {res}"
    # The point of the change: every one of those nodes used to route to JAX.
    assert res["JAXMODS"] == "0", (
        f"an unlowerable node still imported {res['JAXMODS']} jax modules "
        f"({res.get('LEAKED', '?')}) -- the fall-through is back"
    )
    # Abstaining must not break the solve: the relaxation may be looser, but the
    # search still runs and still produces a sound bound.
    assert res["STATUS"] in {"optimal", "feasible", "time_limit"}, (
        f"abstaining broke the solve: {res}"
    )
    # Unconditional on purpose. An earlier draft guarded this with
    # `if res["BOUND"] != "None"` on an instance that timed out without a bound,
    # so the only soundness check in the test never executed once (CLAUDE.md §6).
    assert res["BOUND"] != "None", (
        f"no bound was produced, so the soundness check below would be vacuous: {res}"
    )
    # `dispatch` is a minimisation whose reference optimum is 3155.287927
    # (`=opt=` in minlplib.solu); a valid dual bound never exceeds it.
    assert float(res["BOUND"]) <= 3155.287927 + 1e-6, (
        f"abstaining produced a bound ABOVE the known optimum: {res}"
    )


# --------------------------------------------------------------------------
# Vector-valued constraint bodies (#75). Every JAX-free LP extractor reduced a
# constraint to ONE scalar row: `_extract_lp_data_from_repr` probes
# `ModelRepr.evaluate_constraint` at unit vectors, which returns NaN for an
# array-valued body, and `_extract_linear_coefficients_sparse` refuses an array
# variable in scalar position outright (C-29). So a DAE collocation model or an
# MOL spatial stencil fell all the way through to `_extract_lp_data_autodiff`,
# whose whole reason for using `jax.jacobian` rather than `jax.grad` is that
# fan-out -- and a default solve imported 210 jax modules.
#
# `_extract_lp_data_tape` closes it: `TapeNLPEvaluator` already compiles each
# body with `compile_to_nl_array(...).reshape(-1)`, so an array body is one
# `Constraint` and many rows in the same C order, and `constraint_row_map()`
# hands the senses back.
# --------------------------------------------------------------------------

_DAE_MODEL = """
import discopt.modeling as dm
from discopt.dae import ContinuousSet, DAEBuilder

m = dm.Model("dae")
cs = ContinuousSet("t", (0.0, 1.0), nfe=3, ncp=3)
b = DAEBuilder(m, cs)
b.add_state("z", bounds=(-10.0, 10.0), initial=1.0)
b.set_ode(lambda t, s, a, c: {"z": -2.0 * s["z"]})
b.discretize()
m.minimize(b.state_at("z", 1.0) ** 2)
"""

_VECTOR_SOLVE_DRIVER = (
    """
import sys
import discopt._relax.problem_classifier as pc
import discopt.solver as _S
# The Python routes (the python_routes fixture, in the child process).
_S._crate_declines = lambda options: "a test of the Python routes"

_reached = []
_answered = []
_orig = pc._lp_rows_vectorized


def _counting(*args, **kwargs):
    # Forward the arguments verbatim: this stub only counts, so it must stay
    # transparent to the real signature. Pinning the arity here would make an
    # unrelated signature change look like a jax leak.
    _reached.append(1)
    out = _orig(*args, **kwargs)
    if out is not None:
        _answered.append(1)
    return out


pc._lp_rows_vectorized = _counting
"""
    + _DAE_MODEL
    + """
r = m.solve(time_limit=120)
print("REACHED:" + str(len(_reached)))
print("ANSWERED:" + str(len(_answered)))
print("STATUS:" + str(r.status))
print("OBJ:" + repr(float(r.objective)))
leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("JAXMODS:" + str(len(leaked)))
print("LEAKED:" + ",".join(leaked[:6]))
"""
)

_VECTOR_AGREEMENT_DRIVER = (
    """
import sys
import numpy as np
import discopt._relax.problem_classifier as pc
"""
    + _DAE_MODEL
    + """
# The LP rung's objective is an affine model from the origin, so it has to be
# handed a linear objective: ``_DAE_MODEL``'s ``z(1)**2`` made both arms compare
# two linearisations of a quadratic, which the LP tape rung now refuses
# (``ClassificationMismatchError``, #2191 class). A real solve of that model takes
# the QP route. The agreement under test is the vector-valued *bodies*.
m.minimize(b.state_at("z", 1.0))
# Tape arm FIRST, so "the tape works" cannot be jax quietly doing the work.
tape = pc._extract_lp_data_tape(m)
print("TAPE_NONE:" + str(tape is None))
_jm = lambda: len([k for k in sys.modules if k == "jax" or k.startswith("jax.")])
print("JAXMODS_AFTER_TAPE:" + str(_jm()))

ref = pc._extract_lp_data_autodiff(m)
print("JAXMODS_AFTER_JAX:" + str(_jm()))

A_t = pc.dense_A(tape.A_eq)
A_j = np.asarray(ref.A_eq, dtype=float)
print("SHAPE_T:" + str(A_t.shape))
print("SHAPE_J:" + str(A_j.shape))
# Vacuity control: a (0, n) matrix would satisfy every comparison below while
# comparing nothing, and that is exactly the shape a "collapse to one scalar
# row" bug would NOT produce -- so assert the fan-out happened.
print("ROWS:" + str(A_t.shape[0]))
print("NNZ:" + str(int(np.count_nonzero(A_j))))
comparisons = A_t.size
worst = float(np.max(np.abs(A_t - A_j))) if A_t.size else -1.0
for name in ("c", "b_eq", "x_l", "x_u"):
    a = np.asarray(getattr(tape, name), dtype=float).ravel()
    b_ = np.asarray(getattr(ref, name), dtype=float).ravel()
    assert a.shape == b_.shape, (name, a.shape, b_.shape)
    comparisons += a.size
    worst = max(worst, float(np.max(np.abs(a - b_))) if a.size else 0.0)
worst = max(worst, abs(float(tape.obj_const) - float(ref.obj_const)))
comparisons += 1
print("COMPARISONS:" + str(comparisons))
print("WORST:" + repr(worst))
"""
)


@pytest.mark.correctness
def test_vector_valued_constraint_body_solves_without_jax():
    """A DAE collocation solve must not import JAX.

    This exact model once imported 210 jax modules on a default `solve()`: the
    collocation residuals are array-valued, and no extractor read them without JAX.
    `_lp_rows_vectorized` does now, and `_extract_lp_data_tape` where that declines.
    """
    res = _run_raw(_VECTOR_SOLVE_DRIVER)
    # Vacuity control: if the new rung was never reached the jax count below says
    # nothing about it (CLAUDE.md §6).
    assert int(res["REACHED"]) > 0, f"the new LP rung was never reached: {res}"
    assert int(res["ANSWERED"]) > 0, (
        f"the new LP rung declined every time, so the solve was carried by something else: {res}"
    )
    assert res["JAXMODS"] == "0", (
        f"a vector-valued constraint body still imported {res['JAXMODS']} jax "
        f"modules ({res.get('LEAKED', '?')}) -- #75 regression"
    )
    # JAX-free is worthless if it is also wrong: z' = -2z from z(0) = 1 gives
    # z(1) = e^-2, and the objective is z(1)**2 = e^-4 = 0.0183156... The Radau
    # collocation value is that to ~1e-5 on 3 elements x 3 points.
    assert res["STATUS"] == "optimal", f"the DAE solve did not close: {res}"
    assert float(res["OBJ"]) == pytest.approx(0.0183156, abs=1e-4)


@pytest.mark.correctness
def test_lp_tape_rung_matches_the_jax_rung_on_a_vector_body():
    """The tape and `jax.jacobian` LP extractions must agree elementwise."""
    res = _run_raw(_VECTOR_AGREEMENT_DRIVER)
    assert res["TAPE_NONE"] == "False", "the tape declined a plain collocation model"
    assert res["JAXMODS_AFTER_TAPE"] == "0", (
        f"the tape arm imported jax ({res['JAXMODS_AFTER_TAPE']} modules) -- "
        "it is not a JAX-free route"
    )
    # Control: the reference arm must really be the JAX one, else "they agree"
    # is a comparison of the new code against itself.
    assert int(res["JAXMODS_AFTER_JAX"]) > 0, "the reference arm imported no jax modules"
    assert res["SHAPE_T"] == res["SHAPE_J"], f"row/column counts differ: {res}"
    # The fan-out is the point: one Constraint per state equation, many rows.
    assert int(res["ROWS"]) > 1, f"the body was collapsed to {res['ROWS']} row(s): {res}"
    assert int(res["NNZ"]) > 0, f"the reference matrix is all zeros, so agreement is vacuous: {res}"
    assert int(res["COMPARISONS"]) > 0, f"nothing was compared: {res}"
    assert float(res["WORST"]) == pytest.approx(0.0, abs=1e-12)


_QP_MAXIMIZE_AGREEMENT_DRIVER = """
import sys
import numpy as np
from discopt import Model
import discopt._relax.problem_classifier as pc

m = Model()
x = m.continuous("x", lb=-10.0, ub=10.0)
m.maximize(-(x * x) + 4.0 * x - 4.0)
m.subject_to(x <= 100.0)
n = sum(v.size for v in m._variables)

Qt, ct, dt = pc._qp_terms_tape(m, n)
Qj, cj, dj = pc._qp_terms_jax(m, n)
print("DQ:" + repr(float(np.max(np.abs(np.asarray(Qt) - np.asarray(Qj))))))
print("DC:" + repr(float(np.max(np.abs(np.asarray(ct) - np.asarray(cj))))))
print("DD:" + repr(abs(float(dt) - float(dj))))

qp = pc._extract_qp_data_autodiff(m)
Q = pc.dense_Q(qp.Q)
c = np.asarray(qp.c, dtype=float)
print("Q00:" + repr(float(Q[0, 0])))
print("C0:" + repr(float(c[0])))
print("D:" + repr(float(qp.obj_const)))
"""


@pytest.mark.correctness
def test_qp_tape_terms_are_in_the_models_own_sense_for_a_maximize_objective():
    """`_qp_terms_tape` must agree with `_qp_terms_jax` on a MAXIMIZE objective.

    `TapeNLPEvaluator._build` negates a MAXIMIZE objective, so the tape already
    minimises. `_extract_qp_data_autodiff` then applied the shared MAXIMIZE
    negation on top, and the double flip handed a *maximisation* to a minimiser:
    on `maximize -(x-2)**2` the tape arm produced `Q=-2, c=+4, d=-4` where the
    JAX arm produced `Q=+2, c=-4, d=+4`. A false optimum, not a slow path -- and
    invisible to `test_qp_extraction_tape_matches_jax`, which minimises.
    """
    res = _run_raw(_QP_MAXIMIZE_AGREEMENT_DRIVER)
    assert float(res["DQ"]) == pytest.approx(0.0, abs=1e-9), f"tape and JAX disagree on Q: {res}"
    assert float(res["DC"]) == pytest.approx(0.0, abs=1e-9), f"tape and JAX disagree on c: {res}"
    assert float(res["DD"]) == pytest.approx(0.0, abs=1e-9), f"tape and JAX disagree on d: {res}"
    # And the assembled standard form must be the MINIMISATION of -(x-2)**2's
    # negation: 0.5*Q*x^2 + c*x + d with Q = 2, c = -4, d = 4.
    assert float(res["Q00"]) == pytest.approx(2.0)
    assert float(res["C0"]) == pytest.approx(-4.0)
    assert float(res["D"]) == pytest.approx(4.0)


# --------------------------------------------------------------------------
# The decomposition solvers (#1063). Everything above measures ``Model.solve()``,
# which goes through ``solver._make_evaluator``. Ten call sites in
# ``solvers/``, ``validation/``, ``decomposition/`` and ``nn/`` reached PAST that
# funnel and constructed ``NLPEvaluator(model)`` directly -- the JAX evaluator, by
# name. So every assertion in this file could pass while the OA / GOA / LP-NLP-BB
# / GDPopt-LOA / AMP / GBD / sIPOPT / MPEC paths each paid a cold XLA compile.
#
# It is not merely a slow path: ``jit_concat_constraints`` was measured at 3m0.5s
# on a cold process for ``squfl015-060`` against a 60 s budget, i.e. OA could not
# return an answer at all. ``_tape_nlp_evaluator.make_evaluator`` is the canonical
# funnel and its own docstring already said callers must not reach past it.
#
# ``_relax/differentiable*.py`` and ``_relax/pounce_layer.py`` still construct it
# directly and are deliberately excluded: those ARE the differentiable-solve
# subsystem, where JAX is the point.
# --------------------------------------------------------------------------

_DECOMP_DRIVER = """
import sys
import discopt.modeling as dm
from discopt.solvers.mip_nlp import solve_mip_nlp

m = dm.Model("oa_convex_minlp")
x = m.continuous("x", lb=0.2, ub=4.0)
y = m.continuous("y", lb=0.2, ub=4.0)
b = m.binary("b")
m.subject_to(dm.exp(x) + y * y <= 20.0)
m.subject_to(x + y + b >= 2.0)
m.minimize(x * x + y + 2.0 * b)

# ``milp_solver`` is an lp_nlp_bb-only option and the other methods reject
# unknown keys outright, so it is passed only where it is accepted.
extra = {{"milp_solver": "simplex"}} if "{method}" == "lp_nlp_bb" else {{}}
r = solve_mip_nlp(m, method="{method}", time_limit=120, **extra)
print("STATUS:" + str(r.status))
print("OBJ:" + (repr(float(r.objective)) if r.objective is not None else "None"))
leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("JAXMODS:" + str(len(leaked)))
print("LEAKED:" + ",".join(leaked[:8]))
"""


@pytest.mark.correctness
@pytest.mark.parametrize("method", ["oa", "goa", "lp_nlp_bb"])
def test_decomposition_paths_do_not_import_jax(method):
    """The MIP-NLP family must stay JAX-free, like ``Model.solve()`` already is.

    ``_decompose_model`` is shared by all three, so one leaked constructor there
    covered the whole family. The status/objective assertions are the vacuity
    control (CLAUDE.md §6): a path that errored out early would import no jax
    either, and would make ``JAXMODS == 0`` meaningless.
    """
    res = _run_raw(_DECOMP_DRIVER.format(method=method))
    assert res["STATUS"] in {"optimal", "feasible"}, f"{method} did no real work: {res}"
    assert res["OBJ"] != "None", f"{method} returned no incumbent, so the check is vacuous: {res}"
    assert res["JAXMODS"] == "0", (
        f"{method} imported {res['JAXMODS']} jax modules ({res.get('LEAKED', '?')}) "
        f"-- a call site is reaching past make_evaluator again (#1063)"
    )


@pytest.mark.unit
def test_no_shipped_module_outside_the_differentiable_subsystem_builds_the_jax_evaluator():
    """The structural guard: one grep, so a NEW bypass fails a build.

    The behavioural test above only covers the three paths it exercises; GBD,
    sIPOPT, MPEC, GDPopt-LOA, the examiner and ``nn.trainable`` each had the same
    bypass and none of them is on that route. A source scan is normally the wrong
    instrument here (this file's own header says to assert on ``sys.modules``, not
    on a grep) -- but the failure being guarded is a *constructor call by name*,
    which is exactly what a grep does see, and it is the only check that scales to
    every module at once.
    """
    import pathlib
    import re

    import discopt

    # Word-boundary anchored: ``TapeNLPEvaluator(`` contains ``NLPEvaluator(`` as a
    # substring, and a plain ``in`` test flags the tape backend's own constructor.
    ctor = re.compile(r"\bNLPEvaluator\(")
    root = pathlib.Path(discopt.__file__).parent
    # These ARE the JAX subsystem: relaxing an opaque callable needs AD through
    # it, so they construct the JAX evaluator on purpose.
    allowed = {
        "_relax/differentiable.py",
        "_relax/differentiable_solve.py",
        "_relax/pounce_layer.py",
        # #1370 Part B. Unlike the three above, this module IS reachable from the
        # default solve path -- but only past a default-OFF flag AND a model that
        # declares a block partition, and its JAX import is function-local, so an
        # ordinary solve never executes it. It needs the JAX evaluator
        # specifically: it drives `_cons_fn_jit` and `_lagrangian_hvp_fn_jit`, the
        # jitted forms the tape has no counterpart for. Because that reachability
        # is what the other three do not have, the entry is not left to stand on
        # its own -- `test_block_vector_eval_is_the_only_gate_onto_the_jax_path`
        # below pins BOTH arms of the gate, so this line cannot decay into a
        # silent default-path leak.
        "_block_eval.py",
    }
    offenders = []
    scanned = 0
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in allowed or rel == "_relax/nlp_evaluator.py":
            continue
        scanned += 1
        for i, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or not ctor.search(line):
                continue
            offenders.append(f"{rel}:{i}: {stripped}")

    # Vacuity control: an empty scan would pass while checking nothing.
    assert scanned > 50, f"the scan covered only {scanned} modules -- it is not looking at the tree"
    assert not offenders, (
        "these modules construct the JAX NLPEvaluator directly instead of going "
        "through discopt._tape_nlp_evaluator.make_evaluator (#1063):\n  " + "\n  ".join(offenders)
    )


@pytest.mark.correctness
def test_lp_tape_rung_declines_a_nonlinear_body():
    """The affine gate must refuse to linearise a nonlinear body.

    `_extract_lp_data_tape` reads the constraint matrix off a Jacobian evaluated
    at the origin, which is the true model only when the bodies are affine. A
    mis-classified nonlinear body would become a relaxation that cuts off
    feasible points -- a false `optimal` with no symptom -- so the extractor
    checks its own affine model at two off-origin points and declines on
    disagreement.

    Two points, not one: `x * (x - 1/7)` agrees with its origin tangent EXACTLY
    at `x = 1/7`, which is the first probe pattern. The paired control keeps this
    honest -- if the gate declined everything, the test would still pass on the
    first assertion alone.
    """
    import discopt.modeling as dm
    from discopt._relax import problem_classifier as pc

    m = dm.Model()
    x = m.continuous("x", lb=-5.0, ub=5.0)
    m.subject_to(x * (x - 1.0 / 7.0) <= 1.0)
    m.minimize(x)
    assert pc._extract_lp_data_tape(m) is None, "a nonlinear body was linearised into the LP"

    affine = dm.Model()
    y = affine.continuous("y", lb=-5.0, ub=5.0)
    affine.subject_to(y - 1.0 / 7.0 <= 1.0)
    affine.minimize(y)
    assert pc._extract_lp_data_tape(affine) is not None, (
        "the gate declined an affine body, so the decline above proves nothing"
    )


_BLOCK_GATE_DRIVER = """\
import sys
import numpy as np
import discopt.modeling as dm
from discopt import Model
from discopt.solvers.nlp_pounce import solve_nlp_from_model

# K identical blocks over a shared parameter vector, coupled across time, and
# DECLARED -- the compressed path refuses an undeclared model, so a driver
# without set_block would take the off-arm no matter how the flag is set and
# both arms would read the same (CLAUDE.md §6).
K, steps, dim = 4, 6, 3
m = Model("blocks")
w = m.continuous("w", shape=(dim,), lb=-2.0, ub=2.0)
z = m.continuous("z", shape=(K, steps, dim), lb=-10.0, ub=10.0)
zc = z[:, :-1, :]
rhs = -w[None, None, :] * zc + 0.1 * dm.sin(zc) + 0.05 * zc * z[:, 1:, :]
m.subject_to(z[:, 1:, :] - zc - 0.1 * rhs == 0.0, name="dyn")
m.minimize(dm.sum((z - 1.0) ** 2) + 0.01 * dm.sum(w**2))
m.set_block(z, np.repeat(np.arange(K, dtype=np.int64), steps * dim).reshape(K, steps, dim))
m.set_block(w, -1)

r = solve_nlp_from_model(m)
leaked = sorted(k for k in sys.modules if k == "jax" or k.startswith("jax."))
print("STATUS:" + str(r.status.name))
print("OBJ:" + repr(None if r.objective is None else float(r.objective)))
print("JAXMODS:" + str(len(leaked)))
"""


@pytest.mark.slow
def test_block_vector_eval_is_the_only_gate_onto_the_jax_path():
    """``_block_eval.py`` is on the allowlist above; this is what earns it.

    The module is reachable from the default solve path, so allowlisting it on
    the strength of "it needs JAX on purpose" would be exactly the silent
    weakening the grep exists to prevent. Both arms are asserted instead, on the
    SAME block-declaring model, so the entry is pinned to the flag rather than to
    the module:

    * flag off (the default) -- a solve of a model that declares blocks must
      still leave ``sys.modules`` JAX-free. This is the invariant that matters;
      the grep is only a proxy for it.
    * flag on -- JAX must actually be imported. That is the vacuity control: if
      the compressed path silently refused (an admission failure, a coloring
      that does not pay, a renamed flag), the off-arm would pass for the wrong
      reason and this file would be guarding nothing.

    Asserting a real objective on both arms keeps a solve that died early from
    satisfying either one.
    """
    off = _run_raw(_BLOCK_GATE_DRIVER)
    assert off["STATUS"] == "OPTIMAL", f"off-arm did no real work: {off}"
    assert off["OBJ"] != "None", f"off-arm returned no solution: {off}"
    assert off["JAXMODS"] == "0", (
        f"a default solve of a block-declaring model imported {off['JAXMODS']} jax "
        "modules -- DISCOPT_BLOCK_VECTOR_EVAL is no longer what gates the JAX path"
    )

    import os

    env = dict(os.environ)
    env["DISCOPT_BLOCK_VECTOR_EVAL"] = "1"
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_BLOCK_GATE_DRIVER)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert out.returncode == 0, f"on-arm failed\nstdout={out.stdout}\nstderr={out.stderr[-3000:]}"
    on = {}
    for line in out.stdout.splitlines():
        k, _, v = line.partition(":")
        if _:
            on[k] = v
    assert on["STATUS"] == "OPTIMAL", f"on-arm did no real work: {on}"
    assert on["OBJ"] != "None", f"on-arm returned no solution: {on}"
    assert int(on["JAXMODS"]) > 0, (
        "with DISCOPT_BLOCK_VECTOR_EVAL=1 the compressed path did not import jax, so "
        "it never engaged -- the off-arm above is then vacuous, not a guarantee"
    )
    # The point of the feature, not just of the gate: same model, same answer.
    assert float(on["OBJ"]) == pytest.approx(float(off["OBJ"]), rel=1e-6), (
        f"the compressed path changed the objective: {on['OBJ']} vs {off['OBJ']}"
    )
