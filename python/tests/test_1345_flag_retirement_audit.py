"""Issue #1345/#1421: every default-OFF gate over solver math carries an audit verdict.

CLAUDE.md §5's retirement clause is only worth writing if a new flag cannot quietly
skip it. This test enumerates the default-OFF flags from source and asserts each one
is either explicitly out of scope (a knob, a selector, or a gate over non-solver
behaviour) or has a row in ``docs/dev/flag-retirement-audit.md``.

**What #1421 changed, and why the old version of this file was worse than no test.**
The scan was one regex — ``environ.get(F, "0")``. It saw 10 flags. Fifty were
invisible to it, including all 23 ``_env_flag(..., default=False)`` gates, several of
them bound-changing solver math (the ``DISCOPT_RLT`` family, ``SHOR_SDP_ROOT_BOUND``,
``PHASE2_DBBT``). The file argued that cross-checking the scan against the document's
``<!-- live-solver-math-gates: N -->`` marker was "strictly STRONGER" than a numeric
floor because "a regex that silently stops matching some gates now fails here". That
holds for a regex that *stops* matching; this one never matched those forms at all.
Scan and marker were derived from the same too-narrow definition, so they agreed with
each other while the real population was several times larger — two instruments, one
blind spot, mutual confirmation. The scan now lives in ``flag_audit_scan.py``, reads
all five forms, and decides polarity from the gate's own comparison rather than from
its default literal (five live flags default ON behind an empty-string default).

There is deliberately **no exemption table for untriaged gates**. Every default-OFF
solver-math gate the scan finds must have a row in the audit document, and #1421 wrote
the 37 that were missing. Where no measurement exists for a flag, its row says so —
the document's own words, from the first pass: *"panel owed, never run" is itself the
finding*. A row recording an absent panel is a verdict; no row at all is the defect §5
names, and a test-side "pending" list would have re-created exactly the invisibility
this file is being repaired for.

The only exemptions are ``OUT_OF_SCOPE`` (booleans that gate non-solver behaviour) and
``NOT_A_GATE`` (reads that are values, not switches), both small, both guarded by tests
that fail if an entry goes stale or its flag changes polarity.

**What #2211 changed.** The rebuilt scan still walked ``python/discopt`` only, so every
gate the Rust core reads through ``std::env::var`` was invisible here, and the
document's marker was a Python-only count -- #1421's failure mode one language over.
Ten default-OFF Rust gates over solver math had no row, ``DISCOPT_PRIMAL_EXPAND_RESET``
among them. The scan now reads ``crates/*/src`` as well; the tests at the bottom of this
file pin each Rust consumer shape, on the live tree and on synthetic snippets.
"""

from __future__ import annotations

import pathlib
import re

import pytest
from flag_audit_scan import (
    BOOLEAN_DEFAULTS,
    OFF_WORDS,
    ON_WORDS,
    _rust_polarity,
    _rust_strip,
    polarity_of,
    scan,
    scan_rust,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
AUDIT = REPO / "docs" / "dev" / "flag-retirement-audit.md"

#: Default-OFF booleans that gate NON-solver behaviour — an import strategy, a
#: compilation cache, a subprocess daemon. No §5 panel can apply to them, so they
#: never owe a row. Classified by how the flag is CONSUMED, per §5's own wording.
OUT_OF_SCOPE = {
    "DISCOPT_EAGER_IMPORTS": "import strategy; cannot change a bound",
    "DISCOPT_DISABLE_JAX_CACHE": "compilation cache; cannot change a bound",
    "DISCOPT_GAMS_NO_DAEMON": "subprocess lifetime for the GAMS link",
    # #2211: the Rust scan's three diagnostics. Each only arms counters or writes to
    # stderr; none reaches a pivot, a bound or a branching decision.
    "DISCOPT_PROFILE": "arms the Rust profile counters (`profile.rs`); observation only",
    "DISCOPT_LP_DUAL_TRACE": "one stderr trace line per dual pivot; observation only",
    "DISCOPT_T14_DBG": "stderr accept/reject lines in the warm primal; observation only",
    # Boolean diagnostics of the HiGHS port and MILP driver: replay modes and logs.
    "DISCOPT_HIGHS_SEARCH_REPLAY_VERBOSE": "prints the search replay's steps; observation only",
    "DISCOPT_HIGHS_SEP_REPLAY": "transformed-LP replay in separator mode; observation only",
    "DISCOPT_HIGHS_SEP_REPLAY_RESYNC": "resyncs the separator replay; observation only",
    "DISCOPT_MILP_PRESOLVE_LOG": "prints MILP presolve's statistics; observation only",
    "DISCOPT_RENS_TRACE": "stderr trace of each RENS sub-MIP's box and outcome; observation only",
}

#: Reads the scan cannot classify as a boolean gate, each with the reason it is not
#: one. These are values, not switches, so "default-OFF" is not a meaningful question
#: about them. Every ``unknown`` from the scan must appear here — an unaccounted
#: ``unknown`` fails ``test_no_read_is_left_unclassified``, which is the guard that
#: stops the blind spot from reopening somewhere new.
NOT_A_GATE = {
    "DISCOPT_HEUR_FIRST_LP_PUMP": (
        "an integer position for the LP feasibility pump in the heuristics-first "
        "schedule (#2492): `k >= 1` runs it before the k-th entry, `0` leaves it out; "
        "a selector, not a gate"
    ),
    "DISCOPT_DECOMP_STORE": "a filesystem path for the decomposition record store",
    "DISCOPT_DBG_VIEWER": "the program that the debugger's `viz` opens a picture with (#2933)",
    "DISCOPT_OA_NODE_CUT_CAP": (
        "a row count for the lp_nlp_bb fractional-node ECP budget (SP-4); unset defers to "
        "500, or to DISCOPT_OA_NODE_CUT_CAP_SCALE's object-scaled cap, so there is no "
        "literal default to scan; a number, not a gate"
    ),
    "DISCOPT_FARKAS_FLOAT_CERT": (
        "a three-way selector for the exact Farkas check's final test (#2225): `1` (the "
        "default) certifies in floating point first, `0` runs the exact test only, `check` "
        "runs both and asserts they agree; not a gate"
    ),
    "DISCOPT_MILP_COMPLETION_WARM": (
        "a three-way selector for where a rounding heuristic's completion LP starts "
        "(#2720): `1` (the default) the first root basis, `highs` that basis only under "
        "HiGHS's integer-share rule, `0` cold; heuristic only, never a bound; not a gate"
    ),
    "DISCOPT_FARKAS_FRACTION_FREE": (
        "a three-way selector for the exact Farkas check's arithmetic (#2720): `1` (the "
        "default) the fraction-free integer route, `0` the rational reference, `check` "
        "both, asserting they agree; the same values either way (bound-neutral); not a gate"
    ),
    "DISCOPT_MILP_PRESOLVE_MIP_FEASTOL": (
        "a tolerance value for the MILP presolve's HiGHS-ported absolute slacks (#2225; "
        "default 1e-6, `1e-9` restores the earlier one); a number, not a gate"
    ),
    "DISCOPT_LP_MILP_BACKEND": (
        "an engine selector for the pure LP/MILP route; unset defers to DISCOPT_LP_ENGINE "
        "(2026-11-17): no literal default to scan; not a gate"
    ),
    "DISCOPT_IIS_ENGINE": (
        "an engine selector for the IIS matrix engine (`highs`/`rust`); unset defers to "
        "DISCOPT_LP_ENGINE since the 2026-11-17 engine switch: no literal default; not a gate"
    ),
    "DISCOPT_LP_ENGINE": (
        "the global LP/MILP/IIS engine selector (`auto`/`highs`/`rust`, 2026-11-17); not a gate"
    ),
    "DISCOPT_LP_STD_ENGINE": (
        "an engine selector for `solve_lp_std` (`rust` default since highs-parity P6.4, "
        "`highs` opt-out); unset defers to HiGHS only when the user passed highs_options"
    ),
    "DISCOPT_LP_DUAL_DSE": (
        "a dual-pricing mode selector (`choose` default since 2026-12-02, HiGHS's "
        "DSE-to-Devex switch / `1` DSE / `0` Devex); its modes are judged on its own audit row"
    ),
    "DISCOPT_LU_DUMP_DIR": "a directory each factorized basis is dumped to (lu_bench input)",
    "DISCOPT_LU_PIVOTING": (
        "a pivoting-rule selector for feral's sparse LU (`suhl` default since #2708 / "
        "`markowitz` opt-out); its graduation is recorded on its own audit row"
    ),
    "DISCOPT_LLM_MODEL": "a litellm model identifier",
    "DISCOPT_LLM_TIMEOUT": "a request timeout in seconds; 0 would be a duration, not an off-switch",
    "DISCOPT_PROVENANCE_AUTHOR": "an author name stamped into a provenance block",
    # Diagnostics of the HiGHS port: file paths, replays, dumps and logs (2026-11-15).
    "DISCOPT_HIGHS_DIVE_BATCH": "a batch-size count for the dive-batching experiment, not a switch",
    "DISCOPT_HIGHS_QUEUE_REPLAY": "a path to a HiGHS node-queue dump to replay (test harness)",
    "DISCOPT_HIGHS_SEARCH_REPLAY": "a path to HiGHS search dumps to replay (test harness)",
    "DISCOPT_HIGHS_CUTGEN_REPLAY": "a path to HiGHS generateCut dumps to replay",
    "DISCOPT_HIGHS_CUTGEN_FIXTURE_OUT": "writes the cutgen replay as a test fixture",
    "DISCOPT_HIGHS_POOL_REPLAY": "a path to HiGHS cut-pool dumps to replay",
    "DISCOPT_HIGHS_TL_REPLAY": "a path to HiGHS transformed-LP dumps to replay",
    "DISCOPT_NODEBOX_FILE": "a path the per-node boxes are written to",
    "DISCOPT_NODEBOX_MODE": "the node-box dump's format (fresh / cumulative)",
    "DISCOPT_HIGHS_SEARCH_CHECK_POINT": "a path to a reference point checked against node boxes",
    "DISCOPT_HIGHS_SEPA_CHECK_POINT": "a path to a reference point checked against cuts",
    "DISCOPT_LP_DUMP_UNCERTIFIED": "a path uncertified LPs are dumped to",
    "DISCOPT_LP_DUMP_WARM": "a path sampled warm node LPs are dumped to, for replay",
    "DISCOPT_LP_DUMP_WARM_EVERY": "a sampling step: one warm LP in this many is dumped",
    "DISCOPT_MILP_SEED_POINT": "a path to a seed incumbent (entry experiments; validated)",
    "DISCOPT_MILP_SUBMIP_WORK": (
        "a heuristic sub-MIP's work budget in units (default 2.5e9); `0` selects the "
        "legacy wall-share budget, a selector value. Never a bound. Audit row in "
        "flag-retirement-audit.md (#2220)"
    ),
    "DISCOPT_MILP_PRESOLVE_DUMP": "a path the reduced MILP is written to",
    "DISCOPT_MILP_DUMP_INCUMBENT": "a path the final incumbent is written to",
    "DISCOPT_MILP_ROOT_CMIR": (
        "a mode selector for the root separators (off / on / highs); its modes are "
        "judged through DISCOPT_HIGHS_CONFIG, which sets them"
    ),
    "DISCOPT_LP_SPATIAL_PLUNGE": (
        "a three-state override: unset defers to the caller's `require_incremental`, "
        "so it has no single default polarity. Tracked as a solver-math gate below."
    ),
    "DISCOPT_NN_LP_BIGM": (
        "a three-state override (T-N3.2): unset defers to the ReLU formulation's "
        "LP_BIGM_DEFAULT (ON for relu_bigm, OFF for relu_partition/relu_extended), so it "
        "has no single default polarity. Tracked as a solver-math gate below."
    ),
}


@pytest.fixture(scope="module")
def all_sites() -> dict[str, list]:
    """One scan per module. A cold `scan()` is ~14 s (it imports the package and
    calls accessors), and every test here used to pay it in its call phase, which put
    eight of them on the fast-lane time-budget allowlist (#2211 added two more and
    tripped the budget). The scan is a pure function of the tree, so sharing it moves
    the cost to fixture setup, which the budget does not count. Tests must not mutate it.
    """
    return scan()


@pytest.fixture(scope="module")
def rust_sites() -> dict[str, list]:
    return scan_rust()


def _gates(sites: dict[str, list]) -> dict[str, str]:
    """Default-OFF solver-math gates -> first read site."""
    gates = {}
    for flag, s in sorted(sites.items()):
        if polarity_of(s) != "off" or flag in OUT_OF_SCOPE:
            continue
        gates[flag] = s[0].where
    # LP_SPATIAL_PLUNGE and NN_LP_BIGM have no single default polarity (see NOT_A_GATE)
    # but are unambiguously solver-math gates with a default-OFF route opted into with
    # =1, so they are audited as such rather than falling through the classification.
    for flag, s in sites.items():
        if flag in ("DISCOPT_LP_SPATIAL_PLUNGE", "DISCOPT_NN_LP_BIGM"):
            gates[flag] = s[0].where
    return gates


def test_the_audit_document_exists():
    assert AUDIT.is_file(), f"{AUDIT} is the standing record CLAUDE.md §5 points at"


def test_no_read_is_left_unclassified(all_sites):
    """Every `DISCOPT_*` read lands in a named bucket; nothing falls off the edge.

    This is the guard the pre-#1421 scan lacked. It had no notion of a read it could
    not classify, so 50 flags were not "unclassified" — they were simply absent, and
    absence looks exactly like a clean bill of health.
    """
    sites = all_sites
    unknown = {f: s for f, s in sites.items() if polarity_of(s) == "unknown"}
    unaccounted = sorted(set(unknown) - set(NOT_A_GATE))
    assert not unaccounted, (
        f"the scan cannot classify {unaccounted} and this test does not account for "
        "them either. Decide what each one is: if it is a value or a selector add it "
        "to NOT_A_GATE with the reason; if it is a boolean gate, teach "
        "flag_audit_scan.py the form it uses. Do not leave it undecided — an "
        "unclassified read is how #1421 happened."
    )
    mixed = sorted(f for f, s in sites.items() if polarity_of(s) == "mixed")
    assert not mixed, (
        f"{mixed} are read with DIFFERENT default polarity at different call sites. "
        "That is a defect in the flag, not in the scan: the same variable turns a "
        "feature on in one place and off in another."
    )


def test_every_default_off_solver_math_gate_has_an_audit_verdict(all_sites):
    gates = _gates(all_sites)
    audit = AUDIT.read_text()
    assert gates, "classification removed every flag — the exclusion sets are wrong"

    # A ROW, not a mention. The first version of this test accepted any occurrence of
    # the flag name in the document, and two gates passed it on prose alone:
    # `DISCOPT_OBBT_ITERATE` (named in a paragraph about a verdict nobody acted on) and
    # `DISCOPT_RLT` (named only as "the whole DISCOPT_RLT family"). Both then turned out
    # to have decisive recorded verdicts. Measuring a mention is the same class of error
    # as measuring a docstring: it counts the flag being *spoken about*, not triaged.
    rows = {line.split("`")[1] for line in audit.splitlines() if line.startswith("| `DISCOPT_")}
    missing = [g for g in sorted(gates) if g not in rows]
    assert not missing, (
        "default-OFF gate(s) over solver math with no ROW in "
        f"docs/dev/flag-retirement-audit.md: {missing}. Per CLAUDE.md §5, a new gate "
        "adds its row in the same PR that introduces the flag — graduate, retire, or "
        "keep as a documented opt-out. `panel owed, never run` is a legitimate row "
        "and the audit says so; having NO row is the defect §5 names. A paragraph "
        "mentioning the flag is NOT a row: it does not state a verdict, and this test "
        "used to accept one."
    )

    # Cross-check the scan against the document's declared population. Unlike the
    # pre-#1421 version this is NOT mutual confirmation of one definition: the scan
    # now reads five forms and derives polarity independently of the default literal,
    # and `test_the_scan_sees_every_read_form` pins that it still does.
    m = re.search(r"<!--\s*live-solver-math-gates:\s*(\d+)\s*-->", audit)
    assert m, (
        "docs/dev/flag-retirement-audit.md has no `<!-- live-solver-math-gates: N -->` "
        "marker. It is the machine-readable count this test cross-checks the source "
        "scan against; restore it rather than removing the check."
    )
    declared = int(m.group(1))
    assert len(gates) == declared, (
        f"the source scan finds {len(gates)} default-OFF solver-math gates but "
        f"docs/dev/flag-retirement-audit.md declares {declared}. Either a gate was "
        f"added or retired without updating the marker, or the scan changed. "
        f"Scan: {sorted(gates)}"
    )


def test_the_exemption_tables_name_real_flags(all_sites):
    """A stale entry is a silent exemption for a flag that no longer exists."""
    sites = all_sites
    for label, table in (
        ("OUT_OF_SCOPE", OUT_OF_SCOPE),
        ("NOT_A_GATE", NOT_A_GATE),
    ):
        stale = sorted(set(table) - set(sites))
        assert not stale, (
            f"{label} names {stale}, which the source scan no longer reads. Drop the "
            "entry rather than leaving a stale exemption behind."
        )


def test_the_scan_sees_every_read_form(all_sites):
    """The #1421 regression test. Fails against the pre-#1421 single-regex scan.

    Each form below is represented by a flag that form is the ONLY way to reach. The
    old scan saw the first one and none of the rest.
    """
    sites = all_sites
    expected = {
        "DISCOPT_G_CONVEX_CUTS": "literal",  # environ.get(F, "0") -- the only old form
        "DISCOPT_RLT": "env_flag",  # _env_flag(F, default=False)
        "DISCOPT_NORM_ATOM": "no_default",  # environ.get(F)
        "DISCOPT_BLOCK_VECTOR_EVAL": "literal",  # via a module-level constant name
        "DISCOPT_NLPBB_ROOT_CUTS": "literal",  # environ.get(F, "") -- default ON
    }
    checked = 0
    for flag, form in expected.items():
        assert flag in sites, (
            f"{flag} is not seen by the scan at all. It is read via the {form!r} form; "
            "the scan has stopped recognising that form."
        )
        assert any(s.form == form for s in sites[flag]), (
            f"{flag} is seen but not as {form!r}: {[s.form for s in sites[flag]]}"
        )
        checked += 1
    assert checked == len(expected), "probe did not run every case"

    forms = {s.form for v in sites.values() for s in v}
    for form in ("literal", "env_flag", "no_default"):
        assert form in forms, f"no read of form {form!r} found — the scan narrowed"


def test_polarity_is_not_read_off_the_default_literal(all_sites):
    """The trap #1421 names: `""` is the default of both ON and OFF gates.

    A widening that treated every empty default as OFF would misclassify all five of
    the default-ON gates below, and quietly demand audit rows for shipped defaults.
    """
    sites = all_sites
    on_with_empty_default = [
        "DISCOPT_CONVEX_STALL_ABSTAIN",
        "DISCOPT_GDP_CONFIG_PRIMAL",
        "DISCOPT_NLPBB_ROOT_CUTS",
        "DISCOPT_QUBO_PRIMAL",
        "DISCOPT_ROOT_BOUND_SEED",
    ]
    checked = 0
    for flag in on_with_empty_default:
        assert flag in sites, f"{flag} vanished from the tree; re-check this list"
        assert polarity_of(sites[flag]) == "on", (
            f"{flag} is a default-ON opt-out (its predicate is negative, or it returns "
            f"True on the empty string) but the scan calls it "
            f"{polarity_of(sites[flag])!r}. Polarity must come from the gate's own "
            "comparison, never from the default literal."
        )
        checked += 1
    off_with_empty_default = ["DISCOPT_NODE_PROBING", "DISCOPT_NARROW_BOX_BRANCH"]
    for flag in off_with_empty_default:
        assert flag in sites, f"{flag} vanished from the tree; re-check this list"
        assert polarity_of(sites[flag]) == "off", (
            f"{flag} has the same empty default as the gates above and IS default-OFF; "
            f"the scan calls it {polarity_of(sites[flag])!r}."
        )
        checked += 1
    assert checked == 7, f"probe made {checked} comparisons, expected 7"


def test_the_word_vocabularies_are_disjoint():
    """`ON_WORDS`/`OFF_WORDS` decide polarity; an overlap would make it arbitrary."""
    assert not (ON_WORDS & OFF_WORDS)
    assert (ON_WORDS | OFF_WORDS) <= BOOLEAN_DEFAULTS


@pytest.mark.parametrize("excluded", sorted(OUT_OF_SCOPE))
def test_the_out_of_scope_flags_are_still_default_off(excluded, all_sites):
    """Guard the exclusion list: an excluded flag that flipped ON should be removed."""
    sites = all_sites
    assert excluded in sites, (
        f"{excluded} is on the OUT_OF_SCOPE list but is no longer read at all. Drop it "
        "from the list rather than leaving a stale exemption."
    )
    assert polarity_of(sites[excluded]) == "off", (
        f"{excluded} is exempted as a default-OFF non-solver switch but now reads "
        f"{polarity_of(sites[excluded])!r}."
    )


def test_the_audit_states_the_three_states_from_claude_md():
    audit = AUDIT.read_text().lower()
    for state in ("graduated", "retire", "documented opt-out"):
        assert state in audit, f"the audit never mentions the '{state}' state"


# ------------------------------------------------------------------ #2211: Rust reads


def test_the_scan_reads_the_rust_core(all_sites):
    """The #2211 regression test: fails against the Python-only scan.

    `DISCOPT_SIMPLEX_NO_EXPAND` is read only in `lp/simplex/primal.rs`; before #2211
    `scan()` did not return it at all, so it could not owe a row. (Its sibling
    `DISCOPT_PRIMAL_EXPAND_RESET`, the gate #2211 was filed on, was retired by the
    panel that row prompted.)
    """
    sites = all_sites
    rust = [s for v in sites.values() for s in v if s.path.startswith("crates/")]
    assert len(rust) >= 30, f"only {len(rust)} Rust read sites -- the Rust scan narrowed"
    assert "DISCOPT_SIMPLEX_NO_EXPAND" in sites, "the Rust scan does not reach primal.rs"
    assert all(s.path.startswith("crates/") for s in sites["DISCOPT_SIMPLEX_NO_EXPAND"])


#: Live Rust flags, one or more per consumer shape, with the polarity read by hand from
#: the parse site. Negated presence tests are the #1421 polarity trap in Rust form: the
#: literal `"0"` appears in all three, and all three are default ON.
RUST_EXPECTED = {
    "DISCOPT_SIMPLEX_NO_EXPAND": ("rust_unwrap_or", "off"),  # .map(..).unwrap_or(false)
    # Read through a helper taking the flag name (`member_env("…").unwrap_or(true)`).
    "DISCOPT_LP_DUAL_SPARSE_SOLVES": ("rust_unwrap_or", "on"),
    # Literal-match spelling of the pre-root heuristic switches.
    "DISCOPT_MILP_FEAS_JUMP": ("rust_match", "on"),
    "DISCOPT_MILP_CENTRAL_ROUNDING": ("rust_match", "off"),
    "DISCOPT_NS_MARGIN": ("rust_unwrap_or", "on"),  # .map(..).unwrap_or(true)
    "DISCOPT_PRIMAL_XB_REFRESH": ("rust_unwrap_or", "selector"),  # .parse::<usize>().unwrap_or(0)
    "DISCOPT_TREE_SENTINEL_PRUNE_GUARD": ("rust_presence", "on"),  # !var(F).is_ok_and(=="0")
    "DISCOPT_MILP_NOISE_RELAX": ("rust_presence", "on"),  # !var(F).is_ok_and(in off-words)
    "DISCOPT_OBJ_INTEGRALITY": ("rust_presence", "on"),
    "DISCOPT_MILP_RC_FIX_REFACTOR": ("rust_presence", "off"),  # var(F).is_ok_and(=="1")
    "DISCOPT_DISABLE_CSE": ("rust_presence", "on"),  # var_os(F).is_none()
    "DISCOPT_FBBT_SIGN_DOMAIN": ("rust_match", "on"),  # match var(F) { Err(_) => true, .. }
    "DISCOPT_OBJ_LATTICE_SUBST": ("rust_match", "on"),
    "DISCOPT_LP_DUAL_COST_PERTURB": ("rust_parse_table", "on"),  # "" | "1" | .. => Ok(EPS)
    "DISCOPT_LP_DUAL_STALL_BAIL": ("rust_parse_table", "off"),  # "" | "0" | .. => Ok(0)
    "DISCOPT_LP_KAPPA_RECOVERY": ("rust_parse_table", "off"),  # "" | "0" | .. => Ok(None)
    "DISCOPT_LP_REFAC_INTERVAL": ("rust_parse_table", "selector"),  # is_empty() -> Ok(48)
    "DISCOPT_LP_NOISE_ROW_RUN": ("rust_match", "selector"),  # Err(_) => 16
    "DISCOPT_MILP_ROOT_SEPA_CAP": ("rust_match", "selector"),  # Err(_) => Enum::Variant
}


def test_the_rust_scan_classifies_every_shape_on_the_live_tree(rust_sites):
    sites = rust_sites
    checked = 0
    for flag, (form, pol) in RUST_EXPECTED.items():
        assert flag in sites, f"{flag} is no longer read in crates/; re-pick this example"
        got = {(s.form, s.polarity) for s in sites[flag]}
        assert got == {(form, pol)}, f"{flag}: expected {(form, pol)}, scan says {got}"
        checked += 1
    assert checked == len(RUST_EXPECTED), "probe did not run every case"
    forms = {s.form for v in sites.values() for s in v}
    for form in ("rust_unwrap_or", "rust_presence", "rust_match", "rust_parse_table"):
        assert form in forms, f"no Rust read of form {form!r} found -- the scan narrowed"


#: (snippet, form, polarity). Independent of the live tree, so retiring the last flag
#: of a shape cannot silently take that shape's coverage with it.
RUST_SNIPPETS = [
    (
        'fn f() -> usize { match std::env::var("DISCOPT_X") { Err(_) => 16, Ok(v) => p(v), } }',
        "rust_match",
        "selector",
    ),
    (
        'fn f() -> M { match std::env::var("DISCOPT_X") { Err(_) => M::Auto, Ok(v) => p(v), } }',
        "rust_match",
        "selector",
    ),
    # A default-OFF gate spelled as a variant must not pass as a selector.
    (
        'fn f() -> M { match std::env::var("DISCOPT_X") { Err(_) => M::Off, Ok(v) => p(v), } }',
        "rust_match",
        "unknown:match-err-arm-not-literal",
    ),
    (
        'fn f() -> bool { std::env::var("DISCOPT_X").map(|v| v != "0").unwrap_or(true) }',
        "rust_unwrap_or",
        "on",
    ),
    (
        'fn f() -> bool { !std::env::var("DISCOPT_X").ok().map(|v| v == "1").unwrap_or(false) }',
        "rust_unwrap_or",
        "on",
    ),
    ('fn f() -> bool { std::env::var_os("DISCOPT_X").is_some() }', "rust_presence", "off"),
    # A configuration member: no default of its own, the umbrella's value applies.
    (
        'fn f(on: bool) -> bool { std::env::var("DISCOPT_X").ok().map(|v| v == "1")'
        ".unwrap_or(on) }",
        "rust_delegated",
        "delegated:on",
    ),
    ('fn f() -> bool { !std::env::var_os("DISCOPT_X").is_some() }', "rust_presence", "on"),
    ('fn f() -> bool { env::var("DISCOPT_X").is_err() }', "rust_presence", "on"),
    (
        'fn f() -> bool { match std::env::var("DISCOPT_X") { Err(_) => false, Ok(v) => true } }',
        "rust_match",
        "off",
    ),
    (
        'fn f() -> bool { match std::env::var("DISCOPT_X") { Err(_) => DEF, Ok(_) => true } }',
        "rust_match",
        "unknown:match-err-arm-not-literal",
    ),
    (
        'fn f() -> bool { let raw = std::env::var("DISCOPT_X").unwrap_or_default(); p(&raw) }\n'
        'fn p(raw: &str) -> bool { match raw { "1" | "on" => true, "" | "0" | "off" => false,'
        " _ => panic!() } }",
        "rust_parse_table",
        "off",
    ),
    (
        'fn f() -> bool { let raw = std::env::var("DISCOPT_X").unwrap_or_default(); p(&raw) }\n'
        'fn p(raw: &str) -> bool { match raw { "" | "0" | "1" => true, _ => false } }',
        "rust_parse_table",
        "unknown:parse-mixed-word-set",
    ),
    (
        'fn f() -> u32 { std::env::var("DISCOPT_X").ok().and_then(|v| v.parse().ok())'
        ".unwrap_or(16) }",
        "rust_unwrap_or",
        "selector",
    ),
    (
        'fn f() -> Opt { std::env::var("DISCOPT_X").ok().map(Opt::from).unwrap_or(Opt::A) }',
        "rust_unwrap_or",
        "unknown:unwrap_or-arg:Opt::A",
    ),
    (
        'fn f() -> bool { std::env::var("DISCOPT_X").ok().as_deref() == Some("1") }',
        "rust_unrecognised",
        "unknown:rust-consumer-shape",
    ),
]


@pytest.mark.parametrize(("src", "form", "pol"), RUST_SNIPPETS)
def test_the_rust_polarity_rules_on_snippets(src, form, pol):
    import re

    text = _rust_strip(src)
    m = re.search(r"(?:\bstd::)?\benv::var(_os)?\(\"DISCOPT_X\"\)", text)
    assert m, "snippet has no read"
    assert _rust_polarity(text, m.start(), m.end(), bool(m.group(1))) == (form, pol)


def test_the_rust_scan_ignores_comments_and_test_code():
    """A doc comment quoting a read, or a test saving and restoring a variable, is not
    a gate. Counting either would be measuring the docstring (CLAUDE.md §6)."""
    src = (
        '/// `std::env::var("DISCOPT_DOC").unwrap_or(false)`\n'
        "fn live() -> bool {\n"
        '    std::env::var("DISCOPT_LIVE").map(|v| v == "1").unwrap_or(false) // var("DISCOPT_C")\n'
        "}\n"
        '/* block: std::env::var("DISCOPT_BLOCK") */\n'
        "#[cfg(test)]\n"
        "mod tests {\n"
        '    fn t() { let prior = std::env::var_os("DISCOPT_TEST"); }\n'
        "}\n"
    )
    text = _rust_strip(src)
    assert text.count("\n") == src.count("\n"), "stripping moved line numbers"
    assert "DISCOPT_LIVE" in text
    for gone in ("DISCOPT_DOC", "DISCOPT_C", "DISCOPT_BLOCK", "DISCOPT_TEST"):
        assert gone not in text, f"{gone} survived stripping"


def test_no_rust_read_is_left_unclassified(rust_sites):
    """Rule 3 for the Rust half, stated on its own so a failure names the language."""
    unknown = {
        f: [s.where for s in v if s.polarity.startswith("unknown")] for f, v in rust_sites.items()
    }
    # A value read (a path, a count, a mode) is `unknown` by construction; NOT_A_GATE
    # names each one with its reason, exactly as for the Python half.
    unknown = {f: w for f, w in unknown.items() if w and f not in NOT_A_GATE}
    assert not unknown, (
        f"the Rust scan cannot classify {unknown}. Teach flag_audit_scan._rust_polarity "
        "the consumer shape (and add a snippet to RUST_SNIPPETS), or spell the read in "
        "one of the shapes it knows."
    )


def test_a_brace_in_a_literal_ends_no_test_module():
    """It ended one early, and the reads of the tests after it counted as gates."""
    src = (
        "#[cfg(test)]\nmod tests {\n"
        '    const OPEN: &str = "{\\"cmd\\": "; const END: char = \'}\';\n'
        '    const RAW: &str = r#"}"}"#;\n'
        '    fn f() { std::env::var("DISCOPT_IN_A_TEST").ok(); }\n'
        '}\nfn g() { std::env::var("DISCOPT_A_GATE").ok(); }\n'
    )
    text = _rust_strip(src)
    assert "DISCOPT_IN_A_TEST" not in text and "DISCOPT_A_GATE" in text
    assert len(text) == len(src)
