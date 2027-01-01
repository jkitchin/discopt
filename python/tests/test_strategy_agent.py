"""The agent for hard problems and its memory: that what they name exists, and is general.

An agent does what its file says. A command, an option or a tag that is not there costs it a
failed attempt each time, so the names in the file are compared with the code. Its memory is the
Crucible in ``.crucible/``, whose articles on methods have to be about kinds of problems.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from discopt import skills
from discopt import transformations as tf
from discopt.cli import _BUILTIN_COMMANDS
from discopt.solve_report import _NO_METHOD
from discopt.structure_review import TAGS

ROOT = Path(__file__).parents[2]
AGENT = Path(str(skills.agents_dir())) / "minlp-strategy-expert.md"
TEXT = AGENT.read_text(encoding="utf-8")
METHODS = ROOT / ".crucible" / "wiki" / "methods"
LESSONS = sorted(
    p for p in METHODS.glob("*.org") if ":lesson:" in p.read_text(encoding="utf-8")[:400]
)
#: Words of four letters or more that go on with digits are names of instances: ``pump120a``.
INSTANCE = re.compile(r"(?<![\w/.-])[a-z][a-z_]{3,}\d\w*")
#: An objective value or a coordinate, and not a number that one reasons with.
PRECISE = re.compile(r"(?<![\w./-])\d+\.\d{4,}(?![\w/])")
CITE = re.compile(r"cite[pt]?:([\w-]+(?:,[\w-]+)*)")
PARTS = ("When it applies", "What to do", "Why it holds", "When it stops working", "Evidence")


def _codes() -> set[str]:
    source = (ROOT / "crates/discopt-solver/src/debug/diagnose.rs").read_text()
    return set(re.findall(r'"(\w+)"', source.split("CODES:")[1].split("];")[0]))


def _options() -> set[str]:
    source = (ROOT / "crates/discopt-core/src/bnb/spatial_solve.rs").read_text()
    return set(re.findall(r'"(\w+)"', source.split("pub const NAMES:")[1].split("];")[0]))


def test_the_agent_names_commands_that_exist():
    used = set(re.findall(r"^(?:\s*)discopt ([a-z-]+)", TEXT, re.M)) | set(
        re.findall(r"`discopt ([a-z-]+)", TEXT)
    )
    assert {"review", "report", "about"} <= used
    assert used <= set(_BUILTIN_COMMANDS)


def test_the_agent_names_solvers_and_methods_that_exist():
    source = (ROOT / "python/discopt/solver.py").read_text()
    named = set(re.findall(r'(?:solver|mip_nlp_method|decomposition|gdp_method)="([\w-]+)"', TEXT))
    assert {"rust", "amp", "mip-nlp", "scip", "gurobi"} <= named
    missing = {n for n in named if f'"{n}"' not in source and f"'{n}'" not in source}
    assert not missing


def test_the_agent_names_options_of_the_rust_solver_that_exist():
    part = TEXT.split("Options of the Rust solver go through")[1].split("Presolve in Python")[0]
    named = set(re.findall(r"`([a-z]+(?:_[a-z]+)*)`", part)) - {"set_option", "resolve"}
    assert len(named) > 10
    assert named <= _options()


def test_the_agent_names_every_finding_of_the_debugger():
    table = TEXT.split("| What it says |")[1].split("###")[0]
    assert _codes() - {"steered"} <= set(re.findall(r"`(\w+)`", table))


def test_the_agent_names_transformations_that_exist():
    named = re.findall(r'create_using\("([\w.]+)"', TEXT)
    assert named and set(named) <= set(tf.available())


@pytest.mark.parametrize(
    "path", re.findall(r"`((?:docs|crates|discopt_benchmarks)/[\w./-]+)`", TEXT)
)
def test_the_agent_points_to_files_that_exist(path):
    assert (ROOT / path).exists()


def test_the_agent_sees_what_it_was_asked_to_know():
    for word in ("compute_iis", "oximo", "from discopt import debug", "BARON", "HiGHS", "SCIP",
                 "Gurobi", "crucible record", "--explain", "initial_solution"):  # fmt: skip
        assert word in TEXT, word


# ── its memory ─────────────────────────────────────────────────────────────


def test_there_are_lessons():
    assert len(LESSONS) >= 20


def test_every_tag_that_a_report_gives_for_a_finding_has_a_lesson():
    there = {t for p in LESSONS for t in p.read_text(encoding="utf-8")[:400].split(":")}
    named = {c.replace("_", "-") for c in _codes() - set(_NO_METHOD)}
    assert named and named <= there


@pytest.mark.parametrize("path", LESSONS, ids=lambda p: p.stem)
def test_a_lesson_is_whole_and_general(path):
    text = path.read_text(encoding="utf-8")
    heads = re.findall(r"^\*\* (.+)$", text, re.M)
    assert heads == list(PARTS)
    tags = set(re.search(r"^#\+FILETAGS: :(.+):$", text, re.M)[1].split(":"))
    known = set(TAGS) | {c.replace("_", "-") for c in _codes()}
    assert tags - {"method", "lesson", "caution", "any"} <= known
    assert tags & (known | {"any"}), "nothing leads from a model to this lesson"
    general = text.split("\n:END:\n")[1].split("** Evidence")[0]
    general = CITE.sub("", general)
    assert not INSTANCE.findall(general)
    assert not PRECISE.findall(general)
    evidence = text.split("** Evidence")[1]
    assert re.search(r"^- (Held|Failed) :: ", evidence, re.M)


@pytest.mark.parametrize("path", LESSONS, ids=lambda p: p.stem)
def test_what_a_lesson_cites_is_there(path):
    text = path.read_text(encoding="utf-8")
    bib = (ROOT / ".crucible" / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"^@\w+\{([^,\s]+),", bib, re.M))
    used = {k for group in CITE.findall(text) for k in group.split(",")}
    used |= set(re.search(r"^:SOURCE_KEYS: (.+)$", text, re.M)[1].split())
    assert used and used <= keys
    for link in re.findall(r"\[\[file:([^]]+)\]", text):
        assert (path.parent / link).resolve().is_file(), link
