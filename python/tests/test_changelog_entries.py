"""Entries of the changelog and performance records are files of their own.

Two open pull requests that both add to the end of one file conflict, and a section number
taken by both has to be changed in one of them, wherever it is cited.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.smoke

_spec = importlib.util.spec_from_file_location("collect", ROOT / "scripts/collect_changelog.py")
assert _spec is not None and _spec.loader is not None
collect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(collect)

BEFORE = """# Changelog

## [Unreleased]

### Added

- **Old.** Two
  lines.

### Fixed

- A fix.

## [0.1.0] - 2026-01-01

### Added

- First.

[0.1.0]: https://example.org
"""


def _repo(tmp_path: Path, files: dict[str, str], changelog: str = BEFORE) -> Path:
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "CHANGELOG.md").write_text(changelog)
    (tmp_path / "changelog.d/README.md").write_text("How to.\n")
    for name, text in files.items():
        (tmp_path / "changelog.d" / name).write_text(text)
    return tmp_path


def test_the_entries_of_this_checkout_are_well_formed():
    _, _, wrong = collect.read(ROOT / "changelog.d")
    assert not wrong


def test_the_changelog_of_this_checkout_takes_an_entry():
    before = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entry = "- An entry of this test."
    after = collect.insert(before, {"Security": [entry]})
    left = after.splitlines()
    left.remove(entry)
    # Only blank lines and the heading of the group may be new, and nothing is lost or moved.
    old = [x for x in before.splitlines() if x]
    assert [x for x in left if x and x != "### Security"] == [x for x in old if x != "### Security"]
    assert after.index(entry) < after.index("\n## [0.")


def test_entries_go_to_their_groups_in_the_order_of_their_numbers(tmp_path):
    files = {
        "100-b.added.md": "- Hundred.\n",
        "20-a.added.md": "- Twenty,\n  two lines.\n- And one more.\n",
        "7-c-d.changed.md": "- Seven.\n",
    }
    root = _repo(tmp_path, files)
    assert collect.main([], root) == 0
    text = (root / "CHANGELOG.md").read_text()
    old = "- **Old.** Two\n  lines.\n"
    new = old + "- Twenty,\n  two lines.\n- And one more.\n- Hundred.\n\n### Changed\n\n- Seven.\n"
    assert text == BEFORE.replace(old, new)
    assert [p.name for p in (root / "changelog.d").iterdir()] == ["README.md"]
    # A second run has nothing to move.
    assert collect.main([], root) == 0
    assert (root / "CHANGELOG.md").read_text() == text


def test_a_section_without_groups_gets_them(tmp_path):
    changelog = "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-01-01\n\n- First.\n"
    root = _repo(tmp_path, {"1-a.fixed.md": "- One.\n"}, changelog)
    assert collect.main([], root) == 0
    text = (root / "CHANGELOG.md").read_text()
    assert text == changelog.replace("ed]\n\n", "ed]\n\n### Fixed\n\n- One.\n\n", 1)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("pool-flows.added.md", "- No number.\n"),
        ("12-a.news.md", "- No such group.\n"),
        ("12-a.added.md", "No list.\n"),
        ("12-a.added.md", "- An item.\n## And a heading\n"),
        ("12-a.added.md", ""),
    ],
)
@pytest.mark.parametrize("args", [["--check"], []])
def test_a_wrong_file_is_named_and_nothing_moves(tmp_path, capsys, name, text, args):
    root = _repo(tmp_path, {name: text, "3-good.added.md": "- Good.\n"})
    assert collect.main(args, root) == 1
    assert name in capsys.readouterr().err
    assert (root / "CHANGELOG.md").read_text() == BEFORE
    assert (root / "changelog.d/3-good.added.md").exists()


def test_check_moves_nothing(tmp_path):
    root = _repo(tmp_path, {"3-good.added.md": "- Good.\n"})
    assert collect.main(["--check"], root) == 0
    assert (root / "CHANGELOG.md").read_text() == BEFORE
    assert (root / "changelog.d/3-good.added.md").exists()


def test_performance_records_are_named_after_an_issue():
    names = [p.name for p in (ROOT / "docs/dev/performance").iterdir()]
    assert "README.md" in names
    wrong = [n for n in names if n != "README.md" and not re.fullmatch(r"\d+-[a-z0-9-]+\.md", n)]
    assert not wrong
