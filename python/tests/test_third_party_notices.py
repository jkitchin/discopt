"""Third-party attribution stays complete (CLAUDE.md "Third-party code").

Every file derived from another solver names its source, copyright and license in
its header and points to ``THIRD_PARTY_NOTICES.md``; the notices file lists it; and
the notices ship in the wheel's ``.dist-info/licenses/``. These checks read the
tracked tree only, so they guard the rule without building anything.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NOTICES = REPO / "THIRD_PARTY_NOTICES.md"
HEADER_LINES = 40
# A header that says the file is derived from, translated from or follows an upstream.
# Case-sensitive on the names: ``highs-parity`` and ``PySCIPOpt`` are not provenance.
DERIVED = re.compile(
    r"\b([Dd]erived|[Tt]ranslat\w*|[Pp]orted|[Pp]ort of)\b[^.]{0,120}\b(HiGHS|SCIP)\b"
)


def _tracked_sources() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "crates/*.rs", "python/discopt/*.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [REPO / f for f in out]


def _header(path: Path) -> str:
    with path.open(encoding="utf-8") as fh:
        return "".join(line for _, line in zip(range(HEADER_LINES), fh))


def _named_in_notices(rel: str, notices: str) -> bool:
    """The notices name ``rel`` by full path, name its whole directory, or name its
    file (stem or name) beside its directory."""
    if rel in notices:
        return True
    path = Path(rel)
    for parent in path.parents:
        if str(parent) in (".", ""):
            break
        # The whole directory is listed: named without a following "(`file`, ...)" list.
        if re.search(re.escape(f"`{parent}/`") + r"(?!\s*\(`)", notices):
            return True
        if f"{parent}/" in notices and (f"`{path.stem}`" in notices or f"`{path.name}`" in notices):
            return True
    return False


@pytest.fixture(scope="module")
def sources() -> list[Path]:
    files = _tracked_sources()
    assert len(files) > 500, f"git ls-files found only {len(files)} sources"
    return files


def test_derived_headers_point_to_the_notices(sources: list[Path]) -> None:
    """A header that names an upstream as its origin also points to the notices."""
    checked = 0
    missing = []
    for path in sources:
        head = _header(path)
        if not DERIVED.search(head):
            continue
        checked += 1
        if "THIRD_PARTY_NOTICES" not in head:
            missing.append(str(path.relative_to(REPO)))
    assert checked >= 40, f"only {checked} derived headers found; the pattern has gone stale"
    assert not missing, f"derived from HiGHS/SCIP but no THIRD_PARTY_NOTICES pointer: {missing}"


def test_files_pointing_to_the_notices_are_listed(sources: list[Path]) -> None:
    """A file whose header cites the notices is listed in them, unless it says it is
    discopt code (a harness or a switch over the ported components)."""
    notices = NOTICES.read_text(encoding="utf-8")
    checked = 0
    unlisted = []
    for path in sources:
        head = _header(path)
        if "THIRD_PARTY_NOTICES" not in head or "Provenance: discopt code" in head:
            continue
        checked += 1
        rel = str(path.relative_to(REPO))
        if not _named_in_notices(rel, notices):
            unlisted.append(rel)
    assert checked >= 40, f"only {checked} files cite the notices; the scan has gone stale"
    assert not unlisted, f"cite THIRD_PARTY_NOTICES.md but are not listed in it: {unlisted}"


def test_notices_ship_as_license_files_and_wheel_root_is_clean() -> None:
    """The notices reach ``.dist-info/licenses/``; build inputs stay out of site-packages."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    license_files = project["project"].get("license-files", [])
    assert "LICENSE" in license_files and "THIRD_PARTY_NOTICES.md" in license_files
    checked = 0
    for entry in project["tool"]["maturin"]["include"]:
        checked += 1
        if isinstance(entry, str):
            # A bare path is copied into the wheel at that path; only package data may be.
            assert entry.startswith("python/discopt/"), f"{entry!r} would land in site-packages"
        else:
            assert entry.get("format") == "sdist", entry
    assert checked > 0
