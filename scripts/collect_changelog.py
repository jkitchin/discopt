#!/usr/bin/env python3
"""Move the entries of ``changelog.d/`` into the [Unreleased] section of CHANGELOG.md.

    python scripts/collect_changelog.py          # move them and delete the files
    python scripts/collect_changelog.py --check  # only say whether the files are well formed

Each change brings its entry as a file of its own, ``changelog.d/<number>-<words>.<group>.md``, so
that two open pull requests do not conflict. See ``changelog.d/README.md``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
NAME = re.compile(r"(\d+)-[a-z0-9]+(?:-[a-z0-9]+)*\.(" + "|".join(GROUPS).lower() + r")\.md")
UNRELEASED = "## [Unreleased]"


def read(folder: Path) -> tuple[dict[str, list[str]], list[Path], list[str]]:
    """The entries of each group in the order of their numbers, their files, and what is wrong."""
    entries: dict[str, list[str]] = {}
    files: list[Path] = []
    wrong: list[str] = []
    found = []
    for path in folder.iterdir():
        if path.name == "README.md":
            continue
        name = NAME.fullmatch(path.name)
        if name is None:
            wrong.append(f"{path.name}: the name is not <number>-<words>.<group>.md")
            continue
        found.append((int(name[1]), path.name, path, name[2].capitalize()))
    for _, _, path, group in sorted(found):
        text = path.read_text(encoding="utf-8").strip()
        bad = [x for x in text.splitlines() if x and not x.startswith(("- ", "  "))]
        if not text.startswith("- ") or bad:
            wrong.append(f"{path.name}: not a list of items that start with '- '")
            continue
        entries.setdefault(group, []).append(text)
        files.append(path)
    return entries, files, wrong


def insert(changelog: str, entries: dict[str, list[str]]) -> str:
    """``changelog`` with ``entries`` at the end of the groups of its [Unreleased] section."""
    lines = changelog.splitlines()
    if lines.count(UNRELEASED) != 1:
        raise ValueError(f"CHANGELOG.md needs one line '{UNRELEASED}'")
    start = lines.index(UNRELEASED) + 1
    later = (i for i in range(start, len(lines)) if lines[i].startswith(("## ", "[")))
    end = next(later, len(lines))
    # What stands before the first group, then the groups.
    intro: list[str] = []
    groups: dict[str, list[str]] = {}
    at = intro
    for line in lines[start:end]:
        if line.startswith("### "):
            at = groups.setdefault(line[4:].strip(), [])
        else:
            at.append(line)
    for group, items in entries.items():
        body = "\n".join(groups.get(group, [])).strip("\n")
        groups[group] = "\n".join(filter(None, [body, *items])).splitlines()
    order = [g for g in GROUPS if g in groups] + [g for g in groups if g not in GROUPS]
    blocks = ["\n".join(lines[:start]), "\n".join(intro).strip("\n")]
    blocks += [f"### {g}\n\n" + "\n".join(groups[g]).strip("\n") for g in order]
    blocks.append("\n".join(lines[end:]))
    return "\n\n".join(b for b in blocks if b).rstrip("\n") + "\n"


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing")
    check = parser.parse_args(argv).check
    entries, files, wrong = read(root / "changelog.d")
    for line in wrong:
        print(line, file=sys.stderr)
    if wrong:
        return 1
    if check or not files:
        print(f"{len(files)} entry files in changelog.d, all well formed")
        return 0
    changelog = root / "CHANGELOG.md"
    text = insert(changelog.read_text(encoding="utf-8"), entries)
    changelog.write_text(text, encoding="utf-8")
    for path in files:
        path.unlink()
    print(f"moved {len(files)} files into CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
