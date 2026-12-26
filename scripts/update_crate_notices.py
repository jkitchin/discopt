#!/usr/bin/env python3
"""List the Rust crates linked into ``discopt._rust`` in THIRD_PARTY_NOTICES.md.

    python scripts/update_crate_notices.py          # rewrite the section
    python scripts/update_crate_notices.py --check  # fail if a linked crate is missing (CI)

The wheel is a binary copy of these crates, and their licenses (MIT, ISC, BSD) ask for the
copyright and permission notice in such copies. The set is the one of a wheel build, for
every platform, without procedural macros and build dependencies, which are not in the
binary. Copyright lines come from the license files the crates ship.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
HEADING = "## Rust crates linked into the extension"
# Licenses a crate may be used under here. Anything else needs a decision by the owner.
ACCEPTED = {"MIT", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Zlib", "EPL-2.0"}
LICENSE_FILE = re.compile(r"(?i)(licen[sc]e|copyright)")
COPYRIGHT = re.compile(r"^\W*(Copyright (?:\(c\)|©|\d{4}).*?)(?: or)?\s*$", re.I)


def cargo(*args: str) -> str:
    return subprocess.run(
        ["cargo", *args, "--locked"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def linked() -> list[tuple[str, str]]:
    """(name, version) of every registry crate in the extension of a wheel build."""
    maturin = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["maturin"]
    manifest = ROOT / maturin["manifest-path"]
    package = tomllib.loads(manifest.read_text("utf-8"))["package"]["name"]
    tree = cargo(
        *("tree", "-p", package, "--features", ",".join(maturin["features"])),
        *("--target", "all", "--edges", "normal,no-proc-macro"),
        *("--prefix", "none", "--format", "{p}"),
    )
    crates = set()
    for line in tree.splitlines():
        if "(/" not in line and "(file:" not in line and line.strip():
            name, version = line.split()[:2]
            crates.add((name, version.removeprefix("v")))
    return sorted(crates)


def crate_row(package: dict) -> str:
    """The table row of a crate: name, license, copyright."""
    declared = package["license"] or ""
    options = {part.strip(" ()") for part in re.split(r" OR |/", declared)}
    if not options & ACCEPTED:
        sys.exit(f"{package['name']}: license {declared!r} is not one of {sorted(ACCEPTED)}")
    folder = Path(package["manifest_path"]).parent
    files = [f for f in sorted(folder.iterdir()) if f.is_file() and LICENSE_FILE.match(f.name)]
    files = [f for f in files if "mit" in f.name.lower()] or files
    owners: list[str] = []
    for file in files:
        for line in file.read_text("utf-8", errors="replace").splitlines():
            found = COPYRIGHT.match(line)
            if found and "[yyyy]" not in line and found[1] not in owners:
                owners.append(found[1])
    if not owners:  # none stated: name the authors
        owners = [re.sub(r"\s*<.*?>", "", author) for author in package["authors"]]
        owners = [f"authors: {', '.join(owners)}"] if owners else ["no notice in the crate"]
    return f"| `{package['name']}` | {declared} | {'; '.join(owners)} |"


def main() -> None:
    text = NOTICES.read_text("utf-8")
    start = text.index(HEADING)
    end = text.index("\n## ", start + 1) if "\n## " in text[start + 1 :] else len(text)
    section = text[start:end]
    crates = linked()
    if len(crates) < 50:
        sys.exit(f"only {len(crates)} linked crates found; the scan has gone stale")
    if "--check" in sys.argv[1:]:
        missing = sorted({name for name, _ in crates if f"| `{name}` |" not in section})
        if missing:
            sys.exit(f"not in {NOTICES.name}: {missing}; run scripts/update_crate_notices.py")
        print(f"{len(crates)} linked crates, all in {NOTICES.name}")
        return
    packages = {
        (p["name"], p["version"]): p
        for p in json.loads(cargo("metadata", "--format-version", "1"))["packages"]
    }
    rows = list(dict.fromkeys(crate_row(packages[key]) for key in crates))
    table = re.compile(r"(\| crate \|.*\n\|[-| ]+\|\n)(?:\|.*\n)*")
    if not table.search(section):
        sys.exit(f"no crate table under {HEADING!r}")
    section = table.sub(lambda m: m[1] + "\n".join(rows) + "\n", section, count=1)
    NOTICES.write_text(text[:start] + section + text[end:], "utf-8")
    print(f"{len(rows)} rows written")


if __name__ == "__main__":
    main()
