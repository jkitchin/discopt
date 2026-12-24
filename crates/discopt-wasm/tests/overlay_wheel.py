#!/usr/bin/env python3
"""Stage the browser page with *this tree's* Python in the committed wheel (#2889).

    python crates/discopt-wasm/tests/overlay_wheel.py OUT_DIR

The committed emscripten wheel is rebuilt at release time only, because building
one needs ~1 GB of toolchain. Almost all of it is pure Python, though, so a PR's
``python/discopt/`` can be tested under real Pyodide without building anything:
copy ``web/`` to ``OUT_DIR``, and in the copy replace every ``discopt/`` member
of the wheel except the compiled ``_rust`` extension with the file from the tree.
Serve ``OUT_DIR`` and run ``examples_in_pyodide.mjs`` against it.

The extension stays the one compiled at the last restage. ``overlay.json`` in
``OUT_DIR`` records which Rust sources changed since then, and
``examples_in_pyodide.mjs`` uses it, with ``rust_api_check.py``, to tell a stale
extension apart from a browser-only bug.
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "crates" / "discopt-wasm" / "web"
RUST_SOURCES = ("crates/discopt-core", "crates/discopt-python", "Cargo.toml", "Cargo.lock")


def is_extension(name: str) -> bool:
    return name.startswith("discopt/_rust.") and name.endswith(".so")


def tree_members(pysrc: Path) -> dict[str, bytes]:
    """The package's files as wheel member names, without build products."""
    out = {}
    for f in sorted((pysrc / "discopt").rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        if f.suffix in (".so", ".pyd", ".dylib", ".pyc"):
            continue
        out[f.relative_to(pysrc).as_posix()] = f.read_bytes()
    return out


def overlay(src: Path, dst: Path, pysrc: Path) -> dict[str, int]:
    """Write ``src`` to ``dst`` with its Python replaced; return what changed.

    Raises unless the wheel holds exactly one extension and the tree has modules:
    an overlay that replaced nothing would test the committed wheel and pass.
    """
    tree = tree_members(pysrc)
    modules = sum(n.endswith(".py") for n in tree)
    if modules == 0 or "discopt/__init__.py" not in tree:
        raise SystemExit(f"no discopt package under {pysrc}")

    with zipfile.ZipFile(src) as zin:
        members = {i.filename: zin.read(i) for i in zin.infolist() if not i.is_dir()}
    extensions = [n for n in members if is_extension(n)]
    if len(extensions) != 1:
        raise SystemExit(f"expected one discopt/_rust extension in {src.name}, got {extensions}")
    record = next(n for n in members if n.endswith(".dist-info/RECORD"))
    del members[record]

    old = {n: d for n, d in members.items() if n.startswith("discopt/") and not is_extension(n)}
    new = {n: d for n, d in members.items() if n not in old} | tree
    rows = []
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in new.items():
            zout.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            rows.append(f"{name},sha256={digest.decode()},{len(data)}")
        rows.append(f"{record},,")
        zout.writestr(record, "\n".join(rows) + "\n")
    return {
        "modules": modules,
        "changed": sum(n in old and old[n] != d for n, d in tree.items()),
        "added": sum(n not in old for n in tree),
        "removed": sum(n not in tree for n in old),
    }


def rust_changes(tag: str, root: Path = ROOT) -> list[str] | None:
    """Rust sources differing from ``tag``, or ``None`` when the tag is not here."""
    known = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}"],
        capture_output=True,
    )
    if known.returncode != 0:
        return None
    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", tag, "--", *RUST_SOURCES],
        capture_output=True,
        text=True,
        check=True,
    )
    return diff.stdout.split()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0]).resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists; name a new directory")
    shutil.copytree(WEB, out)

    manifest = json.loads((out / "wheels" / "discopt-wheel.json").read_text())
    counts = overlay(
        WEB / "wheels" / manifest["wheel"], out / "wheels" / manifest["wheel"], ROOT / "python"
    )
    tag = f"v{manifest['version']}"
    changes = rust_changes(tag)
    (out / "overlay.json").write_text(json.dumps({"built_from": tag, "rust_changes": changes}))

    print(f"overlaid python/discopt onto {manifest['wheel']}: {counts}")
    if changes is None:
        print(f"tag {tag} is not in this checkout; cannot tell whether the Rust sources moved")
    else:
        print(f"Rust sources changed since {tag}: {len(changes)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
