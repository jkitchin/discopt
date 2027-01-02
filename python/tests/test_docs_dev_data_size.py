"""Guard: run data stays out of the repository.

#2169 landed 174 MB of per-arm solver logs (single files of ~255k lines) under
``docs/dev/data``, and by January 2027 that directory, ``scratchpad`` and
``discopt_benchmarks/results`` held 41 MB in 1,636 files, of which tests read ten.
What is left has a reader (``docs/dev/data/README.md``) or is a written note. Every clone
and worktree checks these files out, so a new one is a fixture (``python/tests/data``) or
stays untracked.

The size limits sit above every file tracked when this guard was added (largest data
file 1.1 MB, largest log 33 kB), so they fail only on a new oversized file.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

REPO = Path(__file__).resolve().parents[2]
DATA = "docs/dev/data"
MAX_FILE_BYTES = 2_000_000  # any one tracked file
MAX_LOG_BYTES = 100_000  # a raw .log / .log.gz trace


def _tracked_files(*where: str) -> list[Path]:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *where],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [p for p in (REPO / p for p in out.split("\0") if p) if p.is_file()]


def _data_files() -> list[Path]:
    files = _tracked_files(DATA)
    # Prove the probe fired (CLAUDE.md §6): the certification baseline is always there.
    assert REPO / DATA / "cert-baseline.jsonl" in files, f"{DATA} was not listed: {files}"
    return files


def _is_log(p: Path) -> bool:
    return p.name.endswith(".log") or p.name.endswith(".log.gz")


def test_no_oversized_file_in_docs_dev_data():
    big = {
        str(p.relative_to(REPO)): p.stat().st_size
        for p in _data_files()
        if p.stat().st_size > MAX_FILE_BYTES
    }
    assert not big, f"files over {MAX_FILE_BYTES} bytes in {DATA}: {big}"


def test_no_raw_solver_log_in_docs_dev_data():
    assert _is_log(Path("run.log")) and _is_log(Path("run.log.gz"))
    logs = [p for p in _data_files() if _is_log(p)]
    big = {
        str(p.relative_to(REPO)): p.stat().st_size for p in logs if p.stat().st_size > MAX_LOG_BYTES
    }
    assert not big, (
        f"raw solver logs over {MAX_LOG_BYTES} bytes in {DATA}: {big}. Keep the trace out of "
        "the repo; commit the .jsonl/summary it supports, or a tail of the cited lines."
    )


def test_scratchpad_and_panel_results_are_not_tracked():
    """``.gitignore`` covers both, but 97 ignored files had been added with ``git add -f``."""
    files = _tracked_files("scratchpad", "discopt_benchmarks/results")
    fixture = REPO / "discopt_benchmarks/results/issue1526"  # read by test_1526 and test_2395
    assert fixture / "pounce_gate1_smoke_v2.json" in files, "the probe listed nothing"
    extra = [
        str(p.relative_to(REPO))
        for p in files
        if fixture not in p.parents and p.suffix != ".md"  # written notes, not run data
    ]
    assert not extra, f"run data belongs in the PR or the plan doc, not in the repo: {extra[:20]}"
