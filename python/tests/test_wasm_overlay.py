"""The tools behind the ``Browser Python`` workflow (#2889).

That workflow puts a PR's ``python/discopt`` into the committed browser wheel and
solves the page's examples under real Pyodide. The solving needs node and runs
there; what is checked here is what decides whether its answer can be believed:
the wheel really holds the PR's Python, and a stale compiled extension is told
apart from a browser bug in both directions.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import discopt
import numpy as np
import pytest
import yaml
from discopt import _rust

pytestmark = pytest.mark.smoke

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "crates" / "discopt-wasm" / "tests"
WHEELS = REPO / "crates" / "discopt-wasm" / "web" / "wheels"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


overlay_wheel = _load("overlay_wheel")
rust_api_check = _load("rust_api_check")


def test_overlaid_wheel_holds_this_trees_python(tmp_path: Path) -> None:
    src = WHEELS / json.loads((WHEELS / "discopt-wheel.json").read_text())["wheel"]
    pysrc = tmp_path / "python"
    pkg = pysrc / "discopt"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "__init__.py").write_text("MARKER = 'from the tree'\n")
    (pkg / "brand_new.py").write_text("x = 1\n")
    # Build products of the desktop install must not replace or join the wheel's.
    (pkg / "_rust.abi3.so").write_bytes(b"desktop binary")
    (pkg / "__pycache__" / "solver.cpython-312.pyc").write_bytes(b"stale")

    dst = tmp_path / src.name
    counts = overlay_wheel.overlay(src, dst, pysrc)
    assert (counts["modules"], counts["changed"], counts["added"]) == (2, 1, 1)
    assert counts["removed"] > 400  # every other module, solver.py included

    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst) as b:
        in_package = {n for n in b.namelist() if n.startswith("discopt/")}
        assert in_package == {
            "discopt/__init__.py",
            "discopt/brand_new.py",
            "discopt/_rust.abi3.so",
        }
        assert b.read("discopt/__init__.py") == b"MARKER = 'from the tree'\n"
        assert b.read("discopt/_rust.abi3.so") == a.read("discopt/_rust.abi3.so")
        # RECORD is regenerated: every member listed, with its new hash.
        record = next(n for n in b.namelist() if n.endswith("/RECORD"))
        rows = [r.rsplit(",", 2) for r in b.read(record).decode().splitlines()]
        assert {r[0] for r in rows} == set(b.namelist())
        for name, digest, _size in rows:
            if name != record:
                want = base64.urlsafe_b64encode(hashlib.sha256(b.read(name)).digest())
                assert digest == "sha256=" + want.rstrip(b"=").decode(), name


def test_overlay_refuses_to_replace_nothing(tmp_path: Path) -> None:
    src = WHEELS / json.loads((WHEELS / "discopt-wheel.json").read_text())["wheel"]
    with pytest.raises(SystemExit, match="no discopt package"):
        overlay_wheel.overlay(src, tmp_path / "out.whl", tmp_path)


def test_rust_changes_since_the_wheels_release(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        ident = [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
        ]
        subprocess.run(["git", "-C", str(tmp_path), *ident, *args], check=True, capture_output=True)

    lib = tmp_path / "crates" / "discopt-core" / "lib.rs"
    lib.parent.mkdir(parents=True)
    lib.write_text("// 1\n")
    git("init")
    git("add", ".")
    git("commit", "-m", "release")
    git("tag", "--no-sign", "v1.0.0")
    assert overlay_wheel.rust_changes("v1.0.0", tmp_path) == []
    lib.write_text("// 2\n")
    git("commit", "-am", "rust")
    assert overlay_wheel.rust_changes("v1.0.0", tmp_path) == ["crates/discopt-core/lib.rs"]
    # Whose staleness it is: this change touched the Rust, the next one does not.
    assert overlay_wheel.stale_is_fatal("HEAD^1", tmp_path) is True
    (tmp_path / "solver.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-m", "python only")
    assert overlay_wheel.stale_is_fatal("HEAD^1", tmp_path) is False
    assert overlay_wheel.stale_is_fatal(None, tmp_path) is True  # not a PR
    with pytest.raises(subprocess.CalledProcessError):
        overlay_wheel.stale_is_fatal("no-such-rev", tmp_path)
    # Unknown is not "nothing changed".
    assert overlay_wheel.rust_changes("v9.9.9", tmp_path) is None


def test_api_check_is_clean_on_a_matching_extension() -> None:
    """Python and extension are the same tree here, so any report is a false one."""
    checked, problems = rust_api_check.mismatches(Path(discopt.__file__).parent, _rust)
    assert problems == [], (
        "python/discopt uses something this extension does not have; if the Rust "
        "changed, rebuild it (maturin develop --release)"
    )
    assert checked > 100, checked  # 173 on 2026-12-24


def test_api_check_reports_each_way_of_reaching_the_extension(tmp_path: Path) -> None:
    pkg = tmp_path / "discopt"
    pkg.mkdir()
    (pkg / "m.py").write_text(
        "import discopt._rust as r\n"
        "import discopt._rust\n"
        "from discopt import _rust\n"
        "from discopt._rust import PyTreeManager as T, gone_import\n"
        "r.gone_alias\n"
        "discopt._rust.gone_dotted\n"
        "_rust.gone_attr()\n"
        "T(brand_new=1)\n"
        "T(*a, brand_new_starred=1)\n"
        "T(*a, **k)\n"
        "other._rust.fine\n"
    )
    checked, problems = rust_api_check.mismatches(pkg, _rust)
    text = "\n".join(problems)
    wanted = ["gone_import", "gone_alias", "gone_dotted", "gone_attr"]
    wanted += [":8: PyTreeManager()", ":9: PyTreeManager()"]
    for w in wanted:
        assert w in text, (w, problems)
    assert len(problems) == len(wanted), problems
    assert checked > len(wanted)


def _raised(fn) -> BaseException:
    try:
        fn()
    except Exception as exc:
        return exc
    raise AssertionError("did not raise")


def _tree() -> object:
    return _rust.PyTreeManager(1, [0.0], [1.0], [0], [1], "best_first")


def _wrapped_missing_method() -> None:
    try:
        _tree().no_such_method()
    except AttributeError as exc:
        raise RuntimeError("solve failed") from exc


def _missing_name() -> None:
    from discopt._rust import no_such_name  # noqa: F401


@pytest.mark.parametrize(
    "fn",
    [
        _missing_name,
        lambda: _rust.no_such_name,
        lambda: _tree().no_such_method(),
        lambda: _rust.PyTreeManager(brand_new=1),
        lambda: _rust.solve_lp_warm_csc_py(),
        lambda: _tree().initialize(1, 2, 3),
        _wrapped_missing_method,
    ],
    ids=["name", "attr", "method", "ctor-kwarg", "missing-args", "extra-args", "chained"],
)
def test_stale_extension_errors_are_recognized(fn) -> None:
    exc = _raised(fn)
    assert rust_api_check.stale_reason(exc, _rust), repr(exc)


def _python_kwarg() -> None:
    def helper() -> None: ...

    helper(brand_new=1)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "fn",
    [
        # #2706 as wasm32 raises it.
        lambda: np.arange(2, dtype=np.int64).astype(np.int32, casting="safe"),
        lambda: __import__("highspy_is_not_here"),
        lambda: np.no_such_attribute,
        _python_kwarg,
    ],
    ids=["int64-cast", "import", "attr", "python-kwarg"],
)
def test_browser_bugs_are_not_blamed_on_the_extension(fn) -> None:
    exc = _raised(fn)
    assert rust_api_check.stale_reason(exc, _rust) is None, repr(exc)


def test_workflow_runs_on_a_python_only_pr() -> None:
    wf = yaml.safe_load((REPO / ".github" / "workflows" / "wasm-overlay.yml").read_text())
    paths = wf[True]["pull_request"]["paths"]  # YAML 1.1 reads the key `on` as True
    assert "python/discopt/**" in paths
    runs = "\n".join(s.get("run", "") for s in wf["jobs"]["overlay-examples"]["steps"])
    assert "overlay_wheel.py" in runs and "examples_in_pyodide.mjs" in runs
