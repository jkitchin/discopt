"""``pip install -e discopt_benchmarks`` has to be told what to install.

With no ``[tool.setuptools]`` table setuptools looks for packages itself, finds several
top-level directories and stops: "Multiple top-level packages discovered in a flat-layout".
The documented install (``CLAUDE.md``, ``CUTEstProblem.to_instance_info``) failed that way.
"""

from __future__ import annotations

import tomllib
from fnmatch import fnmatch
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

BENCH = Path(__file__).resolve().parents[2] / "discopt_benchmarks"


def test_every_package_and_module_of_the_harness_is_named():
    conf = tomllib.loads((BENCH / "pyproject.toml").read_text(encoding="utf-8"))
    setuptools = conf["tool"]["setuptools"]
    modules = set(setuptools["py-modules"])
    include = setuptools["packages"]["find"]["include"]

    assert modules == {p.stem for p in BENCH.glob("*.py")}
    packages = {p.parent.name for p in BENCH.glob("*/__init__.py")} - {"tests", "perf"}
    assert {"benchmarks", "utils"} <= packages
    assert not [p for p in packages if not any(fnmatch(p, pattern) for pattern in include)]
    for target in conf["project"]["scripts"].values():
        assert target.split(":")[0] in modules
