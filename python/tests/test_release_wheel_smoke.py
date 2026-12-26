"""The release workflow's wheel smoke script agrees with the shipped LP/MILP defaults.

``.github/scripts/wheel_smoke.py`` gates the PyPI upload in ``release.yml``, which runs
only on a tag push. When #2868 made the Rust engine the default, the script still expected
the HiGHS route under ``DISCOPT_LP_ENGINE=auto``, and nothing noticed until the v0.18.0 tag:
all five wheel-smoke jobs failed on correct wheels and the publish was skipped (release run
51556579378). Running both arms here moves that check from release time to every PR.

The script refuses a ``discopt`` imported from under its own repository root (it must test
the installed wheel), so it runs from a copy in ``tmp_path``: the guard is relative to the
script's location and stays active, while ``discopt`` resolves to whatever is installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "wheel_smoke.py"

# Run the script with highspy made unimportable, as in an install without it.
_NO_HIGHS_RUNNER = """
import runpy, sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "highspy" or name.startswith("highspy."):
            raise ImportError("highspy blocked: the --no-highs arm")
sys.meta_path.insert(0, _Block())
script = sys.argv[1]
sys.argv = [script, "--no-highs"]
runpy.run_path(script, run_name="__main__")
"""


def _copy_script(tmp_path: Path) -> Path:
    dst = tmp_path / ".github" / "scripts" / "wheel_smoke.py"
    dst.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, dst)
    return dst


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_LP")}
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=240
    )


@pytest.mark.requires_highs
@pytest.mark.requires_rust_solver
def test_highs_arm_passes_on_the_shipped_defaults(tmp_path):
    script = _copy_script(tmp_path)
    proc = _run([str(script), "--highs"], tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # The default routes and the opt-in routes were each checked, not skipped.
    assert "ok LP: objective 12.0, route 'rust-lp" in proc.stdout
    assert "ok MILP: objective 13.0, route 'rust-linear" in proc.stdout
    assert "route 'highs-lp" in proc.stdout
    assert "route 'highs-milp" in proc.stdout
    assert "wheel smoke (--highs): 6 of 6 checks passed" in proc.stdout


@pytest.mark.requires_rust_solver
def test_no_highs_arm_passes_without_highspy(tmp_path):
    script = _copy_script(tmp_path)
    runner = tmp_path / "no_highs_runner.py"
    runner.write_text(_NO_HIGHS_RUNNER)
    proc = _run([str(runner), str(script)], tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "highspy not installed" in proc.stdout
    assert "wheel smoke (--no-highs): 4 of 4 checks passed" in proc.stdout


def test_the_checkout_guard_still_fires():
    # Run in place, the script must refuse the checkout's discopt: the guard the copies
    # above rely on is real, so their passing results test an import, not a skipped check.
    import discopt

    repo = SCRIPT.parents[2]
    if not Path(discopt.__file__).resolve().is_relative_to(repo):
        pytest.skip("discopt is installed outside this checkout; the guard has nothing to refuse")
    proc = _run([str(SCRIPT), "--no-highs"], SCRIPT.parent)
    assert proc.returncode != 0
    assert "imported discopt from the checkout" in proc.stdout + proc.stderr
