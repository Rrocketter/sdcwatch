"""scripts/run_v030_amd_check.sh finds the clone and checks for pytest before it starts.

The script runs for real in a small fake clone, with a stand-in for Python that
records how it was called. No GPU is used.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NAME = "run_v030_amd_check.sh"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / NAME
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def clone(tmp_path):
    root = tmp_path / "a clone"  # a space in the path must work
    for d in ("sdcwatch", "tests", "benchmarks", "scripts"):
        (root / d).mkdir(parents=True)
    (root / "sdcwatch" / "__init__.py").touch()
    (root / "benchmarks" / "train_overhead.py").touch()
    shutil.copy(SCRIPT, root / "scripts" / NAME)
    return root


@pytest.fixture
def run(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    py = bin_dir / "fakepython"
    py.write_text('#!/bin/sh\necho "$PWD|$*" >> "$CALLS"\n'
                  'case "$*" in *pytest*) exit "$PYTEST_RC";; esac\nexit 0\n')
    py.chmod(0o755)

    def go(script, cwd, python=str(py), pytest_rc=0):
        calls.write_text("")
        env = dict(os.environ, HIP_VISIBLE_DEVICES="0", PYTHON=python, CALLS=str(calls), PYTEST_RC=str(pytest_rc))
        r = subprocess.run(["bash", str(script)], cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
        return r, calls.read_text().splitlines()
    return go


def ran_in(calls, root):
    steps = [c for c in calls if "-m pytest -q" in c or "train_overhead.py" in c]
    return len(steps) == 2 and all(os.path.samefile(c.split("|")[0], root) for c in steps)


def test_runs_from_any_directory(clone, run, tmp_path):
    r, calls = run(clone / "scripts" / NAME, cwd=tmp_path)
    assert r.returncode == 0 and "ALL STEPS PASSED" in r.stdout, r.stdout + r.stderr
    assert ran_in(calls, clone)


def test_a_copy_outside_the_clone_uses_the_clone_it_is_started_in(clone, run, tmp_path):
    copy = shutil.copy(SCRIPT, tmp_path / NAME)
    r, calls = run(copy, cwd=clone / "tests")
    assert r.returncode == 0 and ran_in(calls, clone), r.stdout + r.stderr


def test_a_copy_with_no_clone_stops_at_once(run, tmp_path):
    # issue #3: the script was copied alone, so tests/ and benchmarks/ were missing
    alone = tmp_path / "scratch" / "job"
    alone.mkdir(parents=True)
    r, calls = run(shutil.copy(SCRIPT, alone / NAME), cwd=alone)
    assert r.returncode != 0 and calls == []
    assert "git clone" in r.stderr
    assert not (alone / "results").exists() and not (alone.parent / "results").exists()


def test_stops_at_once_without_pytest_and_keeps_old_results(clone, run, tmp_path):
    old = clone / "results" / "v030_amd_check.txt"
    old.parent.mkdir()
    old.write_text("earlier run")
    r, calls = run(clone / "scripts" / NAME, cwd=tmp_path, pytest_rc=1)
    assert r.returncode != 0 and "pytest" in r.stderr and "pip install" in r.stderr
    assert len(calls) == 1  # only the look for pytest
    assert old.read_text() == "earlier run"


def test_a_relative_python_path_works(clone, run, tmp_path):
    r, calls = run(clone / "scripts" / NAME, cwd=clone, python="../bin/fakepython")
    assert "ALL STEPS PASSED" in r.stdout and ran_in(calls, clone), r.stdout + r.stderr
