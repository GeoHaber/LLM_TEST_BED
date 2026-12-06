"""The suite never runs a real `pip install`: the install endpoint's tests
used to start pip in the test venv on every run (a llama.cpp source build
that outlived pytest)."""

from conftest import wait_until

import comparator_backend as cb


def _install(cmd: str) -> dict:
    job = "nopip-test"
    with cb._install_lock:
        cb._install_jobs[job] = {"state": "starting"}
    cb._run_install(job, cmd)
    return cb._install_jobs[job]


def test_pip_install_is_stubbed_in_the_suite():
    job = _install("pip install llama-cpp-python --no-such-flag-xyz")
    assert job["state"] == "done"
    assert "[test pip stub]" in job["log"]


def test_other_subprocesses_still_run_for_real():
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", "print(41 + 1)"], capture_output=True, text=True)
    assert out.stdout.strip() == "42"


def test_wait_until_fails_loudly():
    import pytest

    with pytest.raises(AssertionError, match="never happened"):
        wait_until(lambda: False, timeout=0.05, what="never happened")
