"""Run_me.bat starts the backend with the project's own Python 3.14 venv.

It used to try a Store python3.13, then `py -3`, then `python`. On this
machine `py -3` is a 3.14 without zen_core_libs or gguf, so the backend
could not start, and which Python ran depended on what else was installed.
"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bat(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def test_the_launcher_uses_the_project_venv():
    src = _bat("Run_me.bat")
    assert 'set "PYEXE=%ROOT%.venv\\Scripts\\python.exe"' in src


def test_the_launcher_never_falls_back_to_another_python():
    src = _bat("Run_me.bat").lower()
    for other in ("py -3", "python3.13", 'set "pyexe=python"', "windowsapps"):
        assert other not in src, other


def test_the_launcher_checks_the_venv_can_run_the_app_before_starting():
    src = _bat("Run_me.bat")
    check = src.index("import zen_core_libs")
    assert check < src.index('start "Backend"')
    assert "MODELS_ROOT" in src
    assert "SWARM_MODELS_DIR" not in src
    assert "gguf" not in src.lower()


def test_the_setup_it_prints_installs_prebuilt_llama_cpp():
    # llama-cpp-python on PyPI is source only; this machine has no C++ compiler
    src = _bat("Run_me.bat")
    assert "--python 3.14" in src
    assert "--only-binary llama-cpp-python" in src
    assert "abetlen.github.io/llama-cpp-python/whl/cpu" in src


def test_no_script_tells_you_to_make_a_312_venv():
    for name in ("Run_me.bat", "Install_llama_cpp.bat"):
        assert not re.search(r"py -3\.1[0-3]\b", _bat(name)), name
