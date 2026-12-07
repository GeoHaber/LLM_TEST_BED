"""Pytest fixtures for Swarm integration tests."""

import io
import os
import subprocess
import sys
import tempfile
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# The suite never writes the app's own stores (zeneval.db and zen_results.db are tracked in git).
# zen_eval reads ZENEVAL_DB and comparator_backend reads ZEN_RESULTS_DB at import,
# so both must precede the backend import.
SUITE_STORE = tempfile.mkdtemp(prefix="llm_testbed_suite_")
os.environ["ZENEVAL_DB"] = os.path.join(SUITE_STORE, "zeneval.db")
os.environ["ZEN_RESULTS_DB"] = os.path.join(SUITE_STORE, "zen_results.db")

# The install endpoint runs `pip install …` with this interpreter. Under test it
# gets a stand-in process, so the real worker code runs but pip never does.
_REAL_POPEN = subprocess.Popen


class _PipStub:
    def __init__(self, args):
        self.args = args
        self.stdout = io.StringIO("[test pip stub] would run: " + " ".join(map(str, args)) + "\n")
        # "--test-stub-exit=N" lets a test drive pip's failure path
        codes = [a.split("=", 1)[1] for a in args if a.startswith("--test-stub-exit=")]
        self.returncode = int(codes[0]) if codes else 0

    def wait(self, timeout=None):
        return self.returncode


class _PopenWithoutPip(_REAL_POPEN):  # a subclass: other code subclasses Popen too
    def __new__(cls, args, *a, **kw):
        argv = [str(x) for x in args] if isinstance(args, (list, tuple)) else str(args).split()
        if "pip" in argv and "install" in argv:
            return _PipStub(argv)  # not a Popen, so __init__ is skipped
        return super().__new__(cls)


subprocess.Popen = _PopenWithoutPip  # type: ignore[misc]


def wait_until(predicate, timeout: float = 10.0, what: str = "condition", interval: float = 0.02):
    """Poll *predicate* until it returns something truthy; fail loudly at *timeout*."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"{what} within {timeout}s")
        time.sleep(interval)


def wait_for_job(get, path: str) -> dict:
    """Poll a job-status endpoint until the job is done or failed; return its body."""

    def finished():
        body = get(path)[2]
        return body if body.get("state") in ("done", "error") else None

    return wait_until(finished, what=f"{path} finished")


from zen_core_libs.llm import gguf_utils  # noqa: E402

# The GGUF header cache defaults to ~/.zen_core_libs, which other apps share.
gguf_utils._GGUF_META_CACHE_PATH = os.path.join(SUITE_STORE, "gguf_meta_cache.json")

import comparator_backend as cb  # noqa: E402
import zen_eval  # noqa: E402

cb._DB_PATH = os.path.join(SUITE_STORE, "zen_results.db")

# Model scans fill the GGUF header cache in a background thread. Under test they
# don't: the scans see the real model folders (8-15 s per multi-GB header), and a
# reader still holding a test's temp model file blocks its deletion on Windows.
# tests/test_gguf_header_cache.py drives the fill and the starter directly.
START_GGUF_FILL = cb._start_gguf_fill
cb._start_gguf_fill = lambda paths: None
cb._db_init()
zen_eval.init_db()

# One backend for every HTTP test, on a free port. The socket listens as soon as
# the server is built, so requests queue until serve_forever picks them up:
# nothing to poll, and no two files racing for the same fixed port.
import threading  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402

_SUITE_SERVER = ThreadingHTTPServer(("127.0.0.1", 0), cb.ComparatorHandler)
threading.Thread(target=_SUITE_SERVER.serve_forever, daemon=True).start()
SUITE_PORT = _SUITE_SERVER.server_address[1]
SUITE_URL = f"http://127.0.0.1:{SUITE_PORT}"


@pytest.fixture
def model_dirs() -> list[str]:
    """Default model directories used by pytest for integration tests."""
    return ["C:\\AI\\Models", "C:\\Users\\Public\\AI\\Models"]


@pytest.fixture(autouse=True)
def reset_global_rate_limiter():
    """Keep the backend's process-global limiter from leaking across tests."""
    with cb._rate_limiter._lock:
        cb._rate_limiter._hits.clear()
    yield
    with cb._rate_limiter._lock:
        cb._rate_limiter._hits.clear()
