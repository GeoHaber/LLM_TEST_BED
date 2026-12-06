"""Pytest fixtures for Swarm integration tests."""

import os
import sys
import tempfile

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# The suite never writes the app's own stores (zeneval.db is tracked in git).
# zen_eval reads ZENEVAL_DB at import, so this must precede the backend import.
SUITE_STORE = tempfile.mkdtemp(prefix="llm_testbed_suite_")
os.environ["ZENEVAL_DB"] = os.path.join(SUITE_STORE, "zeneval.db")

import comparator_backend as cb  # noqa: E402
import zen_eval  # noqa: E402

cb._DB_PATH = os.path.join(SUITE_STORE, "zen_results.db")
cb._db_init()
zen_eval.init_db()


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
