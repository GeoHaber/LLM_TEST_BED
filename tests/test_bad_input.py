"""A malformed number in a request is the client's mistake: answer 400 and say
which field. Before, the handler raised, and the server dropped the connection
without any answer."""

import os

import pytest
from test_skill_lab_routes import _call, _session, base  # noqa: F401 - fixture

import comparator_backend as cb


@pytest.fixture
def chat_model(tmp_path, monkeypatch):
    model = tmp_path / "m-Q4_K_M.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(cb.ComparatorHandler, "model_dirs", [str(tmp_path)])
    return str(model)


CASES = [
    ("GET", "/__prompts?name=n&version=abc", None, "version"),
    ("POST", "/__prompts/alias", {"name": "n", "alias": "a", "version": "v2"}, "version"),
    ("GET", "/__results?limit=-1", None, "limit"),  # SQLite reads LIMIT -1 as no limit
    ("POST", "/__prompts", {"name": "n", "template": "t", "temperature": "nan"}, "temperature"),
    (
        "POST",
        "/__feedback",
        {"judge_name": "j", "prompt": "p", "response": "r", "auto_score": "inf"},
        "auto_score",
    ),
    ("POST", "/__prompts", {"name": "n", "template": "t", "max_tokens": 3.9}, "max_tokens"),
    ("POST", "/__prompts", {"name": "n", "template": "t", "max_tokens": True}, "max_tokens"),
    ("GET", "/__results?limit=abc", None, "limit"),
    ("GET", "/__results?offset=x", None, "offset"),
    ("GET", "/__feedback?limit=many", None, "limit"),
    ("POST", "/__prompts", {"name": "n", "template": "t", "temperature": "hot"}, "temperature"),
    ("POST", "/__prompts", {"name": "n", "template": "t", "max_tokens": None}, "max_tokens"),
    (
        "POST",
        "/__feedback",
        {"judge_name": "j", "prompt": "p", "response": "r", "auto_score": "x"},
        "auto_score",
    ),
    ("POST", "/__feedback/human", {"id": "one", "human_score": 3}, "id"),
    ("POST", "/__feedback/human", {"id": 1, "human_score": "good"}, "human_score"),
]


@pytest.mark.parametrize("method,path,payload,field", CASES)
def test_a_malformed_number_is_a_400_naming_the_field(base, method, path, payload, field):  # noqa: F811
    status, _, body = _call(base, method, path, payload)
    assert status == 400
    assert field in body.decode()


@pytest.mark.parametrize("bad", [{"max_tokens": "lots"}, {"temperature": [1]}])
def test_chat_rejects_malformed_numbers(base, chat_model, bad):  # noqa: F811
    status, _, body = _call(
        base, "POST", "/__chat", {"model_path": chat_model, "messages": [], **bad}
    )
    assert status == 400


@pytest.mark.parametrize("bad", [{"max_rounds": "ten"}, {"patience": {}}])
def test_skill_lab_start_rejects_malformed_numbers(base, bad):  # noqa: F811
    sid = _session(scenarios=[{"id": 1}], evals=[{"id": 1}])
    status, _, body = _call(base, "POST", f"/__skill-lab/start/{sid}", bad)
    assert status == 400


def test_the_suite_never_writes_the_apps_own_stores():
    import zen_eval

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from zen_core_libs.llm import gguf_utils

    # the GGUF header cache lives in the user's home and is shared with other apps
    home_cache = os.path.join(os.path.expanduser("~"), ".zen_core_libs")
    assert not os.path.abspath(gguf_utils._GGUF_META_CACHE_PATH).startswith(home_cache)
    for path in (zen_eval._DB_PATH, cb._DB_PATH):
        assert not os.path.abspath(path).startswith(root), path
