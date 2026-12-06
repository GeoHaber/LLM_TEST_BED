"""Skill Lab HTTP routes: how each one finds its session.

Seven handlers look a session up (five by the id in the path, two by the id in
the body) and answer 404 when it is missing. These tests pin that contract so
the lookup can live in one place.
"""

import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

import pytest

import comparator_backend as cb
import skill_optimizer as so

SKILL = "---\nname: demo\ndescription: d\n---\n# Demo\nSay hi.\n"


@pytest.fixture(scope="module")
def base():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), cb.ComparatorHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _call(base, method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:  # nosec B310 - local test server
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def _session(**fields):
    sid = so.create_skill_session({"SKILL.md": SKILL}, ["SKILL.md"])["session_id"]
    s = so.get_skill_session(sid)
    s.update(fields)
    return sid


PATH_ROUTES = [
    ("GET", "/__skill-lab/status/"),
    ("GET", "/__skill-lab/stream/"),
    ("GET", "/__skill-lab/download/"),
    ("POST", "/__skill-lab/start/"),
    ("POST", "/__skill-lab/stop/"),
]
BODY_ROUTES = ["/__skill-lab/analyze", "/__skill-lab/update-config"]


@pytest.mark.parametrize("method,prefix", PATH_ROUTES)
@pytest.mark.parametrize("sid", ["", "no-such-session"])
def test_path_routes_answer_404_for_a_missing_session(base, method, prefix, sid):
    status, _, body = _call(base, method, prefix + sid, {} if method == "POST" else None)
    assert status == 404
    assert json.loads(body) == {"error": "Session not found"}


@pytest.mark.parametrize("path", BODY_ROUTES)
def test_body_routes_answer_404_for_a_missing_session(base, path):
    status, _, body = _call(base, "POST", path, {"session_id": "no-such-session"})
    assert status == 404
    assert json.loads(body) == {"error": "Session not found"}


def test_status_reports_the_session(base):
    sid = _session(status="configured")
    status, _, body = _call(base, "GET", "/__skill-lab/status/" + sid)
    assert status == 200
    assert json.loads(body) == {
        "status": "configured",
        "experiments": [],
        "error": None,
        "final_result": None,
    }


def test_a_query_string_is_not_part_of_the_session_id(base):
    sid = _session()
    status, _, _ = _call(base, "GET", f"/__skill-lab/status/{sid}?t=1")
    assert status == 200


def test_stop_marks_the_session_stopped(base):
    sid = _session(status="running")
    status, _, body = _call(base, "POST", "/__skill-lab/stop/" + sid, {})
    assert (status, json.loads(body)) == (200, {"status": "stopped"})
    s = so.get_skill_session(sid)
    assert s["stop_requested"] is True and s["status"] == "stopped"


def test_start_refuses_an_unconfigured_session(base):
    sid = _session()
    status, _, body = _call(base, "POST", "/__skill-lab/start/" + sid, {})
    assert status == 400
    assert json.loads(body) == {"error": "Configure scenarios and evals first"}


def test_download_returns_the_skill_as_a_zip(base):
    sid = _session()
    status, ctype, body = _call(base, "GET", "/__skill-lab/download/" + sid)
    assert status == 200
    assert "zip" in ctype
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert z.read("SKILL.md").decode() == SKILL


def test_update_config_saves_scenarios_and_evals(base):
    sid = _session()
    payload = {"session_id": sid, "scenarios": [{"id": 1}], "evals": [{"id": 2}]}
    status, _, body = _call(base, "POST", "/__skill-lab/update-config", payload)
    assert (status, json.loads(body)) == (200, {"status": "ok"})
    s = so.get_skill_session(sid)
    assert (s["scenarios"], s["evals"], s["status"]) == ([{"id": 1}], [{"id": 2}], "configured")
