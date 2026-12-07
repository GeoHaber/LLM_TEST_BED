"""Wave 1 & Wave 2 hardening tests for LLM_TestBed.

Covers:
  - POST /__download-model dest path confinement & URL/repo filename sanitization
  - Bounded job dictionaries (_download_jobs / _install_jobs) with TTL + max-size eviction
  - SQLite WAL mode + isolated DB operations on comparator_backend
  - Smoke/unit tests for benchmark_14_models.py, stress_test_parallel.py, _patch_catalog.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from conftest import SUITE_URL, wait_for_job

import _patch_catalog
import benchmark_14_models as b14
import comparator_backend as cb
import stress_test_parallel as stp


def _post(path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        SUITE_URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:8123"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # nosec B310
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _get(path: str) -> tuple[int, dict, dict]:
    req = urllib.request.Request(SUITE_URL + path)
    with urllib.request.urlopen(req, timeout=10) as resp:  # nosec B310
        return resp.status, dict(resp.headers), json.loads(resp.read() or b"{}")


# ─── 1. Download dest confinement & URL filename sanitization ────────────────


class TestDownloadPathConfinement:
    def test_rejects_dest_outside_model_dirs(self, tmp_path, monkeypatch):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        outside = tmp_path / "outside"
        monkeypatch.setattr(cb.ComparatorHandler, "model_dirs", [str(allowed)])

        before = set(cb._download_jobs)
        status, body = _post(
            "/__download-model",
            {"model": "bartowski/Llama-3.2-1B-Instruct-GGUF/m.gguf", "dest": str(outside)},
        )
        assert status == 403
        assert body.get("ok") is False
        assert not outside.exists()
        assert set(cb._download_jobs) == before

    def test_rejects_dotdot_escape_from_model_dir(self, tmp_path, monkeypatch):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        escaped = str(allowed / ".." / "escaped_dir")
        monkeypatch.setattr(cb.ComparatorHandler, "model_dirs", [str(allowed)])

        status, body = _post(
            "/__download-model",
            {"model": "bartowski/Llama-3.2-1B-Instruct-GGUF/m.gguf", "dest": escaped},
        )
        assert status == 403
        assert not (tmp_path / "escaped_dir").exists()

    def test_rejects_non_string_dest_with_400(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cb.ComparatorHandler, "model_dirs", [str(tmp_path)])
        status, body = _post(
            "/__download-model",
            {"model": "bartowski/repo/m.gguf", "dest": ["not", "a", "path"]},
        )
        assert status == 400
        assert body.get("ok") is False

    def test_allows_subdirectory_inside_model_dirs(self, tmp_path, monkeypatch):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        sub = allowed / "gemma"
        monkeypatch.setattr(cb.ComparatorHandler, "model_dirs", [str(allowed)])

        status, body = _post(
            "/__download-model",
            {"model": "https://localhost/evil.gguf", "dest": str(sub)},
        )
        assert status == 200
        job = wait_for_job(_get, f"/__download-status?job={body['job_id']}")
        assert job["state"] == "error"

    def test_run_download_strips_query_and_fragment_from_url(self, tmp_path, monkeypatch):
        recorded: dict[str, str] = {}

        def fake_urlretrieve(url, out_path, reporthook=None):
            recorded["url"] = url
            recorded["out_path"] = out_path
            Path(out_path).write_bytes(b"gguf")
            return out_path, None

        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(
                hf_hub_download=lambda **kw: "", snapshot_download=lambda **kw: ""
            ),
        )
        monkeypatch.setattr(urllib.request, "urlretrieve", fake_urlretrieve)

        jid = "qstrip-1"
        with cb._download_lock:
            cb._record_job(cb._download_jobs, jid, {"state": "starting"})
        cb._run_download(
            jid,
            "https://huggingface.co/user/repo/resolve/main/model.gguf?download=true#frag",
            str(tmp_path),
        )
        assert cb._download_jobs[jid]["state"] == "done"
        assert Path(recorded["out_path"]).name == "model.gguf"
        assert Path(recorded["out_path"]).resolve().is_relative_to(tmp_path.resolve())

    @pytest.mark.parametrize(
        "bad_url",
        [
            "https://huggingface.co/",
            "https://huggingface.co/user/repo/..",
            "https://huggingface.co/user/repo/.",
            "https://huggingface.co/user/repo/..%5Cevil.gguf",
            "https://huggingface.co/user/repo/a%2Fb.gguf",
            "https://huggingface.co/user/repo/bad%00name.gguf",
        ],
    )
    def test_run_download_rejects_malicious_url_filenames(self, tmp_path, monkeypatch, bad_url):
        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(
                hf_hub_download=lambda **kw: "", snapshot_download=lambda **kw: ""
            ),
        )
        called = []
        monkeypatch.setattr(urllib.request, "urlretrieve", lambda *a, **kw: called.append(a))

        jid = "bad-url"
        with cb._download_lock:
            cb._record_job(cb._download_jobs, jid, {"state": "starting"})
        cb._run_download(jid, bad_url, str(tmp_path))
        assert cb._download_jobs[jid]["state"] == "error"
        assert not called

    @pytest.mark.parametrize(
        "bad_spec",
        [
            "owner/repo/../../evil.gguf",
            "owner/repo/sub\\evil.gguf",
            "owner/..",
        ],
    )
    def test_run_download_rejects_repo_traversal(self, tmp_path, monkeypatch, bad_spec):
        called = []
        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(
                hf_hub_download=lambda **kw: called.append(kw) or "",
                snapshot_download=lambda **kw: called.append(kw) or "",
            ),
        )
        jid = "bad-repo"
        with cb._download_lock:
            cb._record_job(cb._download_jobs, jid, {"state": "starting"})
        cb._run_download(jid, bad_spec, str(tmp_path))
        assert cb._download_jobs[jid]["state"] == "error"
        assert not called


# ─── 2. Job dict bounds & SQLite WAL + connection cleanup ────────────────────


class TestBoundsAndSQLite:
    def test_job_dict_evicts_past_max_jobs(self):
        jobs: dict[str, dict] = {}
        for i in range(cb._MAX_JOBS + 25):
            cb._record_job(jobs, f"job-{i}", {"state": "done"})
        assert len(jobs) <= cb._MAX_JOBS
        assert "job-0" not in jobs
        assert f"job-{cb._MAX_JOBS + 24}" in jobs

    def test_sqlite_uses_wal_and_roundtrips_cleanly(self, tmp_path, monkeypatch):
        test_db = str(tmp_path / "isolated_results.db")
        monkeypatch.setattr(cb, "_DB_PATH", test_db)
        cb._db_init()
        rid = cb.db_save_result(
            "prompt?", "judge.gguf", [{"model": "a.gguf", "judge_score": 8}], 1.0
        )
        assert rid >= 1
        rows = cb.db_get_results(limit=10)
        assert len(rows) == 1 and rows[0]["prompt"] == "prompt?"

        cb.db_update_elo(
            [
                {"model": "a.gguf", "judge_score": 9},
                {"model": "b.gguf", "judge_score": 4},
            ]
        )
        elo = cb.db_get_elo()
        assert [e["model"] for e in elo] == ["a.gguf", "b.gguf"]
        cb.db_clear_elo()
        assert cb.db_get_elo() == []

        con = sqlite3.connect(test_db)
        try:
            mode = con.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            con.close()
        assert mode.lower() == "wal"


# ─── 3. Root helper scripts unit/smoke coverage ──────────────────────────────


class TestRootScripts:
    def test_benchmark_14_models_selection_and_correctness(self, monkeypatch):
        sample_models = [
            {"name": "mmproj-f16.gguf", "path": "/m/mmproj.gguf", "size_mb": 100},
            {"name": "tiny.gguf", "path": "/m/tiny.gguf", "size_mb": 500},
            {"name": "tiny.gguf", "path": "/m/dup/tiny.gguf", "size_mb": 500},
            {"name": "big.gguf", "path": "/m/big.gguf", "size_mb": 9000},
        ]

        class _FakeResp:
            def __init__(self, payload: dict):
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        real_urlopen_backend = b14._urlopen_backend
        monkeypatch.setattr(
            b14, "_urlopen_backend", lambda req, timeout: _FakeResp({"models": sample_models})
        )
        test_models, judge = b14.get_models()
        assert [m["name"] for m in test_models] == ["tiny.gguf", "big.gguf"]
        assert judge["name"] == "big.gguf"
        assert b14.check_correctness("The answer is 391.", "391") is True
        assert b14.check_correctness("", "391") is False

        with pytest.raises(ValueError, match="Unsupported URL scheme"):
            real_urlopen_backend(urllib.request.Request("file:///etc/passwd"), timeout=1)

    def test_stress_test_parallel_discovery_and_inference(self, tmp_path, monkeypatch):
        (tmp_path / "b-large.gguf").write_bytes(b"0" * 200)
        (tmp_path / "a-small.gguf").write_bytes(b"0" * 50)
        (tmp_path / "mmproj-skip.gguf").write_bytes(b"0" * 10)
        monkeypatch.setattr(stp, "MODEL_DIR", str(tmp_path))

        found = stp.discover_models()
        assert [Path(p).name for _, p in found] == ["a-small.gguf", "b-large.gguf"]
        assert "RAM:" in stp.mem_info()

        class _OkAdapter:
            def chat(self, *a, **kw):
                return "4"

        ok = stp.run_single_inference(_OkAdapter(), str(tmp_path / "a-small.gguf"), 0)
        assert ok["ok"] is True and ok["reply"] == "4"

        class _FailAdapter:
            def chat(self, *a, **kw):
                raise RuntimeError("oom")

        bad = stp.run_single_inference(_FailAdapter(), str(tmp_path / "b-large.gguf"), 1)
        assert bad["ok"] is False and "oom" in bad["error"]

    def test_patch_catalog_is_import_safe_and_patches_copy(self, tmp_path):
        html_copy = tmp_path / "comparator.html"
        html_copy.write_text(
            "<script>\nconst _MODEL_CATALOG = [\n  { id:'old' }\n];\n</script>\n",
            encoding="utf-8",
        )
        rc = _patch_catalog.main(str(html_copy))
        assert rc == 0
        updated = html_copy.read_text(encoding="utf-8")
        assert "llama32-1b" in updated and "{ id:'old' }" not in updated

        bad_html = tmp_path / "missing.html"
        bad_html.write_text("<html></html>", encoding="utf-8")
        assert _patch_catalog.main(str(bad_html)) == 1
