"""Tests for zen_core_libs.resource.governor and :8800 VRAM wiring.

CRITICAL ISOLATION:
Every test redirects ``zen_core_libs.resource.governor._PRIORITY_FLAG`` and
``_STATE_FILE`` to ``tmp_path`` so live ``~/.zen_llm/`` files used by ``:8800``
and ``MARKET_AI`` are NEVER mutated.
"""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import comparator_backend as cb
import skill_trainer as st


@pytest.fixture(autouse=True)
def isolated_governor_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect governor flag/state files to tmp_path and reset cached governor state."""
    import zen_core_libs.resource.governor as gov_mod

    flag_file = tmp_path / "priority_active"
    state_file = tmp_path / "governor_state.json"
    monkeypatch.setattr(gov_mod, "_PRIORITY_FLAG", flag_file)
    monkeypatch.setattr(gov_mod, "_STATE_FILE", state_file)
    gov = gov_mod.get_governor()
    gov._cached_state = {}
    gov._cache_time = 0.0
    # Default to an unreachable local port so tests don't depend on live :8800
    monkeypatch.setenv("ZEN_LLM_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(st, "DEFAULT_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("ZEN_TESTBED_IGNORE_GOVERNOR", raising=False)
    monkeypatch.delenv("ZEN_TESTBED_STRICT_GOVERNOR", raising=False)
    monkeypatch.delenv("LLM_N_GPU_LAYERS", raising=False)
    yield {"gov_mod": gov_mod, "flag_file": flag_file, "state_file": state_file}
    gov._cached_state = {}
    gov._cache_time = 0.0


@pytest.fixture
def mock_8800_server():
    """Spin up a lightweight fake :8800 /zen/health + /zen/status HTTP server."""
    state = {
        "health": {"status": "ok"},
        "status": {
            "governor": {"inflight_total": 0},
            "resource_governor": {
                "priority": {"active": False, "app": None},
                "system": {"pressure_level": "normal"},
                "memory_layout": {"max_workers": 3, "trim_recommended": False},
            },
        },
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/zen/health":
                body = json.dumps(state["health"]).encode("utf-8")
            elif self.path == "/zen/status":
                body = json.dumps(state["status"]).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield url, state
    srv.shutdown()
    srv.server_close()


def _install_fake_llama(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    built: list[dict] = []

    class FakeLlama:
        def __init__(self, **kw):
            built.append(kw)

        def create_chat_completion(self, **kw):
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"completion_tokens": 1, "prompt_tokens": 1},
            }

    fake = types.SimpleNamespace(Llama=FakeLlama)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    cb._evict_model_cache()
    return built


class TestGovernorYieldAndBypass:
    def test_yields_when_priority_flag_active_for_market_ai(
        self, isolated_governor_files, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        gov_mod = isolated_governor_files["gov_mod"]
        assert gov_mod.claim_priority(app="market_ai", duration_s=60.0, reason="live_trading")
        gov_mod.get_governor()._cache_time = 0.0

        gate = st.check_governor_gate(app="llm_testbed")
        assert gate["should_yield"] is True
        assert "market_ai" in gate["reason"]

        # Heavy VRAM load in comparator_backend refuses when priority is active
        model_path = tmp_path / "m.gguf"
        model_path.write_bytes(b"x")
        _install_fake_llama(monkeypatch)
        monkeypatch.setenv("LLM_N_GPU_LAYERS", "33")
        with pytest.raises(cb.GovernorYieldError):
            cb._get_or_load_model(str(model_path), 512)

        # Heavy training in skill_trainer refuses when priority is active
        with pytest.raises(st.GovernorYieldError):
            with st.governor_lease(app="llm_testbed"):
                pass

    def test_yields_when_8800_vram_busy(
        self, mock_8800_server, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        url, state = mock_8800_server
        state["health"] = {"status": "ok", "vram_busy": True, "vram_free_mb": 512}
        state["status"]["governor"] = {"inflight_total": 2}
        monkeypatch.setenv("ZEN_LLM_SERVICE_URL", url)
        monkeypatch.setattr(st, "DEFAULT_SERVICE_URL", url)

        gate = st.check_governor_gate(app="llm_testbed", service_url=url)
        assert gate["should_yield"] is True
        assert "service_vram_busy" in gate["reason"]
        assert gate["service_health"]["reachable"] is True

        model_path = tmp_path / "busy.gguf"
        model_path.write_bytes(b"x")
        _install_fake_llama(monkeypatch)
        monkeypatch.setenv("LLM_N_GPU_LAYERS", "-1")
        with pytest.raises(cb.GovernorYieldError):
            cb._get_or_load_model(str(model_path), 512)

    def test_cpu_fallback_caps_threads_and_disables_gpu_when_yielding(
        self, isolated_governor_files, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        gov_mod = isolated_governor_files["gov_mod"]
        gov_mod.claim_priority(app="market_ai", duration_s=60.0, reason="live_trading")
        gov_mod.get_governor()._cache_time = 0.0

        built = _install_fake_llama(monkeypatch)
        model_path = tmp_path / "cpu.gguf"
        model_path.write_bytes(b"x")
        monkeypatch.setenv("LLM_N_GPU_LAYERS", "0")
        cb._get_or_load_model(str(model_path), 512, n_threads_override=12)
        assert built[0]["n_gpu_layers"] == 0
        assert built[0]["flash_attn"] is False
        assert built[0]["n_threads"] <= 2

    def test_ignore_governor_env_bypasses_yield(
        self,
        isolated_governor_files,
        mock_8800_server,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        gov_mod = isolated_governor_files["gov_mod"]
        gov_mod.claim_priority(app="market_ai", duration_s=60.0, reason="live_trading")
        gov_mod.get_governor()._cache_time = 0.0

        url, state = mock_8800_server
        state["health"] = {"status": "ok", "vram_busy": True}
        monkeypatch.setenv("ZEN_LLM_SERVICE_URL", url)
        monkeypatch.setattr(st, "DEFAULT_SERVICE_URL", url)
        monkeypatch.setenv("ZEN_TESTBED_IGNORE_GOVERNOR", "1")
        monkeypatch.setenv("LLM_N_GPU_LAYERS", "33")

        gate = st.check_governor_gate(app="llm_testbed", service_url=url)
        assert gate["should_yield"] is False
        assert gate["ignored"] is True

        built = _install_fake_llama(monkeypatch)
        model_path = tmp_path / "override.gguf"
        model_path.write_bytes(b"x")
        cb._get_or_load_model(str(model_path), 512)
        assert built[0]["n_gpu_layers"] == 33

    def test_unreachable_8800_and_mocked_governor_fallback_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Unreachable :8800 must fall back cleanly without raising
        health = st.probe_service_health("http://127.0.0.1:9", timeout_s=0.1)
        assert health["reachable"] is False
        assert health["busy"] is False

        # Mocked / broken governor module must also fall back cleanly
        monkeypatch.setitem(sys.modules, "zen_core_libs.resource.governor", types.SimpleNamespace())
        gate = st.check_governor_gate(app="llm_testbed", service_url="http://127.0.0.1:9")
        assert gate["should_yield"] is False
        assert "governor_fallback" in gate["governor_reason"]


class TestClaimReleaseLifecycle:
    def test_governor_lease_claims_and_releases_on_exception(self, isolated_governor_files):
        gov_mod = isolated_governor_files["gov_mod"]
        flag_file = isolated_governor_files["flag_file"]
        state_file = isolated_governor_files["state_file"]

        with pytest.raises(RuntimeError, match="boom"):
            with st.governor_lease(app="llm_testbed", reason="unit_test_train"):
                active, app, _ = gov_mod.is_priority_active()
                assert active is True
                assert app == "llm_testbed"
                assert flag_file.exists()
                assert state_file.exists()
                raise RuntimeError("boom")

        gov_mod.get_governor()._cache_time = 0.0
        active_after, _, _ = gov_mod.is_priority_active()
        assert active_after is False
        assert not flag_file.exists()

    def test_comparator_governor_slot_claims_and_releases_in_try_finally(
        self, isolated_governor_files, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        gov_mod = isolated_governor_files["gov_mod"]
        flag_file = isolated_governor_files["flag_file"]

        observed_during = []

        def fake_infer(path, *a):
            active, app, _ = gov_mod.is_priority_active()
            observed_during.append((active, app, flag_file.exists()))
            return cb._model_result(path, response="ok")

        monkeypatch.setattr(cb, "_infer_one", fake_infer)
        m1 = tmp_path / "a.gguf"
        m1.write_bytes(b"x")
        results = cb._run_models_parallel("hi", "", [str(m1)], {"n_ctx": 512})
        assert len(results) == 1
        assert observed_during == [(True, "llm_testbed", True)]

        gov_mod.get_governor()._cache_time = 0.0
        active_after, _, _ = gov_mod.is_priority_active()
        assert active_after is False
        assert not flag_file.exists()
