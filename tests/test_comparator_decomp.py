"""Black-box acceptance tests for decomposed comparator_backend (M5)."""

from __future__ import annotations

from pathlib import Path

import pytest
from zen_core_libs.common.models_root import models_root

import comparator_backend as cb

EXPECTED_REEXPORTS = (
    "ThreadingHTTPServer",
    "scan_gguf_models",
    "get_gpu_info",
    "recommend_llama_build",
    "get_system_info",
    "get_system_info_cached",
    "get_llama_cpp_info",
    "db_save_result",
    "db_get_results",
    "db_get_elo",
    "db_update_elo",
    "db_clear_elo",
    "extract_judge_scores",
    "validate_download_url",
    "_RateLimiter",
    "_is_safe_model_path",
    "_is_safe_download_dest",
    "_sanitize_download_filename",
    "_allowed_pip_argv",
    "_run_models_parallel",
    "ComparatorHandler",
    "run_server",
    "_kill_zombies_on_port",
)


def test_comparator_backend_reexports_complete():
    for sym in EXPECTED_REEXPORTS:
        assert sym in cb.__all__, f"{sym} missing from comparator_backend.__all__"
        assert hasattr(cb, sym), f"{sym} missing from comparator_backend"


def test_scan_gguf_models_defaults_to_models_root_ssot(tmp_path: Path, monkeypatch):
    assert cb.default_models_root() == Path(models_root())

    # Redirect SSOT default_models_root to an isolated tmp_path so scan_gguf_models()
    # default fallback is exercised deterministically without touching C:\AI\Models.
    from comparator import models_discovery

    monkeypatch.setattr(models_discovery, "default_models_root", lambda: tmp_path)
    # Create one partial (<50MB) file and one mmproj file — both must be filtered out.
    (tmp_path / "partial.gguf").write_bytes(b"GGUF" * 10)
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"0" * (51 * 1024 * 1024))
    assert cb.scan_gguf_models() == []


def test_sqlite_results_and_elo_roundtrip_on_tmp_path(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "results_test.db"
    monkeypatch.setattr(cb, "_DB_PATH", str(db_file))
    cb._db_init()

    responses = [
        {"model": "alpha.gguf", "response": "hi", "judge_score": 9.0},
        {"model": "beta.gguf", "response": "ok", "judge_score": 4.0},
    ]
    rid = cb.db_save_result("2+2?", "judge.gguf", responses, ts=1700000000.0)
    assert rid > 0

    rows = cb.db_get_results(limit=10)
    assert len(rows) == 1
    assert rows[0]["prompt"] == "2+2?"
    assert rows[0]["judge_model"] == "judge.gguf"
    assert len(rows[0]["payload"]["responses"]) == 2

    cb.db_update_elo(responses)
    elo = cb.db_get_elo()
    assert [row["model"] for row in elo] == ["alpha.gguf", "beta.gguf"]
    assert elo[0]["rating"] > 1500.0
    assert elo[0]["wins"] == 1
    assert elo[1]["rating"] < 1500.0
    assert elo[1]["losses"] == 1

    cb.db_clear_elo()
    assert cb.db_get_elo() == []


@pytest.mark.parametrize(
    ("raw", "expected_overall"),
    [
        ('{"overall": 8.5, "accuracy": 9}', 8.5),
        ('```json\n{"overall": 7, "safety": "safe"}\n```', 7.0),
        ('{"evaluation": {"overall": 6, "reasoning": 7}}', 6.0),
        ("Overall: 9/10\nAccuracy: 8/10", 9.0),
        ("completely unrelated gibberish", 0),
    ],
)
def test_extract_judge_scores_formats(raw: str, expected_overall: float):
    scores = cb.extract_judge_scores(raw)
    assert scores["overall"] == pytest.approx(expected_overall)


def test_rate_limiter_sliding_window():
    now = [100.0]
    limiter = cb._RateLimiter(max_requests=2, window_sec=10.0, clock=lambda: now[0])

    assert limiter.remaining("127.0.0.1") == 2
    assert limiter.allow("127.0.0.1") is True
    assert limiter.allow("127.0.0.1") is True
    assert limiter.remaining("127.0.0.1") == 0
    assert limiter.allow("127.0.0.1") is False

    # Advance past window expiry.
    now[0] += 10.5
    assert limiter.remaining("127.0.0.1") == 2
    assert limiter.allow("127.0.0.1") is True


def test_download_dest_and_url_ssrf_guards(tmp_path: Path):
    allowed_dir = tmp_path / "models"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    assert cb._is_safe_download_dest(str(allowed_dir / "sub"), [str(allowed_dir)]) is True
    assert cb._is_safe_download_dest(str(outside_dir), [str(allowed_dir)]) is False
    assert cb._is_safe_download_dest("", [str(allowed_dir)]) is False
    assert cb._is_safe_download_dest(str(allowed_dir) + "\x00evil", [str(allowed_dir)]) is False

    assert cb.validate_download_url("https://huggingface.co/owner/repo/resolve/main/m.gguf") is True
    assert cb.validate_download_url("http://huggingface.co/owner/repo/m.gguf") is False
    assert cb.validate_download_url("https://localhost/m.gguf") is False
    assert cb.validate_download_url("https://127.0.0.1/m.gguf") is False
    assert cb.validate_download_url("https://192.168.1.50/m.gguf") is False
    assert cb.validate_download_url("https://evil.example.com/m.gguf") is False
