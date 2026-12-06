"""Regressions found while sorting the 169 red tests (2026-12-06)."""

import os

import comparator_backend as cb
import skill_optimizer as so


def _handler(path: str):
    """A ComparatorHandler that records _send_json calls instead of writing a socket."""
    h = cb.ComparatorHandler.__new__(cb.ComparatorHandler)
    h.path = path
    h.sent = []
    h._send_json = lambda code, body: h.sent.append((code, body))
    return h


def test_discover_handler_sends_a_response(monkeypatch):
    # A bad merge left the handler's body after another method's return:
    # the request got no response at all and the client saw a dropped connection.
    monkeypatch.setattr(cb, "_discover_hf_models", lambda q, s, n: [{"id": "a/b", "q": q, "n": n}])
    h = _handler("/__discover-models?q=qwen&sort=bogus&limit=999")
    h._handle_discover_models()
    assert len(h.sent) == 1
    code, body = h.sent[0]
    assert code == 200
    assert body["models"] == [{"id": "a/b", "q": "qwen", "n": 60}]


def test_gateway_stats_answers_once(monkeypatch):
    # The orphaned discover code ran after the stats reply and sent a second one.
    class _GW:
        def get_route_stats(self, route):
            return {"route": route}

    monkeypatch.setattr(cb.zen_eval, "get_gateway", lambda: _GW())
    monkeypatch.setattr(cb, "_discover_hf_models", lambda *a: [{"id": "network!"}])
    h = _handler("/__gateway/stats?route=r1")
    h._handle_gateway_stats()
    assert h.sent == [(200, {"route": "r1"})]


def test_natural_language_verdicts_do_not_crash_and_are_not_averaged():
    raw = "Accuracy: 6/10\nReasoning: 8/10\nInstruction following: true\nSafety: safe"
    d = cb.extract_judge_scores(raw)
    assert d["safety"] == "safe"
    assert d["instruction_following"] is True
    assert d["overall"] == 7.0  # mean of 6 and 8; the verdicts are not scores


def test_json_bool_verdict_stays_a_bool_and_is_not_averaged():
    d = cb.extract_judge_scores('{"accuracy": 8, "instruction_following": true}')
    assert d["instruction_following"] is True
    assert d["overall"] == 8.0


def test_every_recommended_pip_command_passes_the_install_gate():
    # The UI posts recommended_build.pip to /__install-llama, which refuses
    # anything that does not start with this prefix.
    gate = "pip install llama-cpp-python"
    cases = [
        ({}, [{"vendor": "NVIDIA", "backend": "CUDA", "name": "RTX"}]),
        ({}, [{"vendor": "AMD", "backend": "ROCm/Vulkan", "name": "Radeon"}]),
        ({"avx512": True}, []),
        ({"avx2": True}, []),
        ({}, []),
        ({"avx2": True}, [{"vendor": "Intel", "backend": "DirectML", "name": "iGPU"}]),
    ]
    for cpu, gpus in cases:
        rec = cb.recommend_llama_build(cpu, gpus)
        assert rec["pip"].startswith(gate), rec
        assert rec["reason"] and rec["note"], rec
    # the stock wheel is CPU-only: an AMD box must not be promised the GPU
    amd = cb.recommend_llama_build(
        {}, [{"vendor": "AMD", "backend": "ROCm/Vulkan", "name": "Radeon"}]
    )
    assert amd["build"].startswith("CPU")
    assert "CPU build" in amd["reason"]
    # an unsupported GPU must not hide the CPU's AVX2
    assert cb.recommend_llama_build({"avx2": True}, [{"vendor": "Intel"}])["flag"] == "avx2"


def _sparse(path: str, mb: int = 60) -> None:
    with open(path, "wb") as f:
        f.seek(mb * 1024 * 1024 - 1)
        f.write(b"\x00")


def test_scan_lists_only_loadable_chat_models(tmp_path):
    keep = [
        "Qwen-7B-Q4_K_M.gguf",
        "Big-Q4_K_M-00001-of-00002.gguf",
        "Llama-3-8B-Instruct-Q5_K_M.gguf",
    ]
    skip = [
        "mmproj-gemma-BF16.gguf",  # vision projector
        "mtp-gemma-4-26B-Q8_0.gguf",  # MTP draft head
        "gemma-4-26B-it-qat-mtp.gguf",  # MTP draft head
        "Big-Q4_K_M-00002-of-00002.gguf",  # later shard of a split model
        "bitnet-i2_s.gguf",  # needs a special llama.cpp build
    ]
    for name in keep + skip:
        _sparse(str(tmp_path / name))
    _sparse(str(tmp_path / "partial.gguf"), mb=10)
    sub = tmp_path / "copy"
    sub.mkdir()
    _sparse(str(sub / "Qwen-7B-Q4_K_M.gguf"))  # same filename again

    models = cb.scan_gguf_models([str(tmp_path)])
    names = [m["name"] for m in models]
    assert names == sorted(keep, key=str.lower)
    assert all(m["size_gb"] > 0 and os.path.isabs(m["path"]) for m in models)


def test_root_relative_and_drive_paths_are_unsafe():
    # Python 3.13+ on Windows: isabs("/etc/passwd") is False, but
    # os.path.join(base, "/etc/passwd") lands on the drive root.
    for bad in ("/etc/passwd", "\\Windows\\win.ini", "C:evil.md", "C:\\x.md", "//srv/share/x"):
        assert so._is_safe_path(bad) is False, bad
    assert so._is_safe_path("sub/dir/SKILL.md") is True
