"""/__system-info answers the same "does this model fit?" whether or not the
hardware part came from the cache."""

import comparator_backend as cb


def _fake_hardware(monkeypatch):
    monkeypatch.setattr(cb, "get_cpu_info", lambda: {"cores": 8, "name": "cpu"})
    monkeypatch.setattr(cb, "get_gpu_info", lambda: [{"name": "gpu", "vram_gb": 8.04}])
    monkeypatch.setattr(cb, "get_memory_gb", lambda: 16.0)
    monkeypatch.setattr(cb, "get_llama_cpp_info", lambda: {"installed": True, "version": "x"})
    monkeypatch.setattr(cb, "recommend_llama_build", lambda cpu, gpus: {})
    monkeypatch.setattr(cb, "quantization_advisor", lambda mem, vram: {})
    monkeypatch.setattr(
        cb,
        "scan_gguf_models",
        lambda dirs=None: [{"name": "m.gguf", "size_mb": 1, "quantization": "Q4_K_M"}],
    )
    # 8.02 GB fits in 8.04 GB of VRAM, but not in the 8.0 the cache rounds it to.
    monkeypatch.setattr(cb, "estimate_model_memory_gb", lambda size_mb, quant: 8.02)


def test_cached_and_fresh_answers_agree(monkeypatch):
    _fake_hardware(monkeypatch)
    monkeypatch.setattr(cb, "_sysinfo_cache", None)
    fresh = cb.get_system_info_cached(["x"])["models"]  # fills the cache
    cached = cb.get_system_info_cached(["x"])["models"]  # served from it
    assert cached == fresh


def test_fitness_is_judged_against_the_vram_it_reports(monkeypatch):
    _fake_hardware(monkeypatch)
    info = cb.get_system_info(["x"])
    m = info["models"][0]
    assert m["fits_vram"] == (m["estimated_memory_gb"] <= info["vram_gb"])
    assert m["fits_ram"] == (m["estimated_memory_gb"] <= info["memory_gb"])
