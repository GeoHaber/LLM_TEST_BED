"""Tests verifying LLM_TestBed resolves default GGUF scan dir via models_root()."""

from __future__ import annotations

from zen_core_libs.common import models_root as models_root_mod

import comparator_backend


def test_scan_gguf_models_uses_zen_core_libs_models_root(monkeypatch, tmp_path):
    called = {"count": 0}

    def _fake_models_root():
        called["count"] += 1
        return tmp_path

    monkeypatch.setattr(models_root_mod, "models_root", _fake_models_root)
    result = comparator_backend.scan_gguf_models(None)

    assert called["count"] == 1
    assert result == []
