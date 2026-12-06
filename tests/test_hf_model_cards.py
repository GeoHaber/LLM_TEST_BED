"""Discover, Scout and the tool ecosystem describe a HuggingFace model the same way."""

import sys
import types

import pytest

import comparator_backend as cb


class _Model:
    def __init__(self, mid, **kw):
        self.id = mid
        self.downloads = kw.get("downloads")
        self.likes = kw.get("likes", 3)
        self.last_modified = kw.get("last_modified", "2026-11-01")
        self.tags = kw.get("tags", ["gguf", "code"])
        self.pipeline_tag = kw.get("pipeline_tag", "text-generation")
        self.trending_score = 9


MODELS = [_Model("bartowski/Coder-7B-GGUF", downloads=1200), _Model("noslash", downloads=None)]


@pytest.fixture
def fake_hub(monkeypatch):
    calls = []

    class HfApi:
        def list_models(self, **kw):
            calls.append(kw)
            return iter(MODELS)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=HfApi))
    monkeypatch.setattr(cb, "_discovery_cache", {})
    monkeypatch.setattr(cb, "_SCOUT_CACHE", {})
    return calls


SHARED = ("id", "author", "trusted", "downloads", "likes")


def test_the_three_views_agree_on_a_model(fake_hub):
    discover = cb._discover_hf_models("coder")
    scout = cb._scout_hf_trending()
    eco = next(iter(cb._scout_tool_ecosystem().values()))["top_models"]
    for a, b, c in zip(discover, scout, eco, strict=True):
        assert {k: a[k] for k in SHARED} == {k: b[k] for k in SHARED} == {k: c[k] for k in SHARED}
    assert discover[0]["author"] == "bartowski" and discover[0]["trusted"] is True
    assert discover[1]["author"] == "" and discover[1]["downloads"] == 0


def test_discover_and_scout_share_their_detail_fields(fake_hub):
    discover = cb._discover_hf_models()
    scout = cb._scout_hf_trending()
    detail = ("lastModified", "tags", "pipeline")
    assert [{k: m[k] for k in detail} for m in discover] == [
        {k: m[k] for k in detail} for m in scout
    ]
    assert scout[0]["capabilities"] == ["code"]


def test_every_query_asks_for_gguf_only(fake_hub):
    cb._discover_hf_models()
    cb._scout_hf_trending()
    cb._scout_tool_ecosystem()
    assert fake_hub and all(kw["filter"] == "gguf" for kw in fake_hub)


def test_a_missing_hub_library_is_reported_the_same_everywhere(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # import raises ImportError
    monkeypatch.setattr(cb, "_discovery_cache", {})
    monkeypatch.setattr(cb, "_SCOUT_CACHE", {})
    msg = "huggingface_hub not installed"
    assert cb._discover_hf_models() == [{"error": msg}]
    assert cb._scout_hf_trending() == [{"error": msg}]
    assert cb._scout_tool_ecosystem() == {"error": msg}
