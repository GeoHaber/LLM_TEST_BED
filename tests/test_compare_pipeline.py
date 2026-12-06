"""/__comparison/mixed and /__comparison/stream are one pipeline with two outputs.

Both validate the request, run the local models in parallel, optionally judge,
and report. These tests drive both endpoints with a fake llama.cpp and require
them to give the same per-model results, and to never load a file outside the
configured model folders (judge included).
"""

import json
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import comparator_backend as cb

VOLATILE = {"time_ms", "load_time_ms", "tokens_per_sec", "ttft_ms", "ram_delta_mb", "efficiency"}


class FakeLLM:
    def __init__(self, path):
        self.path = path

    def create_chat_completion(self, messages=None, **kw):
        name = self.path.replace("\\", "/").rsplit("/", 1)[-1]
        text = f"answer from {name}"
        return {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"completion_tokens": 4, "prompt_tokens": 7},
        }


@pytest.fixture
def env(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    good = models / "good-Q4_K_M.gguf"
    bad = models / "bad-Q4_K_M.gguf"
    good.write_bytes(b"x" * 2048)
    bad.write_bytes(b"x" * 1024)
    outside = tmp_path / "outside-Q8_0.gguf"
    outside.write_bytes(b"x" * 4096)

    loaded = []

    def fake_load(path, n_ctx=4096, *a, **kw):
        loaded.append(str(path))
        if "bad-" in str(path):
            raise RuntimeError("boom")
        return FakeLLM(str(path))

    monkeypatch.setattr(cb, "_get_or_load_model", fake_load)
    monkeypatch.setattr(cb, "_llama_cpp_installed", lambda: True)
    monkeypatch.setattr(cb.ComparatorHandler, "model_dirs", [str(models)])

    srv = ThreadingHTTPServer(("127.0.0.1", 0), cb.ComparatorHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield {
        "base": f"http://127.0.0.1:{srv.server_address[1]}",
        "good": str(good),
        "bad": str(bad),
        "outside": str(outside),
        "loaded": loaded,
    }
    srv.shutdown()
    srv.server_close()


def _post(base, path, payload):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:  # nosec B310 - local test server
        return r.read().decode("utf-8")


def _mixed(env, payload):
    return json.loads(_post(env["base"], "/__comparison/mixed", payload))


def _stream_events(env, payload):
    events = []
    for block in _post(env["base"], "/__comparison/stream", payload).split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            events.append((lines["event"], json.loads(lines.get("data", "{}"))))
    return events


def _stable(responses):
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in responses]


def test_both_endpoints_give_the_same_results(env):
    payload = {"prompt": "hi", "local_models": [env["good"], env["bad"]]}
    mixed = _mixed(env, payload)["responses"]
    done = [d for e, d in _stream_events(env, payload) if e == "done"]
    assert len(done) == 1
    assert _stable(done[0]["responses"]) == _stable(mixed)


def test_results_keep_the_request_order(env):
    payload = {"prompt": "hi", "local_models": [env["bad"], env["good"]]}
    paths = [r["model_path"] for r in _mixed(env, payload)["responses"]]
    assert paths == [env["bad"], env["good"]]


def test_a_model_that_fails_to_load_reports_why(env):
    payload = {"prompt": "hi", "local_models": [env["bad"]]}
    for responses in (
        _mixed(env, payload)["responses"],
        [d for e, d in _stream_events(env, payload) if e == "done"][0]["responses"],
    ):
        assert responses[0]["error"] == "boom"
        assert responses[0]["tokens"] == 0


def test_a_good_model_answers(env):
    r = _mixed(env, {"prompt": "hi", "local_models": [env["good"]]})["responses"][0]
    assert r["response"] == "answer from good-Q4_K_M.gguf"
    assert r["tokens"] == 4 and r["prompt_tokens"] == 7


def test_stream_announces_each_model_before_its_result(env):
    payload = {"prompt": "hi", "local_models": [env["good"], env["bad"]]}
    names = [e for e, _ in _stream_events(env, payload)]
    assert names.count("model_start") == 2
    assert names.count("model_done") == 2
    assert names[-1] == "done"


@pytest.mark.parametrize("endpoint", ["mixed", "stream"])
def test_models_outside_the_model_folders_are_never_loaded(env, endpoint):
    payload = {"prompt": "hi", "local_models": [env["outside"], env["good"]]}
    _mixed(env, payload) if endpoint == "mixed" else _stream_events(env, payload)
    assert env["outside"] not in env["loaded"]


@pytest.mark.parametrize("endpoint", ["mixed", "stream"])
@pytest.mark.parametrize("judge", ["path", "local:best"])
def test_the_judge_is_never_loaded_from_outside_the_model_folders(env, endpoint, judge):
    payload = {
        "prompt": "hi",
        "local_models": [env["good"], env["outside"]],
        "judge_model": env["outside"] if judge == "path" else "local:best",
    }
    _mixed(env, payload) if endpoint == "mixed" else _stream_events(env, payload)
    assert env["outside"] not in env["loaded"]


def test_stream_announces_each_model_before_its_result_for_that_model(env):
    payload = {"prompt": "hi", "local_models": [env["good"], env["bad"]]}
    events = _stream_events(env, payload)
    for idx in (0, 1):
        start = next(
            i for i, (e, d) in enumerate(events) if e == "model_start" and d["model_index"] == idx
        )
        done = next(
            i for i, (e, d) in enumerate(events) if e == "model_done" and d["model_index"] == idx
        )
        assert start < done


@pytest.mark.parametrize("endpoint", ["/__comparison/mixed", "/__comparison/stream"])
@pytest.mark.parametrize(
    "bad", [{"n_ctx": "abc"}, {"temperature": None}, {"inference_timeout": []}]
)
def test_a_malformed_number_is_a_400_not_a_dropped_connection(env, endpoint, bad):
    payload = {"prompt": "hi", "local_models": [env["good"]], **bad}
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(env["base"], endpoint, payload)
    assert err.value.code == 400


def test_load_time_is_not_counted_as_generation_time(monkeypatch, tmp_path):
    path = tmp_path / "slow-Q4_K_M.gguf"
    path.write_bytes(b"x" * 1024)

    def slow_load(p, n_ctx=4096, *a, **kw):
        time.sleep(0.3)
        return FakeLLM(str(p))

    monkeypatch.setattr(cb, "_get_or_load_model", slow_load)
    r = cb._infer_one(str(path), "hi", "", {}, None)
    assert r["load_time_ms"] >= 300
    assert r["time_ms"] < 300


def test_a_model_past_the_timeout_is_reported_and_a_late_finisher_is_kept(monkeypatch):
    def fake_infer(path, *a):
        time.sleep(0.6 if path == "slow" else 0)
        return cb._model_result(path, response="ok")

    monkeypatch.setattr(cb, "_infer_one", fake_infer)
    seen = []
    out = cb._run_models_parallel(
        "hi",
        "",
        ["fast", "slow"],
        {"inference_timeout": 0.2},
        on_result=lambda i, r: seen.append(i),
    )
    assert out[0]["response"] == "ok"
    assert out[1]["error"] == "timeout"
    assert sorted(seen) == [0, 1]


# ── Speculative decoding: llama-cpp-python offers prompt-lookup decoding only ──


def test_prompt_lookup_reaches_the_loader_and_is_reported(monkeypatch, env):
    seen = {}

    def fake_load(path, n_ctx=4096, *a, speculative=False, **kw):
        seen[path] = speculative
        llm = FakeLLM(str(path))
        llm.draft_model = object() if speculative else None
        return llm

    monkeypatch.setattr(cb, "_get_or_load_model", fake_load)
    on = _mixed(
        env, {"prompt": "hi", "local_models": [env["good"]], "speculative": "prompt_lookup"}
    )
    assert seen[env["good"]] is True
    assert on["responses"][0]["speculative"] == "prompt_lookup"
    off = _mixed(env, {"prompt": "hi", "local_models": [env["good"]]})
    assert seen[env["good"]] is False
    assert off["responses"][0]["speculative"] is None


def test_the_loader_builds_a_prompt_lookup_decoder(monkeypatch, tmp_path):
    built = []

    class Llama:
        def __init__(self, **kw):
            built.append(kw)

    class LlamaPromptLookupDecoding:
        def __init__(self, num_pred_tokens=10, max_ngram_size=2):
            self.num_pred_tokens = num_pred_tokens

    spec = types.SimpleNamespace(LlamaPromptLookupDecoding=LlamaPromptLookupDecoding)
    fake = types.SimpleNamespace(Llama=Llama, llama_speculative=spec)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_speculative", spec)
    path = tmp_path / "m-Q4_K_M.gguf"
    path.write_bytes(b"x")
    cb._get_or_load_model(str(path), 512, speculative=True)
    cb._get_or_load_model(str(path), 512)
    assert isinstance(built[0]["draft_model"], LlamaPromptLookupDecoding)
    # llama.cpp 0.3.34 sizes its logits buffer from the logits_all *argument*;
    # without it a draft model overflows the buffer past n_batch tokens.
    assert built[0]["logits_all"] is True
    assert "draft_model" not in built[1]  # a separate cache entry, loaded without it


def test_the_ui_offers_what_the_backend_can_do():
    from pathlib import Path

    root = Path(cb.__file__).parent
    js = (root / "app.js").read_text(encoding="utf-8")
    html = (root / "model_comparator.html").read_text(encoding="utf-8")
    assert "speculative: document.getElementById('speculativeMode')" in js
    assert "draftModel" not in js + html  # no list of GGUF "draft models" it could never load
    assert 'value="prompt_lookup"' in html


def test_a_failed_speculative_run_says_so(monkeypatch, env):
    def fake_load(path, n_ctx=4096, *a, speculative=False, **kw):
        raise RuntimeError("llama_decode returned -1")

    monkeypatch.setattr(cb, "_get_or_load_model", fake_load)
    payload = {"prompt": "hi", "local_models": [env["good"]], "speculative": "prompt_lookup"}
    r = _mixed(env, payload)["responses"][0]
    assert r["speculative"] == "prompt_lookup"
    assert "speculative decoding" in r["response"].lower()
    assert "hybrid" in r["response"].lower()
    assert r["error"] == "llama_decode returned -1"
