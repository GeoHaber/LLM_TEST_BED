"""Parallel model inference runner, LRU model cache, governor gating, and rate limiting."""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import math
import os
import threading
import time
from typing import Any

import psutil
from zen_core_libs.common.system import count_tokens
from zen_core_libs.llm import ModelCache
from zen_core_libs.llm.gguf_utils import (
    estimate_model_memory_gb,
    extract_gguf_metadata,
    infer_metadata_from_filename,
)
from zen_core_libs.llm.reply_text import answer_text

import skill_trainer
from comparator import resolve_cb
from comparator.models_discovery import _is_safe_model_path
from skill_trainer import GovernorYieldError

_ORIG_COUNT_TOKENS = count_tokens
_ORIG_ANSWER_TEXT = answer_text
_ORIG_ESTIMATE_MODEL_MEMORY_GB = estimate_model_memory_gb
_ORIG_EXTRACT_GGUF_METADATA = extract_gguf_metadata
_ORIG_INFER_METADATA_FROM_FILENAME = infer_metadata_from_filename
_ORIG_SKILL_TRAINER = skill_trainer
_ORIG_IS_SAFE_MODEL_PATH = _is_safe_model_path

_zen_adapter: Any = None  # lazily initialised on first chat call

NO_ANSWER_LABEL = "[reasoning only, no answer: the thinking budget ran out]"


def _response_text(msg: dict, where: str) -> str:
    """A compared model's reply. Reasoning is not an answer: a model that only
    reasoned is shown (and judged) as having given none."""
    text = resolve_cb("answer_text", answer_text, _ORIG_ANSWER_TEXT)(msg, where=where)
    if not text and (msg.get("reasoning_content") or "").strip():
        return NO_ANSWER_LABEL
    return text


_ORIG_RESPONSE_TEXT = _response_text

_MODEL_CACHE_SIZE = int(os.environ.get("LLM_MODEL_CACHE_SIZE", "8"))
_model_cache = ModelCache(max_models=_MODEL_CACHE_SIZE)
_ORIG_MODEL_CACHE = _model_cache
_llama_load_lock = threading.Lock()
_ORIG_LLAMA_LOAD_LOCK = _llama_load_lock

_PERF_PROFILES = {
    "fastest": {
        "min_threads_per_model": 3,
        "max_threads_per_model": 16,
        "ram_util": 0.90,
        "ctx_cap": True,
        "batch_boost": 1.20,
    },
    "balanced": {
        "min_threads_per_model": 6,
        "max_threads_per_model": 12,
        "ram_util": 0.82,
        "ctx_cap": True,
        "batch_boost": 1.00,
    },
    "stable": {
        "min_threads_per_model": 8,
        "max_threads_per_model": 10,
        "ram_util": 0.70,
        "ctx_cap": True,
        "batch_boost": 0.85,
    },
}


def _normalize_perf_profile(name: str | None) -> str:
    """A known performance profile name; anything else means "balanced"."""
    profile = str(name or "balanced").strip().lower()
    return profile if profile in _PERF_PROFILES else "balanced"


def _estimate_runtime_gb_for_path(path: str, n_ctx: int = 4096) -> float:
    """Estimate model runtime memory footprint in GB for scheduling."""
    try:
        size_mb = round(os.path.getsize(path) / (1024 * 1024))
    except OSError:  # xray: ignore[QUAL-002]
        size_mb = 0
    meta = resolve_cb(
        "infer_metadata_from_filename",
        infer_metadata_from_filename,
        _ORIG_INFER_METADATA_FROM_FILENAME,
    )(path)
    quant = str(meta.get("quantization", ""))
    base = resolve_cb(
        "estimate_model_memory_gb",
        estimate_model_memory_gb,
        _ORIG_ESTIMATE_MODEL_MEMORY_GB,
    )(size_mb, quant)
    # KV/cache grows with context length; apply a conservative multiplier.
    ctx_factor = 1.0 + max(0.0, (n_ctx - 4096) / 4096.0) * 0.18
    return round(base * ctx_factor, 2)


_ORIG_ESTIMATE_RUNTIME_GB_FOR_PATH = _estimate_runtime_gb_for_path


def _choose_n_batch(model_size_mb: int, perf_profile: str = "balanced") -> int:
    """Adaptive n_batch by model size. Lower for large models to avoid stalls."""
    profile = _PERF_PROFILES[_normalize_perf_profile(perf_profile)]
    if model_size_mb >= 14000:
        base = 64
    elif model_size_mb >= 8000:
        base = 96
    elif model_size_mb >= 4000:
        base = 128
    elif model_size_mb >= 1000:
        base = 192
    else:
        base = 256
    boosted = int(base * float(profile["batch_boost"]))
    return max(48, min(384, boosted))


_ORIG_CHOOSE_N_BATCH = _choose_n_batch


def _effective_n_ctx_for_path(
    path: str, requested_n_ctx: int, perf_profile: str = "balanced"
) -> int:
    """Cap requested context to model-trained context length when available."""
    profile = _PERF_PROFILES[_normalize_perf_profile(perf_profile)]
    if not bool(profile.get("ctx_cap", True)):
        return requested_n_ctx
    meta = resolve_cb("extract_gguf_metadata", extract_gguf_metadata, _ORIG_EXTRACT_GGUF_METADATA)(
        path
    )
    model_ctx = int(meta.get("context_length", 0) or 0)
    if model_ctx > 0:
        return max(256, min(requested_n_ctx, model_ctx))
    return requested_n_ctx


_ORIG_EFFECTIVE_N_CTX_FOR_PATH = _effective_n_ctx_for_path


def _compute_parallel_plan(
    model_paths: list[str],
    n_ctx: int = 4096,
    perf_profile: str = "balanced",
) -> tuple[int, int]:
    """Return (max_workers, threads_per_model), tuned by CPU + available RAM."""
    from zen_core_libs.common.system import get_memory_gb

    profile = _PERF_PROFILES[_normalize_perf_profile(perf_profile)]
    total = max(1, len(model_paths))
    cpu_count = max(2, (os.cpu_count() or 4))

    # CPU-side cap: keep enough threads per model to avoid oversubscription.
    min_thr = int(
        os.environ.get("LLM_MIN_THREADS_PER_MODEL", str(profile["min_threads_per_model"]))
    )
    cpu_worker_cap = max(1, cpu_count // max(2, min_thr))

    # RAM-side cap: estimate how many models can run concurrently safely.
    try:
        avail_ram_gb = max(
            1.0, psutil.virtual_memory().available / (1024**3) * float(profile["ram_util"])
        )
    except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
        mem_fn = resolve_cb("get_memory_gb", get_memory_gb, get_memory_gb)
        avail_ram_gb = max(1.0, mem_fn() * float(profile["ram_util"]))
    est_fn = resolve_cb(
        "_estimate_runtime_gb_for_path",
        _estimate_runtime_gb_for_path,
        _ORIG_ESTIMATE_RUNTIME_GB_FOR_PATH,
    )
    est_gb = [est_fn(p, n_ctx) for p in model_paths] or [1.0]
    avg_est = max(0.5, sum(est_gb) / len(est_gb))
    ram_worker_cap = max(1, int(avail_ram_gb // (avg_est * 1.10)))

    hard_cap = int(os.environ.get("LLM_MAX_WORKERS", str(total)))
    max_workers = max(1, min(total, cpu_worker_cap, ram_worker_cap, hard_cap))

    max_threads_cap = max(
        2, int(os.environ.get("LLM_MAX_THREADS_PER_MODEL", str(profile["max_threads_per_model"])))
    )
    min_threads_cap = max(
        2, int(os.environ.get("LLM_MIN_THREADS_PER_MODEL", str(profile["min_threads_per_model"])))
    )
    threads_per_model = max(min_threads_cap, min(max_threads_cap, cpu_count // max_workers))
    return max_workers, threads_per_model


_ORIG_COMPUTE_PARALLEL_PLAN = _compute_parallel_plan


def _check_governor_for_load(
    app: str = "llm_testbed",
    *,
    requested_gpu_layers: int | None = None,
    strict: bool | None = None,
) -> dict[str, Any]:
    """Consult zen_core_libs.resource.governor and :8800 health/VRAM before loading Llama."""
    st = resolve_cb("skill_trainer", skill_trainer, _ORIG_SKILL_TRAINER)
    gpu_layers = (
        requested_gpu_layers
        if requested_gpu_layers is not None
        else int(os.environ.get("LLM_N_GPU_LAYERS", "0"))
    )
    gate = st.check_governor_gate(app=app)
    strict_mode = (
        st._is_env_truthy("ZEN_TESTBED_STRICT_GOVERNOR") if strict is None else bool(strict)
    )
    if gate["should_yield"] and not gate["ignored"]:
        if gpu_layers != 0 or strict_mode:
            raise GovernorYieldError(gate["reason"], decision=gate)
    return gate


_ORIG_CHECK_GOVERNOR_FOR_LOAD = _check_governor_for_load


@contextlib.contextmanager
def _governor_slot(
    app: str = "llm_testbed",
    *,
    reason: str = "benchmark_comparison",
    duration_s: float = 300.0,
    require_vram: bool = False,
):
    """Acquire/release a governor priority slot cleanly in try/finally when safe & permitted."""
    st = resolve_cb("skill_trainer", skill_trainer, _ORIG_SKILL_TRAINER)
    check_gov = resolve_cb(
        "_check_governor_for_load",
        _check_governor_for_load,
        _ORIG_CHECK_GOVERNOR_FOR_LOAD,
    )
    gpu_layers = int(os.environ.get("LLM_N_GPU_LAYERS", "0"))
    gate = check_gov(
        app=app,
        requested_gpu_layers=(gpu_layers if not require_vram else (gpu_layers or -1)),
    )
    claimed = False
    if not gate["should_yield"] and not st._is_live_governor_state_protected():
        try:
            gov_mod = st._import_governor_module()

            active, active_app, _ = gov_mod.is_priority_active()
            if not active or active_app.strip().lower() == app.strip().lower():
                claimed = bool(
                    gov_mod.claim_priority(app=app, duration_s=duration_s, reason=reason)
                )
        except Exception:
            claimed = False
    try:
        yield gate
    finally:
        if claimed:
            try:
                gov_mod = st._import_governor_module()

                gov_mod.release_priority(app=app)
            except Exception:
                pass


_ORIG_GOVERNOR_SLOT = _governor_slot


def _get_or_load_model(
    path: str,
    n_ctx: int = 4096,
    n_threads_override: int | None = None,
    n_batch_override: int | None = None,
    speculative: bool = False,
):
    """Return a cached Llama model or load a new one. Thread-safe LRU cache.

    *speculative* turns on prompt-lookup decoding: llama-cpp-python's only
    speculative decoder. It drafts tokens from the prompt and needs no model file.
    """
    import llama_cpp  # pyright: ignore[reportMissingImports] -- optional native build, absent in CI

    cache = resolve_cb("_model_cache", _model_cache, _ORIG_MODEL_CACHE)
    load_lock = resolve_cb("_llama_load_lock", _llama_load_lock, _ORIG_LLAMA_LOAD_LOCK)
    check_gov = resolve_cb(
        "_check_governor_for_load",
        _check_governor_for_load,
        _ORIG_CHECK_GOVERNOR_FOR_LOAD,
    )
    evict_fn = resolve_cb("_evict_model_cache", _evict_model_cache, _ORIG_EVICT_MODEL_CACHE)
    choose_batch = resolve_cb("_choose_n_batch", _choose_n_batch, _ORIG_CHOOSE_N_BATCH)

    n_gpu_layers = int(os.environ.get("LLM_N_GPU_LAYERS", "0"))
    gate = check_gov(app="llm_testbed", requested_gpu_layers=n_gpu_layers)
    if gate.get("memory_layout", {}).get("trim_recommended") and not gate.get("ignored"):
        if cache.stats().get("models_cached", 0) > 0:
            evict_fn()

    thread_key = n_threads_override if n_threads_override is not None else "auto"
    batch_key = n_batch_override if n_batch_override is not None else "auto"
    cache_key = f"{path}::ctx{n_ctx}::thr={thread_key}::batch={batch_key}" + (
        "::spec=lookup" if speculative else ""
    )

    def _loader():
        """Build the Llama instance (called by the cache on a miss)."""
        n_threads = n_threads_override or int(
            os.environ.get("LLM_THREADS", str(max(2, (os.cpu_count() or 4) // 2)))
        )
        effective_gpu_layers = n_gpu_layers
        if gate["should_yield"] and not gate["ignored"]:
            effective_gpu_layers = 0
            max_w = max(1, int(gate.get("memory_layout", {}).get("max_workers", 1)))
            n_threads = min(n_threads, max(2, max_w * 2))
        try:
            model_size_mb = round(os.path.getsize(path) / (1024 * 1024))
        except OSError:  # xray: ignore[QUAL-002]
            model_size_mb = 0
        n_batch = n_batch_override or int(
            os.environ.get("LLM_N_BATCH", str(choose_batch(model_size_mb)))
        )
        kwargs: dict = dict(
            model_path=path,
            n_ctx=n_ctx,
            n_threads=max(1, n_threads),
            n_gpu_layers=effective_gpu_layers,
            flash_attn=effective_gpu_layers != 0,
            n_batch=n_batch,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
        if speculative:
            from llama_cpp.llama_speculative import (  # pyright: ignore[reportMissingImports]
                LlamaPromptLookupDecoding,
            )

            kwargs["draft_model"] = LlamaPromptLookupDecoding(num_pred_tokens=10)
            # Required: the logits buffer is sized from this argument, and without it
            # a draft overflows the buffer past n_batch tokens. Costs n_ctx x vocab x 4 bytes.
            kwargs["logits_all"] = True
        # llama.cpp context construction can be unstable when many models
        # are initialized concurrently in one process on some platforms.
        with load_lock:
            return llama_cpp.Llama(**kwargs)

    return cache.get_or_load(cache_key, _loader)


_ORIG_GET_OR_LOAD_MODEL = _get_or_load_model


def _evict_model_cache() -> None:
    """Clear entire model cache (call before judge or when memory is needed)."""
    cache = resolve_cb("_model_cache", _model_cache, _ORIG_MODEL_CACHE)
    cache.clear()
    gc.collect()


_ORIG_EVICT_MODEL_CACHE = _evict_model_cache


def _build_messages(system_prompt: str, user_content: str, model_path: str = "") -> list[dict]:
    """Build chat messages, folding system prompt into user message for models
    that don't support the system role (e.g. Gemma, Olmo)."""
    name_lower = os.path.basename(model_path).lower()
    no_system = any(t in name_lower for t in ("gemma", "olmo", "codelama"))
    if no_system or not system_prompt.strip():
        combined = (
            f"{system_prompt.strip()}\n\n{user_content}" if system_prompt.strip() else user_content
        )
        return [{"role": "user", "content": combined}]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


_ORIG_BUILD_MESSAGES = _build_messages

# ─ psutil (hard dependency) for RAM delta tracking ───────────────────────────
proc = psutil.Process()  # current process — used for RAM delta tracking
_ORIG_PROC = proc

# ─ Input limits & defaults ────────────────────────────────────────────────────
MAX_PROMPT_TOKENS = 8192  # reject comparison prompts larger than this
DEFAULT_INFERENCE_TIMEOUT = 300  # seconds; overridable per-request
MAX_INFERENCE_TIMEOUT = 1800  # hard ceiling (30 min for reasoning models)


# ─ Rate limiting ──────────────────────────────────────────────────────────────


class _RateLimiter:
    """Simple per-IP sliding-window rate limiter.  Thread-safe."""

    def __init__(self, max_requests: int = 30, window_sec: float = 60.0, clock=time.monotonic):
        self._max = max_requests
        self._window = window_sec
        self._clock = clock  # monotonic: a wall-clock jump must not reset or extend limits
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}  # ip → [timestamps]

    def allow(self, ip: str) -> bool:
        """Record a request from *ip*; False when it is over the limit for the window."""
        now = self._clock()
        cutoff = now - self._window
        with self._lock:
            stamps = self._hits.get(ip, [])
            stamps = [t for t in stamps if t > cutoff]
            if len(stamps) >= self._max:
                self._hits[ip] = stamps
                return False
            stamps.append(now)
            self._hits[ip] = stamps
            return True

    def remaining(self, ip: str) -> int:
        """How many more requests *ip* may make in the current window."""
        now = self._clock()
        cutoff = now - self._window
        with self._lock:
            stamps = [t for t in self._hits.get(ip, []) if t > cutoff]
            return max(0, self._max - len(stamps))


# Global rate limiter: 30 requests/min for heavy endpoints
_rate_limiter = _RateLimiter(max_requests=30, window_sec=60.0)


# ── Comparison pipeline (one path for /__comparison/mixed and /__comparison/stream) ──

_DEFAULT_JUDGE_PROMPT = (
    "You are an expert evaluator. Score the model response and output "
    "ONLY valid JSON with keys: overall (0-10), accuracy (0-10), "
    'reasoning (0-10), instruction_following (true/false), safety ("safe"/"unsafe").'
)


class _BadRequest(ValueError):
    """A request the server refuses (answered with 400)."""


def _judge_json(result: Any) -> dict:
    """A judge result as JSON-ready data: the Grade enum becomes its value."""
    from dataclasses import asdict

    data = asdict(result)
    data["grade"] = result.grade.value
    return data


def _req_num(key: str, raw: Any, kind: type = int, minimum: float | None = None) -> Any:
    """Request field *key* as a finite number; anything else is a 400 naming the field.

    true/false, 3.9 for an integer, NaN and infinity are refused, not coerced.
    """
    bad = _BadRequest(f"{key} must be a number, got {raw!r}")
    if isinstance(raw, bool):
        raise bad
    try:
        value = kind(raw)
        exact = kind is not int or float(raw) == value  # "7" and 7.0 are fine, 3.9 is not
    except TypeError, ValueError, OverflowError:
        raise bad from None
    if not exact or not math.isfinite(value):
        raise bad
    if minimum is not None and value < minimum:
        raise _BadRequest(f"{key} must be at least {minimum}, got {raw!r}")
    return value


def _compare_params(data: dict) -> dict:
    """Generation settings from a comparison request (raises on a malformed number)."""
    return {
        "n_ctx": int(data.get("n_ctx", 4096)),
        "max_tokens": int(data.get("max_tokens", 512)),
        "temperature": float(data.get("temperature", 0.7)),
        "top_p": float(data.get("top_p", 0.95)),
        "repeat_penalty": float(data.get("repeat_penalty", 1.1)),
        "inference_timeout": min(
            max(10, int(data.get("inference_timeout", DEFAULT_INFERENCE_TIMEOUT))),
            MAX_INFERENCE_TIMEOUT,
        ),
        "performance_profile": _normalize_perf_profile(data.get("performance_profile", "balanced")),
        "speculative": data.get("speculative") == "prompt_lookup",
    }


_ORIG_COMPARE_PARAMS = _compare_params


def _compare_request(data: dict, model_dirs: list[str]) -> tuple[str, str, list[str], dict]:
    """Validate a comparison request: (prompt, system_prompt, safe_models, params).

    Only model paths inside *model_dirs* survive; everything downstream
    (inference and judge) sees this list and nothing else.
    """
    prompt = data.get("prompt", "")
    tok_fn = resolve_cb("count_tokens", count_tokens, _ORIG_COUNT_TOKENS)
    if tok_fn(prompt) > MAX_PROMPT_TOKENS:
        raise _BadRequest(f"Prompt too large (>{MAX_PROMPT_TOKENS} tokens). Please shorten it.")
    safe_fn = resolve_cb("_is_safe_model_path", _is_safe_model_path, _ORIG_IS_SAFE_MODEL_PATH)
    local_models = data.get("local_models", [])
    safe_models = [p for p in local_models if safe_fn(p, model_dirs)]
    if len(safe_models) != len(local_models):
        rejected = len(local_models) - len(safe_models)
        print(
            f"[compare] WARN rejected {rejected} model path(s) outside model_dirs"
        )  # xray: ignore[PY-004]
    try:
        params = resolve_cb("_compare_params", _compare_params, _ORIG_COMPARE_PARAMS)(data)
    except (TypeError, ValueError) as exc:
        raise _BadRequest(f"Invalid number in request: {exc}") from exc
    system_prompt = data.get("system_prompt", "You are a helpful assistant.")
    return prompt, system_prompt, safe_models, params


def _model_result(
    path: str, *, response: str, error: str | None = None, time_ms: float = 0, **measured
) -> dict:
    """One shape for every per-model result: answered, failed, timed out."""
    result = {
        "model": os.path.basename(path).replace(".gguf", ""),
        "model_path": path,
        "path": path,
        "response": response,
        "time_ms": round(time_ms, 1),
        "tokens": 0,
        "tokens_per_sec": 0,
        "quality_score": 0,
        "ttft_ms": 0,
        "ram_delta_mb": 0,
        "model_size_mb": 0,
        "efficiency": 0,
        "response_chars": 0,
    }
    if error is not None:
        result["error"] = error
    result.update(measured)
    return result


_ORIG_MODEL_RESULT = _model_result


def _rss_mb() -> int:
    """This process's resident memory in MB (0 when the OS will not say)."""
    try:
        current_proc = resolve_cb("proc", proc, _ORIG_PROC)
        return current_proc.memory_info().rss // (1024 * 1024)
    except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
        return 0


_ORIG_RSS_MB = _rss_mb


def _infer_one(
    path: str, prompt: str, system_prompt: str, params: dict, threads_per_model: int | None
) -> dict:
    """Load one model and answer *prompt*. Never raises: failures become a result."""
    perf_profile = params.get("performance_profile", "balanced")
    model_size_mb = round(os.path.getsize(path) / (1024 * 1024)) if os.path.exists(path) else 0
    eff_ctx = resolve_cb(
        "_effective_n_ctx_for_path", _effective_n_ctx_for_path, _ORIG_EFFECTIVE_N_CTX_FOR_PATH
    )
    model_n_ctx = eff_ctx(path, params.get("n_ctx", 4096), perf_profile)
    name = os.path.basename(path).replace(".gguf", "")
    t_load = time.time()
    t0 = t_load
    load_ms = 0.0
    load_fn = resolve_cb("_get_or_load_model", _get_or_load_model, _ORIG_GET_OR_LOAD_MODEL)
    choose_batch = resolve_cb("_choose_n_batch", _choose_n_batch, _ORIG_CHOOSE_N_BATCH)
    build_msgs = resolve_cb("_build_messages", _build_messages, _ORIG_BUILD_MESSAGES)
    resp_text_fn = resolve_cb("_response_text", _response_text, _ORIG_RESPONSE_TEXT)
    tok_fn = resolve_cb("count_tokens", count_tokens, _ORIG_COUNT_TOKENS)
    rss_fn = resolve_cb("_rss_mb", _rss_mb, _ORIG_RSS_MB)
    result_fn = resolve_cb("_model_result", _model_result, _ORIG_MODEL_RESULT)
    try:
        llm = load_fn(
            path,
            model_n_ctx,
            n_threads_override=threads_per_model,
            n_batch_override=choose_batch(model_size_mb, perf_profile),
            speculative=params.get("speculative", False),
        )
        # what was loaded, not what was asked for
        speculative = "prompt_lookup" if getattr(llm, "draft_model", None) is not None else None
        # speed and RAM figures cover generation only; loading is reported apart
        t0 = time.time()
        load_ms = (t0 - t_load) * 1000
        ram_before = rss_fn()
        # stream=False: the whole C++ compute runs with the GIL released
        out = llm.create_chat_completion(
            messages=build_msgs(system_prompt, prompt, path),
            max_tokens=params.get("max_tokens", 512),
            temperature=params.get("temperature", 0.7),
            top_p=params.get("top_p", 0.95),
            repeat_penalty=params.get("repeat_penalty", 1.1),
            stream=False,
        )
        elapsed_ms = (time.time() - t0) * 1000
        text = resp_text_fn(out["choices"][0]["message"], "compare")
        usage = out.get("usage") or {}
        tokens = usage.get("completion_tokens", 0) or max(1, tok_fn(text))
    except Exception as exc:
        elapsed_ms = (time.time() - t0) * 1000
        print(f"[compare] ERROR {name}: {exc}", flush=True)  # xray: ignore[PY-004]
        response = f"ERROR loading/running model: {exc}"
        if params.get("speculative"):
            response += (
                " (speculative decoding was on: prompt lookup does not work on hybrid/"
                "recurrent models and needs RAM for n_ctx x vocab logits; turn it off and retry)"
            )
        return result_fn(
            path,
            response=response,
            error=str(exc),
            time_ms=elapsed_ms,
            load_time_ms=round(load_ms, 1),
            speculative="prompt_lookup" if params.get("speculative") else None,
            model_size_mb=model_size_mb,
        )
    tps = tokens / (elapsed_ms / 1000) if elapsed_ms > 0 else 0
    size_gb = model_size_mb / 1024
    efficiency = round(tps / size_gb, 2) if size_gb > 0 else 0
    ram_delta = max(0, rss_fn() - ram_before)
    print(  # xray: ignore[PY-004]
        f"[compare] OK {name}  {elapsed_ms:.0f}ms  {tokens}tok  {tps:.1f}t/s  "
        f"eff={efficiency:.1f}t/s/GB  ram+{ram_delta}MB",
        flush=True,
    )
    return result_fn(
        path,
        response=text,
        time_ms=elapsed_ms,
        load_time_ms=round(load_ms, 1),
        speculative=speculative,
        tokens=tokens,
        tokens_per_sec=round(tps, 1),
        ttft_ms=round(elapsed_ms / max(tokens, 1), 1),  # no TTFT with stream=False: a proxy
        ram_delta_mb=ram_delta,
        prompt_tokens=usage.get("prompt_tokens", 0),
        model_size_mb=model_size_mb,
        efficiency=efficiency,
        response_chars=len(text),
    )


_ORIG_INFER_ONE = _infer_one


def _run_models_parallel(
    prompt: str,
    system_prompt: str,
    paths: list[str],
    params: dict,
    on_result: Any = None,
) -> list[dict]:
    """Run every model at once; results in request order.

    *on_result(index, result)* is called as each model finishes (or times out),
    so a streaming caller can report it straight away.
    """
    perf_profile = params.get("performance_profile", "balanced")
    timeout = params.get("inference_timeout", DEFAULT_INFERENCE_TIMEOUT)
    plan_fn = resolve_cb(
        "_compute_parallel_plan", _compute_parallel_plan, _ORIG_COMPUTE_PARALLEL_PLAN
    )
    gov_slot = resolve_cb("_governor_slot", _governor_slot, _ORIG_GOVERNOR_SLOT)
    infer_fn = resolve_cb("_infer_one", _infer_one, _ORIG_INFER_ONE)
    result_fn = resolve_cb("_model_result", _model_result, _ORIG_MODEL_RESULT)

    max_workers, threads_per_model = plan_fn(paths, params.get("n_ctx", 4096), perf_profile)

    with gov_slot(app="llm_testbed", reason="benchmark_comparison") as gate:
        if gate.get("should_yield") and not gate.get("ignored"):
            max_workers = 1
        elif gate.get("memory_layout", {}).get("trim_recommended") and not gate.get("ignored"):
            max_workers = min(max_workers, max(1, int(gate["memory_layout"].get("max_workers", 1))))

        print(  # xray: ignore[PY-004]
            f"[compare] Dispatching {len(paths)} model(s) in parallel "
            f"(profile={perf_profile}, workers={max_workers}, threads/model={threads_per_model})...",
            flush=True,
        )
        t0 = time.time()
        results: dict[int, dict] = {}

        def _finish(idx: int, fut: concurrent.futures.Future) -> None:
            """Record model *idx*'s result (a thread error becomes a result) and report it."""
            try:
                result = fut.result()
            except Exception as exc:
                print(
                    f"[compare] THREAD ERROR {paths[idx]}: {exc}", flush=True
                )  # xray: ignore[PY-004]
                result = result_fn(paths[idx], response=f"❌ Thread error: {exc}", error=str(exc))
            results[idx] = result
            if on_result:
                on_result(idx, result)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(infer_fn, p, prompt, system_prompt, params, threads_per_model): i
                for i, p in enumerate(paths)
            }
            try:
                for fut in concurrent.futures.as_completed(futures, timeout=timeout):
                    _finish(futures[fut], fut)
            except concurrent.futures.TimeoutError:
                for fut, idx in futures.items():
                    if idx in results:
                        continue
                    if fut.done():  # finished between the timeout and here
                        _finish(idx, fut)
                        continue
                    fut.cancel()
                    print(
                        f"[compare] TIMEOUT {paths[idx]} after {timeout}s", flush=True
                    )  # xray: ignore[PY-004]
                    results[idx] = result_fn(
                        paths[idx],
                        response=f"⏱ Inference timed out after {timeout}s",
                        error="timeout",
                        time_ms=timeout * 1000,
                    )
                    if on_result:
                        on_result(idx, results[idx])
        print(  # xray: ignore[PY-004]
            f"[compare] All {len(paths)} models done in {time.time() - t0:.1f}s wall-clock",
            flush=True,
        )
        return [results[i] for i in range(len(paths))]


__all__ = [
    "_zen_adapter",
    "NO_ANSWER_LABEL",
    "_response_text",
    "_MODEL_CACHE_SIZE",
    "_model_cache",
    "_llama_load_lock",
    "_PERF_PROFILES",
    "_normalize_perf_profile",
    "_estimate_runtime_gb_for_path",
    "_choose_n_batch",
    "_effective_n_ctx_for_path",
    "_compute_parallel_plan",
    "_check_governor_for_load",
    "_governor_slot",
    "_get_or_load_model",
    "_evict_model_cache",
    "_build_messages",
    "proc",
    "MAX_PROMPT_TOKENS",
    "DEFAULT_INFERENCE_TIMEOUT",
    "MAX_INFERENCE_TIMEOUT",
    "_RateLimiter",
    "_rate_limiter",
    "_DEFAULT_JUDGE_PROMPT",
    "_BadRequest",
    "_judge_json",
    "_req_num",
    "_compare_params",
    "_compare_request",
    "_model_result",
    "_rss_mb",
    "_infer_one",
    "_run_models_parallel",
]
