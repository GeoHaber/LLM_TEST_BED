"""
LLM Model Comparator Backend
=============================
Serves system info, scans local models, and handles comparisons.

Uses **zen_core_libs** for hardware detection, model caching, token counting,
GGUF scanning, and build recommendations — avoiding code duplication.

Usage:
    python comparator_backend.py       → runs on port 8123
    python comparator_backend.py 9000  → runs on custom port

Endpoints:
    GET  /__system-info                → {cpu_count, memory_gb, model_count, has_llama_cpp, models: [...]}
    POST /__comparison/mixed           → {local_models, online_models, prompt, ...} → results
"""

import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any
from urllib.parse import parse_qs, urlparse

import psutil

# ── zen_core_libs — single source of truth for shared utilities ───────────────
# Hard dependency (listed in pyproject.toml). No try/except fallback stubs.
from zen_core_libs.common.system import (
    count_tokens,
    get_cpu_count,
    get_cpu_info,
    get_memory_gb,
)
from zen_core_libs.llm import ModelCache
from zen_core_libs.llm.gguf_utils import (
    background_fill_gguf_cache,
    estimate_model_memory_gb,
    extract_gguf_metadata,
    infer_metadata_from_filename,
    quantization_advisor,
)
from zen_core_libs.llm.inprocess_adapter import get_inprocess_adapter
from zen_core_libs.llm.native_build import build_status as _native_build_status_fn
from zen_core_libs.llm.native_build import ensure_native_build as ensure_native_llama_cpp
from zen_core_libs.llm.native_build import load_fingerprint as _load_saved_fingerprint
from zen_core_libs.llm.reply_text import answer_text

# ── Skill Lab & zen_eval imports ─────────────────────────────────────────────
import skill_optimizer
import skill_trainer
import zen_eval
from comparator.inference_runner import (
    _DEFAULT_JUDGE_PROMPT,
    _MODEL_CACHE_SIZE,
    _PERF_PROFILES,
    DEFAULT_INFERENCE_TIMEOUT,
    MAX_INFERENCE_TIMEOUT,
    MAX_PROMPT_TOKENS,
    NO_ANSWER_LABEL,
    _BadRequest,
    _build_messages,
    _check_governor_for_load,
    _choose_n_batch,
    _compare_params,
    _compare_request,
    _compute_parallel_plan,
    _effective_n_ctx_for_path,
    _estimate_runtime_gb_for_path,
    _evict_model_cache,
    _get_or_load_model,
    _governor_slot,
    _infer_one,
    _judge_json,
    _llama_load_lock,
    _model_cache,
    _model_result,
    _normalize_perf_profile,
    _rate_limiter,
    _RateLimiter,
    _req_num,
    _response_text,
    _rss_mb,
    _run_models_parallel,
    _zen_adapter,
    proc,
)
from comparator.models_discovery import (
    _ALLOWED_DOWNLOAD_HOSTS,
    _DISCOVERY_TTL,
    _INCOMPATIBLE_QUANT_SUFFIXES,
    _JOB_TTL_SEC,
    _MAX_JOBS,
    _MIN_MODEL_BYTES,
    _NOT_A_CHAT_MODEL,
    _PIP_FLAGS,
    _PIP_PACKAGE,
    _PIP_WHEEL_INDEX,
    _SCOUT_CACHE,
    _SCOUT_TTL,
    _SYSINFO_TTL,
    _TOOL_CATEGORIES,
    _TRUSTED_QUANTIZERS,
    _allowed_pip_argv,
    _annotate_model_fitness,
    _discover_hf_models,
    _discovery_cache,
    _discovery_lock,
    _download_jobs,
    _download_lock,
    _evict_jobs,
    _gguf_fill_lock,
    _gguf_fill_thread,
    _hf_card,
    _hf_gguf_models,
    _HubMissing,
    _install_jobs,
    _install_lock,
    _is_safe_download_dest,
    _is_safe_model_path,
    _job_timestamps,
    _llama_cpp_installed,
    _record_job,
    _run_download,
    _run_install,
    _sanitize_download_filename,
    _scout_hf_trending,
    _scout_lock,
    _scout_tool_ecosystem,
    _start_gguf_fill,
    _sysinfo_cache,
    _sysinfo_lock,
    _touch_job,
    default_model_dirs,
    default_models_root,
    get_gpu_info,
    get_llama_cpp_info,
    get_system_info,
    get_system_info_cached,
    recommend_llama_build,
    scan_gguf_models,
    scan_models,
    validate_download_url,
)
from comparator.results_db import (
    _DB_PATH,
    _db_connect,
    _db_init,
    _db_lock,
    _extract_balanced_json,
    _extract_scores_regex,
    _normalise_scores,
    _try_json,
    db_clear_elo,
    db_get_elo,
    db_get_results,
    db_save_result,
    db_update_elo,
    extract_judge_scores,
)
from comparator.skill_routes import SkillRoutesMixin
from skill_trainer import GovernorYieldError

# Vulkan GPU backend for llama-cpp-python. Must be set before llama_cpp is
# imported (every llama_cpp import in this process is lazy, so here is early
# enough). Multi-GPU: GGML_VK_VISIBLE_DEVICES=0,1.
os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", "0")

_rebuild_status = _native_build_status_fn  # callable → dict


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle each request in a separate thread so inference doesn't block the UI."""

    daemon_threads = True
    allow_reuse_address = True  # prevent "Address already in use" on restart


class ComparatorHandler(SkillRoutesMixin, BaseHTTPRequestHandler):
    """HTTP request handler for model comparator endpoints."""

    # Model directories resolved via zen_core_libs.common.models_root.models_root() SSOT.
    model_dirs = default_model_dirs()

    # ── CORS preflight ────────────────────────────────────────────────────────
    def do_OPTIONS(self) -> None:
        """Answer a CORS preflight."""
        try:
            self.send_response(204)
            self._cors_headers()
            self.end_headers()
        except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
            pass

    def do_GET(self) -> None:
        self._refusing_bad_requests(self._route_get)

    def do_POST(self) -> None:
        self._refusing_bad_requests(self._route_post)

    def _refusing_bad_requests(self, route) -> None:
        """Run a route; a _BadRequest it raises becomes a 400 that names the problem."""
        try:
            route()
        except _BadRequest as e:
            self._send_json(400, {"error": str(e)})

    def _route_get(self) -> None:
        """Send a GET to the handler for its path."""
        if self.path == "/__system-info":
            self._handle_system_info()
        elif self.path == "/__health":
            self._send_json(200, {"ok": True, "ts": time.time()})
        elif self.path == "/__build-status":
            self._send_json(
                200,
                _native_build_status_fn()
                if callable(_native_build_status_fn)
                else dict(_native_build_status_fn),
            )
        elif self.path == "/__config":
            self._send_json(
                200,
                {
                    "vk_devices": os.environ.get("GGML_VK_VISIBLE_DEVICES", "0"),
                    "default_inference_timeout": DEFAULT_INFERENCE_TIMEOUT,
                    "max_inference_timeout": MAX_INFERENCE_TIMEOUT,
                    "max_prompt_tokens": MAX_PROMPT_TOKENS,
                    "rate_limit": {
                        "max_requests": _rate_limiter._max,
                        "window_sec": _rate_limiter._window,
                    },
                },
            )
        elif self.path.startswith("/__discover-models"):
            self._handle_discover_models()
        elif self.path.startswith("/__scout"):
            self._handle_scout()
        elif self.path.startswith("/__tool-ecosystem"):
            self._handle_tool_ecosystem()
        elif self.path.startswith("/__download-status"):
            self._handle_download_status()
        elif self.path.startswith("/__install-status"):
            self._handle_install_status()
        # ── zen_eval GET endpoints ────────────────────────────────────────
        elif self.path.startswith("/__prompts"):
            self._handle_prompts_get()
        elif self.path.startswith("/__feedback"):
            self._handle_feedback_get()
        elif self.path.startswith("/__judge/conversation/"):
            self._handle_judge_conversation_get()
        elif self.path.startswith("/__gateway/stats"):
            self._handle_gateway_stats()
        elif self.path.startswith("/__gateway/routes"):
            self._handle_gateway_routes_get()
        elif self.path.startswith("/__results"):
            self._handle_results_get()
        elif self.path.startswith("/__elo"):
            self._handle_elo_get()
        # ── Skill Lab GET endpoints ───────────────────────────────────────
        elif self.path == "/__skill-lab/examples":
            self._handle_skill_lab_examples()
        elif self.path.startswith("/__skill-lab/stream/"):
            self._handle_skill_lab_stream()
        elif self.path.startswith("/__skill-lab/download/"):
            self._handle_skill_lab_download()
        elif self.path.startswith("/__skill-lab/status/"):
            self._handle_skill_lab_status()
        elif self.path in ("/", "/model_comparator.html", "/index.html"):
            # Serve the main HTML app directly from the backend
            html_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "model_comparator.html"
            )
            try:
                with open(html_path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self._cors_headers()
                self.end_headers()
                self.wfile.write(body)
            except FileNotFoundError:  # xray: ignore[QUAL-002]
                self._send_json(404, {"error": "model_comparator.html not found"})
            except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
                pass
        else:
            # Serve static assets (images, icons) from the same directory
            _STATIC_TYPES = {
                ".js": "application/javascript",
                ".css": "text/css",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".ico": "image/x-icon",
                ".svg": "image/svg+xml",
                ".webp": "image/webp",
            }
            _ext = os.path.splitext(self.path.split("?")[0])[1].lower()
            if _ext in _STATIC_TYPES:
                _static_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    os.path.basename(self.path.split("?")[0]),
                )
                try:
                    with open(_static_path, "rb") as f:
                        body = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", _STATIC_TYPES[_ext])
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self._cors_headers()
                    self.end_headers()
                    self.wfile.write(body)
                except FileNotFoundError:  # xray: ignore[QUAL-002]
                    self._send_json(404, {"error": "Static asset not found"})
                except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
                    pass
            else:
                self._send_json(404, {"error": "Not found"})

    def _client_ip(self) -> str:
        return self.client_address[0] if self.client_address else "unknown"

    def _route_post(self) -> None:
        """Parse the JSON body, apply the rate limit, and send a POST to its handler."""
        # A page on another site can send a text/plain or form POST with no CORS
        # preflight. Requiring JSON forces the preflight, which _cors_headers refuses.
        content_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._send_json(415, {"error": "POST bodies must be application/json"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body) if body else {}
        except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
            self._send_json(400, {"error": "Invalid JSON"})
            return

        # Rate-limit heavy POST endpoints
        if self.path in ("/__comparison/mixed", "/__comparison/stream", "/__chat"):
            if not _rate_limiter.allow(self._client_ip()):
                remaining = _rate_limiter.remaining(self._client_ip())
                self._send_json(
                    429,
                    {
                        "error": "Too many requests. Please wait a moment.",
                        "retry_after": 60,
                        "remaining": remaining,
                    },
                )
                return

        if self.path == "/__comparison/mixed":
            self._handle_comparison(data)
        elif self.path == "/__comparison/stream":
            self._handle_stream_comparison(data)
        elif self.path == "/__download-model":
            self._handle_download(data)
        elif self.path == "/__install-llama":
            self._handle_install_llama(data)
        elif self.path == "/__chat":
            self._handle_chat(data)
        # ── zen_eval POST endpoints ───────────────────────────────────────
        elif self.path == "/__prompts":
            self._handle_prompts_post(data)
        elif self.path == "/__prompts/alias":
            self._handle_prompt_alias(data)
        elif self.path == "/__feedback":
            self._handle_feedback_post(data)
        elif self.path == "/__feedback/human":
            self._handle_feedback_human(data)
        elif self.path == "/__judge/conversation":
            self._handle_judge_conversation(data)
        elif self.path == "/__judge/toolcall":
            self._handle_judge_toolcall(data)
        elif self.path == "/__gateway/routes":
            self._handle_gateway_routes_post(data)
        elif self.path == "/__gateway/resolve":
            self._handle_gateway_resolve(data)
        elif self.path == "/__results/save":
            self._handle_results_save(data)
        elif self.path == "/__elo/reset":
            db_clear_elo()
            self._send_json(200, {"ok": True})
        # ── Skill Lab POST endpoints ──────────────────────────────────────
        elif self.path == "/__skill-lab/upload":
            self._handle_skill_lab_upload(data)
        elif self.path == "/__skill-lab/analyze":
            self._handle_skill_lab_analyze(data)
        elif self.path == "/__skill-lab/update-config":
            self._handle_skill_lab_update_config(data)
        elif self.path == "/__skill-lab/regenerate":
            self._handle_skill_lab_analyze(data)  # same handler
        elif self.path.startswith("/__skill-lab/start/"):
            self._handle_skill_lab_start(data)
        elif self.path.startswith("/__skill-lab/stop/"):
            self._handle_skill_lab_stop(data)
        elif self.path.startswith("/__skill-lab/examples/") and self.path.endswith("/load"):
            self._handle_skill_lab_load_example(data)
        else:
            self._send_json(404, {"error": "Not found"})

    # ── Handlers ─────────────────────────────────────────────────────────────
    def _handle_system_info(self) -> None:
        """GET /__system-info: hardware, llama.cpp build and the scanned models."""
        try:
            info = get_system_info_cached(self.model_dirs)
            self._send_json(200, info)
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def _handle_results_get(self) -> None:
        """GET /__results?limit=50&offset=0"""
        qs = parse_qs(urlparse(self.path).query)
        limit = min(_req_num("limit", qs.get("limit", ["50"])[0], minimum=0), 500)
        offset = _req_num("offset", qs.get("offset", ["0"])[0], minimum=0)
        self._send_json(200, db_get_results(limit, offset))

    def _handle_results_save(self, data: dict) -> None:
        """POST /__results/save — persist a comparison result."""
        prompt = data.get("prompt", "")
        judge = data.get("judge_model", "")
        responses = data.get("responses", [])
        ts = data.get("timestamp", time.time())
        rid = db_save_result(prompt, judge, responses, ts)
        # Also update ELO
        db_update_elo(responses)
        self._send_json(201, {"ok": True, "id": rid})

    def _handle_elo_get(self) -> None:
        """GET /__elo — return persistent ELO rankings."""
        self._send_json(200, db_get_elo())

    def _handle_install_status(self) -> None:
        """GET /__install-status?job=<id>"""
        qs = parse_qs(urlparse(self.path).query)
        job_id = qs.get("job", [""])[0]
        with _install_lock:
            job = dict(_install_jobs.get(job_id) or {"state": "unknown"})
        self._send_json(200, job)

    def _handle_install_llama(self, data: dict) -> None:
        """POST /__install-llama — run pip install in background, stream log."""
        import uuid

        pip_cmd = str(data.get("pip", "pip install llama-cpp-python")).strip()
        if _allowed_pip_argv(pip_cmd) is None:
            self._send_json(
                400,
                {"ok": False, "error": "Only llama-cpp-python, installed the way the app offers"},
            )
            return
        job_id = str(uuid.uuid4())[:8]
        with _install_lock:
            _record_job(
                _install_jobs,
                job_id,
                {
                    "state": "starting",
                    "log": "",
                    "error": "",
                    "status_text": "Starting…",
                },
            )
        t = threading.Thread(target=_run_install, args=(job_id, pip_cmd), daemon=True)
        t.start()
        self._send_json(200, {"ok": True, "job_id": job_id})

    def _handle_download_status(self) -> None:
        """GET /__download-status?job=<id>"""
        qs = parse_qs(urlparse(self.path).query)
        job_id = qs.get("job", [""])[0]
        with _download_lock:
            job = dict(_download_jobs.get(job_id) or {"state": "unknown"})
        self._send_json(200, job)

    def _handle_download(self, data: dict) -> None:
        """POST /__download-model — fire a background download, return job_id immediately."""
        import uuid

        model = str(data.get("model", "")).strip()
        raw_dest = data.get("dest")
        default_dest = self.model_dirs[0] if self.model_dirs else str(default_models_root())
        if raw_dest is None or raw_dest == "":
            dest = default_dest
        elif not isinstance(raw_dest, str):
            self._send_json(400, {"ok": False, "error": "dest must be a directory path string"})
            return
        else:
            dest = raw_dest.strip() or default_dest

        if not model:
            self._send_json(400, {"ok": False, "error": "model is required"})
            return

        if not _is_safe_download_dest(dest, self.model_dirs):
            self._send_json(
                403,
                {"ok": False, "error": "Download destination outside allowed model directories"},
            )
            return

        job_id = str(uuid.uuid4())[:8]
        with _download_lock:
            _record_job(
                _download_jobs,
                job_id,
                {
                    "state": "starting",
                    "progress": 0,
                    "path": "",
                    "error": "",
                },
            )

        # Start the real work in a background thread so this request returns instantly
        t = threading.Thread(target=_run_download, args=(job_id, model, dest), daemon=True)
        t.start()

        self._send_json(200, {"ok": True, "job_id": job_id})

    def _handle_comparison(self, data: dict) -> None:
        """POST /__comparison/mixed: run the models, judge, answer once with JSON."""
        try:
            prompt, system_prompt, safe_models, params = _compare_request(data, self.model_dirs)
        except _BadRequest as e:
            self._send_json(400, {"error": str(e)})
            return
        try:
            if _llama_cpp_installed():
                responses = _run_models_parallel(prompt, system_prompt, safe_models, params)
            else:
                responses = [
                    _model_result(
                        p,
                        response="WARNING: llama-cpp-python not installed. Click Install in the sidebar.",
                        error="llama_cpp not installed",
                    )
                    for p in safe_models
                ]
            responses = self._judge_responses(responses, prompt, data, safe_models, params)
            self._send_json(
                200,
                {
                    "prompt": prompt,
                    "models_tested": len(data.get("local_models", []))
                    + len(data.get("online_models", [])),
                    "responses": responses,
                    "judge_model": data.get("judge_model"),
                    "timestamp": time.time(),
                },
            )
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def _handle_stream_comparison(self, data: dict) -> None:
        """POST /__comparison/stream: the same pipeline, reported as SSE events."""
        try:
            prompt, system_prompt, safe_models, params = _compare_request(data, self.model_dirs)
        except _BadRequest as e:
            self._send_json(400, {"error": str(e)})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self._cors_headers()
        self.end_headers()

        disconnected = False

        def _sse(event: str, payload: dict) -> None:
            """Write one SSE event; after a disconnect, write nothing more."""
            nonlocal disconnected
            if disconnected:
                return
            try:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                self.wfile.flush()
            except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
                disconnected = True
                print(
                    "[SSE] Client disconnected, suppressing further events", flush=True
                )  # xray: ignore[PY-004]

        try:
            if not _llama_cpp_installed():
                _sse("error", {"error": "llama-cpp-python not installed"})
                _sse("done", {})
                return
            for idx, path in enumerate(safe_models):
                _sse(
                    "model_start",
                    {
                        "model": os.path.basename(path).replace(".gguf", ""),
                        "model_index": idx,
                        "total_models": len(safe_models),
                    },
                )

            def _on_result(idx: int, result: dict) -> None:
                """Stream one finished model as token + model_done events."""
                _sse(
                    "token",
                    {
                        "model": result["model"],
                        "model_index": idx,
                        "token": result.get("response", ""),
                        "token_count": result.get("tokens", 0),
                        "elapsed_ms": round(result.get("time_ms", 0)),
                    },
                )
                _sse("model_done", {**result, "model_index": idx})

            responses = _run_models_parallel(
                prompt, system_prompt, safe_models, params, on_result=_on_result
            )
            judge_model = data.get("judge_model")
            if judge_model and safe_models:
                _sse("judge_start", {"judge_model": judge_model})
                responses = self._judge_responses(responses, prompt, data, safe_models, params)
                _sse("judge_done", {"responses": responses})
            _sse(
                "done",
                {
                    "prompt": prompt,
                    "models_tested": len(safe_models),
                    "responses": responses,
                    "judge_model": judge_model,
                    "timestamp": time.time(),
                },
            )
        except Exception as e:
            _sse("error", {"error": str(e)})

    def _judge_responses(
        self, responses: list[dict], prompt: str, data: dict, safe_models: list[str], params: dict
    ) -> list[dict]:
        """Score *responses* with the requested judge, chosen from validated models only."""
        judge_model = data.get("judge_model")
        if not (judge_model and safe_models):
            return responses
        judge_path = self._resolve_judge_path(judge_model, safe_models)
        if not judge_path:
            return responses
        judge_system_prompt = data.get("judge_system_prompt", "") or _DEFAULT_JUDGE_PROMPT
        return self._run_judge(responses, prompt, judge_path, judge_system_prompt, params)

    def _resolve_judge_path(self, judge_model: str, local_models: list[str]) -> str | None:
        """The judge model's path, or None. Never a file outside the model folders."""
        path = self._pick_judge_path(judge_model, local_models)
        return path if path and _is_safe_model_path(path, self.model_dirs) else None

    def _pick_judge_path(self, judge_model: str, local_models: list[str]) -> str | None:
        """local:best (largest model), an explicit path, or a basename among the models."""
        local_models = [p for p in local_models if _is_safe_model_path(p, self.model_dirs)]
        if judge_model == "local:best":
            # Pick the LARGEST model as judge — quality matters more than speed
            # for scoring. A 135M model can't judge a 9B model's output.
            # Exclude non-text models (mmproj, embedding) by name.
            candidates = [
                p
                for p in local_models
                if os.path.exists(p)
                and not any(
                    skip in os.path.basename(p).lower()
                    for skip in ("mmproj", "embed", "ggml-model")
                )
            ]
            if not candidates:
                candidates = local_models
            best = max(
                candidates,
                key=lambda p: os.path.getsize(p) if os.path.exists(p) else 0,
                default=None,
            )
            return best
        if judge_model and not judge_model.startswith("online:"):
            # Could be an explicit path passed through
            if os.path.exists(judge_model):
                return judge_model
            # Try to match by basename against local_models
            for p in local_models:
                if os.path.basename(p).lower().startswith(judge_model.lower()):
                    return p
        return None

    def _run_judge(
        self,
        responses: list[dict],
        original_prompt: str,
        judge_path: str | list[str],
        judge_system_prompt: str,
        params: dict,
        reference_answer: str = "",
    ) -> list[dict]:
        """Score each response using one or more judge models.

        Supports:
          - E1: Structured JSON output via response_format
          - E3: Multi-judge consensus (pass list of paths)
          - E4: Reference-guided judging (optional reference_answer)
        """
        if not _llama_cpp_installed():
            return responses

        # Normalise judge_path to list for multi-judge support (E3)
        judge_paths = judge_path if isinstance(judge_path, list) else [judge_path]

        for idx, r in enumerate(responses):
            if r.get("error"):
                continue

            all_judge_scores: list[float] = []
            all_judge_details: list[dict] = []

            for jp in judge_paths:
                judge_name = os.path.basename(jp).replace(".gguf", "")
                try:
                    llm = _get_or_load_model(jp, min(params.get("n_ctx", 4096), 8192))
                except Exception as load_err:
                    print(
                        f"[judge] WARN cannot load {judge_name}: {load_err}"
                    )  # xray: ignore[PY-004]
                    continue

                # Build user message — inject reference answer when provided (E4)
                user_msg = f"Original question: {original_prompt}\n\n"
                if reference_answer:
                    user_msg += f"Reference answer:\n{reference_answer}\n\n"
                user_msg += f"Model response:\n{r.get('response', '')}"

                for attempt in range(2):  # retry once on failure
                    try:
                        sys_prompt = (
                            judge_system_prompt
                            if attempt == 0
                            else (
                                "Rate the response quality 0-10. Output ONLY a JSON "
                                'object: {"overall": <number>}'
                            )
                        )
                        # E1: request structured JSON output
                        create_kwargs: dict = dict(
                            messages=_build_messages(sys_prompt, user_msg, jp),
                            max_tokens=512,
                            temperature=0.1,
                            stream=False,
                        )
                        try:
                            create_kwargs["response_format"] = {"type": "json_object"}
                            out = llm.create_chat_completion(**create_kwargs)
                        except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
                            # Fallback for models that don't support response_format
                            create_kwargs.pop("response_format", None)
                            out = llm.create_chat_completion(**create_kwargs)

                        _jmsg = out["choices"][0]["message"]  # type: ignore[index]
                        # content only: the score parser would read numbers out of a judge's reasoning
                        raw = answer_text(_jmsg, where=f"judge {judge_name}")
                        if not raw:
                            print(
                                f"[judge] WARN empty response from {judge_name} for {r['model']}",
                                flush=True,
                            )  # xray: ignore[PY-004]
                        else:
                            print(
                                f"[judge] raw ({judge_name}, len={len(raw)}): {raw[:200]}",
                                flush=True,
                            )  # xray: ignore[PY-004]
                        jd = extract_judge_scores(raw)
                        score = float(jd.get("overall", 0))
                        jd["judge_model"] = judge_name
                        all_judge_scores.append(score)
                        all_judge_details.append(jd)
                        break
                    except Exception as je:
                        print(  # xray: ignore[PY-004]
                            f"[judge] WARN attempt {attempt + 1} "
                            f"failed for {r['model']} ({judge_name}): {je}"
                        )

            if all_judge_scores:
                # Consensus: average across judges (E3)
                avg_score = round(sum(all_judge_scores) / len(all_judge_scores), 1)
                # Merge detail from first judge, add consensus info
                detail = all_judge_details[0].copy()
                detail["overall"] = avg_score
                if len(all_judge_details) > 1:
                    detail["consensus"] = {
                        "num_judges": len(all_judge_details),
                        "scores": [round(s, 1) for s in all_judge_scores],
                        "judges": [d.get("judge_model", "?") for d in all_judge_details],
                        "spread": round(max(all_judge_scores) - min(all_judge_scores), 1),
                    }
                r["judge_score"] = avg_score
                r["quality_score"] = avg_score
                r["judge_detail"] = detail
                print(
                    f"[judge] OK {r['model']}  score={avg_score:.1f}"  # xray: ignore[PY-004]
                    + (f" ({len(all_judge_scores)} judges)" if len(all_judge_scores) > 1 else "")
                )
            else:
                r["judge_score"] = 0
                r["quality_score"] = 0
                r["judge_detail"] = {
                    "overall": 0,
                    "error": "Judge failed after retries",
                }
        return responses

    def _handle_chat(self, data: dict) -> None:
        """POST /__chat: one chat turn with a local model from the model folders."""
        model_path = data.get("model_path", "").strip()
        if not model_path or not os.path.isfile(model_path):
            self._send_json(400, {"error": "Model file not found"})
            return
        # Validate path is inside configured model directories
        if not _is_safe_model_path(model_path, self.model_dirs):
            self._send_json(403, {"error": "Model path not allowed"})
            return
        system = data.get("system", "You are a helpful assistant.")
        messages = data.get("messages", [])
        max_tokens = min(_req_num("max_tokens", data.get("max_tokens", 512)), 2048)
        temperature = _req_num("temperature", data.get("temperature", 0.4), float)
        try:
            # Use zen_core_libs InProcessAdapter (single source of truth)
            global _zen_adapter  # xray: ignore[PY-006]
            if get_inprocess_adapter is not None:
                if _zen_adapter is None:
                    _zen_adapter = get_inprocess_adapter(max_models=8, default_n_ctx=4096)
                reply = _zen_adapter.chat(
                    model_path,
                    system=system,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                if not reply:  # the adapter returns "" for an empty or reasoning-only reply
                    reply = "[no answer from the model: empty, or reasoning only (thinking budget ran out)]"
            else:
                # Fallback: direct llama_cpp if zen_core_libs unavailable
                llm = _get_or_load_model(model_path, 4096)
                full_messages = (
                    _build_messages(system, messages[0]["content"] if messages else "", model_path)
                    if len(messages) <= 1
                    else [{"role": "system", "content": system}] + messages
                )
                try:
                    out = llm.create_chat_completion(
                        full_messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stream=False,
                    )
                except ValueError:  # xray: ignore[QUAL-002]
                    if full_messages and full_messages[0].get("role") == "system":
                        sys_text = full_messages.pop(0)["content"]
                        if full_messages and full_messages[0].get("role") == "user":
                            full_messages[0]["content"] = (
                                sys_text + "\n\n" + full_messages[0]["content"]
                            )
                        else:
                            full_messages.insert(0, {"role": "user", "content": sys_text})
                    out = llm.create_chat_completion(
                        full_messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stream=False,
                    )
                _cmsg = out["choices"][0]["message"]
                reply = _response_text(_cmsg, "chat")
            self._send_json(200, {"response": reply})
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def _handle_discover_models(self) -> None:
        """GET /__discover-models?q=&sort=trending&limit=30"""
        qs = parse_qs(urlparse(self.path).query)
        query = qs.get("q", [""])[0][:200]  # cap query length
        sort = qs.get("sort", ["trending"])[0]
        if sort not in ("trending", "downloads", "newest", "likes"):
            sort = "trending"
        try:
            limit = min(int(qs.get("limit", ["30"])[0]), 60)
        except ValueError, TypeError:
            limit = 30
        results = _discover_hf_models(query, sort, limit)
        self._send_json(200, {"models": results, "cached": bool(_discovery_cache)})

    def _cors_headers(self) -> None:
        """Add CORS headers; only localhost pages get an allow-origin."""
        origin = self.headers.get("Origin", "")
        # Only localhost pages (any port) may call cross-origin. Same-origin needs
        # no header. "null" is refused: it is file:// but also any sandboxed iframe.
        if re.match(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", origin):
            self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, data: Any) -> None:
        """Send *data* as a JSON response; a client that already left is ignored."""
        try:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)
        except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
            pass  # Client disconnected before response was sent

    def log_message(self, format, *args):
        """Log a request, dropping the noise from clients that disconnected."""
        msg = format % args
        if any(
            k in msg for k in ("ConnectionAbortedError", "BrokenPipeError", "ConnectionResetError")
        ):
            return  # Silently ignore client-disconnect noise
        print(f"[{self.log_date_time_string()}] {msg}")  # xray: ignore[PY-004]


def _kill_zombies_on_port(port: int) -> int:
    """Kill any leftover processes listening on *port*.  Returns count killed."""
    killed = 0
    my_pid = os.getpid()
    for conn in psutil.net_connections(kind="tcp"):
        if conn.laddr and conn.laddr.port == port and conn.status == "LISTEN":
            if conn.pid and conn.pid != my_pid:
                try:
                    victim = psutil.Process(conn.pid)
                    victim.terminate()
                    victim.wait(timeout=3)
                    killed += 1
                    print(
                        f"[cleanup] Killed zombie PID {conn.pid} on port {port}", flush=True
                    )  # xray: ignore[PY-004]
                except psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired:
                    pass
    return killed


def run_server(port: int = 8123) -> None:
    """Start the HTTP server."""
    # Ensure emoji/unicode in log lines don't crash on Windows cp1252 consoles
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
            pass
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
            pass

    # Kill any zombie processes from previous runs
    zombies = _kill_zombies_on_port(port)
    if zombies:
        print(
            f"[cleanup] Killed {zombies} zombie process(es) on port {port}", flush=True
        )  # xray: ignore[PY-004]
        time.sleep(0.5)  # let OS release the port

    # Auto-detect CPU and rebuild llama-cpp-python with native flags if needed
    ensure_native_llama_cpp()

    # Initialize zen_eval database
    zen_eval.init_db()
    print("[zen_eval] Database initialized")  # xray: ignore[PY-004]

    server = ThreadingHTTPServer(("127.0.0.1", port), ComparatorHandler)
    print(f"[OK] Comparator backend listening on http://127.0.0.1:{port}")  # xray: ignore[PY-004]
    print("   System info: /__system-info")  # xray: ignore[PY-004]
    print("   Comparison:  /__comparison/mixed")  # xray: ignore[PY-004]

    # Warm up the system-info cache in a background thread so the first
    # browser request returns instantly instead of waiting for GPU/CPU detection.
    def _warm_cache():
        """Fill the system-info cache in the background so the first page load is fast."""
        try:
            get_system_info_cached(ComparatorHandler.model_dirs)
            print("[cache] system-info warm-up done")  # xray: ignore[PY-004]
        except Exception as exc:
            print(f"[cache] warm-up error: {exc}")  # xray: ignore[PY-004]

    threading.Thread(target=_warm_cache, daemon=True).start()

    # Graceful shutdown on Ctrl+C / SIGTERM
    import signal

    def _shutdown(signum, frame):
        """Stop the server cleanly on SIGINT/SIGTERM."""
        print(
            f"\n[shutdown] Signal {signum} received, stopping server...", flush=True
        )  # xray: ignore[PY-004]
        server.shutdown()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        print("[shutdown] Server closed cleanly", flush=True)  # xray: ignore[PY-004]


__all__ = [
    "count_tokens",
    "get_cpu_count",
    "get_cpu_info",
    "get_memory_gb",
    "ModelCache",
    "background_fill_gguf_cache",
    "estimate_model_memory_gb",
    "extract_gguf_metadata",
    "infer_metadata_from_filename",
    "quantization_advisor",
    "get_inprocess_adapter",
    "_native_build_status_fn",
    "ensure_native_llama_cpp",
    "_load_saved_fingerprint",
    "answer_text",
    "skill_optimizer",
    "skill_trainer",
    "zen_eval",
    "GovernorYieldError",
    "_rebuild_status",
    "_zen_adapter",
    "ThreadingHTTPServer",
    "ComparatorHandler",
    "SkillRoutesMixin",
    "_kill_zombies_on_port",
    "run_server",
    "default_models_root",
    "default_model_dirs",
    "_INCOMPATIBLE_QUANT_SUFFIXES",
    "_MIN_MODEL_BYTES",
    "_NOT_A_CHAT_MODEL",
    "scan_gguf_models",
    "scan_models",
    "_gguf_fill_lock",
    "_gguf_fill_thread",
    "_start_gguf_fill",
    "get_gpu_info",
    "recommend_llama_build",
    "_annotate_model_fitness",
    "get_system_info",
    "_llama_cpp_installed",
    "get_llama_cpp_info",
    "_ALLOWED_DOWNLOAD_HOSTS",
    "validate_download_url",
    "_sysinfo_cache",
    "_sysinfo_lock",
    "_SYSINFO_TTL",
    "get_system_info_cached",
    "_discovery_cache",
    "_discovery_lock",
    "_DISCOVERY_TTL",
    "_TRUSTED_QUANTIZERS",
    "_HubMissing",
    "_hf_gguf_models",
    "_hf_card",
    "_discover_hf_models",
    "_MAX_JOBS",
    "_JOB_TTL_SEC",
    "_download_jobs",
    "_download_lock",
    "_install_jobs",
    "_install_lock",
    "_job_timestamps",
    "_evict_jobs",
    "_record_job",
    "_touch_job",
    "_is_safe_model_path",
    "_is_safe_download_dest",
    "_sanitize_download_filename",
    "_run_download",
    "_PIP_FLAGS",
    "_PIP_PACKAGE",
    "_PIP_WHEEL_INDEX",
    "_allowed_pip_argv",
    "_run_install",
    "_SCOUT_CACHE",
    "_SCOUT_TTL",
    "_scout_lock",
    "_TOOL_CATEGORIES",
    "_scout_hf_trending",
    "_scout_tool_ecosystem",
    "_DB_PATH",
    "_db_lock",
    "_db_connect",
    "_db_init",
    "db_save_result",
    "db_get_results",
    "db_get_elo",
    "db_update_elo",
    "db_clear_elo",
    "extract_judge_scores",
    "_extract_balanced_json",
    "_try_json",
    "_extract_scores_regex",
    "_normalise_scores",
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


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("Usage: comparator_backend.py [PORT]  (default port: 8123)")  # xray: ignore[PY-004]
        raise SystemExit(0)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
    run_server(port)
