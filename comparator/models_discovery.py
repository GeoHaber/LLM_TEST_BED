"""Model scanning, hardware detection, HF discovery/scout, and download/install workers."""

from __future__ import annotations

import importlib
import ipaddress
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse, urlsplit

from zen_core_libs.common.system import (
    get_cpu_count,
    get_cpu_info,
    get_memory_gb,
)
from zen_core_libs.llm.gguf_utils import (
    background_fill_gguf_cache,
    estimate_model_memory_gb,
    extract_gguf_metadata,
    quantization_advisor,
)
from zen_core_libs.llm.native_build import build_status as _native_build_status_fn
from zen_core_libs.llm.native_build import load_fingerprint as _load_saved_fingerprint

from comparator import resolve_cb

_ORIG_GET_CPU_INFO = get_cpu_info
_ORIG_GET_CPU_COUNT = get_cpu_count
_ORIG_GET_MEMORY_GB = get_memory_gb
_ORIG_EXTRACT_GGUF_METADATA = extract_gguf_metadata
_ORIG_ESTIMATE_MODEL_MEMORY_GB = estimate_model_memory_gb
_ORIG_QUANTIZATION_ADVISOR = quantization_advisor
_ORIG_BACKGROUND_FILL_GGUF_CACHE = background_fill_gguf_cache
_ORIG_NATIVE_BUILD_STATUS_FN = _native_build_status_fn
_ORIG_LOAD_SAVED_FINGERPRINT = _load_saved_fingerprint


def default_models_root() -> Path:
    """Resolve the SSOT model directory via ``zen_core_libs.common.models_root.models_root()``."""
    try:
        from zen_core_libs.common.models_root import models_root

        return Path(models_root())
    except ImportError:
        env_root = os.environ.get("MODELS_ROOT", "").strip()
        if env_root:
            return Path(env_root)
        return Path("C:/Ai/Models") if os.name == "nt" else Path.home() / "AI" / "Models"


def default_model_dirs() -> list[str]:
    """Return deduplicated model directories with ``models_root()`` as the primary SSOT."""
    root = default_models_root()
    candidates = [
        str(root),
        os.environ.get("MODELS_ROOT", ""),
        os.environ.get("ZENAI_MODEL_DIR", ""),
        os.environ.get("SWARM_MODELS_DIR", ""),
        str(Path.home() / "AI" / "Models"),
    ]
    seen: set[str] = set()
    deduped: list[str] = []
    for d in candidates:
        if not d or not Path(d).is_dir():
            continue
        key = str(Path(d).resolve()).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(d)
    return deduped or [str(root)]


# ── Application-specific model scanning (enriched schema for API responses) ──

# BitNet / IQ1-3 style quants need a special llama.cpp build and fail to load.
_INCOMPATIBLE_QUANT_SUFFIXES = ("i2_s", "i1", "i2", "i3")
_MIN_MODEL_BYTES = 50 * 1024 * 1024  # smaller is a partial download
# Files that sit beside a model (or live in audio/TTS dirs) that are not chat LLMs:
# vision projectors, MTP draft heads, Supertonic TTS models, and shards 2..N.
_NOT_A_CHAT_MODEL = re.compile(
    r"^mmproj|(?:^|[-_.])mtp(?:[-_.]|$)|^supertonic|-(?!00001)\d{5}-of-\d{5}$",
    re.IGNORECASE,
)
_NON_LLM_SUBDIRS = {"audio", "tts", "supertonic", "upscalers"}


def scan_gguf_models(dirs: list[str] | None = None) -> list[dict]:
    """Scan directories for .gguf model files, enriched with GGUF metadata.

    Uses zen_core_libs primitives for metadata extraction and caching.
    Returns dicts sorted by name, with keys: id, path, name (the filename),
    size_mb, size_gb, architecture, context_length, quantization, parameters,
    embedding_length. Skips partial downloads (< 50 MB), quant formats stock
    llama.cpp cannot load, projector/draft-head/later-shard files, and a
    filename already found in an earlier dir.
    """
    if not dirs:
        dirs = [str(default_models_root())]
    extract_meta = resolve_cb(
        "extract_gguf_metadata", extract_gguf_metadata, _ORIG_EXTRACT_GGUF_METADATA
    )
    start_fill = resolve_cb("_start_gguf_fill", _start_gguf_fill, _ORIG_START_GGUF_FILL)
    models = []
    all_paths = []
    seen: set[str] = set()
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in p.rglob("*.gguf"):
            if any(part.lower() in _NON_LLM_SUBDIRS for part in f.relative_to(p).parts[:-1]):
                continue
            stem = f.stem.lower()
            if any(
                stem.endswith(f"-{q}") or stem.endswith(f"_{q}")
                for q in _INCOMPATIBLE_QUANT_SUFFIXES
            ):
                continue
            if _NOT_A_CHAT_MODEL.search(f.stem):
                continue
            key = f.name.lower()
            if key in seen:
                continue
            try:
                size_bytes = f.stat().st_size
            except OSError:
                continue
            if size_bytes < _MIN_MODEL_BYTES:
                continue
            seen.add(key)
            try:
                meta = extract_meta(str(f))
            except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
                meta = {}  # unreadable header: still list the file, loading reports why
            models.append(
                {
                    "id": f.name,
                    "path": str(f),
                    "name": f.name,
                    "size_mb": round(size_bytes / (1024 * 1024)),
                    "size_gb": round(size_bytes / (1024**3), 2),
                    "architecture": meta.get("architecture", ""),
                    "context_length": meta.get("context_length", 0),
                    "quantization": meta.get("quantization", ""),
                    "parameters": meta.get("parameters", ""),
                    "embedding_length": meta.get("embedding_length", 0),
                }
            )
            all_paths.append(str(f))
    models.sort(key=lambda m: m["name"].lower())
    # Kick off background thread to fill GGUF header cache for next request
    if all_paths:
        start_fill(all_paths)
    return models


_ORIG_SCAN_GGUF_MODELS = scan_gguf_models
# ─ Alias for backward compat — tests call cb.scan_models() ──────────────────
scan_models = scan_gguf_models

_gguf_fill_lock = threading.Lock()
_ORIG_GGUF_FILL_LOCK = _gguf_fill_lock
_gguf_fill_thread: threading.Thread | None = None


def _start_gguf_fill(paths: list[str]) -> None:
    """Read GGUF headers into the metadata cache in the background, one fill at a time."""
    global _gguf_fill_thread
    bg_fill = resolve_cb(
        "background_fill_gguf_cache",
        background_fill_gguf_cache,
        _ORIG_BACKGROUND_FILL_GGUF_CACHE,
    )
    fill_lock = resolve_cb("_gguf_fill_lock", _gguf_fill_lock, _ORIG_GGUF_FILL_LOCK)
    cb = sys.modules.get("comparator_backend")
    with fill_lock:
        current_thread = (
            getattr(cb, "_gguf_fill_thread")
            if cb is not None and hasattr(cb, "_gguf_fill_thread")
            else _gguf_fill_thread
        )
        if current_thread is not None and current_thread.is_alive():
            return  # every scan asks; a running fill already covers these models
        t = threading.Thread(target=bg_fill, args=(paths,), daemon=True, name="gguf-header-fill")
        _gguf_fill_thread = t
        if cb is not None and hasattr(cb, "_gguf_fill_thread"):
            setattr(cb, "_gguf_fill_thread", t)
        t.start()


_ORIG_START_GGUF_FILL = _start_gguf_fill


# ── Hardware detection & build recommendations ──────────────────────────────


def get_gpu_info() -> list[dict]:
    """Detect GPUs. Returns list of dicts with name/vendor/vram_gb/backend."""
    gpus: list[dict] = []
    # Try NVIDIA via nvidia-smi
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            timeout=5,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                gpus.append(
                    {
                        "name": parts[0],
                        "vendor": "NVIDIA",
                        "vram_gb": round(float(parts[1]) / 1024, 1),
                        "backend": "CUDA",
                    }
                )
    except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
        pass
    # Try WMI on Windows (catches AMD / Intel iGPU)
    if not gpus and sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["wmic", "path", "win32_videocontroller", "get", "Name,AdapterRAM", "/format:csv"],
                timeout=5,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for line in out.strip().splitlines()[1:]:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    vram = int(parts[1]) / (1024**3) if parts[1].isdigit() else 0
                    name = parts[2]
                    vendor = (
                        "AMD"
                        if "AMD" in name.upper() or "RADEON" in name.upper()
                        else "NVIDIA"
                        if "NVIDIA" in name.upper()
                        else "Intel"
                        if "INTEL" in name.upper()
                        else "Unknown"
                    )
                    backend = (
                        "CUDA"
                        if vendor == "NVIDIA"
                        else "ROCm/Vulkan"
                        if vendor == "AMD"
                        else "DirectML"
                    )
                    gpus.append(
                        {
                            "name": name,
                            "vendor": vendor,
                            "vram_gb": round(vram, 1),
                            "backend": backend,
                        }
                    )
        except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
            pass
    return gpus


_ORIG_GET_GPU_INFO = get_gpu_info


def recommend_llama_build(cpu: dict | None = None, gpus: list | None = None) -> dict:
    """Recommend best llama.cpp build based on detected hardware.

    ``pip`` is the exact command the UI posts to /__install-llama, so it must
    start with "pip install llama-cpp-python" or that endpoint refuses it.
    """
    pip = "pip install llama-cpp-python"
    for g in gpus if isinstance(gpus, list) else []:
        gd = g if isinstance(g, dict) else {}
        backend = gd.get("backend", "")
        vendor = gd.get("vendor", "").upper()
        name = gd.get("name", "GPU")
        if "CUDA" in backend or "NVIDIA" in vendor:
            return {
                "build": "CUDA (GPU)",
                "flag": "cuda",
                "pip": pip
                + " --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124",
                "reason": f"{name} → GPU acceleration via CUDA",
                "note": "Fastest option: runs models on the GPU",
            }
        if "ROCm" in backend or "Vulkan" in backend or "AMD" in vendor:
            return {
                # the install button can only run the stock wheel, which is CPU-only
                "build": "CPU wheel (Vulkan needs a source build)",
                "flag": "rocm",
                "pip": pip,
                "reason": f"{name} found, but this installs the CPU build; for the GPU, "
                "reinstall with CMAKE_ARGS=-DGGML_VULKAN=on",
                "note": "GPU acceleration is not part of this install",
            }
    cpu = cpu or {}
    if cpu.get("avx512"):
        return {
            "build": "CPU (AVX-512)",
            "flag": "avx512",
            "pip": pip,
            "reason": "CPU supports AVX-512 → fastest CPU inference",
            "note": "Best CPU performance on processors with AVX-512",
        }
    if cpu.get("avx2"):
        return {
            "build": "CPU (AVX2)",
            "flag": "avx2",
            "pip": pip,
            "reason": "CPU supports AVX2",
            "note": "The default pre-built wheel already uses AVX2",
        }
    return {
        "build": "CPU (OpenBLAS)",
        "flag": "cpu",
        "pip": pip,
        # not detected is not absent: CPU flags are unreadable on some OSes
        "reason": "AVX2 and a supported GPU were not detected (detection may be "
        "unavailable on this OS) → stock CPU build",
        "note": "Performance will be limited",
    }


_ORIG_RECOMMEND_LLAMA_BUILD = recommend_llama_build


def _annotate_model_fitness(models: list[dict], mem_gb: float, vram_gb: float) -> None:
    """Mark each model with its memory estimate and whether it fits RAM / VRAM.

    *mem_gb* and *vram_gb* are the figures reported to the user, so the verdict
    never disagrees with the numbers shown beside it.
    """
    estimate_mem = resolve_cb(
        "estimate_model_memory_gb",
        estimate_model_memory_gb,
        _ORIG_ESTIMATE_MODEL_MEMORY_GB,
    )
    for m in models:
        est = estimate_mem(m.get("size_mb", 0), m.get("quantization", ""))
        m["estimated_memory_gb"] = est
        m["fits_ram"] = est <= mem_gb
        m["fits_vram"] = vram_gb > 0 and est <= vram_gb


_ORIG_ANNOTATE_MODEL_FITNESS = _annotate_model_fitness


def get_system_info(model_dirs: list[str] | None = None) -> dict:
    """Return comprehensive system info dict for the frontend."""
    cpu = resolve_cb("get_cpu_info", get_cpu_info, _ORIG_GET_CPU_INFO)()
    gpus = resolve_cb("get_gpu_info", get_gpu_info, _ORIG_GET_GPU_INFO)()
    models = resolve_cb("scan_gguf_models", scan_gguf_models, _ORIG_SCAN_GGUF_MODELS)(model_dirs)
    llama = resolve_cb("get_llama_cpp_info", get_llama_cpp_info, _ORIG_GET_LLAMA_CPP_INFO)()
    build_rec = resolve_cb(
        "recommend_llama_build", recommend_llama_build, _ORIG_RECOMMEND_LLAMA_BUILD
    )(cpu, gpus)
    mem_gb = round(resolve_cb("get_memory_gb", get_memory_gb, _ORIG_GET_MEMORY_GB)(), 1)
    vram_gb = round(sum(g.get("vram_gb", 0) for g in gpus), 1)
    quant_advice = resolve_cb(
        "quantization_advisor", quantization_advisor, _ORIG_QUANTIZATION_ADVISOR
    )(mem_gb, vram_gb)
    resolve_cb("_annotate_model_fitness", _annotate_model_fitness, _ORIG_ANNOTATE_MODEL_FITNESS)(
        models, mem_gb, vram_gb
    )
    return {
        "cpu_count": cpu.get(
            "cores", resolve_cb("get_cpu_count", get_cpu_count, _ORIG_GET_CPU_COUNT)()
        ),
        "cpu_name": cpu.get("name", ""),
        "cpu_brand": cpu.get("brand", "Unknown"),
        "cpu_avx2": bool(cpu.get("avx2")),
        "cpu_avx512": bool(cpu.get("avx512")),
        "memory_gb": mem_gb,
        "gpus": gpus,
        "vram_gb": vram_gb,
        "models": models,
        "model_count": len(models),
        "recommended_build": build_rec,
        "quant_advice": quant_advice,
        "has_llama_cpp": llama["installed"],
        "llama_cpp_version": llama["version"],
        "timestamp": time.time(),
    }


_ORIG_GET_SYSTEM_INFO = get_system_info


def _llama_cpp_installed() -> bool:
    """True when llama-cpp-python imports; a real import, not just a find_spec lookup."""
    try:
        importlib.import_module("llama_cpp")
    except ImportError:
        return False
    return True


def get_llama_cpp_info() -> dict:
    """Return llama.cpp version and recommended build for this hardware."""
    installed = False
    version = None  # None (not a truthy string) so frontend can check falsiness
    try:
        import llama_cpp  # pyright: ignore[reportMissingImports] -- optional native build, absent in CI

        installed = True
        version = getattr(llama_cpp, "__version__", "installed") or "installed"
    except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
        pass

    load_fp = resolve_cb(
        "_load_saved_fingerprint", _load_saved_fingerprint, _ORIG_LOAD_SAVED_FINGERPRINT
    )
    build_status = resolve_cb(
        "_native_build_status_fn", _native_build_status_fn, _ORIG_NATIVE_BUILD_STATUS_FN
    )
    saved = load_fp() if callable(load_fp) else None
    status = build_status() if callable(build_status) else {}
    return {
        "installed": installed,
        "version": version,
        "native_build": saved is not None,
        "cpu_fingerprint": saved.get("cpu", "") if isinstance(saved, dict) else "",
        "build_status": status.get("state", "idle") if isinstance(status, dict) else "idle",
    }


_ORIG_GET_LLAMA_CPP_INFO = get_llama_cpp_info


# ─ URL validation (SSRF prevention) ──────────────────────────────────────────

# Allowed HTTPS hosts for model downloads
_ALLOWED_DOWNLOAD_HOSTS = {
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "releases.githubusercontent.com",
    "gitlab.com",
    "ollama.com",
}


def validate_download_url(url: str) -> bool:
    """Validate a download URL for safety (prevent SSRF).

    Returns True only if the URL:
      - Uses HTTPS scheme
      - Targets an allowed host
      - Does not resolve to a private/loopback IP
    """
    try:
        parsed = urlparse(url)
    except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
        return False

    # Only HTTPS allowed
    if parsed.scheme not in ("https",):
        return False

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return False

    # Block loopback and private IPs
    try:
        addr = ipaddress.ip_address(hostname)
        if addr.is_private or addr.is_loopback or addr.is_reserved:
            return False
    except ValueError:  # xray: ignore[QUAL-002]
        # Not an IP literal — that's fine, check hostname
        pass

    # Block localhost names
    if hostname == "localhost":  # IP literals were already rejected above
        return False

    # Check against allowed hosts
    if hostname not in _ALLOWED_DOWNLOAD_HOSTS:
        return False

    return True


_ORIG_VALIDATE_DOWNLOAD_URL = validate_download_url


# ─ System info cache (hardware detection is slow on first call) ───────────────
_sysinfo_cache: dict | None = None
_sysinfo_lock = threading.Lock()
_SYSINFO_TTL = 60  # seconds — rescan models each minute, hw rarely changes


def get_system_info_cached(model_dirs: list[str] | None = None) -> dict:
    """Return system info, recomputing only after TTL expires."""
    global _sysinfo_cache  # xray: ignore[PY-006]
    cb = sys.modules.get("comparator_backend")
    with _sysinfo_lock:
        current_cache = (
            getattr(cb, "_sysinfo_cache")
            if cb is not None and hasattr(cb, "_sysinfo_cache")
            else _sysinfo_cache
        )
        if current_cache is not None:
            age = time.time() - current_cache.get("_cache_ts", 0)
            if age < _SYSINFO_TTL:
                # Refresh model list inline (fast) while keeping cached hw data
                fresh_models = resolve_cb(
                    "scan_gguf_models", scan_gguf_models, _ORIG_SCAN_GGUF_MODELS
                )(model_dirs)
                resolve_cb(
                    "_annotate_model_fitness",
                    _annotate_model_fitness,
                    _ORIG_ANNOTATE_MODEL_FITNESS,
                )(fresh_models, current_cache["memory_gb"], current_cache["vram_gb"])
                result = dict(current_cache)
                result["models"] = fresh_models
                result["model_count"] = len(fresh_models)
                return result
        info = resolve_cb("get_system_info", get_system_info, _ORIG_GET_SYSTEM_INFO)(model_dirs)
        info["_cache_ts"] = time.time()
        _sysinfo_cache = info
        if cb is not None and hasattr(cb, "_sysinfo_cache"):
            setattr(cb, "_sysinfo_cache", info)
        return info


# ─ HF Model Discovery cache ──────────────────────────────────────────────────
_discovery_cache: dict[str, dict] = {}  # cache_key → {ts, data}
_ORIG_DISCOVERY_CACHE = _discovery_cache
_discovery_lock = threading.Lock()
_DISCOVERY_TTL = 900  # 15 minutes

_TRUSTED_QUANTIZERS = {
    "bartowski",
    "mradermacher",
    "unsloth",
    "TheBloke",
    "QuantFactory",
    "MaziyarPanahi",
    "lmstudio-community",
}


class _HubMissing(Exception):
    """huggingface_hub is not installed."""

    message = "huggingface_hub not installed"


def _hf_gguf_models(**query: Any) -> list:
    """GGUF models from the HuggingFace API (raises _HubMissing without the library)."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise _HubMissing from exc
    return list(HfApi().list_models(filter="gguf", **query))


_ORIG_HF_GGUF_MODELS = _hf_gguf_models


def _hf_card(m: Any) -> dict:
    """One description of a HuggingFace model, shared by Discover, Scout and the ecosystem."""
    mid = m.id or ""
    author = mid.split("/")[0] if "/" in mid else ""
    return {
        "id": m.id,
        "author": author,
        "trusted": author in _TRUSTED_QUANTIZERS,
        "downloads": getattr(m, "downloads", 0) or 0,
        "likes": getattr(m, "likes", 0) or 0,
        "lastModified": str(getattr(m, "last_modified", "") or ""),
        "tags": list(getattr(m, "tags", []) or []),
        "pipeline": getattr(m, "pipeline_tag", "") or "",
    }


_ORIG_HF_CARD = _hf_card


def _discover_hf_models(query: str = "", sort: str = "trending", limit: int = 30) -> list[dict]:
    """Search HuggingFace for GGUF models. Uses huggingface_hub API."""
    cache_key = f"{query}|{sort}|{limit}"
    cache = resolve_cb("_discovery_cache", _discovery_cache, _ORIG_DISCOVERY_CACHE)
    with _discovery_lock:
        cached = cache.get(cache_key)
        if cached and time.time() - cached["ts"] < _DISCOVERY_TTL:
            return cached["data"]

    hf_models_fn = resolve_cb("_hf_gguf_models", _hf_gguf_models, _ORIG_HF_GGUF_MODELS)
    hf_card_fn = resolve_cb("_hf_card", _hf_card, _ORIG_HF_CARD)
    try:
        kwargs: dict[str, Any] = {"limit": min(limit, 60)}
        if sort == "trending":
            kwargs["sort"] = "trendingScore"
        elif sort == "downloads":
            kwargs["sort"] = "downloads"
        elif sort == "newest":
            kwargs["sort"] = "lastModified"
        elif sort == "likes":
            kwargs["sort"] = "likes"

        if query.strip():
            kwargs["search"] = query.strip()

        results = [hf_card_fn(m) for m in hf_models_fn(**kwargs)]
        with _discovery_lock:
            cache[cache_key] = {"ts": time.time(), "data": results}
        return results
    except _HubMissing:
        return [{"error": _HubMissing.message}]
    except Exception as exc:
        return [{"error": str(exc)}]


# ─ Download & Install job tracking (bounded + TTL eviction) ─────────────────
_MAX_JOBS = 200
_JOB_TTL_SEC = 3600.0
_download_jobs: dict[str, dict] = {}  # job_id → {state, progress, path, error}
_ORIG_DOWNLOAD_JOBS = _download_jobs
_download_lock = threading.Lock()
_install_jobs: dict[str, dict] = {}  # job_id → {state, log, error, status_text}
_ORIG_INSTALL_JOBS = _install_jobs
_install_lock = threading.Lock()
_job_timestamps: dict[tuple[int, str], float] = {}


def _evict_jobs(
    jobs: dict[str, dict], max_jobs: int = _MAX_JOBS, ttl: float = _JOB_TTL_SEC
) -> None:
    """Evict TTL-expired finished jobs and cap *jobs* to *max_jobs* (must hold lock)."""
    now = time.monotonic()
    store_id = id(jobs)
    expired = [
        jid
        for jid, info in jobs.items()
        if info.get("state") in ("done", "error")
        and (now - _job_timestamps.get((store_id, jid), now)) >= ttl
    ]
    for jid in expired:
        jobs.pop(jid, None)
        _job_timestamps.pop((store_id, jid), None)

    while len(jobs) >= max_jobs:
        finished = next(
            (jid for jid, info in jobs.items() if info.get("state") in ("done", "error")),
            None,
        )
        victim = finished if finished is not None else next(iter(jobs))
        jobs.pop(victim, None)
        _job_timestamps.pop((store_id, victim), None)


def _record_job(jobs: dict[str, dict], job_id: str, payload: dict) -> None:
    """Insert a job entry after evicting stale/excess jobs (must hold lock)."""
    _evict_jobs(jobs)
    jobs[job_id] = payload
    _job_timestamps[(id(jobs), job_id)] = time.monotonic()


def _touch_job(jobs: dict[str, dict], job_id: str, **kw: Any) -> None:
    """Update a job entry and refresh its timestamp (must hold lock)."""
    if job_id in jobs:
        jobs[job_id].update(kw)
        _job_timestamps[(id(jobs), job_id)] = time.monotonic()


def _is_safe_model_path(path: str, model_dirs: list[str]) -> bool:
    """Check that *path* is a .gguf file inside one of *model_dirs*.

    Prevents path-traversal attacks (e.g. loading /etc/passwd via the API).
    """
    if not path or not path.lower().endswith(".gguf"):
        return False
    try:
        real = os.path.realpath(path)
    except OSError, ValueError:
        return False
    for d in model_dirs:
        try:
            if real.startswith(os.path.realpath(d) + os.sep):
                return True
        except OSError, ValueError:
            continue
    return False


def _is_safe_download_dest(dest: str, model_dirs: list[str]) -> bool:
    """Check that *dest* resolves inside *model_dirs* or the SSOT models root."""
    if not isinstance(dest, str) or not dest.strip() or "\x00" in dest:
        return False
    try:
        resolved_dest = Path(dest).resolve()
    except OSError, ValueError:
        return False
    allowed_roots: list[Path] = []
    for d in model_dirs:
        if d:
            try:
                allowed_roots.append(Path(d).resolve())
            except OSError, ValueError:
                continue
    for fallback_root in (default_models_root(), Path.home() / "AI" / "Models"):
        try:
            allowed_roots.append(fallback_root.resolve())
        except OSError, ValueError:
            pass
    return any(resolved_dest.is_relative_to(root) for root in allowed_roots)


def _sanitize_download_filename(raw_name: str) -> str | None:
    """Validate a single filename extracted from a download URL or repo name."""
    if not raw_name or raw_name in (".", ".."):
        return None
    if "/" in raw_name or "\\" in raw_name:
        return None
    if any(ord(c) < 32 or ord(c) == 127 for c in raw_name):
        return None
    decoded = unquote(raw_name)
    if not decoded or decoded in (".", ".."):
        return None
    if "/" in decoded or "\\" in decoded:
        return None
    if any(ord(c) < 32 or ord(c) == 127 for c in decoded):
        return None
    return raw_name


_ORIG_SANITIZE_DOWNLOAD_FILENAME = _sanitize_download_filename


def _run_download(job_id: str, model: str, dest: str) -> None:
    """Background download worker — updates _download_jobs[job_id]."""
    jobs = resolve_cb("_download_jobs", _download_jobs, _ORIG_DOWNLOAD_JOBS)
    validate_url = resolve_cb(
        "validate_download_url", validate_download_url, _ORIG_VALIDATE_DOWNLOAD_URL
    )
    sanitize_name = resolve_cb(
        "_sanitize_download_filename",
        _sanitize_download_filename,
        _ORIG_SANITIZE_DOWNLOAD_FILENAME,
    )

    def _upd(**kw: Any) -> None:
        """Update this download job's status under the lock."""
        with _download_lock:
            _touch_job(jobs, job_id, **kw)

    _upd(state="downloading", progress=5, message="Starting…")
    try:
        dest_resolved = Path(dest).resolve()
        os.makedirs(dest_resolved, exist_ok=True)
        from huggingface_hub import hf_hub_download, snapshot_download

        # Determine repo_id and filename
        if model.lower().startswith("http"):  # nosec B310 — URL validated below
            # Validate URL for SSRF prevention
            if not validate_url(model):
                _upd(
                    state="error",
                    progress=0,
                    message="Download URL not allowed (must be HTTPS from trusted hosts)",
                    error="URL validation failed",
                )
                return
            # Direct URL — stream download with progress
            import urllib.request as _ur

            url_path = urlsplit(model).path
            raw_last = url_path.rsplit("/", 1)[-1]
            if any(seg in (".", "..") for seg in url_path.split("/")):
                raw_last = ""
            filename = sanitize_name(PurePosixPath(url_path).name) if raw_last else None
            if not filename:
                _upd(
                    state="error",
                    progress=0,
                    message="Invalid download filename in URL",
                    error="Invalid filename",
                )
                return
            out_path_obj = (dest_resolved / filename).resolve()
            if not out_path_obj.is_relative_to(dest_resolved):
                _upd(
                    state="error",
                    progress=0,
                    message="Download path escapes destination directory",
                    error="Path traversal blocked",
                )
                return
            out_path = str(out_path_obj)
            _upd(state="downloading", progress=10, message=f"Connecting to {filename}…")

            def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
                """urlretrieve progress callback: report percent done (capped at 99 until finished)."""
                if total_size > 0:
                    pct = min(99, int(block_num * block_size * 100 / total_size))
                    _upd(progress=pct, message=f"Downloading {filename}… {pct}%")

            _ur.urlretrieve(model, out_path, reporthook=_reporthook)  # nosec B310

        elif model.count("/") >= 2:
            # "owner/repo/file.gguf"
            parts = model.split("/", 2)
            repo_id = "/".join(parts[:2])
            filename = parts[2]
            if (
                not filename
                or filename.startswith(("/", "\\"))
                or "\\" in filename
                or any(ord(c) < 32 or ord(c) == 127 for c in filename)
                or any(p in ("", ".", "..") for p in PurePosixPath(filename).parts)
                or not (dest_resolved / filename).resolve().is_relative_to(dest_resolved)
            ):
                _upd(
                    state="error",
                    progress=0,
                    message="Invalid model filename",
                    error="Invalid filename",
                )
                return
            _upd(
                state="downloading",
                progress=15,
                message=f"Fetching {filename} from {repo_id}…",
            )
            out_path = hf_hub_download(  # nosec B615
                repo_id=repo_id, filename=filename, local_dir=str(dest_resolved)
            )

        elif model.count("/") == 1:
            # "owner/repo" — snapshot (all files in repo)
            repo_name = sanitize_name(model.split("/")[-1])
            if not repo_name:
                _upd(
                    state="error",
                    progress=0,
                    message="Invalid repository name",
                    error="Invalid repository",
                )
                return
            snap_dir = (dest_resolved / repo_name).resolve()
            if not snap_dir.is_relative_to(dest_resolved):
                _upd(
                    state="error",
                    progress=0,
                    message="Download path escapes destination directory",
                    error="Path traversal blocked",
                )
                return
            _upd(
                state="downloading",
                progress=15,
                message=f"Fetching repo metadata for {model}…",
            )
            out_path = snapshot_download(  # nosec B615
                repo_id=model,
                local_dir=str(snap_dir),
                ignore_patterns=["*.bin", "*.pt", "*.safetensors"],  # GGUF repos only
            )
        else:
            _upd(
                state="error",
                progress=0,
                message="Use format: owner/repo/file.gguf or a direct URL",
                error="Invalid format",
            )
            return

        _upd(state="done", progress=100, message="Download complete", path=str(out_path))
        print(f"[download] {job_id} DONE → {out_path}")  # xray: ignore[PY-004]
    except Exception as exc:
        _upd(state="error", progress=0, message=str(exc), error=str(exc))
        print(f"[download] {job_id} ERROR: {exc}")  # xray: ignore[PY-004]


# Installing a package runs its code: accept exactly what the app offers
# (recommend_llama_build), plus flags that do not change what gets installed.
_PIP_FLAGS = {
    "--dry-run",
    "--upgrade",
    "-U",
    "--force-reinstall",
    "--no-cache-dir",
    "--prefer-binary",
}
_PIP_PACKAGE = re.compile(r"^llama-cpp-python(==\d+(\.\d+){1,3})?$")
_PIP_WHEEL_INDEX = re.compile(r"^https://abetlen\.github\.io/llama-cpp-python/whl/[a-z0-9]+/?$")


def _allowed_pip_argv(pip_cmd: str) -> list[str] | None:
    """The argv for an allowed llama-cpp-python install command, or None."""
    try:
        parts = shlex.split(pip_cmd)
    except ValueError:
        return None
    if parts[:2] != ["pip", "install"] or len(parts) < 3 or not _PIP_PACKAGE.match(parts[2]):
        return None
    rest, i = parts[3:], 0
    while i < len(rest):
        if rest[i] in _PIP_FLAGS:
            i += 1
        elif (
            rest[i] == "--extra-index-url"
            and i + 1 < len(rest)
            and _PIP_WHEEL_INDEX.match(rest[i + 1])
        ):
            i += 2
        else:
            return None
    return parts


def _run_install(job_id: str, pip_cmd: str) -> None:
    """Background install worker — updates _install_jobs[job_id] with live log."""
    jobs = resolve_cb("_install_jobs", _install_jobs, _ORIG_INSTALL_JOBS)

    def _upd(**kw: Any) -> None:
        """Update this install job's status under the lock."""
        with _install_lock:
            _touch_job(jobs, job_id, **kw)

    _upd(state="running", log="", error="", status_text="Starting pip…")
    try:
        parts = shlex.split(pip_cmd)
        # Always use the same Python executable as the running backend
        if parts[0] in ("pip", "pip3"):
            parts = [sys.executable, "-m", "pip"] + parts[1:]
        process = subprocess.Popen(
            parts,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        accumulated = ""
        for line in iter(process.stdout.readline, ""):  # type: ignore[union-attr]
            accumulated += line
            short = line.strip()[:100] if line.strip() else "Installing…"
            _upd(log=accumulated, status_text=short)
        process.wait()
        if process.returncode == 0:
            _upd(
                state="done",
                status_text="Installation complete!",
                log=accumulated + "\n✅ Done! Restart the backend to activate.",
            )
            print(f"[install] {job_id} DONE")  # xray: ignore[PY-004]
        else:
            _upd(
                state="error",
                error=f"pip exited with code {process.returncode}",
                log=accumulated,
            )
            print(f"[install] {job_id} FAILED (code {process.returncode})")  # xray: ignore[PY-004]
    except Exception as exc:
        _upd(state="error", error=str(exc), log=f"ERROR: {exc}")
        print(f"[install] {job_id} EXCEPTION: {exc}")  # xray: ignore[PY-004]


# ─ Internet Scout ────────────────────────────────────────────────────────────
# Scours HuggingFace for new high-quality GGUF models and relevant AI tools
# that could enhance the user's workflow (voice, OCR, formatting, etc.).

_SCOUT_CACHE: dict[str, dict] = {}  # key → {ts, data}
_ORIG_SCOUT_CACHE = _SCOUT_CACHE
_SCOUT_TTL = 600  # 10-minute cache
_scout_lock = threading.Lock()

# Categories of tools the scout searches for
_TOOL_CATEGORIES = {
    "voice": {
        "search": "whisper speech-to-text voice GGUF",
        "icon": "🎙️",
        "desc": "Voice/Speech-to-Text",
    },
    "ocr": {
        "search": "OCR document extraction GGUF",
        "icon": "📷",
        "desc": "OCR & Document Understanding",
    },
    "vision": {
        "search": "vision multimodal image GGUF",
        "icon": "👁️",
        "desc": "Vision & Image Understanding",
    },
    "embedding": {
        "search": "embedding sentence-similarity GGUF",
        "icon": "🔗",
        "desc": "Embeddings & Retrieval",
    },
    "code": {"search": "code generation programming GGUF", "icon": "💻", "desc": "Code Generation"},
    "agent": {
        "search": "function-calling agent tool-use GGUF",
        "icon": "🤖",
        "desc": "Agents & Tool Use",
    },
    "translate": {
        "search": "translation multilingual GGUF",
        "icon": "🌍",
        "desc": "Translation & Multilingual",
    },
    "reasoning": {"search": "reasoning math logic GGUF", "icon": "🧠", "desc": "Reasoning & Math"},
    "medical": {
        "search": "medical clinical biomedical GGUF",
        "icon": "🏥",
        "desc": "Medical & Clinical",
    },
    "small": {
        "search": "small tiny efficient edge GGUF",
        "icon": "⚡",
        "desc": "Small & Efficient",
    },
}


def _scout_hf_trending(category: str = "all", limit: int = 20) -> list[dict]:
    """Discover trending GGUF models on HuggingFace, optionally filtered."""
    cache_key = f"scout|{category}|{limit}"
    cache = resolve_cb("_SCOUT_CACHE", _SCOUT_CACHE, _ORIG_SCOUT_CACHE)
    with _scout_lock:
        cached = cache.get(cache_key)
        if cached and time.time() - cached["ts"] < _SCOUT_TTL:
            return cached["data"]

    hf_models_fn = resolve_cb("_hf_gguf_models", _hf_gguf_models, _ORIG_HF_GGUF_MODELS)
    hf_card_fn = resolve_cb("_hf_card", _hf_card, _ORIG_HF_CARD)
    results: list[dict] = []
    try:
        if category != "all" and category in _TOOL_CATEGORIES:
            search_q = _TOOL_CATEGORIES[category]["search"]
        else:
            search_q = "GGUF"

        raw = hf_models_fn(search=search_q, sort="trendingScore", limit=min(limit, 60))

        for m in raw:
            card = hf_card_fn(m)
            # Auto-classify capabilities from tags
            caps = []
            tag_str = " ".join(card["tags"]).lower()
            if any(k in tag_str for k in ("code", "starcoder", "codellama", "deepseek-coder")):
                caps.append("code")
            if any(k in tag_str for k in ("medical", "bio", "clinical", "med")):
                caps.append("medical")
            if any(k in tag_str for k in ("vision", "multimodal", "image", "llava")):
                caps.append("vision")
            if any(k in tag_str for k in ("embedding", "sentence", "retrieval")):
                caps.append("embedding")
            if any(k in tag_str for k in ("whisper", "speech", "voice", "audio")):
                caps.append("voice")
            if any(k in tag_str for k in ("math", "reason", "logic")):
                caps.append("reasoning")
            if any(k in tag_str for k in ("translation", "multilingual", "nllb")):
                caps.append("translate")
            if any(k in tag_str for k in ("function", "tool", "agent")):
                caps.append("agent")
            if not caps:
                caps.append("chat")

            card["capabilities"] = caps
            card["trending_score"] = getattr(m, "trending_score", 0) or 0
            results.append(card)

        with _scout_lock:
            cache[cache_key] = {"ts": time.time(), "data": results}
        return results
    except _HubMissing:
        return [{"error": _HubMissing.message}]
    except Exception as exc:
        return [{"error": f"Scout failed: {exc}"}]


def _scout_tool_ecosystem() -> dict:
    """Return curated list of AI tool categories with HF trending models."""
    hf_models_fn = resolve_cb("_hf_gguf_models", _hf_gguf_models, _ORIG_HF_GGUF_MODELS)
    hf_card_fn = resolve_cb("_hf_card", _hf_card, _ORIG_HF_CARD)
    ecosystem: dict[str, dict] = {}
    try:
        for cat_key, cat_info in _TOOL_CATEGORIES.items():
            try:
                raw = hf_models_fn(search=cat_info["search"], sort="trendingScore", limit=5)
                ecosystem[cat_key] = {
                    "icon": cat_info["icon"],
                    "desc": cat_info["desc"],
                    "top_models": [hf_card_fn(m) for m in raw],
                    "count": len(raw),
                }
            except _HubMissing:
                raise
            except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
                ecosystem[cat_key] = {
                    "icon": cat_info["icon"],
                    "desc": cat_info["desc"],
                    "top_models": [],
                    "count": 0,
                    "error": "search failed",
                }
        return ecosystem
    except _HubMissing:
        return {"error": _HubMissing.message}
    except Exception as exc:
        return {"error": str(exc)}


__all__ = [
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
]
