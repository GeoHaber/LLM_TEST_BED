#!/usr/bin/env python3
"""
Download a GGUF model into MODEL_CACHE_DIR (default: ./models).

Built-in presets (when MODEL_REPO_ID is not set):
  llama32   — DEFAULT: Llama-3.2-3B-Instruct Q4_K_M (~2 GB; may need HF token if gated)
  tinyllama — TinyLlama-1.1B chat (~0.6 GB)
  gccl      — GCCL-Medical-LLM-8B Q4_K_M (~4.7 GB)

If zen_core_libs is installed, all 23+ catalog models are also available as presets
(e.g. gemma-4-26b, gemma-4-12b, devstral-small-24b, qwen3.5-9b, etc.).

Profiles (higher-level: preset + benchmark criteria + server params):
  --profile general      Llama 3.2 3B — fast, good for scheduling/reporting
  --profile medical      GCCL-Medical-LLM-8B — domain-tuned for clinical queries
  --profile lightweight  TinyLlama 1.1B — minimal resources, demo/testing only
  --profile gemma4       Gemma 4 26B-A4B MoE — multimodal + thinking, 14.5 GB
  --profile gemma4-small Gemma 4 E4B — efficient 4.5B multimodal, 2.8 GB
  --profile code         Devstral Small 24B — coding flagship, 13.3 GB

Usage:
  python download_model.py                         # Llama-3.2-3B-Instruct (default)
  python download_model.py gemma-4-26b             # Gemma 4 MoE from zen_core_libs catalog
  python download_model.py --profile gemma4        # Gemma 4 with benchmark criteria
  python download_model.py --profile gemma4-small  # Efficient 4.5B multimodal

Env override (wins over preset):
  MODEL_REPO_ID    Hugging Face repo id
  MODEL_FILENAME   file in repo (required for custom repos not listed in presets; if omitted, filename
                   is inferred when MODEL_REPO_ID matches a preset repo, else defaults to Llama 3.2 Q4 name)
  MODEL_CACHE_DIR  root directory for models (default: ./models)

Gated models: accept the license on huggingface.co and set HF_TOKEN or run
`huggingface-cli login` if download fails with 401/403.

Progress: tqdm is enabled on stderr; Docker logs also get **newline** ``[model] … X%`` lines because
``\\r`` updates often look "stuck". Chunk size is reduced (default 1 MiB) so the bar moves sooner on slow links.

Env: ``HF_HUB_DISABLE_PROGRESS_BARS=1`` (quiet), ``HF_HUB_DOWNLOAD_TIMEOUT`` (seconds between stream reads,
default **120** here), ``ZENAI_HF_DOWNLOAD_CHUNK_MB`` (1–10, default **1**).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

# Safer than hub default (10s) for slow / VPN links when streaming multi‑GB files.
_DEFAULT_HF_READ_TIMEOUT_SEC = "120"
# Smaller than hub default (10 MiB) so tqdm updates more often before first 10 MiB arrives.
_DEFAULT_HF_CHUNK_MB = "1"


class _StderrActsAsTTY:
    """Make tqdm/http_get show a bar in Docker (no TTY) by reporting isatty() True on stderr."""

    __slots__ = ("_real",)

    def __init__(self, real: TextIO) -> None:
        object.__setattr__(self, "_real", real)

    def isatty(self) -> bool:
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@contextlib.contextmanager
def _cli_download_progress() -> Iterator[None]:
    """
    huggingface_hub disables tqdm when stderr is not a TTY (common in ``docker run`` without ``-t``).
    Also avoids ``disable=True`` when the hub logger level is logging.NOTSET.
    Respect ``HF_HUB_DISABLE_PROGRESS_BARS=1`` to keep output quiet.
    """
    off = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if off:
        yield
        return

    logging.getLogger("huggingface_hub").setLevel(logging.INFO)
    try:
        from huggingface_hub.utils.tqdm import enable_progress_bars

        enable_progress_bars()
    except ImportError, AttributeError:
        pass

    real_err = sys.stderr
    sys.stderr = _StderrActsAsTTY(real_err)  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.stderr = real_err
        try:
            real_err.flush()
        except OSError:  # xray: ignore[QUAL-002]
            pass


# Preset id -> (repo_id, filename)
PRESETS: dict[str, tuple[str, str]] = {
    "llama32": (
        "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    ),
    "tinyllama": (
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    ),
    "gccl": (
        "mradermacher/GCCL-Medical-LLM-8B-GGUF",
        "GCCL-Medical-LLM-8B.Q4_K_M.gguf",
    ),
}


# ── Bridge to zen_core_libs catalog (single source of truth) ─────────────
# Imports the full curated catalog so `python download_model.py gemma4` etc. work.
# Falls back gracefully if zen_core_libs is not installed.
def _load_zen_catalog_presets() -> dict[str, tuple[str, str]]:
    """Import MODEL_CATALOG from zen_core_libs and convert to preset format."""
    try:
        from zen_core_libs.acquire.model_hub import MODEL_CATALOG
    except ImportError:  # xray: ignore[QUAL-002]
        return {}
    extra: dict[str, tuple[str, str]] = {}
    for m in MODEL_CATALOG:
        # Skip models already in PRESETS (local presets take precedence)
        if m.id in PRESETS:
            continue
        extra[m.id] = (m.repo_id, m.filename)
    return extra


# Merge zen_core_libs catalog into PRESETS (local defs win on conflict)
PRESETS.update(_load_zen_catalog_presets())

# Convenience aliases for common downloads
_ALIASES: dict[str, str] = {
    "gemma4": "gemma-4-26b",
    "gemma4-small": "gemma-4-12b",
    "gemma4-tiny": "gemma-4-3b",
    "devstral": "devstral-small-24b",
    "qwen3": "qwen3.5-9b",
    "deepseek": "deepseek-r1-qwen-14b",
}
for alias, target in _ALIASES.items():
    if alias not in PRESETS and target in PRESETS:
        PRESETS[alias] = PRESETS[target]

# Model profiles — higher-level than presets, include benchmark acceptance criteria
# and recommended server parameters for different workloads.
MODEL_PROFILES: dict[str, dict] = {
    "general": {
        "preset": "llama32",
        "description": "General-purpose 3B model — fast, good for scheduling/reporting",
        "size_gb": 2.0,
        "recommended_ctx": 4096,
        "temperature": 0.7,
        "benchmark": {
            "min_tokens_per_sec": 10,
            "max_first_token_ms": 2000,
        },
    },
    "medical": {
        "preset": "gccl",
        "description": "GCCL-Medical-LLM-8B — domain-tuned for clinical/hospital queries",
        "size_gb": 4.7,
        "recommended_ctx": 4096,
        "temperature": 0.3,
        "benchmark": {
            "min_tokens_per_sec": 5,
            "max_first_token_ms": 4000,
        },
    },
    "lightweight": {
        "preset": "tinyllama",
        "description": "TinyLlama 1.1B — minimal resources, demo/testing only",
        "size_gb": 0.6,
        "recommended_ctx": 2048,
        "temperature": 0.7,
        "benchmark": {
            "min_tokens_per_sec": 20,
            "max_first_token_ms": 1000,
        },
    },
    "gemma4": {
        "preset": "gemma-4-26b",
        "description": "Gemma 4 26B-A4B MoE — only 4B active, 256K ctx, multimodal + thinking",
        "size_gb": 14.5,
        "recommended_ctx": 32768,
        "temperature": 0.7,
        "benchmark": {
            "min_tokens_per_sec": 8,
            "max_first_token_ms": 3000,
        },
    },
    "gemma4-small": {
        "preset": "gemma-4-12b",
        "description": "Gemma 4 E4B — efficient 4.5B, 256K ctx, multimodal, fits any machine",
        "size_gb": 2.8,
        "recommended_ctx": 16384,
        "temperature": 0.7,
        "benchmark": {
            "min_tokens_per_sec": 15,
            "max_first_token_ms": 1500,
        },
    },
    "code": {
        "preset": "devstral-small-24b",
        "description": "Devstral Small 24B — Mistral's 2026 coding flagship",
        "size_gb": 13.3,
        "recommended_ctx": 32768,
        "temperature": 0.3,
        "benchmark": {
            "min_tokens_per_sec": 6,
            "max_first_token_ms": 3500,
        },
    },
}

DEFAULT_PRESET = "llama32"


def _apply_hf_hub_download_tweaks() -> None:
    """Larger read timeout + smaller HTTP chunks → fewer false 'stuck at 0%%' impressions."""
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", _DEFAULT_HF_READ_TIMEOUT_SEC)
    # hf_transfer can confuse progress / stall in some environments; keep vanilla HTTP unless user opts in.
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    try:
        mb = int(os.environ.get("ZENAI_HF_DOWNLOAD_CHUNK_MB", _DEFAULT_HF_CHUNK_MB), 10)
    except ValueError:  # xray: ignore[QUAL-002]
        mb = int(_DEFAULT_HF_CHUNK_MB, 10)
    mb = max(1, min(10, mb))
    chunk = mb * 1024 * 1024
    try:
        import huggingface_hub.constants as hf_constants  # type: ignore[import-untyped]

        hf_constants.DOWNLOAD_CHUNK_SIZE = chunk
    except ImportError, AttributeError:
        pass


def _install_line_logged_tqdm() -> Any:
    """
    Hugging Face http_get uses tqdm with carriage-return refresh; Docker log drivers often show one frozen line.
    Return a tqdm subclass that emits newline status to stdout every few percent / MiB.
    """
    try:
        from tqdm import tqdm as _Base
    except ImportError:  # xray: ignore[QUAL-002]
        return None

    class _LineLoggedTqdm(_Base):
        """tqdm that also prints a plain line per 1% or 8 MB, for logs without a terminal."""

        __slots__ = ("_zenai_last_log_pct", "_zenai_last_log_n")

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("mininterval", 0.5)
            kwargs.setdefault("miniters", 1)
            super().__init__(*args, **kwargs)
            self._zenai_last_log_pct = -1.0
            self._zenai_last_log_n = 0

        def update(self, n: float | None = 1) -> bool | None:
            """Advance the bar, and print a progress line when enough has changed."""
            r = super().update(n)
            total = self.total
            n_done = int(getattr(self, "n", 0) or 0)
            if total and total > 0:
                pct = 100.0 * n_done / total
                if (
                    pct - self._zenai_last_log_pct >= 1.0
                    or n_done - self._zenai_last_log_n >= 8 * 1024 * 1024
                ):
                    gi_done = n_done / (1024.0**3)
                    gi_tot = total / (1024.0**3)
                    print(  # xray: ignore[PY-004]
                        f"[model] … download {pct:.1f}% ({gi_done:.2f} / {gi_tot:.2f} GiB)",
                        flush=True,
                    )
                    self._zenai_last_log_pct = pct
                    self._zenai_last_log_n = n_done
            elif n_done > 0 and n_done - self._zenai_last_log_n >= 32 * 1024 * 1024:
                print(
                    f"[model] … downloaded {n_done / (1024**2):.0f} MiB …", flush=True
                )  # xray: ignore[PY-004]
                self._zenai_last_log_n = n_done
            return r

    try:
        import huggingface_hub.file_download as fd

        if hasattr(fd, "tqdm"):
            fd.tqdm = _LineLoggedTqdm  # type: ignore[attr-defined]
    except ImportError:  # xray: ignore[QUAL-002]
        pass
    return _LineLoggedTqdm


@contextlib.contextmanager
def _download_heartbeat() -> Iterator[threading.Event]:
    """Periodic message so operators know we did not exit (and bytes may still be trickling)."""
    stop = threading.Event()

    def _run() -> None:
        """Print a still-downloading line (after 30 s, then every 60 s) until *stop* is set."""
        t0 = time.monotonic()
        # First ping a bit sooner — common case: slow first chunk still shows 0%%.
        first = 30.0
        while not stop.wait(first):
            first = 60.0
            elapsed = int(time.monotonic() - t0)
            print(  # xray: ignore[PY-004]
                f"[model] … still downloading ({elapsed}s elapsed; "
                "if progress stays at 0% for many minutes, check network, VPN, or HF_TOKEN for gated repos)",
                flush=True,
            )

    th = threading.Thread(target=_run, name="model-download-heartbeat", daemon=True)
    th.start()
    try:
        yield stop
    finally:
        stop.set()


def resolve_repo_and_file(args: argparse.Namespace) -> tuple[str, str]:
    """
    Env MODEL_REPO_ID overrides preset.

    If MODEL_FILENAME is set, use it. Otherwise, if MODEL_REPO_ID matches a PRESETS repo id,
    use that preset's filename. Else default filename to the default preset (Llama-3.2-3B-Instruct Q4_K_M);
    set MODEL_FILENAME explicitly for other repos.
    """
    env_repo = os.environ.get("MODEL_REPO_ID", "").strip()
    if env_repo:
        env_file = os.environ.get("MODEL_FILENAME", "").strip()
        if env_file:
            return env_repo, env_file
        for repo_id, filename in PRESETS.values():
            if repo_id == env_repo:
                return env_repo, filename
        return env_repo, PRESETS[DEFAULT_PRESET][1]
    return PRESETS[args.preset]


def main() -> int:
    """Command line: download the chosen preset (or MODEL_REPO_ID) into MODEL_CACHE_DIR (default ./models)."""
    parser = argparse.ArgumentParser(
        description="Download a GGUF model for ZenAIos (llama-cpp / chat).",
        epilog=f"Default preset: {DEFAULT_PRESET}. Set MODEL_REPO_ID (+ optional MODEL_FILENAME) to override.",
    )
    parser.add_argument(
        "preset",
        nargs="?",
        default=DEFAULT_PRESET,
        choices=sorted(PRESETS.keys()),
        metavar="PRESET",
        help=(
            f"Model preset when MODEL_REPO_ID is unset (default: {DEFAULT_PRESET}). "
            f"Choices: {', '.join(sorted(PRESETS))}."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=sorted(MODEL_PROFILES.keys()),
        default=None,
        help="Use a named model profile (overrides preset). Profiles: "
        + ", ".join(sorted(MODEL_PROFILES)),
    )
    args = parser.parse_args()

    # Profile overrides preset
    if args.profile:
        profile = MODEL_PROFILES[args.profile]
        args.preset = profile["preset"]
        print(f"[model] profile: {args.profile} — {profile['description']}")  # xray: ignore[PY-004]
        print(
            f"[model]   recommended ctx: {profile['recommended_ctx']}, temp: {profile['temperature']}"
        )  # xray: ignore[PY-004]
        bm = profile.get("benchmark", {})
        if bm:
            print(  # xray: ignore[PY-004]
                f"[model]   benchmark: ≥{bm.get('min_tokens_per_sec', '?')} tok/s, "
                f"≤{bm.get('max_first_token_ms', '?')}ms first token"
            )

    _apply_hf_hub_download_tweaks()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:  # xray: ignore[QUAL-002]
        print(
            "Install huggingface_hub: pip install huggingface-hub", file=sys.stderr
        )  # xray: ignore[PY-004]
        return 1

    tqdm_cls = _install_line_logged_tqdm()

    repo_id, filename = resolve_repo_and_file(args)
    cache_root = Path(os.environ.get("MODEL_CACHE_DIR", "./models")).expanduser().resolve()

    model_stem = Path(filename).stem
    target_dir = cache_root / model_stem
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / filename

    if target_file.is_file():
        print(f"[model] already present: {target_file}")  # xray: ignore[PY-004]
        return 0

    print(f"[model] repo: {repo_id}")  # xray: ignore[PY-004]
    print(f"[model] file: {filename}")  # xray: ignore[PY-004]
    print(f"[model] target: {target_dir}")  # xray: ignore[PY-004]
    print(
        "[model] downloading (tqdm + periodic [model] … lines below)…", flush=True
    )  # xray: ignore[PY-004]

    revision = os.environ.get("MODEL_REVISION") or None
    dl_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(target_dir),
    }
    if revision is not None:
        dl_kwargs["revision"] = revision
    if tqdm_cls is not None:
        dl_kwargs["tqdm_class"] = tqdm_cls

    with _cli_download_progress(), _download_heartbeat():
        local_path = hf_hub_download(**dl_kwargs)  # nosec B615

    print(f"[model] downloaded: {local_path}", flush=True)  # xray: ignore[PY-004]
    return 0


if __name__ == "__main__":  # xray: ignore[INTEG-006]
    raise SystemExit(main())
