# Zen LLM Compare

[![GitHub Stars](https://img.shields.io/github/stars/GeoHaberC/Zen_LLM_Compare?style=social)](https://github.com/GeoHaberC/Zen_LLM_Compare/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/GeoHaberC/Zen_LLM_Compare?style=social)](https://github.com/GeoHaberC/Zen_LLM_Compare/network/members)
[![GitHub Issues](https://img.shields.io/github/issues/GeoHaberC/Zen_LLM_Compare)](https://github.com/GeoHaberC/Zen_LLM_Compare/issues)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.14%2B-blue)](https://www.python.org/)

> **Run the same prompt through multiple local LLMs simultaneously — speed, quality, and RAM, ranked side-by-side.**

Zen LLM Compare is a self-hosted, zero-cloud benchmarking tool for local GGUF language models.  
Send any prompt to 1–6 models at once, score every response with a configurable **LLM judge**, and get a ranked results table with per-model metrics in seconds.

## Three Projects Architecture

| Project | Role | Location |
|---------|------|----------|
| **LLM_TEST_BED** (this repo) | The Exam Hall — model comparison, LLM-as-judge, benchmarking | Root |
| **LlamaFactory** (fork) | The University — multi-teacher distillation, student training | `ZEN_Forge/LlamaFactory/` |
| **zen_core_libs** | The Library — shared utilities (inference, evaluation, system) | [GeoHaber/zen_core_libs](https://github.com/GeoHaber/zen_core_libs) |

```
zen_core_libs (pip install -e)
  ├── llm/          InProcessAdapter, ModelCache, GGUF utils, Gateway
  ├── eval/         JudgeResult, multi-turn judges, tool-call evaluators
  └── common/       SPSCRingBuffer, RAMPressureThrottle, system detection
       │
       ├── LLM_TEST_BED imports from zen_core_libs
       │   ├── comparator_backend.py   (GGUF metadata, model cache)
       │   ├── zen_eval.py             (judges, gateway, prompt versioning)
       │   └── stress_test_parallel.py (InProcessAdapter)
       │
       └── LlamaFactory/scripts/ imports from zen_core_libs
           ├── multi_teacher_generate.py (SPSCRingBuffer, RAMPressureThrottle)
           └── zena_dean.py             (InProcessAdapter)
```

---

## ✨ Features

- **Side-by-side inference** — up to 6 local GGUF models run in parallel threads
- **LLM-as-judge scoring** — a separate local model grades every response on accuracy, reasoning, instruction-following, and safety (0–10)
- **Auto-judge selection** — automatically picks the best available local model as judge
- **5 judge templates** — Medical/Clinical · General Assistant · Code Quality · Reasoning/Math · Multilingual
- **Broad model compatibility** — Gemma, Olmo, CodeLlama, and other models that reject the system role are handled automatically
- **32 question bank** — categorised test prompts across 6 categories (ops, emergency, cardiology, coding, reasoning, multilingual)
- **Live performance metrics** — TTFT, tokens/s, RAM delta, total time
- **Catalog + Hugging Face discovery** — 42 curated download cards plus live GGUF search with source, trust, fit, and preset hints
- **ModelScope discovery** — alternative model source alongside HuggingFace
- **Random mode** — randomised model + prompt + judge for unattended regression runs
- **Zena AI assistant** — built-in chat powered by any of your local models
- **Eval Studio** — versioned prompts with aliases (`prod` → v2), judge alignment against your own human scores (rows you have not rated yet show a calibrated score next to the auto score, with how many rated samples the calibration rests on; correlation shows `---` until it is defined), and multi-turn conversation judges (each Judge saves the conversation under a new id, which loads it back)
- **Skill Lab** — improves an agent skill file in a score-and-mutate loop; the download zip holds the improved skill, `CHANGELOG.json`, and the run's training data when it collected any: `training/dpo.jsonl` (pairs of skill versions: `chosen`, `rejected`, score `margin`; no `prompt` field) and `training/sft.jsonl` (`instruction` = the skill that produced the output, `input`, `output`)
- **No build step** — single HTML file + one Python file, pure stdlib backend
- **Tuned for performance** — OS page cache (no mlock), half-core threading, optimised batch size
- **Dark mode** · **RTL languages** (Hebrew, Arabic) · **CSV export**

---

## 🚀 Quick Start

The app runs on **Python 3.14**, in this folder's own `.venv`. `zen_core_libs` is the sibling checkout `../zen_core_libs`.

### Set up once

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt -e ../zen_core_libs --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

`llama-cpp-python` is source-only on PyPI. The extra index has prebuilt Windows builds, so no C++ compiler is needed.

### Windows — one click
Double-click **`Run_me.bat`**. It starts the backend with `.venv`'s Python and opens the UI. It never falls back to another Python on the machine. If `.venv` is missing or cannot import `zen_core_libs`, it prints the setup above and stops.

### Manual

```bash
# Start the backend (serves UI + API on port 8123)
.venv/Scripts/python.exe comparator_backend.py

# Open in browser
# http://127.0.0.1:8123
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `llama-cpp-python` | Local GGUF model inference |
| `psutil` | RAM / CPU monitoring |
| `huggingface_hub` | Model downloads |

```bash
pip install -r requirements.txt
```

`llama-cpp-python` can also be installed directly from the UI (Settings → Install llama.cpp).

---

## 🗂️ Model Storage

Drop `.gguf` files into **`C:\AI\Models`** — they are auto-detected on startup and after each download.  
The backend also checks `%USERPROFILE%\AI\Models`, a repo-local `models/` folder, and `ZENAI_MODEL_DIR` when set.

---

## 🏗️ Architecture

```
Browser  ─────────────────────────────────────────
  model_comparator.html  (single-file SPA)
         │  HTTP  │
         ▼        ▼
comparator_backend.py  :8123
         │
         ├── GET  /                    serve the HTML app
         ├── GET  /__system-info       hardware scan + model list
         ├── GET  /__discover-models   live Hugging Face GGUF search
         ├── POST /__comparison/mixed  parallel inference + judge scoring
         ├── POST /__comparison/stream SSE streaming comparison
         ├── POST /__chat              Zena assistant chat
         ├── POST /__download-model    fetch GGUF from URL or repo path
         ├── GET  /__download-status   download progress
         ├── POST /__install-llama     pip install llama_cpp
         ├── GET  /__install-status    install progress
         ├── GET  /__prompts[/aliases] prompt versions and their aliases
         ├── GET  /__feedback[/stats]  judge feedback (+ calibrated score), alignment stats
         ├── POST /__judge/conversation        multi-turn judges; save=true stores it
         ├── GET  /__judge/conversation/<id>   a saved conversation
         └── GET  /__skill-lab/download/<id>   improved skill + training data (zip)
```

- **Frontend** — vanilla JS, Tailwind CSS (CDN), no framework, no build step
- **Backend** — Python `ThreadingHTTPServer` (stdlib only + `llama_cpp`)
- **Judge** — same backend, different model instance; fires after all comparisons complete

### Parallel Inference Engine

The core architectural decision is **true thread-parallel inference** using `stream=False`.
This design originates from the [Local_LLM Swarm](https://github.com/GeoHaberC/Local_LLM) `run_arena()` pattern.

```
 User clicks RUN (2 models selected)
          │
  ┌───────┴────────┐
  │  Phase 1:      │   Sequential — one at a time
  │  Pre-load      │   Each model loaded into LRU cache (up to 8)
  │  models        │   SSE events: model_loading → model_loaded
  └───────┬────────┘
          │
  ┌───────┴────────┐
  │  Phase 2:      │   ThreadPoolExecutor(max_workers=6)
  │  Parallel      │   ┌─ Thread 0: llm.create_chat_completion(stream=False)
  │  dispatch      │   │  → GIL released during entire C++ GGML compute
  │                │   ├─ Thread 1: llm.create_chat_completion(stream=False)
  │                │   │  → runs TRULY in parallel (not serialised)
  │  as_completed()│   └─ Results arrive as each model finishes
  └───────┬────────┘
          │
  ┌───────┴────────┐
  │  Phase 3:      │   Judge model scores each response
  │  Judge scoring  │   Single-pass evaluation with structured JSON output
  └───────┬────────┘
          │
       Results table + per-model metrics
```

**Why `stream=False`?**
`llama-cpp-python` wraps C++ llama.cpp. With `stream=True`, Python holds the GIL during each
`yield` token iteration, which **serialises** threads — models run one-after-another despite
`ThreadPoolExecutor`. With `stream=False`, the entire C++ compute block runs with the GIL
released, enabling genuine parallel execution. The trade-off: no per-token streaming (text
appears all-at-once when a model finishes), but wall-clock time equals the **slowest** model
instead of the **sum** of all models.

### Model Cache (LRU)

```python
_MODEL_CACHE_SIZE = 8          # keep up to 8 Llama instances in memory
_model_cache: OrderedDict      # path → Llama, LRU eviction
_get_or_load_model(path, n_ctx)  # cache-hit = instant, miss = load + evict oldest
```

Models stay resident between runs. The first comparison is slower (cold-load), subsequent
runs with the same models are near-instant on the load phase. Parameters: `flash_attn=True`,
`n_batch=512`, `use_mmap=True`, `use_mlock=False` (trusts OS page cache for better performance).

### Per-Model Metrics

Each inference run captures and displays:

| Metric | Description |
|--------|-------------|
| **Tokens/s** | Completion tokens ÷ wall-clock seconds |
| **Efficiency** | Tokens/s ÷ model file size (GB) — normalised speed |
| **Total time** | Wall-clock milliseconds for full completion |
| **Prompt eval** | Prompt tokens processed (from `usage.prompt_tokens`) |
| **Response length** | Completion token count + character count |
| **RAM delta** | Process RSS increase during inference (via `psutil`) |
| **Model size** | GGUF file size on disk |
| **TTFT (est.)** | Estimated time-to-first-token (total ÷ tokens) |

---

## 🖥️ Usage

1. **Start** — run `Run_me.bat` or `python comparator_backend.py`
2. **Select models** — tick checkboxes in the left panel (auto-scanned from `C:\AI\Models`)
3. **Enter a prompt** — or pick one from the 📚 Question Bank
4. **Choose a judge template** and a **judge model**
5. **Click RUN** — results appear as each model finishes; judge scores follow

### Results table (14 columns)
`Model · Response Preview · TTFT · Total · Tok/s · Efficiency · RAM ↑ · Size · Quality ★ · Accuracy · Reasoning · Instruction · Safety · Cost`

---

## 📊 Judge Templates

| Template | Value | Best for |
|----------|-------|----------|
| Medical / Clinical | `medical` | Emergency care, triage, clinical decisions |
| General Assistant | `general` | General-purpose Q&A, instruction following |
| Code Quality | `coding` | Programming, debugging, code review |
| Reasoning / Math | `reasoning` | Logic, math, multi-step reasoning |
| Multilingual Quality | `multilingual` | Translation, cross-language prompts |

All templates output a unified JSON schema: `overall · accuracy · reasoning · instruction · safety · explanation`

---

## 📁 File Structure

| File | Role |
|---|---|
| `model_comparator.html` | Complete single-file SPA — UI, CSS, JS |
| `comparator_backend.py` | Python HTTP API — hardware scan, inference, judge, discovery, downloads |
| `zen_eval.py` | Eval Studio — prompt versioning, calibration, multi-turn & gateway logging (`zen_core_libs.eval.judge`) |
| `skill_optimizer.py` | Skill Lab — 3-persona local GGUF loop (`Executor`/`Analyst`/`Mutator`) exporting `sft.jsonl`/`dpo.jsonl` |
| `skill_trainer.py` | Skill Lab → Unsloth/PEFT LoRA/DPO → GGUF trainer + `zen_core_libs.resource.governor` (`:8800`) integration |
| `adk_optimizer.py` | Google ADK (`google-adk`, `google-genai`) SkillOptimizer adapter |
| `dist/LLM_TestBed.exe` | Stripped standalone Windows binary built via PyInstaller |
| `_patch_catalog.py` | Utility: update MODEL_CATALOG in HTML |
| `requirements.txt` | Python dependencies |
| `Run_me.bat` | One-click Windows launcher |
| `HOW_TO_USE.md` | Full user guide |
| `LLM_COMPARE_2026.md` | Landscape analysis / competitive research |
| `docs/Enhance_plan.md` | Enhancement roadmap with cost/benefit analysis |
| `Rebuild_Prompt.md` | Step-by-step rebuild prompt for LLMs |
| `tests/test_discovery_install.py` | Discovery / install / hardware / model-card backend tests |
| `tests/test_zombie_and_process_audit.py` | Process hygiene, daemon threads, connection errors, port binding |
| `tests/test_llm_integration.py` | Live inference integration test (requires GGUF model) |

---

## ⚙️ Configuration

| Setting | Where to change |
|---|---|
| Backend port (default `8123`) | Top of `comparator_backend.py` · `const BACKEND` in the HTML |
| Model scan directories | `ComparatorHandler.model_dirs` defaults + `ZENAI_MODEL_DIR` |
| Judge system prompt | Judge Template dropdown in the UI |

---

## 🧪 Tests

```bash
# Run all 1,063 Python tests (~35 seconds). zen_core_libs is a sibling checkout, not installed:
PYTHONPATH=../zen_core_libs .venv/Scripts/python.exe -m pytest tests -q

# Individual suites
pytest tests/test_bug_fixes.py -v                # 100 tests
pytest tests/test_xray_comprehensive.py -v       # 119 tests
pytest tests/test_completeness_audit.py -v       #  78 tests
pytest tests/test_discovery_install.py -v        #  85 tests
pytest tests/test_zombie_and_process_audit.py -v #  21 tests

# Live inference test (requires GGUF model on disk)
python tests/test_llm_integration.py              #   3 tests
```

Open `tests/test_comparator.html` in a browser for the JS / DOM suite, including catalog-card and discovery-card rendering checks.

---

## Code Quality — X-Ray v4 Review

| Metric | Value |
|--------|-------|
| Scope | Whole repository (`xray4 review .`) |
| Python gates | Syntax, undefined names, cycles, test boundary, docstrings all **pass** |
| Remaining gates | 10 `innerHTML` findings (`SEC-001`) + `/api/dashboard/${userId}` string in `app.js` |

Run locally: `xray4 review .` (and `.venv/Scripts/python.exe -m pytest tests -q`)

## 📄 License

MIT — see [LICENSE](LICENSE)
