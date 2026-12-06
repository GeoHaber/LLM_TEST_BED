# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Eval Studio: prompt aliases are listed (`GET /__prompts/aliases`); feedback rows carry `calibrated_score` from the judge's measured bias (`None` until a human has rated that judge); each judged conversation is saved under a new id, so judging never overwrites a saved one, and loads back by id (`GET /__judge/conversation/<id>`)
- Skill Lab download zip includes `training/dpo.jsonl` and `training/sft.jsonl` when the run collected training data
- `tests/test_eval_studio_wiring.py` — runs the page's Eval Studio functions in node against the live backend

### Changed
- One Python: `Run_me.bat` starts the backend with the project's Python 3.14 `.venv`, and nothing else. It used to try a Store Python 3.13, then `py -3`, then `python`. On this machine `py -3` is a 3.14 without `zen_core_libs`, so the backend could not start from the launcher. Without a working `.venv`, the launcher prints the one-time setup (prebuilt `llama-cpp-python`, no compiler needed) and stops before touching port 8123.

### Fixed
- Eval Studio panels were empty or reported failure: the page read response shapes the backend never sent (`data.prompts`, `data.versions`, `data.ok`, `data.stats`, `data.result`) and sent `judge` where the backend reads `judges`
- `POST /__judge/conversation` and `/__judge/toolcall` always failed: the `Grade` enum is not JSON. Results now send the grade as text
- Saving a conversation twice doubled its turns
- A human score of 0 was dropped as "no score"
- Skill Lab SFT examples from a rejected round named the old skill as their instruction; the instruction is now the skill that produced the output
- The GGUF header cache never filled: `gguf` was not a declared dependency, so the background reader died on the first model (no architecture or trained context in the model list, and the context cap never applied). `gguf==0.19.0` is now declared (0.10.0 imports the undeclared `sentencepiece`)
- Every model scan started another header-reading thread while one was still running; one fill runs at a time now
- The suite no longer writes the shared `~/.zen_core_libs/.gguf_meta_cache.json`, and a crash in a background thread now fails the test instead of becoming a warning
- Judge correlation was reported as 0.0 when it is undefined (fewer than 3 rated rows, or no variance); it is now `None` and the page shows `---`

- `_build_messages()` helper — automatic system-role folding for Gemma, Olmo, and CodeLlama models that reject the `system` chat role
- Auto-judge selection — `populateJudgeOptions()` auto-selects the best local model as judge; manual choice is remembered
- `test_zombie_and_process_audit.py` — 21 tests for daemon threads, port binding, connection error handling, model browser cleanup, loading spinners
- Loading spinners on Discover grid, Catalog grid, and Download button
- ModelScope as third model discovery source alongside HuggingFace and Discover
- ConnectionAbortedError/ConnectionResetError/BrokenPipeError handling on all write paths (`_send_json`, `do_OPTIONS`, `_sse`, static file serving, `log_message`)
- Enhancement plan updated with latest research: GGUF metadata extraction, epistemic reliability scoring, contamination detection, memory estimation
- Total test count: 406 (was 385)

### Fixed
- **Gemma "System role not supported"** — models that don't accept `{"role": "system"}` now get the system prompt folded into the first user message automatically
- Backend no longer crashes with stack trace when browser tab is closed mid-response
- Removed non-functional GitHub tab from model download browser

### Changed
- **UI simplified** — removed terrain navigation bar (9 tabs), stats dashboard (6 panels), winner glow animation; military/gaming vocabulary replaced with clean professional language ("LLM Compare", "Run", "Models", "Results", "Leaderboard")
- **Performance tuned** — `use_mlock=False` (trusts OS page cache, +38%), `n_threads=cores//2` (avoids thermal throttle), `n_batch=512` (was 2048), single-pass judge scoring (was 2-pass), judge model stays cached between runs
- Quick-prompt pills consolidated into one compact row (was two rows with emoji)
- Judge + document context collapsed into one inline row
- Rebuild_Prompt.md updated with connection error handling guidance and new test suite
- Enhance_plan.md updated with July 2026 research, process hygiene audit results, and new enhancement items (E14-E17)

## [Previous]

### Added
- Vulkan GPU backend support for AMD Radeon 890M (RDNA 3.5)
- ThreadingHTTPServer — inference no longer blocks UI polling requests
- Backend now serves `model_comparator.html` directly (single-server setup)
- Auto-judge selection: picks largest model when no judge is manually chosen
- Chat bar "Ask Zena" with `/__chat` endpoint and HOW_TO_USE.md system prompt
- `/__download-status` and `/__install` endpoints for model management
- BitNet / incompatible quantization formats (i2_s, i1, i2, i3) skipped at scan time
- `test_completeness_audit.py` — 78 spec-vs-implementation validation tests
- `test_discovery_install.py` — 85 local tests for Hugging Face discovery, llama.cpp install, hardware detection, and model-card data (total: 385 Python tests)

### Fixed
- Backend default port changed 8787 → 8123 (was silently refusing all UI requests)
- `_autoPickJudge()` used `size_mb` but backend returns `size_gb` — fixed unit math
- Judge option values were `local:N` indices; now use real file paths
- Judge scoring now fires with just `judge_model + local_models` (no longer requires
  `judge_system_prompt` to be non-empty — falls back to built-in scoring prompt)
- Model library now scans `C:\AI\Models` by default in addition to home/repo-local locations
- Hugging Face discovery updated for current `huggingface_hub` API (`trendingScore` sort)
- `__del__` traceback from llama_cpp on model unload suppressed

### Changed
- `Run_me.bat` simplified to single server on port 8123
- `requirements.txt` — dependencies pinned to exact installed versions
- Local model library table: family badges now use solid, high-contrast dark-mode colors (replaces faint semi-transparent overlays)
- Local model rows now show the parent directory path instead of the full GGUF file path (filename is already visible in the row label)
- Model name column uses flexible overflow truncation instead of a fixed 170 px cap
