# X-Ray v4 triage: LLM_TestBed, 2026-12-06

## Baseline

The baseline is `.xray/baseline_2026-12-06.json`. It was produced with:

```
xray4 scan . --format json --include-tests --taint-mode strict
      --analyzers connections dead_functions design docs duplicates ffi imports semantic_dedup undefined_names
      --exclude '\.venv' '__pycache__'
```

It was taken after the Ruff cleanup, so it is the first v4 baseline. The old `xray_results.json` is v3 format and is not used.

- **Totals:** 304 findings, 51 suppressed. By severity: HIGH 15, MEDIUM 98, LOW 153, INFO 38.
- **`review`:** NOT READY. 2 of 8 gates fail: a HIGH finding from the rules (JS-SEC-001), and an orphan UI call.
- **`debt`:** 0 markers.

Line numbers are those of the baseline scan, so later edits shift them; findings from review give current lines.

The verdicts below are **real**, **FP** (false positive, recorded for the X_Ray_v4 session), and **intended** (a precise, justified ignore).

## HIGH

| Finding | Verdict | Reason / action |
|---|---|---|
| JS-SEC-001 `model_comparator.html:1718` (EXPLOITABLE) | **real, fixed** | An example-skill name went into a JS string inside `onclick` through `escHtml`, which does not escape `'`. A name like `a');alert(1);//` ran script. It now goes through the new `slExampleButton(name)` (app.js), which JSON-quotes for JS and then escapes for the attribute. `tests/test_frontend_xss.py` runs the decoded handler in node; it was red on the old template (`it's` → SyntaxError, injection → alert ran). |
| JS-SEC-001 `app.js:236` (UNKNOWN) | **real, fixed** | `${quant}` was unescaped. `m.quantization` is the GGUF header's `general.file_type`, written by whoever published the file. Fixed to `${escHtml(quant)}`, at 236 and in the same cell at 304. |
| JS-SEC-001 `model_comparator.html:1361` (EXPLOITABLE) | FP | The prompt is escaped. `auto_score` and `human_score` are `float()`-coerced by the backend before they are stored (`comparator_backend.py` `/__feedback`, `/__feedback/human`). FP class: values numeric-coerced at the write boundary are not taint. Minor real nit: `escHtml(..).slice(0, 40)` can cut an entity in half. That is cosmetic, not XSS. |
| Same bug class, found in review, not by X-Ray | **real, fixed** | Event handlers that put a dynamic value inside a hand-quoted JS string. `escHtml` is the wrong escape there. Sites:<br>• `app.js:248/312`: the local-model row, `toggleModel('…','${escHtml(m.path…)}')`. A GGUF file named `Bob's.gguf` could not be selected, and `');alert(1);//` in a file name ran script.<br>• `model_comparator.html:1276`: `_evalLoadPromptVersions`, user-named prompts. It was hidden by an `xray: ignore[JS-SEC-001]` that is now removed.<br>• `app.js:2184`: the HF grid repo id. It was quote-escaped only; safe today only because HF ids cannot contain `"` or `\`.<br>• `529`, `2252`, `2517/2518`: static or client-made ids, converted for uniformity.<br>• `app.js:3555`: `window.open('https://huggingface.co/${…}')`, found by the critic.<br>All now go through one helper, `jsArg(v)`. `test_no_event_handler_hand_quotes_a_dynamic_value` looks inside each `on…="…"` value, ignores `jsArg(...)` calls, and fails on any interpolation inside a hand-written quoted string (`'…${…}…'`) or a `\'' + … + '\'` concatenation. Run on the pre-fix files, it flags all 10 sites. |
| JS-SEC-001 `app.js:304, 519, 1124, 1172, 1534, 2151, 2230, 2478` (template text, not handlers) | FP | Every non-constant string in the markup goes through `escHtml`, or is a number, a fixed label, or a static table (`ONLINE_MODELS`, `_MODEL_CATALOG`). Download names (2478) are escaped when assigned (`fname = escHtml(...)`). FP class: the rule does not follow an escape applied to a local variable before interpolation. The handler arguments in these templates were a real problem: see the row above. |
| SEC-016 `tests/test_comprehensive.py:235, 810, 812, 879` | intended | Tests delete their own `tempfile.mkdtemp()` dirs. |

## Gates and connections

- **XRAY-ORPHAN-CALL `app.js:2663` `/api/dashboard/${userId}`:** FP. The "call" is text inside a benchmark prompt (a React code sample the model is asked to review). FP class: URLs inside string literals that are prose or code samples.
- **XRAY-ORPHAN-ROUTE x49:** FP. The UI calls `fetch(BACKEND + '/__…')` (39 call sites in app.js and model_comparator.html), and the analyzer does not resolve a constant base plus a path, so `wired = 0`. `/api/login` (`comparator_backend.py:2660`) is again inside a prompt string. Real follow-up: the Claude_4.7_to_do note says `/__judge/toolcall` has no UI caller. Re-check it once the FP is fixed in X-Ray.

## Dead code

| Finding | Verdict |
|---|---|
| `skill_optimizer.cleanup_expired_sessions` (test_only) | **real, fixed**. Nothing called it, so Skill Lab sessions (skill files, results) lived as long as the server. Now swept on every `create_skill_session`. The TTL counts from the last `get_skill_session`, not from the upload, so a session in use is never swept. Red tests: `test_creating_a_session_evicts_expired_ones` and `test_a_session_in_use_does_not_expire`. |
| `skill_optimizer.export_training_data`, `zen_eval.load_conversation`, `zen_eval.calibrate_score`, `zen_eval.list_aliases` (test_only) | **real, fixed (round 9)**. Wired: training data into the Skill Lab zip, calibration into the feedback rows, conversation load and alias list as GET routes with page controls. See Round 9. |
| `archive/` (whole folder) | **real, fixed (round 1)**. Self-declared deprecated ("do not import or call") and replaced elsewhere. Deleted; git history keeps it. |
| 15 tracked `*.bak` files; `rust_output/` (transpiler output, 39 RS-001 findings) | real, **open**. Nothing references them. Delete once the operator agrees (`rust_output` came from an X-Ray auto-fix commit, 92b4eb3). |

## Duplicates and twins (XRAY-DUPLICATE 22, XRAY-TWIN 53)

- **`adk_optimizer.py` vs `skill_optimizer.py`:** about 30 twin and duplicate sites. `_optimize_async` and `optimize` (94% shared callees), `_score_skill`, `_analyze_skill_async`/`analyze_skill`, and `_analyze_failures`. **Real, fixed (round 3).** `ADKSkillOptimizer` is now a `SkillOptimizer` that overrides only `_chat`. The fork had drifted into a crash: it had no `patience` parameter, so the backend's `optimize(..., patience=...)` raised TypeError on every Gemini run, and it never collected DPO/SFT data. Pinned by `tests/test_adk_optimizer.py` (fake `google.adk`, same scripted model for both, red first).
- **`comparator_backend._run_one` vs `_thread_infer`:** 100% shared callees. **Real, fixed (round 3).** One `_infer_one` + `_run_models_parallel` serves both endpoints.
- **`_handle_comparison` vs `_handle_stream_comparison`:** **Real, fixed (round 3).** One `_compare_request` validates both. The merge found a **SEC bug**: the judge was picked from the *unvalidated* model list (or an explicit `judge_model` path), so any `.gguf` on disk could be loaded as judge. `_resolve_judge_path` now only returns paths inside the model folders. It also found drift: the stream path dropped measured fields that `/mixed` reported. Pinned by `tests/test_compare_pipeline.py` (both endpoints, same results; nothing loaded from outside).
- **`_discover_hf_models` vs `_scout_hf_trending` vs `_scout_tool_ecosystem`:** **Real, fixed (round 3).** `_hf_gguf_models` + `_hf_card` are shared. A missing `huggingface_hub` now gets one message from all three (it used to get three different ones). Pinned by `tests/test_hf_model_cards.py`.
- **The 7 `_handle_skill_lab_*` handlers:** the same "parse session id, look it up, 404" block. **Real, fixed (round 3):** `_skill_session_or_404()` / `_skill_session_from_path()`. A query string used to become part of the session id. Pinned by `tests/test_skill_lab_routes.py`.
- **`get_system_info` vs `get_system_info_cached`:** **Real, fixed (round 3).** Both use `_annotate_model_fitness`. They had drifted: fresh calls judged `fits_vram` against the unrounded VRAM sum, while cached calls used the rounded figure, so the same model could flip between fitting and not fitting. Fitness is now judged against the VRAM figure that is reported. Pinned by `tests/test_system_info_fitness.py`.
- **`db_get_results`/`db_get_elo`, `get_feedback_history`/`list_prompts`, `_extract_scores_regex`/`_normalise_scores`:** **Intended.** These are the same small SQL or row-to-dict shape over different tables. Merging them would hide the column lists.
- **`benchmark_14_models.main` vs `stress_test_parallel.main` vs `download_model.main`:** **Intended.** These are separate CLI scripts whose print banners look alike.

## Watchlist rules

| Rule | Count | Verdict |
|---|---|---|
| TEST-005 `time.sleep` in tests | 15 | Mostly real-weak: the server-start fixtures sleep instead of polling `/__health`. **Open:** one shared `wait_for_health()` fixture. |
| SEAM-003 `urlopen` in tests | 31 | Intended: integration tests that hit the in-process server on 127.0.0.1. |
| SEC-005 `urlopen(f"…")` in tests | 5 | FP: the URL is `http://127.0.0.1:{port}`, built from a test constant. |
| TEST-001 `assert True` | 3 | **Real, fixed.**<br>• The duplicate question-count "note" test is deleted.<br>• The README/model-dir test now asserts that every folder the README names is one the backend scans.<br>• The CORS doc test now asserts that HOW_TO_USE does not say "CORS is open". It was red: the doc was wrong, and is fixed in both copies (`HOW_TO_USE.md` and `docs/HOW_TO_USE.md` were identical duplicates; fixed in round 5). |
| DESTRUCT-003/007 `rmtree` in tests | 8 | Intended: test temp dirs. |
| PY-008 `open()` without encoding | 6 | **Real, fixed.** `encoding="utf-8"` added at all 6 sites. `benchmark_14_models.py:330` also lost a PY-008 ignore that `ruff format` had moved. |
| PY-010 `sys.exit` in `test_llm_integration.py:394` | 1 | Real-minor, open. |
| SEC-008 `api_key="fake-key"` in a test | 1 | FP: a test literal. |
| PY-004 `print` in `skill_optimizer.py:836-849` | 4 | Intended: CLI demo under `__main__`. |
| PY-005, PERF-002, PORT-002, QUAL-005, QUAL-014, JS-ASYNC-001 | 7 | Not yet adjudicated one by one. |
| XRAY-DOC-MISSING | 38 | Open: docstrings via `xray4 docstrings --plan`, reviewed by hand (22 in comparator_backend.py). |

## Found by hand (not by X-Ray)

- **`requirements.txt` vs `pyproject.toml`:** `llama-cpp-python>=0.3.20` vs `==0.3.16`. A second dependency list drifting from the first. **Fixed (round 5):** requirements.txt mirrors pyproject (`llama-cpp-python>=0.3.16`, since the app's Install button installs the newest build). `gguf` and `tiktoken` were dropped because nothing imports them. Gemini deps are a `gemini` extra. `tests/test_dependency_lists.py` keeps the two lists equal.
- **`.venv`:** has an editable `zen-core-libs 0.5.0` installed from an old path (`Documents\GitHub\GeorgeHaber\zen_core_libs`). `PYTHONPATH=../zen_core_libs` hides it.
- **`_cors_headers`:** answers `Origin: null` (file://) with `Access-Control-Allow-Origin: http://127.0.0.1:8123`, which a browser rejects. Its comment says file:// is allowed. **Fixed (round 5) by refusing it:** `null` is also the origin of every sandboxed iframe on any website, so granting it would let any web page drive this API. The launcher opens the served URL, and HOW_TO_USE says to use it. The old test only checked for a 200.
- **zen_core_libs `gguf_utils.extract_gguf_metadata`:** reads `general.file_type` (a uint32) as UTF-8 bytes. Reported to the zen_core_libs session.
- **Speculative decoding never ran:** the backend built `llama_cpp.LlamaDraftModel(model_path=...)`, an abstract class, so it always threw and fell back. It was also never reached: no handler passed the UI's `draft_model` through, so the "Draft model" dropdown did nothing. And llama-cpp-python cannot load a separate draft GGUF at all; its only speculative decoder is prompt lookup. **Fixed (round 4):** the dropdown now offers "Prompt-lookup speculative decoding", which goes through the request to `LlamaPromptLookupDecoding`. Each result reports `speculative` from what was actually loaded. Pinned by three tests in `tests/test_compare_pipeline.py`. The critic ran it on real llama-cpp-python 0.3.34 and found it still crashed past n_batch tokens: the logits buffer is sized from the `logits_all` argument. It now passes `logits_all=True`, which costs n_ctx × vocab × 4 bytes (about 4 GB at ctx 4096 with a 256k vocabulary). The tooltip says so, and also says it fails on hybrid/recurrent models (e.g. Qwen3.5); a failed speculative run says so in its result. Checked end to end through `_infer_one` on gemma-4-E2B with a 450-token prompt. The speedup is not measured (the runs were sequential on a busy machine). Still open: the UI does not display `speculative`. pyright on `comparator_backend.py`: 3 errors → 0.
- **`ruff format`:** moves a trailing `# xray: ignore[...]` off a wrapped call onto its closing line, which silently drops the suppression. Recorded for the X_Ray_v4 session.

## Round 3 result

Full suite after the critic's fixes: 982 passed, exit 0. `xray4 diff` against the baseline: 21 new, 78 resolved, 226 still open (304 → 247). The two "new" HIGH JS-SEC-001 entries are moved sinks (FP class 6 in the notes; model_comparator.html:1718 shows up as both new and resolved). The three new XRAY-DOC-MISSING entries are fixed.

The critic found four more problems, all fixed with red tests first:
- The merged pipeline timed model loading as generation, so a cold model's tok/s dropped by about 4x. `time_ms` and `tokens_per_sec` now cover generation only, and `load_time_ms` is reported on its own.
- A new event loop for every Gemini call would break the async client after the first call. The optimizer now keeps one loop.
- A malformed number (`n_ctx: "abc"`) dropped the connection. It is now a 400.
- The timeout path and the order of stream events had no tests. Both are now pinned.

## Round 5

- The UI shows how each result was produced: load time, and "⚡ prompt lookup" when speculative decoding was really on. The `model_loading`/`model_loaded` stream handlers were never sent by any backend version, and are removed.
- Eight docs existed twice (root and `docs/`; the copies were made 2026-11-13 by a commit titled "aa"). The `docs/` copies are deleted; each was identical to, or an older subset of, the root one. A test forbids it recurring.
- The docs said 1–8 models per run, but the UI caps it at 6. They also said Zena's persona is HOW_TO_USE, but it is `_CHAT_SYSTEM` in app.js. Both fixed and pinned by tests.
- A malformed number dropped the connection on nine more fields (results, chat, prompts, feedback, feedback/human, Skill Lab start). They now answer 400 and name the field, through one `_req_num` and one dispatcher catch.
- **The suite wrote the app's own database.** `zen_eval` stores in the tracked `zeneval.db` (and the backend in `zen_results.db`), with nothing redirecting them under test. Found when a new bad-input case that the old code accepted inserted a prompt. `conftest.py` now points both at a temp folder before the backend import. `test_the_suite_never_writes_the_apps_own_stores` fails without that, and the polluted `zeneval.db` was restored from git.
- The critic's follow-ups:
  - two `int(version)` sites in the prompt routes;
  - NaN, infinity, `true` and 3.9 are no longer coerced into numbers;
  - `limit=-1` (SQLite reads it as "no limit") is refused;
  - the live stats line escapes its numbers;
  - the never-shown loading banner is removed.
- Suite: 1016 passed, exit 0.

## Round 6: docstrings

All 31 XRAY-DOC-MISSING findings are fixed, each written by hand from the code (the three CLI `main`s checked against their full bodies). Rescan: DOC-MISSING 0. `xray4 diff` against the baseline: 147 still open + 68 "new" = 215 (from 304). Every "new" one has been checked:
- 43 XRAY-ORPHAN-ROUTE: the known FP (`BACKEND + '/__…'` is not resolved), reported as new only because the lines moved.
- 2 JS-SEC-001: moved sinks (FP class 6).
- 2 XRAY-TWIN: `_handle_results_get`/`_handle_feedback_get` and discover/scout share a 14-node "parse the query, answer JSON" shape for different routes. Intended.
- 3 SEC-008 in `tests/test_adk_optimizer.py`: `api_key="test-key"` passed to a fake ADK. FP class 7 (a dummy literal in a test, flagged by parameter name). Sent to the X_Ray_v4 notes.

## Round 7: test sleeps, and what they were hiding

- **The suite ran a real `pip install llama-cpp-python` on every run.** Six accepted install tests started pip in the test venv: a llama.cpp source build in a child process that outlived pytest. `conftest.py` now swaps in a stand-in for any `pip install` process, so `_run_install`'s real code runs but pip never does. `tests/test_no_real_pip.py` checks this. The stand-in can also exit nonzero, which finally tests the "pip failed" branch.
- **Sleeps removed:**
  - The rate limiter takes a clock (now `time.monotonic`), and its four window tests move a fake clock instead of sleeping.
  - Job-status checks poll with a deadline (`wait_for_job`) instead of sleeping once and checking once.
  - Seven files each started a single-threaded server on a fixed port and polled until it answered. Two pairs shared ports 18125 and 18130, which SO_REUSEADDR let both bind on Windows. Now there is one threaded server on a free port, built in conftest; it is listening as soon as it exists, so there is nothing to wait for.
  - `test_llm_integration` serves on a free port too.
  - Suite: 40–48 s → 36 s.
- **SEC: `/__install-llama` ran pip with anything appended.** The only check was the prefix `pip install llama-cpp-python`, so extra packages, `--index-url`, local paths or git URLs passed, and installing a package runs its code. An old test even pinned `…; rm -rf /` as accepted. `_allowed_pip_argv` now accepts exactly the commands `recommend_llama_build` offers (an optional `==version`, the abetlen wheel index, flags that change nothing about what is installed).
- **SEC: cross-site POSTs.** The backend parsed every POST body as JSON whatever its content type, so any web page could send a text/plain "simple" POST (no CORS preflight) and start installs, downloads or deletes. POSTs must now be `application/json` (415 otherwise), which forces the preflight that `_cors_headers` refuses. All 22 POSTs in the UI already send JSON. Tests: `tests/test_install_and_csrf.py`.
- Suite: 1036 passed, exit 0. pyright 0.
- Known, not fixed: `test_llm_integration` sets `ComparatorHandler.model_dirs` for the rest of the run, and `test_zombie_and_process_audit` asserts that an unused port (18131) is free, which cannot fail.

## Round 8

The operator decided to delete them: the ten tracked `.bak` copies and `rust_output/` (542 tracked files, 45 MB, including Cargo `target/` build output) are removed. Nothing referred to either. Both are in `.gitignore`, and git history keeps them.

## Round 9: the test-only functions

The operator chose to wire them rather than delete them. Wiring them showed that the Eval Studio panels they belong to had never worked.

- `list_aliases` → `GET /__prompts/aliases?name=`. The prompt panel shows each prompt's aliases.
- `calibrate_score` → every `GET /__feedback` row carries `calibrated_score`. It is `None` when the judge has no human-rated rows, so the raw score is never shown again under a "calibrated" label. The page labels it "cal." and its tooltip names the sample size, which includes the row itself. `calibrate_score` takes `stats=` so a page of rows costs one stats query per judge.
- `load_conversation` → `GET /__judge/conversation/<id>`. The page judges with `save: true`, shows the id, and a Load button refills the turns. `save_conversation` appended turns on a re-save, which doubled them on load. It now replaces them.
- `export_training_data` → the Skill Lab zip gains `training/dpo.jsonl` and `training/sft.jsonl` when the run collected any.
- **The page spoke a contract the backend never had.** It read `data.prompts`, `data.versions`, `data.ok`, `data.stats`/`data.history` and `data.result`, and sent `judge` where the backend reads `judges`. So the prompt list was always "No prompts yet", register and record always toasted "Failed", the alignment card never filled, and the conversation judge showed "Error".
- **The judge POST routes could not answer.** `asdict(JudgeResult)` keeps the `Grade` enum, and `json.dumps` raises on it. Now `_judge_json` sends the grade's value.
- **Critic round.** These findings were fixed red-first:
  - The page wrote the saved id back into the id box, so the next Judge overwrote that conversation. A loaded conversation also lost its model name and metadata. Now every Judge saves under a new id.
  - SFT examples from a rejected round named the old skill as their instruction, and the zip now hands those out. The instruction is now the skill that produced the output.
  - Correlation was 0.0 when undefined. It is now `None`, and the page shows `---`.
  - "cal." on a rated row only echoed that row's human score, so it is now shown on unrated rows only.
  - The zero-score and escaping fixes now have tests that fail when the fix is reverted.
- Tests: `tests/test_eval_studio_wiring.py` (23). It runs the page's own functions in node against the suite server. All 5 page tests fail on the old page, and the backend tests failed before the change.
- Suite: 1059 passed.
- X-Ray follow-up: there is no rule for a frontend reading a field that the route it calls never returns. That class hid four broken panels. It has been filed to the X_Ray_v4 notes.

## Round 10: the background thread that died on every run

The suite printed `PytestUnhandledThreadExceptionWarning` 40 times. In each one, `background_fill_gguf_cache` died on `ModuleNotFoundError: No module named 'gguf'`.

- **Real, fixed: `gguf` was never declared.** zen_core_libs imports it lazily inside `read_gguf_header`, and its `except` does not cover `ImportError`. So the thread died on the first uncached model. The cache never filled, the model list had no architecture or trained context, and `_effective_n_ctx_for_path` never capped `n_ctx`. The app worked only under an interpreter where `gguf` happened to be installed. `gguf==0.19.0` is now in pyproject, requirements and CI. 0.10.0 (the version installed globally) imports `sentencepiece` without declaring it.
- **Real, fixed: one fill at a time.** Every `/__system-info` scan started another fill thread over the whole model folder while the last one was still running. One header takes 8 to 15 s to parse, because the reader walks the whole tokenizer vocabulary. `_start_gguf_fill` now skips the start while a fill is alive.
- **Hidden by the crash: the suite would have written a shared store.** Once the thread worked, every scan in the suite would have written `~/.zen_core_libs/.gguf_meta_cache.json`. Other apps share that file. conftest now points it at the suite's temp store, and `test_the_suite_never_writes_the_apps_own_stores` checks it.
- **Guard:** `filterwarnings = error::pytest.PytestUnhandledThreadExceptionWarning`. A background-thread crash now fails the test it happened in, so it can no longer pass with a warning. With the guard on, the crash turned into 41 failures and errors.
- Tests: `tests/test_gguf_header_cache.py`.
  - Writes tiny GGUF files and reads their header through the app.
  - Checks the cache location.
  - Checks single-flight. That test fails as 3 == 1 without the guard.
- Under test, scans do not fill the cache: they would read the real 86 GB model folder.
- Suite: 1063 passed, in 37 s.
- **Not fixed here (zen_core_libs):**
  - `read_gguf_header` should catch `ImportError` and keep the filename-inferred metadata.
  - It should also read only the KV header rather than build a full `GGUFReader` (15 s per model).
- **Found, not fixed: `Run_me.bat` falls back to `py -3`.** On this machine that is Python 3.14, without `zen_core_libs` or `gguf`, so the backend cannot start from the launcher. Which interpreter the launcher should use is an operator decision.
