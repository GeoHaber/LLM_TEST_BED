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
| `skill_optimizer.export_training_data`, `zen_eval.load_conversation`, `zen_eval.calibrate_score`, `zen_eval.list_aliases` (test_only) | real, **open**. These are built and tested but not wired to a route. Operator call: wire them (DPO/SFT export to the Skill Lab download; calibration to `/__feedback/stats`) or delete them with their tests. |
| `archive/` (whole folder) | **real, fixed (round 1)**. Self-declared deprecated ("do not import or call") and replaced elsewhere. Deleted; git history keeps it. |
| 15 tracked `*.bak` files; `rust_output/` (transpiler output, 39 RS-001 findings) | real, **open**. Nothing references them. Delete once the operator agrees (`rust_output` came from an X-Ray auto-fix commit, 92b4eb3). |

## Duplicates and twins (XRAY-DUPLICATE 22, XRAY-TWIN 53)

- **`adk_optimizer.py` vs `skill_optimizer.py`:** about 30 twin and duplicate sites. `_optimize_async` and `optimize` (94% shared callees), `_score_skill`, `_analyze_skill_async`/`analyze_skill`, and `_analyze_failures`. **Real, open (SSOT).** One loop with a pluggable "ask" backend should serve both. This is the largest real finding. It needs a characterization test of the loop before any merge.
- **`comparator_backend._run_one` vs `_thread_infer`:** 100% shared callees. **Real, open.** The parallel and sequential inference paths duplicate load → measure RAM → infer → score.
- **`_handle_comparison` vs `_handle_stream_comparison`:** **Real, open.** The same parameter parsing and validation block.
- **`_discover_hf_models` vs `_scout_hf_trending` vs `_scout_tool_ecosystem`:** **Real, open.** The same HfApi query and shaping.
- **The 7 `_handle_skill_lab_*` handlers:** the same "parse session id, look it up, 404" block. **Real, open:** one `_skill_session_or_404()` helper.
- **`get_system_info` vs `get_system_info_cached`:** **Real, open.** The cached function rebuilds part of the uncached one.
- **`db_get_results`/`db_get_elo`, `get_feedback_history`/`list_prompts`, `_extract_scores_regex`/`_normalise_scores`:** **Intended.** These are the same small SQL or row-to-dict shape over different tables. Merging them would hide the column lists.
- **`benchmark_14_models.main` vs `stress_test_parallel.main` vs `download_model.main`:** **Intended.** These are separate CLI scripts whose print banners look alike.

## Watchlist rules

| Rule | Count | Verdict |
|---|---|---|
| TEST-005 `time.sleep` in tests | 15 | Mostly real-weak: the server-start fixtures sleep instead of polling `/__health`. **Open:** one shared `wait_for_health()` fixture. |
| SEAM-003 `urlopen` in tests | 31 | Intended: integration tests that hit the in-process server on 127.0.0.1. |
| SEC-005 `urlopen(f"…")` in tests | 5 | FP: the URL is `http://127.0.0.1:{port}`, built from a test constant. |
| TEST-001 `assert True` | 3 | **Real, fixed.**<br>• The duplicate question-count "note" test is deleted.<br>• The README/model-dir test now asserts that every folder the README names is one the backend scans.<br>• The CORS doc test now asserts that HOW_TO_USE does not say "CORS is open". It was red: the doc was wrong, and is fixed in both copies (`HOW_TO_USE.md` and `docs/HOW_TO_USE.md` are identical duplicates, which is open). |
| DESTRUCT-003/007 `rmtree` in tests | 8 | Intended: test temp dirs. |
| PY-008 `open()` without encoding | 6 | **Real, fixed.** `encoding="utf-8"` added at all 6 sites. `benchmark_14_models.py:330` also lost a PY-008 ignore that `ruff format` had moved. |
| PY-010 `sys.exit` in `test_llm_integration.py:394` | 1 | Real-minor, open. |
| SEC-008 `api_key="fake-key"` in a test | 1 | FP: a test literal. |
| PY-004 `print` in `skill_optimizer.py:836-849` | 4 | Intended: CLI demo under `__main__`. |
| PY-005, PERF-002, PORT-002, QUAL-005, QUAL-014, JS-ASYNC-001 | 7 | Not yet adjudicated one by one. |
| XRAY-DOC-MISSING | 38 | Open: docstrings via `xray4 docstrings --plan`, reviewed by hand (22 in comparator_backend.py). |

## Found by hand (not by X-Ray)

- **`requirements.txt` vs `pyproject.toml`:** `llama-cpp-python>=0.3.20` vs `==0.3.16`. A second dependency list drifting from the first. **Open.**
- **`.venv`:** has an editable `zen-core-libs 0.5.0` installed from an old path (`Documents\GitHub\GeorgeHaber\zen_core_libs`). `PYTHONPATH=../zen_core_libs` hides it.
- **`_cors_headers`:** answers `Origin: null` (file://) with `Access-Control-Allow-Origin: http://127.0.0.1:8123`, which a browser rejects. Its comment says file:// is allowed. **Open:** either allow `null` or fix the comment.
- **zen_core_libs `gguf_utils.extract_gguf_metadata`:** reads `general.file_type` (a uint32) as UTF-8 bytes. Reported to the zen_core_libs session.
- **`ruff format`:** moves a trailing `# xray: ignore[...]` off a wrapped call onto its closing line, which silently drops the suppression. Recorded for the X_Ray_v4 session.
