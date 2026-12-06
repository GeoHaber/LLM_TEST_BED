"""Each result says how it was produced: load time apart, and whether
speculative decoding was really on (from the backend's result, not the setting)."""

import json
import subprocess

from test_frontend_xss import APP_JS, NODE, _js_function, _read


def _tags(result: dict) -> str:
    assert NODE, "node is required for the frontend tests"
    src = _read(APP_JS)
    script = (
        _js_function(src, "escHtml")
        + _js_function(src, "_runTags")
        + "\nprocess.stdout.write(_runTags(JSON.parse(process.argv[1])));"
    )
    out = subprocess.run(
        [NODE, "-e", script, json.dumps(result)], capture_output=True, text=True, check=True
    )
    return out.stdout


def test_speculative_runs_are_marked():
    assert "prompt lookup" in _tags({"speculative": "prompt_lookup", "load_time_ms": 0})


def test_standard_runs_are_not_marked():
    assert "prompt lookup" not in _tags({"speculative": None, "load_time_ms": 0})


def test_load_time_is_shown_apart_from_generation():
    assert "load 3.2s" in _tags({"load_time_ms": 3210})
    assert "load" not in _tags({"load_time_ms": 0})  # cached model: nothing to report


def test_both_views_use_the_one_helper():
    src = _read(APP_JS)
    assert src.count("_runTags(") >= 3  # definition + live card + results table
    assert "'model_loading'" not in src and "'model_loaded'" not in src  # never sent


def test_no_dead_loading_phase_is_left():
    src = _read(APP_JS)
    assert "stream-phase-" not in src  # nothing ever showed it
    assert "_phase === 'loading'" not in src  # nothing ever set it


def test_the_live_stats_line_escapes_every_value():
    src = _read(APP_JS)
    line = next(
        ln for ln in src.splitlines() if "statsEl.innerHTML" in ln and "tokens_per_sec" in ln
    )
    assert "${payload." not in line.replace("${escHtml(payload.", "")
