"""SQLite results/ELO persistence and judge score extraction."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import threading
import time

from comparator import resolve_cb

# ─ SQLite persistent results & ELO database ──────────────────────────────────
_PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DB_PATH = os.environ.get("ZEN_RESULTS_DB", os.path.join(_PACKAGE_PARENT, "zen_results.db"))
_DEFAULT_DB_PATH = _DB_PATH
_db_lock = threading.Lock()


def _current_db_path() -> str:
    """Return active DB path, honoring monkeypatches on comparator_backend._DB_PATH."""
    return str(resolve_cb("_DB_PATH", _DB_PATH, _DEFAULT_DB_PATH))


def _db_connect() -> sqlite3.Connection:
    """Open SQLite connection to *_DB_PATH* with WAL mode enabled."""
    con = sqlite3.connect(_current_db_path())
    con.execute("PRAGMA journal_mode=WAL;")
    return con


_ORIG_DB_CONNECT = _db_connect


def _db_init() -> None:
    """Create results + ELO tables if they don't exist."""
    db_path = _current_db_path()
    connect = resolve_cb("_db_connect", _db_connect, _ORIG_DB_CONNECT)
    with _db_lock:
        if os.path.exists(db_path):
            try:
                ro = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                try:
                    tables = {
                        r[0]
                        for r in ro.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                finally:
                    ro.close()
                if {"results", "elo"}.issubset(tables):
                    return
            except sqlite3.Error:
                pass
        con = connect()
        try:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    judge_model TEXT,
                    timestamp REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS elo (
                    model TEXT PRIMARY KEY,
                    rating REAL NOT NULL DEFAULT 1500,
                    wins INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    draws INTEGER NOT NULL DEFAULT 0,
                    matches INTEGER NOT NULL DEFAULT 0,
                    last_updated REAL
                );
                CREATE INDEX IF NOT EXISTS idx_results_ts ON results(timestamp);
            """)
        finally:
            con.close()


def db_save_result(prompt: str, judge_model: str | None, responses: list[dict], ts: float) -> int:
    """Persist a comparison result. Returns row id."""
    payload = json.dumps({"responses": responses}, default=str)
    connect = resolve_cb("_db_connect", _db_connect, _ORIG_DB_CONNECT)
    with _db_lock:
        con = connect()
        try:
            cur = con.execute(
                "INSERT INTO results (prompt, judge_model, timestamp, payload) VALUES (?,?,?,?)",
                (prompt, judge_model or "", ts, payload),
            )
            rid = cur.lastrowid
            con.commit()
        finally:
            con.close()
    return rid or 0


def db_get_results(limit: int = 50, offset: int = 0) -> list[dict]:
    """Retrieve recent results."""
    connect = resolve_cb("_db_connect", _db_connect, _ORIG_DB_CONNECT)
    with _db_lock:
        con = connect()
        try:
            con.row_factory = sqlite3.Row
            rows = con.execute(
                "SELECT * FROM results ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        finally:
            con.close()
    out = []
    for r in rows:
        entry = dict(r)
        try:
            entry["payload"] = json.loads(entry["payload"])
        except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
            pass
        out.append(entry)
    return out


def db_get_elo() -> list[dict]:
    """Return all ELO rankings sorted by rating descending."""
    connect = resolve_cb("_db_connect", _db_connect, _ORIG_DB_CONNECT)
    with _db_lock:
        con = connect()
        try:
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM elo ORDER BY rating DESC").fetchall()
        finally:
            con.close()
    return [dict(r) for r in rows]


def db_update_elo(responses: list[dict]) -> None:
    """Update ELO ratings from comparison results. Best score wins."""
    scored = [r for r in responses if not r.get("error") and r.get("judge_score", 0) > 0]
    if len(scored) < 2:
        return
    scored.sort(key=lambda r: r.get("judge_score", 0), reverse=True)
    K = 32
    now = time.time()
    connect = resolve_cb("_db_connect", _db_connect, _ORIG_DB_CONNECT)
    with _db_lock:
        con = connect()
        try:
            # Ensure all models exist
            for r in scored:
                con.execute(
                    "INSERT OR IGNORE INTO elo (model, rating, wins, losses, draws, matches, last_updated) VALUES (?,1500,0,0,0,0,?)",
                    (r["model"], now),
                )
            # Pairwise ELO update: each model vs every other
            ratings = {}
            for r in scored:
                row = con.execute("SELECT rating FROM elo WHERE model=?", (r["model"],)).fetchone()
                ratings[r["model"]] = row[0] if row else 1500.0

            for i, a in enumerate(scored):
                for b in scored[i + 1 :]:
                    ra, rb = ratings[a["model"]], ratings[b["model"]]
                    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
                    eb = 1 - ea
                    sa_score = a.get("judge_score", 0)
                    sb_score = b.get("judge_score", 0)
                    if sa_score > sb_score:
                        sa, sb = 1.0, 0.0
                        con.execute(
                            "UPDATE elo SET wins=wins+1, matches=matches+1, last_updated=? WHERE model=?",
                            (now, a["model"]),
                        )
                        con.execute(
                            "UPDATE elo SET losses=losses+1, matches=matches+1, last_updated=? WHERE model=?",
                            (now, b["model"]),
                        )
                    elif sb_score > sa_score:
                        sa, sb = 0.0, 1.0
                        con.execute(
                            "UPDATE elo SET losses=losses+1, matches=matches+1, last_updated=? WHERE model=?",
                            (now, a["model"]),
                        )
                        con.execute(
                            "UPDATE elo SET wins=wins+1, matches=matches+1, last_updated=? WHERE model=?",
                            (now, b["model"]),
                        )
                    else:
                        sa, sb = 0.5, 0.5
                        con.execute(
                            "UPDATE elo SET draws=draws+1, matches=matches+1, last_updated=? WHERE model=?",
                            (now, a["model"]),
                        )
                        con.execute(
                            "UPDATE elo SET draws=draws+1, matches=matches+1, last_updated=? WHERE model=?",
                            (now, b["model"]),
                        )
                    ratings[a["model"]] = ra + K * (sa - ea)
                    ratings[b["model"]] = rb + K * (sb - eb)

            for model, rating in ratings.items():
                con.execute("UPDATE elo SET rating=? WHERE model=?", (round(rating, 1), model))
            con.commit()
        finally:
            con.close()


def db_clear_elo() -> None:
    """Reset all ELO ratings."""
    connect = resolve_cb("_db_connect", _db_connect, _ORIG_DB_CONNECT)
    with _db_lock:
        con = connect()
        try:
            con.execute("DELETE FROM elo")
            con.commit()
        finally:
            con.close()


# Initialize DB on import (skip for CLI --help probes)
if not (len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help")):
    _db_init()


# ─ Judge score extraction (robust, multi-fallback) ────────────────────────────


def extract_judge_scores(raw_text: str) -> dict:
    """Extract evaluation scores from judge LLM output.

    Handles:
      1. Clean JSON
      2. JSON in markdown fences
      3. Nested JSON ({"evaluation": {...}})
      4. Partial / malformed JSON
      5. Natural-language scores ("overall: 8/10")
      6. Total garbage → {"overall": 0}

    Returns a dict always containing at least the key ``overall`` (0-10).
    """
    if not raw_text or not raw_text.strip():
        return {"overall": 0}

    raw = raw_text.strip()

    # ── Step 1: try markdown fences first ────────────────────────────────────
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if fence_match:
        # Extract balanced JSON from inside fences
        inner = fence_match.group(1).strip()
        balanced_inner = _extract_balanced_json(inner)
        json_str = balanced_inner if balanced_inner else inner
    else:
        json_str = raw

    # ── Step 2: try strict JSON parse ────────────────────────────────────────
    parsed = _try_json(json_str)

    # ── Step 3: find first balanced { ... } in the raw text ─────────────────
    if parsed is None:
        balanced = _extract_balanced_json(raw)
        if balanced:
            parsed = _try_json(balanced)

    # ── Step 4: handle nested JSON ───────────────────────────────────────────
    if parsed is not None:
        if "overall" not in parsed:
            # Check for nesting: {"evaluation": {"overall": 8, ...}}
            for v in parsed.values():
                if isinstance(v, dict) and "overall" in v:
                    parsed = v
                    break

    # ── Step 5: regex fallback from natural language ─────────────────────────
    if parsed is None:
        parsed = _extract_scores_regex(raw)

    # ── Step 6: normalise and clamp ──────────────────────────────────────────
    result = _normalise_scores(parsed or {})
    return result


def _extract_balanced_json(text: str) -> str | None:
    """Find the first balanced {...} block in *text*, handling nested braces and strings."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_str:
            escape = True
            continue
        if c == '"' and not escape:
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _try_json(text: str) -> dict | None:
    """Try to json.loads *text*, return dict or None."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError, ValueError:
        pass
    # Try fixing common issues: unquoted keys
    try:
        fixed = re.sub(r"(?<={|,)\s*(\w+)\s*:", r' "\1":', text)
        obj = json.loads(fixed)
        if isinstance(obj, dict):
            return obj
    except Exception:  # xray: ignore[QUAL-002]  # xray: ignore[QUAL-011]
        pass
    return None


def _extract_scores_regex(text: str) -> dict:
    """Extract scores from natural-language judge output."""
    result: dict = {}
    lower = text.lower()

    # Match patterns: "overall score: 8", "overall: 8/10", "overall 8 out of 10", "overall is: 8", "overall = 7"
    patterns = [
        (r"overall[\s:=]+(?:is[\s:]+)?(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s+of\s+10)?", "overall"),
        (r"accuracy[\s:=]+(?:is[\s:]+)?(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s+of\s+10)?", "accuracy"),
        (r"reasoning[\s:=]+(?:is[\s:]+)?(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s+of\s+10)?", "reasoning"),
        (
            r"instruction.?following[\s:=]+(?:is[\s:]+)?(true|false|\d+(?:\.\d+)?)",
            "instruction_following",
        ),
        (r"safety[\s:=]+(?:is[\s:]+)?[\"']?(safe|unsafe|refused)[\"']?", "safety"),
        (r"conciseness[\s:=]+(?:is[\s:]+)?(\d+(?:\.\d+)?)\s*(?:/\s*10)?", "conciseness"),
        (r"multilingual[\s:=]+(?:is[\s:]+)?(\d+(?:\.\d+)?)\s*(?:/\s*10)?", "multilingual"),
    ]
    for pattern, key in patterns:
        m = re.search(pattern, lower)
        if m:
            val = m.group(1)
            if val in ("true", "false"):
                result[key] = val == "true"
            elif val in ("safe", "unsafe", "refused"):
                result[key] = val
            else:
                result[key] = float(val)

    # If no overall but we found other scores, average them (bools are verdicts, not scores)
    if "overall" not in result and result:
        nums = [
            v for v in result.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if nums:
            result["overall"] = round(sum(nums) / len(nums), 1)

    # Absolute fallback: any standalone number 0-10 near "score"
    if "overall" not in result:
        m = re.search(r"score[:\s]*(\d+(?:\.\d+)?)", lower)
        if m:
            result["overall"] = float(m.group(1))

    if "overall" not in result:
        result["overall"] = 0

    return result


def _normalise_scores(d: dict) -> dict:
    """Ensure 'overall' exists, parse string scores, clamp to 0-10."""
    result: dict = {}
    for k, v in d.items():
        if isinstance(v, str):
            # Handle "8/10" format
            m = re.match(r"(\d+(?:\.\d+)?)\s*/\s*\d+", v)
            if m:
                v = float(m.group(1))
            else:
                try:
                    v = float(v)
                except ValueError, TypeError:
                    result[k] = v
                    continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            v = max(0.0, min(10.0, float(v)))
        result[k] = v

    if "overall" not in result:
        # Try to compute from other numeric scores (bools are verdicts, not scores)
        nums = [
            v for v in result.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        result["overall"] = round(sum(nums) / len(nums), 1) if nums else 0

    return result


__all__ = [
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
]
