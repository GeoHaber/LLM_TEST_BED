"""HTTP route mixin for Skill Lab, zen_eval, gateway, and Internet Scout endpoints."""

from __future__ import annotations

import json
import threading
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote, urlparse

import skill_optimizer
import zen_eval
from comparator import resolve_cb
from comparator.inference_runner import _governor_slot, _judge_json, _req_num
from comparator.models_discovery import (
    _TOOL_CATEGORIES,
    _is_safe_model_path,
    _scout_hf_trending,
    _scout_tool_ecosystem,
)

_ORIG_SKILL_OPTIMIZER = skill_optimizer
_ORIG_ZEN_EVAL = zen_eval
_ORIG_IS_SAFE_MODEL_PATH = _is_safe_model_path
_ORIG_GOVERNOR_SLOT = _governor_slot
_ORIG_SCOUT_HF_TRENDING = _scout_hf_trending
_ORIG_SCOUT_TOOL_ECOSYSTEM = _scout_tool_ecosystem


class SkillRoutesMixin:
    """Mixin providing Skill Lab, zen_eval, gateway, and scout routes for ComparatorHandler."""

    if TYPE_CHECKING:
        path: str
        model_dirs: list[str]
        wfile: Any

        def _send_json(self, status: int, data: Any) -> None: ...
        def send_response(self, code: int, message: str | None = None) -> None: ...
        def send_header(self, keyword: str, value: str) -> None: ...
        def end_headers(self) -> None: ...
        def _cors_headers(self) -> None: ...

    # ── zen_eval handler methods ──────────────────────────────────────────

    def _handle_prompts_get(self) -> None:
        """GET /__prompts?name=X&version=N&alias=A or /__prompts/aliases?name=X"""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        name = qs.get("name", [None])[0]
        if parsed.path == "/__prompts/aliases":
            if not name:
                self._send_json(400, {"error": "name parameter required"})
                return
            self._send_json(200, ze.list_aliases(name))
            return
        version = qs.get("version", [None])[0]
        alias = qs.get("alias", [None])[0]
        if name and (version or alias):
            p = ze.load_prompt(
                name, version=_req_num("version", version) if version else None, alias=alias
            )
            if p:
                from dataclasses import asdict

                self._send_json(200, asdict(p))
            else:
                self._send_json(404, {"error": "Prompt not found"})
        else:
            self._send_json(200, ze.list_prompts(name))

    def _handle_prompts_post(self, data: dict) -> None:
        """POST /__prompts — register a new prompt version."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        name = data.get("name", "").strip()
        template = data.get("template", "").strip()
        if not name or not template:
            self._send_json(400, {"error": "name and template required"})
            return
        p = ze.register_prompt(
            name=name,
            template=template,
            system_prompt=data.get("system_prompt", ""),
            temperature=_req_num("temperature", data.get("temperature", 0.7), float),
            max_tokens=_req_num("max_tokens", data.get("max_tokens", 512)),
            commit_msg=data.get("commit_msg", ""),
        )
        from dataclasses import asdict

        self._send_json(201, asdict(p))

    def _handle_prompt_alias(self, data: dict) -> None:
        """POST /__prompts/alias — set or delete an alias."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        name = data.get("name", "").strip()
        alias = data.get("alias", "").strip()
        if not name or not alias:
            self._send_json(400, {"error": "name and alias required"})
            return
        if data.get("delete"):
            ok = ze.delete_alias(name, alias)
            self._send_json(200 if ok else 404, {"ok": ok})
        else:
            version = data.get("version")
            if version is None:
                self._send_json(400, {"error": "version required"})
                return
            ok = ze.set_alias(name, alias, _req_num("version", version))
            self._send_json(200 if ok else 404, {"ok": ok})

    def _handle_feedback_get(self) -> None:
        """GET /__feedback?judge=X&limit=N or /__feedback/stats?judge=X"""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == "/__feedback/stats":
            judge = qs.get("judge", [""])[0]
            if not judge:
                self._send_json(400, {"error": "judge parameter required"})
                return
            self._send_json(200, ze.get_alignment_stats(judge))
        else:
            judge = qs.get("judge", [None])[0]
            limit = _req_num("limit", qs.get("limit", ["50"])[0], minimum=0)
            rows = ze.get_feedback_history(judge, limit)
            stats: dict[str, dict] = {}
            for row in rows:
                name = row["judge_name"]
                if name not in stats:
                    stats[name] = ze.get_alignment_stats(name)
                # no human scores yet means no measured bias: say so, don't echo the raw score
                row["calibrated_score"] = (
                    ze.calibrate_score(name, row["auto_score"], stats=stats[name])
                    if stats[name]["total_feedback"]
                    else None
                )
            self._send_json(200, rows)

    def _handle_feedback_post(self, data: dict) -> None:
        """POST /__feedback — record judge feedback."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        required = ["judge_name", "prompt", "response", "auto_score"]
        if not all(data.get(k) is not None for k in required):
            self._send_json(400, {"error": f"Required: {', '.join(required)}"})
            return
        fid = ze.record_feedback(
            judge_name=data["judge_name"],
            prompt=data["prompt"],
            response=data["response"],
            auto_score=_req_num("auto_score", data["auto_score"], float),
            human_score=(
                _req_num("human_score", data["human_score"], float)
                if data.get("human_score") is not None
                else None
            ),
            feedback=data.get("feedback", ""),
        )
        self._send_json(201, {"id": fid})

    def _handle_feedback_human(self, data: dict) -> None:
        """POST /__feedback/human — update human score for existing feedback."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        fid = data.get("id")
        human_score = data.get("human_score")
        if fid is None or human_score is None:
            self._send_json(400, {"error": "id and human_score required"})
            return
        ok = ze.update_human_score(
            _req_num("id", fid),
            _req_num("human_score", human_score, float),
            data.get("feedback", ""),
        )
        self._send_json(200 if ok else 404, {"ok": ok})

    def _handle_judge_conversation(self, data: dict) -> None:
        """POST /__judge/conversation — run multi-turn judges on a conversation."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        turns_raw = data.get("turns", [])
        if len(turns_raw) < 2:
            self._send_json(400, {"error": "At least 2 turns required"})
            return

        conv_id = data.get("conversation_id", f"conv_{int(time.time() * 1000)}")
        model_name = data.get("model_name", "unknown")
        judges = data.get("judges", ["UserFrustration", "KnowledgeRetention"])

        turns = [
            ze.TurnData(
                role=t.get("role", "user"),
                content=t.get("content", ""),
                turn_num=i,
                metadata=t.get("metadata", {}),
            )
            for i, t in enumerate(turns_raw)
        ]
        ctx = ze.ConversationContext(
            conversation_id=conv_id,
            model_name=model_name,
            turns=turns,
            metadata=data.get("metadata", {}),
        )

        results = {}
        if "UserFrustration" in judges:
            results["UserFrustration"] = _judge_json(ze.judge_user_frustration(ctx))
        if "KnowledgeRetention" in judges:
            results["KnowledgeRetention"] = _judge_json(ze.judge_knowledge_retention(ctx))

        # Optionally persist the conversation
        if data.get("save", False):
            ze.save_conversation(ctx)

        self._send_json(200, {"conversation_id": conv_id, "results": results})

    def _handle_judge_conversation_get(self) -> None:
        """GET /__judge/conversation/{conversation_id} — a conversation saved by the POST."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        conv_id = unquote(urlparse(self.path).path.split("/", 3)[3])
        ctx = ze.load_conversation(conv_id)
        if ctx is None:
            self._send_json(404, {"error": "Conversation not found"})
            return
        from dataclasses import asdict

        self._send_json(200, asdict(ctx))

    def _handle_judge_toolcall(self, data: dict) -> None:
        """POST /__judge/toolcall — evaluate tool call correctness & efficiency."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        actual_raw = data.get("actual_calls", [])
        expected_raw = data.get("expected_calls", [])

        actual = [
            ze.ToolCall(
                name=c.get("name", ""),
                arguments=c.get("arguments", {}),
                result=c.get("result"),
            )
            for c in actual_raw
        ]
        expected = [
            ze.ToolCallExpectation(
                name=e.get("name", ""),
                arguments=e.get("arguments"),
                required=e.get("required", True),
                order=e.get("order"),
            )
            for e in expected_raw
        ]

        results = {}

        judges = data.get("judges", ["ToolCallCorrectness", "ToolCallEfficiency"])
        if "ToolCallCorrectness" in judges:
            results["ToolCallCorrectness"] = _judge_json(
                ze.judge_tool_call_correctness(actual, expected)
            )
        if "ToolCallEfficiency" in judges:
            results["ToolCallEfficiency"] = _judge_json(
                ze.judge_tool_call_efficiency(
                    actual,
                    min_expected=data.get("min_calls", 1),
                    max_expected=data.get("max_calls"),
                )
            )

        self._send_json(200, {"results": results})

    def _handle_gateway_routes_get(self) -> None:
        """GET /__gateway/routes — list all routes."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        gw = ze.get_gateway()
        self._send_json(200, gw.list_routes())

    def _handle_gateway_routes_post(self, data: dict) -> None:
        """POST /__gateway/routes — add/update a route."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        name = data.get("name", "").strip()
        strategy = data.get("strategy", "").strip()
        models = data.get("models", [])
        if not name or not strategy or not models:
            self._send_json(400, {"error": "name, strategy, and models required"})
            return
        if strategy not in ("round_robin", "weighted", "fallback", "ab_test"):
            self._send_json(
                400, {"error": "strategy must be: round_robin, weighted, fallback, ab_test"}
            )
            return
        gw = ze.get_gateway()
        route = ze.GatewayRoute(
            name=name,
            strategy=strategy,
            models=models,
            config=data.get("config", {}),
            enabled=data.get("enabled", True),
        )
        gw.add_route(route)
        self._send_json(201, {"ok": True, "route": name})

    def _handle_gateway_resolve(self, data: dict) -> None:
        """POST /__gateway/resolve — resolve a route to a model."""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        route_name = data.get("route", "").strip()
        if not route_name:
            self._send_json(400, {"error": "route name required"})
            return
        gw = ze.get_gateway()
        model = gw.resolve(route_name)
        if model:
            self._send_json(200, {"model": model, "route": route_name})
        else:
            self._send_json(404, {"error": f"Route '{route_name}' not found"})

    def _handle_gateway_stats(self) -> None:
        """GET /__gateway/stats?route=X"""
        ze = resolve_cb("zen_eval", zen_eval, _ORIG_ZEN_EVAL)
        qs = parse_qs(urlparse(self.path).query)
        route = qs.get("route", [""])[0]
        if not route:
            self._send_json(400, {"error": "route parameter required"})
            return
        gw = ze.get_gateway()
        self._send_json(200, gw.get_route_stats(route))

    def _handle_scout(self) -> None:
        """GET /__scout?category=all&limit=20 — Internet Scout for new models."""
        qs = parse_qs(urlparse(self.path).query)
        category = qs.get("category", ["all"])[0][:50]
        try:
            limit = min(int(qs.get("limit", ["20"])[0]), 60)
        except ValueError, TypeError:
            limit = 20
        scout_fn = resolve_cb("_scout_hf_trending", _scout_hf_trending, _ORIG_SCOUT_HF_TRENDING)
        results = scout_fn(category, limit)
        self._send_json(
            200,
            {
                "models": results,
                "category": category,
                "categories": {
                    k: {"icon": v["icon"], "desc": v["desc"]} for k, v in _TOOL_CATEGORIES.items()
                },
            },
        )

    def _handle_tool_ecosystem(self) -> None:
        """GET /__tool-ecosystem — Discover AI tool categories with top models."""
        eco_fn = resolve_cb(
            "_scout_tool_ecosystem", _scout_tool_ecosystem, _ORIG_SCOUT_TOOL_ECOSYSTEM
        )
        ecosystem = eco_fn()
        self._send_json(200, ecosystem)

    # ── Skill Lab Handlers ───────────────────────────────────────────────────

    def _skill_session_or_404(self, session_id: str) -> dict | None:
        """The Skill Lab session, or None after answering 404."""
        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        session = so.get_skill_session(session_id)
        if session is None:
            self._send_json(404, {"error": "Session not found"})
        return session

    def _skill_session_from_path(self) -> dict | None:
        """Session for /__skill-lab/<action>/<session_id>[?query], or None after a 404."""
        parts = urlparse(self.path).path.split("/")
        return self._skill_session_or_404(parts[3] if len(parts) > 3 else "")

    def _handle_skill_lab_examples(self) -> None:
        """GET /__skill-lab/examples — List bundled example skills."""
        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        examples = so.list_example_skills()
        self._send_json(200, {"examples": examples})

    def _handle_skill_lab_load_example(self, data: dict) -> None:
        """POST /__skill-lab/examples/{name}/load — Load an example skill."""
        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        # Extract example name from path: /__skill-lab/examples/{name}/load
        parts = self.path.split("/")
        # ['', '__skill-lab', 'examples', '{name}', 'load']
        if len(parts) < 5:
            self._send_json(400, {"error": "Invalid path"})
            return
        example_name = parts[3]
        try:
            skill_files, file_list = so.load_example_skill(example_name)
            result = so.create_skill_session(skill_files, file_list)
            if "error" in result:
                self._send_json(400, result)
            else:
                self._send_json(200, result)
        except ValueError as e:
            self._send_json(400, {"error": str(e)})

    def _handle_skill_lab_upload(self, data: dict) -> None:
        """POST /__skill-lab/upload — Upload skill as base64-encoded zip or raw files."""
        import base64

        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        zip_b64 = data.get("zip_base64", "")
        raw_files = data.get("files", {})

        if zip_b64:
            try:
                raw_bytes = base64.b64decode(zip_b64)
                skill_files, file_list = so.extract_upload(raw_bytes)
            except (ValueError, Exception) as e:
                self._send_json(400, {"error": str(e)})
                return
        elif raw_files and isinstance(raw_files, dict):
            # Direct file upload: {"filename": "content", ...}
            skill_files = {}
            file_list = []
            for name, content in raw_files.items():
                if not so._is_safe_path(name):
                    continue
                if not so._is_allowed_file(name):
                    continue
                if len(content) > so.MAX_FILE_SIZE:
                    continue
                if len(file_list) >= so.MAX_FILE_COUNT:
                    break
                skill_files[name] = content
                file_list.append(name)
        else:
            self._send_json(400, {"error": "Provide zip_base64 or files dict"})
            return

        if not skill_files:
            self._send_json(400, {"error": "No valid files found in upload"})
            return

        result = so.create_skill_session(skill_files, file_list)
        if "error" in result:
            self._send_json(400, result)
        else:
            self._send_json(200, result)

    def _handle_skill_lab_analyze(self, data: dict) -> None:
        """POST /__skill-lab/analyze — Generate scenarios + evals for a skill."""
        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        safe_path = resolve_cb("_is_safe_model_path", _is_safe_model_path, _ORIG_IS_SAFE_MODEL_PATH)
        session_id = data.get("session_id", "")
        model_path = data.get("model_path", "")
        gemini_api_key = data.get("gemini_api_key", "")

        session = self._skill_session_or_404(session_id)
        if session is None:
            return

        if not model_path and not gemini_api_key:
            self._send_json(400, {"error": "Provide model_path or gemini_api_key"})
            return

        # Validate model path if using local model
        if model_path and not safe_path(model_path, self.model_dirs):
            self._send_json(400, {"error": "Invalid model path"})
            return

        try:
            optimizer = so.create_optimizer(
                model_path=model_path or "",
                gemini_api_key=gemini_api_key,
            )
            analysis = optimizer.analyze_skill(session["skill_files"])
            session["scenarios"] = analysis.get("scenarios", [])
            session["evals"] = analysis.get("evals", [])
            session["status"] = "analyzed"
            self._send_json(
                200,
                {
                    "scenarios": session["scenarios"],
                    "evals": session["evals"],
                },
            )
        except Exception as e:
            print(f"[skill-lab] Analysis error: {e}", flush=True)  # xray: ignore[PY-004]
            self._send_json(500, {"error": "Analysis failed. Check model availability."})

    def _handle_skill_lab_update_config(self, data: dict) -> None:
        """POST /__skill-lab/update-config — Save user-edited scenarios/evals."""
        session_id = data.get("session_id", "")
        session = self._skill_session_or_404(session_id)
        if session is None:
            return
        session["scenarios"] = data.get("scenarios", session.get("scenarios", []))
        session["evals"] = data.get("evals", session.get("evals", []))
        session["status"] = "configured"
        self._send_json(200, {"status": "ok"})

    def _handle_skill_lab_start(self, data: dict) -> None:
        """POST /__skill-lab/start/{session_id} — Start optimization in background."""
        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        safe_path = resolve_cb("_is_safe_model_path", _is_safe_model_path, _ORIG_IS_SAFE_MODEL_PATH)
        gov_slot = resolve_cb("_governor_slot", _governor_slot, _ORIG_GOVERNOR_SLOT)
        session = self._skill_session_from_path()
        if session is None:
            return
        if not session.get("scenarios") or not session.get("evals"):
            self._send_json(400, {"error": "Configure scenarios and evals first"})
            return
        if session.get("status") == "running":
            self._send_json(400, {"error": "Optimization already running"})
            return

        model_path = data.get("model_path", "")
        gemini_api_key = data.get("gemini_api_key", "")
        max_rounds = min(
            max(1, _req_num("max_rounds", data.get("max_rounds", 10))),
            so.MAX_OPTIMIZATION_ROUNDS,
        )
        patience = max(0, _req_num("patience", data.get("patience", 0)))

        if model_path and not safe_path(model_path, self.model_dirs):
            self._send_json(400, {"error": "Invalid model path"})
            return

        if not model_path and not gemini_api_key:
            self._send_json(400, {"error": "Provide model_path or gemini_api_key"})
            return

        session["status"] = "running"
        session["stop_requested"] = False
        session["experiments"] = []
        session["sse_events"] = []  # buffer for SSE streaming

        def _run() -> None:
            """Run the optimization loop on a worker thread, recording events in the session."""
            try:
                optimizer = so.create_optimizer(
                    model_path=model_path or "",
                    gemini_api_key=gemini_api_key,
                )

                def callback(event: dict) -> None:
                    """Record one optimizer event for the SSE stream and status polling."""
                    session["sse_events"].append(event)
                    # Track experiments for status polling
                    if event["type"] == "baseline":
                        session["experiments"].append(
                            {
                                "experiment_id": 0,
                                "pass_rate": event["data"].get("score", 0),
                                "status": "baseline",
                                "per_eval": event["data"].get("per_eval", []),
                            }
                        )
                    elif event["type"] == "experiment_result":
                        session["experiments"].append(
                            {
                                "experiment_id": event["data"].get("round", 0),
                                "pass_rate": event["data"].get("score_after", 0),
                                "status": event["data"].get("status", ""),
                                "per_eval": event["data"].get("per_eval", []),
                                "description": event["data"].get("description", ""),
                                "strategy": event["data"].get("strategy_type", ""),
                            }
                        )
                    elif event["type"] == "complete":
                        d = event["data"]
                        ml = d.get("mutation_log", [])
                        session["final_result"] = {
                            "baseline_score": d.get("baseline_score", 0),
                            "final_score": d.get("final_score", 0),
                            "improved_skill_content": d.get("improved_skill_content", ""),
                            "original_skill_content": session.get("original_skill_content", ""),
                            "score_history": d.get("score_history", []),
                            "experiments_run": len(ml),
                            "kept": sum(1 for m in ml if m.get("kept")),
                            "discarded": sum(1 for m in ml if not m.get("kept")),
                            "changelog": [
                                {
                                    "description": m.get("description", ""),
                                    "reasoning": m.get("diagnosis", ""),
                                    "status": "keep" if m.get("kept") else "discard",
                                    "score_before": m.get("score_before", 0),
                                    "score_after": m.get("score_after", 0),
                                    "strategy": m.get("strategy_type", ""),
                                }
                                for m in ml
                            ],
                            "mutation_log": ml,
                            "strategy_stats": d.get("strategy_stats", {}),
                            "dpo_pairs": d.get("dpo_pairs", []),
                            "sft_examples": d.get("sft_examples", []),
                        }
                        session["current_skill_content"] = d.get("improved_skill_content", "")

                with gov_slot(app="llm_testbed", reason="skill_lab_optimize"):
                    result = optimizer.optimize(
                        skill_files=session["skill_files"],
                        scenarios=session["scenarios"],
                        evals=session["evals"],
                        max_rounds=max_rounds,
                        patience=patience,
                        callback=callback,
                    )
                session["status"] = "complete"
                session["current_skill_content"] = result.get("improved_skill_content", "")
            except Exception as e:
                print(f"[skill-lab] Optimization error: {e}", flush=True)  # xray: ignore[PY-004]
                session["status"] = "error"
                session["error"] = str(e)
                session["sse_events"].append({"type": "error", "data": {"message": str(e)}})

        # Run in background thread
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        self._send_json(200, {"status": "started", "session_id": session["session_id"]})

    def _handle_skill_lab_stop(self, data: dict) -> None:
        """POST /__skill-lab/stop/{session_id} — Stop optimization."""
        session = self._skill_session_from_path()
        if session is None:
            return
        session["stop_requested"] = True
        session["status"] = "stopped"
        self._send_json(200, {"status": "stopped"})

    def _handle_skill_lab_stream(self) -> None:
        """GET /__skill-lab/stream/{session_id} — SSE stream of optimization progress."""
        session = self._skill_session_from_path()
        if session is None:
            return

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._cors_headers()
            self.end_headers()

            sent_index = 0
            _disconnected = False

            while not _disconnected:
                events = session.get("sse_events", [])
                while sent_index < len(events):
                    event = events[sent_index]
                    sent_index += 1
                    try:
                        line = f"data: {json.dumps(event)}\n\n"
                        self.wfile.write(line.encode("utf-8"))
                        self.wfile.flush()
                    except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
                        _disconnected = True
                        break

                    if event.get("type") in ("complete", "error"):
                        _disconnected = True
                        break

                if session.get("status") in ("complete", "error", "stopped") and sent_index >= len(
                    events
                ):
                    break

                if not _disconnected:
                    time.sleep(0.3)  # poll interval

        except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
            pass

    def _handle_skill_lab_download(self) -> None:
        """GET /__skill-lab/download/{session_id} — Download improved skill as zip."""
        so = resolve_cb("skill_optimizer", skill_optimizer, _ORIG_SKILL_OPTIMIZER)
        session = self._skill_session_from_path()
        if session is None:
            return
        if not session.get("current_skill_content"):
            self._send_json(400, {"error": "No improved skill available"})
            return

        import io
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for filename, content in session["skill_files"].items():
                if filename == session.get("skill_key", "SKILL.md"):
                    zf.writestr(filename, session["current_skill_content"])
                else:
                    zf.writestr(filename, content)
            # Add changelog
            if session.get("final_result"):
                zf.writestr(
                    "CHANGELOG.json",
                    json.dumps(session["final_result"].get("changelog", []), indent=2),
                )
                # DPO: skill-version pairs (chosen/rejected/margin), no prompt field; SFT: instruction/input/output
                training = so.export_training_data(session["session_id"])
                for kind in ("dpo", "sft"):
                    if training[f"{kind}_jsonl"]:
                        zf.writestr(f"training/{kind}.jsonl", training[f"{kind}_jsonl"] + "\n")
        buf.seek(0)
        body = buf.read()

        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", "attachment; filename=improved_skill.zip")
            self.send_header("Content-Length", str(len(body)))
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)
        except ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError:
            pass

    def _handle_skill_lab_status(self) -> None:
        """GET /__skill-lab/status/{session_id} — Poll-based status."""
        session = self._skill_session_from_path()
        if session is None:
            return
        self._send_json(
            200,
            {
                "status": session.get("status", "unknown"),
                "experiments": session.get("experiments", []),
                "error": session.get("error"),
                "final_result": session.get("final_result"),
            },
        )


__all__ = ["SkillRoutesMixin"]
