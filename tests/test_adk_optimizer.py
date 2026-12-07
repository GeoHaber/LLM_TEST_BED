"""The Gemini (ADK) optimizer runs the same loop as the local one.

google-adk is optional and not installed here, so a fake package stands in
for it. Both optimizers get the same scripted model: a skill scores 0% until
the mutator adds the word FIXED, then 100%.
"""

import importlib
import json
import os
import sys
import threading
import types

import pytest

import skill_optimizer as so

SCENARIOS = [{"id": 1, "name": "s", "input": "do it"}]
EVALS = [{"id": 1, "name": "e", "question": "ok?"}]
SKILL = {"SKILL.md": "# skill\nDo the thing."}


def scripted_reply(system_prompt: str, prompt: str) -> str:
    if system_prompt == so.MUTATOR_SYSTEM:
        return json.dumps({"description": "add FIXED", "new_skill_content": "# skill FIXED"})
    if system_prompt == so.ANALYST_SYSTEM:
        return json.dumps({"diagnosis": "missing", "mutation_strategy": "add_example"})
    if prompt.startswith("Execute this skill"):
        return "OUT_OK" if "FIXED" in prompt else "OUT_BAD"
    if prompt.startswith("Evaluate"):
        return json.dumps({"results": [{"eval_id": 1, "passed": "OUT_OK" in prompt}]})
    return json.dumps({"scenarios": SCENARIOS, "evals": EVALS})


def _fake_google(monkeypatch):
    class Agent:
        def __init__(self, name, model, instruction, output_schema=None):
            self.name, self.instruction = name, instruction

    class _Session:
        id = "s1"

    class InMemorySessionService:
        async def create_session(self, app_name, user_id):
            return _Session()

    class Runner:
        def __init__(self, agent, app_name, session_service):
            self.agent = agent

        async def run_async(self, user_id, session_id, new_message):
            text = scripted_reply(self.agent.instruction, new_message.parts[0].text)
            part = types.SimpleNamespace(text=text)
            yield types.SimpleNamespace(content=types.SimpleNamespace(parts=[part]))

    clients_created = []

    class FakeClient:
        def __init__(self, api_key=None):
            clients_created.append(api_key)
            self.api_key = api_key

    genai_types = types.SimpleNamespace(
        Content=lambda parts: types.SimpleNamespace(parts=parts),
        Part=lambda text: types.SimpleNamespace(text=text),
    )
    genai_mod = types.SimpleNamespace(types=genai_types, Client=FakeClient)
    mods = {
        "google": types.ModuleType("google"),
        "google.adk": types.ModuleType("google.adk"),
        "google.adk.agents": types.SimpleNamespace(Agent=Agent),
        "google.adk.runners": types.SimpleNamespace(Runner=Runner),
        "google.adk.sessions": types.SimpleNamespace(InMemorySessionService=InMemorySessionService),
        "google.genai": genai_mod,
    }
    mods["google"].genai = genai_mod  # type: ignore[attr-defined]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "adk_optimizer", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    mod = importlib.import_module("adk_optimizer")
    mod._clients_created = clients_created  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def adk(monkeypatch):
    return _fake_google(monkeypatch).ADKSkillOptimizer(api_key="test-key")


@pytest.fixture
def local(monkeypatch):
    opt = so.SkillOptimizer(model_path="unused.gguf")
    monkeypatch.setattr(opt, "_chat", scripted_reply)
    return opt


def _run(opt):
    # the call comparator_backend makes for every Skill Lab run
    return opt.optimize(SKILL, SCENARIOS, EVALS, max_rounds=3, patience=2, callback=None)


def test_the_backend_call_works_with_gemini(adk):
    result = _run(adk)
    assert result["baseline_score"] == 0.0
    assert result["final_score"] == 100.0
    assert result["improved_skill_content"] == "# skill FIXED"


def test_gemini_and_local_give_the_same_result(adk, local):
    assert _run(adk) == _run(local)


def test_gemini_runs_export_training_data(adk):
    result = _run(adk)
    assert result["dpo_pairs"] and result["sft_examples"]


def test_gemini_analyze_skill_matches_local(adk, local):
    assert adk.analyze_skill(SKILL) == local.analyze_skill(SKILL)


def test_create_optimizer_picks_gemini_when_a_key_is_given(monkeypatch):
    _fake_google(monkeypatch)
    opt = so.create_optimizer("unused.gguf", gemini_api_key="k")
    assert type(opt).__name__ == "ADKSkillOptimizer"
    assert isinstance(opt, so.SkillOptimizer)


def test_every_gemini_call_shares_one_event_loop(monkeypatch):
    # Gemini's async HTTP client binds to the loop it was first used on; a new
    # loop per call fails after the first one.
    adk_mod = _fake_google(monkeypatch)
    loops = []
    runner_cls = sys.modules["google.adk.runners"].Runner
    original = runner_cls.run_async

    async def recording(self, **kw):
        import asyncio

        loops.append(asyncio.get_running_loop())
        async for ev in original(self, **kw):
            yield ev

    monkeypatch.setattr(runner_cls, "run_async", recording)
    opt = adk_mod.ADKSkillOptimizer(api_key="k")
    try:
        _run(opt)
    finally:
        opt.close()
    assert len(loops) > 2 and len(set(map(id, loops))) == 1


def test_init_does_not_mutate_global_env_and_uses_client_api_key(monkeypatch):
    adk_mod = _fake_google(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "original-global-key")
    opt = adk_mod.ADKSkillOptimizer(api_key="scoped-secret-key")
    try:
        assert os.environ["GOOGLE_API_KEY"] == "original-global-key"
        assert adk_mod._clients_created == ["scoped-secret-key"]
        assert opt.model == "gemini-2.5-flash"
        assert "preview" not in opt.model
    finally:
        opt.close()


def test_close_closes_event_loop_and_refuses_further_calls(monkeypatch):
    adk_mod = _fake_google(monkeypatch)
    opt = adk_mod.ADKSkillOptimizer(api_key="k")
    assert not opt._loop.is_closed()
    opt.close()
    assert opt._loop.is_closed()
    with pytest.raises(RuntimeError, match="closed"):
        opt._chat(so.EXECUTOR_SYSTEM, "hello")


def test_chat_surfaces_errors_instead_of_swallowing(monkeypatch):
    adk_mod = _fake_google(monkeypatch)
    opt = adk_mod.ADKSkillOptimizer(api_key="k")

    async def boom(agent, prompt):
        raise ConnectionError("gemini api unreachable")

    monkeypatch.setattr(opt, "_ask", boom)
    try:
        with pytest.raises(ConnectionError, match="gemini api unreachable"):
            opt._chat(so.EXECUTOR_SYSTEM, "hello")
        assert opt.last_error == "gemini api unreachable"
    finally:
        opt.close()


def test_chat_serializes_concurrent_calls_with_loop_lock(monkeypatch):
    adk_mod = _fake_google(monkeypatch)
    opt = adk_mod.ADKSkillOptimizer(api_key="k")
    active = 0
    max_active = 0
    guard = threading.Lock()

    async def tracked_ask(agent, prompt):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            return f"ok:{prompt}"
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(opt, "_ask", tracked_ask)
    results = []
    threads = [
        threading.Thread(
            target=lambda idx=i: results.append(opt._chat(so.EXECUTOR_SYSTEM, f"p{idx}"))
        )
        for i in range(6)
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) == [f"ok:p{i}" for i in range(6)]
        assert max_active == 1
    finally:
        opt.close()
