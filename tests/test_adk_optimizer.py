"""The Gemini (ADK) optimizer runs the same loop as the local one.

google-adk is optional and not installed here, so a fake package stands in
for it. Both optimizers get the same scripted model: a skill scores 0% until
the mutator adds the word FIXED, then 100%.
"""

import importlib
import json
import sys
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

    genai_types = types.SimpleNamespace(
        Content=lambda parts: types.SimpleNamespace(parts=parts),
        Part=lambda text: types.SimpleNamespace(text=text),
    )
    mods = {
        "google": types.ModuleType("google"),
        "google.adk": types.ModuleType("google.adk"),
        "google.adk.agents": types.SimpleNamespace(Agent=Agent),
        "google.adk.runners": types.SimpleNamespace(Runner=Runner),
        "google.adk.sessions": types.SimpleNamespace(InMemorySessionService=InMemorySessionService),
        "google.genai": types.SimpleNamespace(types=genai_types),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "adk_optimizer", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    return importlib.import_module("adk_optimizer")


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
    _run(adk_mod.ADKSkillOptimizer(api_key="k"))
    assert len(loops) > 2 and len(set(map(id, loops))) == 1
