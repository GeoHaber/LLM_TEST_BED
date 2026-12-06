"""
ADK Skill Optimizer (Google Agent Development Kit)
==================================================
Runs the SkillOptimizer loop with Gemini models through Google ADK agents.
Only the chat call differs from the local optimizer: the loop, scoring,
patience, DPO/SFT collection and events are inherited, so both stay in step.

Requires: pip install google-adk google-genai
Plus a Gemini API key from https://aistudio.google.com/apikey

Only imported when ADK is available AND a Gemini API key is provided.
"""

import asyncio
import os

from google.adk.agents import Agent  # xray: ignore[SEC-015]
from google.adk.runners import Runner  # xray: ignore[SEC-015]
from google.adk.sessions import InMemorySessionService  # xray: ignore[SEC-015]
from google.genai import types  # xray: ignore[SEC-015]

from skill_optimizer import (
    ANALYST_SYSTEM,
    EXECUTOR_SYSTEM,
    MUTATOR_SYSTEM,
    FailureAnalysis,
    SkillMutation,
    SkillOptimizer,
)


class ADKSkillOptimizer(SkillOptimizer):
    """SkillOptimizer whose three personas are ADK agents on Gemini.

    The analyst and mutator agents carry structured output schemas.
    """

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash-preview-04-17"):
        super().__init__(model_path=model)
        os.environ["GOOGLE_API_KEY"] = api_key
        self.model = model
        self._session_service = InMemorySessionService()
        self._call_id = 0
        # One loop for the optimizer's life: Gemini's async client binds to the
        # loop it first ran on, so a fresh loop per call breaks every later call.
        self._loop = asyncio.new_event_loop()
        self._agents = {
            EXECUTOR_SYSTEM: Agent(name="executor", model=model, instruction=EXECUTOR_SYSTEM),
            ANALYST_SYSTEM: Agent(
                name="analyst",
                model=model,
                instruction=ANALYST_SYSTEM,
                output_schema=FailureAnalysis,
            ),
            MUTATOR_SYSTEM: Agent(
                name="mutator",
                model=model,
                instruction=MUTATOR_SYSTEM,
                output_schema=SkillMutation,
            ),
        }

    def _chat(self, system_prompt: str, user_content: str) -> str:
        """Ask the agent for *system_prompt*'s persona. Runs on the optimizer's worker thread."""
        try:
            return self._loop.run_until_complete(
                self._ask(self._agents[system_prompt], user_content)
            )
        except Exception as e:
            print(f"[adk_optimizer] Chat error: {e}", flush=True)  # xray: ignore[PY-004]
            return ""

    async def _ask(self, agent: Agent, prompt: str) -> str:
        """Run an ADK agent with a prompt, return its text response."""
        self._call_id += 1
        uid = f"u{self._call_id}"
        runner = Runner(agent=agent, app_name="skill_opt", session_service=self._session_service)
        session = await self._session_service.create_session(app_name="skill_opt", user_id=uid)
        text = ""
        async for event in runner.run_async(
            user_id=uid,
            session_id=session.id,
            new_message=types.Content(parts=[types.Part(text=prompt)]),
        ):
            if getattr(event, "content", None):
                for part in event.content.parts or []:
                    if getattr(part, "text", None):
                        text += part.text
        return text
