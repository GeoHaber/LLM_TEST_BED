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
import logging
import threading
from typing import Any

import google.adk.sessions as _adk_sessions  # type: ignore[import-not-found]
import google.genai as genai  # type: ignore[import-not-found]  # xray: ignore[SEC-015]
from google.adk.agents import Agent  # type: ignore[import-not-found]  # xray: ignore[SEC-015]
from google.adk.runners import Runner  # type: ignore[import-not-found]  # xray: ignore[SEC-015]
from google.genai import types  # type: ignore[import-not-found]  # xray: ignore[SEC-015]

from skill_optimizer import (
    ANALYST_SYSTEM,
    EXECUTOR_SYSTEM,
    MUTATOR_SYSTEM,
    FailureAnalysis,
    SkillMutation,
    SkillOptimizer,
)

logger = logging.getLogger(__name__)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _build_adk_model(model: str, genai_client: Any) -> Any:
    """Attach a per-instance GenAI client to ADK's Gemini model when available."""
    if genai_client is None:
        return model
    try:
        from google.adk.models.google_llm import Gemini  # type: ignore[import-not-found]

        gemini_model = Gemini(model=model)
        # Inject the scoped Client so ADK never requires global GOOGLE_API_KEY mutation.
        gemini_model.__dict__["api_client"] = genai_client
        return gemini_model
    except Exception:
        logger.debug("_build_adk_model: error caught, falling back", exc_info=True)
        return model


class ADKSkillOptimizer(SkillOptimizer):
    """SkillOptimizer whose three personas are ADK agents on Gemini.

    The analyst and mutator agents carry structured output schemas.
    """

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL):
        if not api_key or not str(api_key).strip():
            raise ValueError("api_key is required")
        super().__init__(model_path=model)
        self._api_key = api_key
        self.model = model
        self.last_error: str | None = None
        client_cls = getattr(genai, "Client", None)
        self._genai_client = client_cls(api_key=api_key) if callable(client_cls) else None
        adk_model = _build_adk_model(model, self._genai_client)
        self._session_service = _adk_sessions.InMemorySessionService()
        self._call_id = 0
        # One loop for the optimizer's life: Gemini's async client binds to the
        # loop it first ran on, so a fresh loop per call breaks every later call.
        self._loop = asyncio.new_event_loop()
        self._loop_lock = threading.Lock()
        self._agents = {
            EXECUTOR_SYSTEM: Agent(name="executor", model=adk_model, instruction=EXECUTOR_SYSTEM),
            ANALYST_SYSTEM: Agent(
                name="analyst",
                model=adk_model,
                instruction=ANALYST_SYSTEM,
                output_schema=FailureAnalysis,
            ),
            MUTATOR_SYSTEM: Agent(
                name="mutator",
                model=adk_model,
                instruction=MUTATOR_SYSTEM,
                output_schema=SkillMutation,
            ),
        }

    def close(self) -> None:
        """Close the dedicated asyncio event loop owned by this optimizer."""
        with self._loop_lock:
            if not self._loop.is_closed():
                self._loop.close()

    def __enter__(self) -> "ADKSkillOptimizer":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _chat(self, system_prompt: str, user_content: str) -> str:
        """Ask the agent for *system_prompt*'s persona. Thread-safe via _loop_lock."""
        with self._loop_lock:
            if self._loop.is_closed():
                raise RuntimeError("ADKSkillOptimizer is closed")
            try:
                return self._loop.run_until_complete(
                    self._ask(self._agents[system_prompt], user_content)
                )
            except Exception as e:
                self.last_error = str(e)
                logger.exception("ADKSkillOptimizer chat error (model=%s): %s", self.model, e)
                raise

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
