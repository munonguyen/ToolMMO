"""CrewAI orchestration for generating short-form video production plans."""

from __future__ import annotations

import os
import logging
from textwrap import dedent
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task

from schemas.video_plan import ViralVideoPlan, parse_director_output

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_AGENT_MODEL = "gemini/gemini-2.5-flash"
DEFAULT_GEMINI_AGENT_MODELS = [
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-flash-lite",
    "gemini/gemini-2.0-flash",
    "gemini/gemini-2.0-flash-lite",
]
DEFAULT_OPENAI_AGENT_MODEL = "gpt-4.1-mini"
FALLBACK_ERROR_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "exhausted",
    "tokens",
    "context length",
    "context_length",
    "overloaded",
    "unavailable",
    "deadline",
    "timeout",
    "temporarily",
)


def resolve_agent_llm_model() -> str:
    """Resolve the CrewAI agent model from environment variables."""
    configured_model = os.getenv("AGENT_LLM_MODEL")
    if configured_model:
        return configured_model

    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return DEFAULT_GEMINI_AGENT_MODEL

    return os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_AGENT_MODEL)


def resolve_agent_llm_models() -> list[str]:
    """Resolve ordered CrewAI model candidates for automatic failover."""
    configured_models = os.getenv("AGENT_LLM_MODELS")
    if configured_models:
        return _split_model_list(configured_models)

    configured_model = os.getenv("AGENT_LLM_MODEL")
    if configured_model:
        if _is_gemini_model(configured_model) and (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        ):
            return _dedupe_models([configured_model, *DEFAULT_GEMINI_AGENT_MODELS])
        return [configured_model]

    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return DEFAULT_GEMINI_AGENT_MODELS.copy()

    return [os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_AGENT_MODEL)]


def validate_agent_llm_credentials() -> None:
    """Validate credentials for the configured CrewAI agent model."""
    models = resolve_agent_llm_models()
    needs_gemini_key = any(_is_gemini_model(model) for model in models)
    needs_openai_key = any(_is_openai_model(model) for model in models)

    if needs_gemini_key and not _gemini_api_key():
        raise ValueError(
            "Missing GEMINI_API_KEY or GOOGLE_API_KEY. Add one to .env before "
            "running Gemini-powered CrewAI agents."
        )

    if needs_openai_key and not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "Missing OPENAI_API_KEY. Add it to .env before running OpenAI-powered "
            "CrewAI agents."
        )


def create_agent_llm(model: str | None = None) -> LLM:
    """Create the CrewAI LLM instance used by all video agents."""
    selected_model = model or resolve_agent_llm_model()
    api_key = _api_key_for_model(selected_model)
    temperature = float(os.getenv("AGENT_LLM_TEMPERATURE", "0.7"))

    llm_kwargs: dict[str, Any] = {
        "model": selected_model,
        "temperature": temperature,
    }
    if api_key:
        llm_kwargs["api_key"] = api_key

    return LLM(**llm_kwargs)


def should_fallback_llm_error(error: Exception) -> bool:
    """Return whether an LLM error should trigger the next model candidate."""
    error_text = str(error).lower()
    return any(marker in error_text for marker in FALLBACK_ERROR_MARKERS)


def _split_model_list(raw_models: str) -> list[str]:
    """Parse comma-separated model candidates into a clean ordered list."""
    models = _dedupe_models(
        [model.strip() for model in raw_models.split(",") if model.strip()]
    )
    if not models:
        raise ValueError("AGENT_LLM_MODELS must contain at least one model.")
    return models


def _dedupe_models(models: list[str]) -> list[str]:
    """Remove duplicate models while preserving order."""
    deduped_models: list[str] = []
    seen_models: set[str] = set()
    for model in models:
        if model in seen_models:
            continue
        deduped_models.append(model)
        seen_models.add(model)
    return deduped_models


def _api_key_for_model(model: str) -> str | None:
    """Return the API key associated with a model provider."""
    if _is_gemini_model(model):
        return _gemini_api_key()
    if _is_openai_model(model):
        return os.getenv("OPENAI_API_KEY")
    return None


def _gemini_api_key() -> str | None:
    """Return a Gemini API key from supported environment variable names."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _is_gemini_model(model: str) -> bool:
    """Return whether a model string points to Gemini."""
    normalized_model = model.lower()
    return normalized_model.startswith(("gemini/", "google/", "gemini-"))


def _is_openai_model(model: str) -> bool:
    """Return whether a model string points to OpenAI."""
    normalized_model = model.lower()
    return normalized_model.startswith(("openai/", "gpt-", "o1", "o3", "o4"))


class VideoCrew:
    """Build and run the AI agent crew for one viral video idea."""

    def __init__(
        self,
        topic_hint: str,
        llm: Any | None = None,
        model_candidates: list[str] | None = None,
    ) -> None:
        """Initialize the crew with a broad topic hint."""
        self.topic_hint = topic_hint
        self.llm = llm
        self.model_candidates = model_candidates

    def _create_agents(self, llm: Any | None = None) -> tuple[Agent, Agent, Agent]:
        """Create the trend, script, and director agents."""
        selected_llm = llm or self.llm or create_agent_llm()

        trend_agent = Agent(
            role="Viral Trend Analyst",
            goal=(
                "Identify a highly engaging and viral sub-topic related to "
                f"'{self.topic_hint}' for short-form video platforms."
            ),
            backstory=(
                "You are a seasoned social media strategist who knows exactly "
                "what goes viral on TikTok and Instagram Reels. You analyze "
                "trends and find the perfect angle."
            ),
            verbose=True,
            allow_delegation=False,
            llm=selected_llm,
        )

        script_agent = Agent(
            role="Short-form Script Writer",
            goal=(
                "Write a compelling, fast-paced 60-second script with a strong "
                "3-second hook based on the trending topic."
            ),
            backstory=(
                "You are an expert copywriter for TikTok creators. You know how "
                "to retain viewer attention using punchy hooks, fast pacing, "
                "and clear calls to action."
            ),
            verbose=True,
            allow_delegation=False,
            llm=selected_llm,
        )

        director_agent = Agent(
            role="Video Director",
            goal=(
                "Extract the script and format it perfectly into the required "
                "JSON production plan."
            ),
            backstory=(
                "You are a meticulous video director. You take creative scripts "
                "and turn them into structured data so the automated editing "
                "software can render the video without errors."
            ),
            verbose=True,
            allow_delegation=False,
            llm=selected_llm,
        )

        return trend_agent, script_agent, director_agent

    def _create_tasks(
        self,
        trend_agent: Agent,
        script_agent: Agent,
        director_agent: Agent,
    ) -> list[Task]:
        """Create the sequential CrewAI tasks for the production plan."""
        analyze_task = Task(
            description=dedent(
                f"""
                1. Analyze current social media trends related to the broad topic:
                   '{self.topic_hint}'.
                2. Select ONE specific, highly engaging angle.
                3. Explain why this angle will retain viewer attention.
                """
            ).strip(),
            expected_output=(
                "A brief explanation of the chosen viral angle and why it works."
            ),
            agent=trend_agent,
        )

        write_task = Task(
            description=dedent(
                """
                1. Based on the viral angle from the Analyst, write a 45-60 second
                   video script.
                2. The script MUST start with a strong, curiosity-inducing hook
                   in the first 3 seconds.
                3. Use natural, conversational language optimized for Text-to-
                   Speech (TTS).
                4. DO NOT include stage directions or visual descriptions in the
                   spoken text itself.
                """
            ).strip(),
            expected_output=(
                "A complete, highly engaging video script ready for voiceover."
            ),
            agent=script_agent,
            context=[analyze_task],
        )

        direct_task = Task(
            description=dedent(
                """
                1. Take the written script and format it into the strict production
                   plan.
                2. 'voiceover_text': ONLY the words to be spoken. Ensure
                   punctuation is correct for TTS pacing.
                3. 'title': A catchy, clickbaity title for the post.
                4. 'visual_cues': Briefly describe the background vibe, such as
                   'dark aesthetic coding background' or 'fast-paced abstract
                   colors'.
                5. 'hashtags': Provide exactly 3 to 5 highly relevant hashtags
                   starting with '#'.
                6. 'estimated_duration_seconds': Estimate the length, usually
                   45-60.
                """
            ).strip(),
            expected_output=(
                "A valid JSON object matching the ViralVideoPlan structure."
            ),
            agent=director_agent,
            context=[write_task],
            output_pydantic=ViralVideoPlan,
        )

        return [analyze_task, write_task, direct_task]

    def generate_plan(self) -> ViralVideoPlan:
        """Run the crew and return a validated viral video production plan."""
        if self.llm is not None:
            return self._generate_plan_with_llm(self.llm)

        model_candidates = self.model_candidates or resolve_agent_llm_models()
        last_error: Exception | None = None

        for index, model in enumerate(model_candidates, start=1):
            try:
                logger.info(
                    "Running VideoCrew with model candidate %s/%s: %s",
                    index,
                    len(model_candidates),
                    model,
                )
                return self._generate_plan_with_llm(create_agent_llm(model))
            except Exception as error:
                last_error = error
                if index >= len(model_candidates) or not should_fallback_llm_error(error):
                    raise

                logger.warning(
                    "Model %s failed with a fallback-eligible error. Trying next "
                    "candidate.",
                    model,
                    exc_info=True,
                )

        if last_error is not None:
            raise last_error

        raise RuntimeError("No CrewAI model candidates were available.")

    def _generate_plan_with_llm(self, llm: Any) -> ViralVideoPlan:
        """Run the CrewAI workflow with one concrete LLM instance."""
        trend_agent, script_agent, director_agent = self._create_agents(llm=llm)
        tasks = self._create_tasks(trend_agent, script_agent, director_agent)

        crew = Crew(
            agents=[trend_agent, script_agent, director_agent],
            tasks=tasks,
            process=Process.sequential,
            verbose=True,
        )

        result: Any = crew.kickoff()
        pydantic_result = getattr(result, "pydantic", None)

        if isinstance(pydantic_result, ViralVideoPlan):
            return pydantic_result

        raw_result = getattr(result, "raw", None)
        if isinstance(raw_result, str):
            return parse_director_output(raw_result)

        return ViralVideoPlan.model_validate(pydantic_result)
