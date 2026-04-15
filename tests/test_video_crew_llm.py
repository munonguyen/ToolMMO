"""Tests for CrewAI LLM provider configuration."""

from __future__ import annotations

import pytest

from agents.video_crew import (
    create_agent_llm,
    resolve_agent_llm_models,
    resolve_agent_llm_model,
    should_fallback_llm_error,
    validate_agent_llm_credentials,
    VideoCrew,
)
from schemas.video_plan import ViralVideoPlan


def test_resolve_agent_llm_model_prefers_gemini_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gemini becomes the default agent model when a Gemini key exists."""
    monkeypatch.delenv("AGENT_LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    assert resolve_agent_llm_model() == "gemini/gemini-2.5-flash"


def test_resolve_agent_llm_models_reads_ordered_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify comma-separated model fallback order is preserved."""
    monkeypatch.setenv(
        "AGENT_LLM_MODELS",
        "gemini/gemini-2.5-flash, gemini/gemini-2.0-flash",
    )

    assert resolve_agent_llm_models() == [
        "gemini/gemini-2.5-flash",
        "gemini/gemini-2.0-flash",
    ]


def test_resolve_agent_llm_models_expands_single_gemini_model_to_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AGENT_LLM_MODEL still gets Gemini fallback candidates."""
    monkeypatch.delenv("AGENT_LLM_MODELS", raising=False)
    monkeypatch.setenv("AGENT_LLM_MODEL", "gemini/gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    assert resolve_agent_llm_models() == [
        "gemini/gemini-2.5-flash",
        "gemini/gemini-2.5-flash-lite",
        "gemini/gemini-2.0-flash",
        "gemini/gemini-2.0-flash-lite",
    ]


def test_create_agent_llm_uses_native_gemini_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CrewAI can initialize its native Gemini provider."""
    monkeypatch.setenv("AGENT_LLM_MODEL", "gemini/gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    llm = create_agent_llm()

    assert type(llm).__name__ == "GeminiCompletion"
    assert llm.model == "gemini-2.5-flash"
    assert llm.llm_type == "gemini"


def test_validate_agent_llm_credentials_requires_gemini_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gemini model configuration requires a Gemini API key."""
    monkeypatch.setenv("AGENT_LLM_MODEL", "gemini/gemini-2.5-flash")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Missing GEMINI_API_KEY or GOOGLE_API_KEY"):
        validate_agent_llm_credentials()


def test_validate_agent_llm_credentials_requires_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OpenAI model configuration still requires OpenAI credentials."""
    monkeypatch.setenv("AGENT_LLM_MODEL", "gpt-4.1-mini")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Missing OPENAI_API_KEY"):
        validate_agent_llm_credentials()


def test_should_fallback_llm_error_detects_quota_errors() -> None:
    """Verify quota and rate limit failures are fallback eligible."""
    assert should_fallback_llm_error(RuntimeError("RESOURCE_EXHAUSTED quota"))
    assert should_fallback_llm_error(RuntimeError("429 rate limit"))
    assert not should_fallback_llm_error(RuntimeError("invalid schema output"))


def test_video_crew_falls_back_to_next_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VideoCrew retries the next model on quota/rate-limit failures."""
    created_models: list[str] = []
    attempted_models: list[str] = []

    class FakeLLM:
        """Fake LLM carrying only the selected model."""

        def __init__(self, model: str) -> None:
            """Store model name."""
            self.model = model

    def fake_create_agent_llm(model: str | None = None) -> FakeLLM:
        """Capture LLM creation and return a fake LLM."""
        assert model is not None
        created_models.append(model)
        return FakeLLM(model)

    def fake_generate_plan_with_llm(self: VideoCrew, llm: FakeLLM) -> ViralVideoPlan:
        """Fail the first model and succeed on the fallback model."""
        attempted_models.append(llm.model)
        if llm.model == "gemini/gemini-2.5-flash":
            raise RuntimeError("RESOURCE_EXHAUSTED quota")
        return ViralVideoPlan(
            topic="AI productivity",
            title="Fallback worked",
            voiceover_text="This is a generated script.",
            visual_cues="Fast coding background.",
            hashtags=["#AI", "#Gemini", "#Automation"],
            estimated_duration_seconds=45,
        )

    monkeypatch.setattr("agents.video_crew.create_agent_llm", fake_create_agent_llm)
    monkeypatch.setattr(VideoCrew, "_generate_plan_with_llm", fake_generate_plan_with_llm)

    crew = VideoCrew(
        topic_hint="AI tools",
        model_candidates=[
            "gemini/gemini-2.5-flash",
            "gemini/gemini-2.0-flash",
        ],
    )
    plan = crew.generate_plan()

    assert plan.title == "Fallback worked"
    assert created_models == [
        "gemini/gemini-2.5-flash",
        "gemini/gemini-2.0-flash",
    ]
    assert attempted_models == [
        "gemini/gemini-2.5-flash",
        "gemini/gemini-2.0-flash",
    ]
