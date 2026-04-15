"""Pydantic contracts shared across the viral video pipeline."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ViralVideoPlan(BaseModel):
    """Validated output contract produced by the Director agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    topic: str = Field(
        ...,
        min_length=1,
        description="The core viral trend or idea.",
    )
    title: str = Field(
        ...,
        min_length=1,
        description="Catchy title for the social post.",
    )
    voiceover_text: str = Field(
        ...,
        min_length=1,
        description="Exact TTS-ready script with natural punctuation.",
    )
    visual_cues: str = Field(
        ...,
        min_length=1,
        description="Creative guidance for the background video mood and pacing.",
    )
    hashtags: list[str] = Field(
        ...,
        min_length=1,
        max_length=30,
        description="Platform-ready hashtags, each beginning with '#'.",
    )
    estimated_duration_seconds: int = Field(
        ...,
        ge=1,
        le=180,
        description="Expected runtime in seconds.",
    )

    @field_validator("hashtags")
    @classmethod
    def validate_hashtags(cls, hashtags: list[str]) -> list[str]:
        """Ensure hashtags are non-empty platform-ready strings."""
        normalized_hashtags: list[str] = []
        for hashtag in hashtags:
            cleaned_hashtag = hashtag.strip()
            if not cleaned_hashtag.startswith("#"):
                raise ValueError("Every hashtag must start with '#'.")
            if len(cleaned_hashtag) == 1:
                raise ValueError("Hashtags must contain text after '#'.")
            if any(character.isspace() for character in cleaned_hashtag):
                raise ValueError("Hashtags must not contain whitespace.")
            normalized_hashtags.append(cleaned_hashtag)
        return normalized_hashtags

    def to_director_json(self) -> str:
        """Serialize the plan into the exact JSON contract used downstream."""
        return self.model_dump_json(indent=2)


def parse_director_output(raw_output: str) -> ViralVideoPlan:
    """Parse and validate the Director agent's JSON string output."""
    decoded_output: Any = json.loads(raw_output)
    return ViralVideoPlan.model_validate(decoded_output)
