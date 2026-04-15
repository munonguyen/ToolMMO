"""Subtitle data contracts for timed video captions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SubtitleSegment(BaseModel):
    """A timed subtitle unit returned by speech-to-text transcription."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    word: str = Field(
        ...,
        min_length=1,
        description="Subtitle text for this timed segment.",
    )
    start: float = Field(
        ...,
        ge=0,
        description="Start time in seconds.",
    )
    end: float = Field(
        ...,
        ge=0,
        description="End time in seconds.",
    )

    @field_validator("word")
    @classmethod
    def validate_word(cls, word: str) -> str:
        """Normalize subtitle text and reject empty strings."""
        cleaned_word = word.strip()
        if not cleaned_word:
            raise ValueError("Subtitle text must not be empty.")
        return cleaned_word

    @model_validator(mode="after")
    def validate_time_range(self) -> "SubtitleSegment":
        """Ensure subtitle end time is after start time."""
        if self.end <= self.start:
            raise ValueError("Subtitle end time must be greater than start time.")
        return self
