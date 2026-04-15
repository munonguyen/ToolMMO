"""Tests for the OpenAI Whisper subtitle engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from media_engine.subtitle_engine import DEFAULT_WHISPER_MODEL, SubtitleEngine
from schemas.subtitle import SubtitleSegment


class FakeTranscriptions:
    """Fake OpenAI transcriptions resource."""

    def __init__(self, response: Any) -> None:
        """Store a fake transcription response."""
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        """Capture transcription arguments and return fake data."""
        self.calls.append(kwargs)
        return self.response


class FakeAudio:
    """Fake OpenAI audio resource."""

    def __init__(self, response: Any) -> None:
        """Create a fake audio namespace."""
        self.transcriptions = FakeTranscriptions(response)


class FakeOpenAIClient:
    """Fake OpenAI client exposing the audio namespace."""

    def __init__(self, response: Any) -> None:
        """Create a fake OpenAI client."""
        self.audio = FakeAudio(response)


def test_generate_subtitles_uses_whisper_word_timestamps(tmp_path: Path) -> None:
    """Verify Whisper word timestamp responses become SubtitleSegment objects."""
    audio_path = tmp_path / "audio.mp3"
    audio_path.write_bytes(b"fake-audio")
    fake_response = {
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
        ]
    }
    fake_client = FakeOpenAIClient(fake_response)

    engine = SubtitleEngine(client=fake_client)
    subtitles = engine.generate_subtitles(str(audio_path))
    transcription_call = fake_client.audio.transcriptions.calls[0]

    assert subtitles == [
        SubtitleSegment(word="Hello", start=0.0, end=0.5),
        SubtitleSegment(word="world", start=0.5, end=1.0),
    ]
    assert transcription_call["model"] == DEFAULT_WHISPER_MODEL
    assert transcription_call["response_format"] == "verbose_json"
    assert transcription_call["timestamp_granularities"] == ["word"]
    assert transcription_call["timeout"] == 120


def test_generate_subtitles_falls_back_to_segments(tmp_path: Path) -> None:
    """Verify segment timestamp responses are supported as a fallback."""
    audio_path = tmp_path / "audio.mp3"
    audio_path.write_bytes(b"fake-audio")
    fake_client = FakeOpenAIClient(
        {
            "segments": [
                {"text": "First sentence.", "start": 0.0, "end": 1.2},
                {"text": "Second sentence.", "start": 1.2, "end": 2.4},
            ]
        }
    )

    engine = SubtitleEngine(client=fake_client)
    subtitles = engine.generate_subtitles(str(audio_path))

    assert subtitles == [
        SubtitleSegment(word="First sentence.", start=0.0, end=1.2),
        SubtitleSegment(word="Second sentence.", start=1.2, end=2.4),
    ]


def test_generate_subtitles_rejects_missing_openai_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify missing OpenAI credentials fail before creating a client."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    audio_path = tmp_path / "audio.mp3"
    audio_path.write_bytes(b"fake-audio")
    engine = SubtitleEngine()

    with pytest.raises(ValueError, match="Missing OPENAI_API_KEY"):
        engine.generate_subtitles(str(audio_path))


def test_subtitle_segment_rejects_invalid_time_range() -> None:
    """Verify subtitle schema rejects inverted or zero-length ranges."""
    with pytest.raises(ValueError, match="end time must be greater"):
        SubtitleSegment(word="bad", start=1.0, end=1.0)
