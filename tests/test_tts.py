"""Tests for the ElevenLabs TTS wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from media_engine.tts import ELEVENLABS_MODEL_ID, TTSEngine


class FakeResponse:
    """Small fake response object matching the requests API we use."""

    def raise_for_status(self) -> None:
        """Simulate a successful HTTP response."""
        return None

    def iter_content(self, chunk_size: int) -> list[bytes]:
        """Return fake MP3 bytes in stream-like chunks."""
        assert chunk_size == 1024
        return [b"fake-", b"mp3"]


def test_generate_audio_writes_file_and_returns_absolute_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify the TTS wrapper writes streamed bytes without calling the network."""
    captured_request: dict[str, Any] = {}

    def fake_post(
        url: str,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: int,
    ) -> FakeResponse:
        """Capture request data and return a fake audio response."""
        captured_request.update(
            {
                "url": url,
                "json": json,
                "headers": headers,
                "timeout": timeout,
            }
        )
        return FakeResponse()

    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-api-key")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "test-voice-id")
    monkeypatch.setattr("media_engine.tts.requests.post", fake_post)

    engine = TTSEngine(temp_dir=tmp_path)
    output_file_path = engine.generate_audio("Hello from the TTS test.")
    output_path = Path(output_file_path)

    assert output_path.is_absolute()
    assert output_path.exists()
    assert output_path.read_bytes() == b"fake-mp3"
    assert captured_request["url"].endswith("/test-voice-id")
    assert captured_request["json"]["model_id"] == ELEVENLABS_MODEL_ID
    assert captured_request["json"]["text"] == "Hello from the TTS test."
    assert captured_request["headers"]["xi-api-key"] == "test-api-key"
    assert captured_request["timeout"] == 30


def test_generate_audio_rejects_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify missing ElevenLabs credentials fail before any API call."""
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_VOICE_ID", raising=False)

    engine = TTSEngine(temp_dir=tmp_path)

    with pytest.raises(ValueError, match="Missing ElevenLabs credentials"):
        engine.generate_audio("Hello")
