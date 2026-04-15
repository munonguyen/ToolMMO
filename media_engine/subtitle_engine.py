"""OpenAI Whisper transcription engine for generating timed subtitles."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Final

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI
from openai import OpenAIError
from openai import RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from schemas.subtitle import SubtitleSegment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_WHISPER_MODEL: Final[str] = "whisper-1"
DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS: Final[int] = 120


class SubtitleEngine:
    """Generate timed subtitle segments from an audio file using Whisper."""

    def __init__(
        self,
        client: OpenAI | None = None,
        model: str | None = None,
        timeout_seconds: int = DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the subtitle engine from environment configuration."""
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
        self.timeout_seconds = timeout_seconds
        self.client = client

        if not self.api_key and self.client is None:
            logger.warning("OPENAI_API_KEY is missing from the environment.")

    def generate_subtitles(self, audio_path: str) -> list[SubtitleSegment]:
        """Transcribe an audio file and return timed subtitle segments."""
        audio_file_path = Path(audio_path)
        if not audio_file_path.exists():
            raise FileNotFoundError(f"Audio file was not found: {audio_path}")
        if not audio_file_path.is_file():
            raise ValueError(f"Audio path is not a file: {audio_path}")
        if audio_file_path.stat().st_size <= 0:
            raise ValueError(f"Audio file is empty: {audio_path}")

        client = self._get_client()
        transcription = self._create_transcription(
            client=client,
            audio_file_path=audio_file_path,
        )
        subtitle_segments = self._parse_transcription(transcription)

        logger.info("Generated %s subtitle segments.", len(subtitle_segments))
        return subtitle_segments

    def _get_client(self) -> OpenAI:
        """Return an OpenAI client or raise when credentials are missing."""
        if self.client is not None:
            return self.client

        if not self.api_key:
            raise ValueError(
                "Missing OPENAI_API_KEY. Add it to .env before generating subtitles."
            )

        self.client = OpenAI(api_key=self.api_key)
        return self.client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=15),
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        reraise=True,
    )
    def _create_transcription(
        self,
        client: OpenAI,
        audio_file_path: Path,
    ) -> Any:
        """Call OpenAI Whisper with retry for transient API/network failures."""
        logger.info("Transcribing audio with Whisper model %s: %s", self.model, audio_file_path)

        try:
            with audio_file_path.open("rb") as audio_file:
                return client.audio.transcriptions.create(
                    model=self.model,
                    file=audio_file,
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                    timeout=self.timeout_seconds,
                )
        except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError):
            logger.exception("OpenAI Whisper transcription request failed.")
            raise
        except OpenAIError:
            logger.exception("OpenAI Whisper transcription request failed permanently.")
            raise

    def _parse_transcription(self, transcription: Any) -> list[SubtitleSegment]:
        """Parse OpenAI verbose transcription data into subtitle segments."""
        word_items = self._read_collection(transcription, "words")
        if word_items:
            return self._parse_items(
                items=word_items,
                text_keys=("word", "text"),
            )

        segment_items = self._read_collection(transcription, "segments")
        if segment_items:
            return self._parse_items(
                items=segment_items,
                text_keys=("text", "word"),
            )

        raise RuntimeError("Whisper response did not include word or segment timestamps.")

    def _parse_items(
        self,
        items: list[Any],
        text_keys: tuple[str, ...],
    ) -> list[SubtitleSegment]:
        """Parse timestamped transcription items into schema objects."""
        subtitle_segments: list[SubtitleSegment] = []

        for item in items:
            text = self._first_present_value(item, text_keys)
            start = self._read_value(item, "start")
            end = self._read_value(item, "end")

            if text is None or start is None or end is None:
                logger.warning("Skipping incomplete subtitle item: %s", item)
                continue

            subtitle_segments.append(
                SubtitleSegment(
                    word=str(text),
                    start=float(start),
                    end=float(end),
                )
            )

        if not subtitle_segments:
            raise RuntimeError("Whisper response did not contain usable subtitle timestamps.")

        return subtitle_segments

    def _read_collection(self, source: Any, key: str) -> list[Any]:
        """Read a list field from an OpenAI object or dict response."""
        value = self._read_value(source, key)
        if value is None:
            return []
        if not isinstance(value, list):
            raise RuntimeError(f"Whisper response field '{key}' must be a list.")
        return value

    def _first_present_value(self, source: Any, keys: tuple[str, ...]) -> Any | None:
        """Return the first available value from a source object."""
        for key in keys:
            value = self._read_value(source, key)
            if value is not None:
                return value
        return None

    def _read_value(self, source: Any, key: str) -> Any | None:
        """Read one value from either a dict-like or attribute-style object."""
        if isinstance(source, dict):
            return source.get(key)

        return getattr(source, key, None)
