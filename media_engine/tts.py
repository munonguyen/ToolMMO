"""ElevenLabs text-to-speech client for generated video scripts."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Final

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

ELEVENLABS_TTS_BASE_URL: Final[str] = "https://api.elevenlabs.io/v1/text-to-speech"
ELEVENLABS_MODEL_ID: Final[str] = "eleven_multilingual_v2"
REQUEST_TIMEOUT_SECONDS: Final[int] = 30


class TTSEngine:
    """Generate MP3 voiceover files through the ElevenLabs API."""

    def __init__(self, temp_dir: Path | None = None) -> None:
        """Initialize the TTS engine using credentials from environment variables."""
        self.api_key = os.getenv("ELEVENLABS_API_KEY")
        self.voice_id = os.getenv("ELEVENLABS_VOICE_ID")
        self.base_url = ELEVENLABS_TTS_BASE_URL

        if not self.api_key or not self.voice_id:
            logger.warning(
                "ELEVENLABS_API_KEY or ELEVENLABS_VOICE_ID is missing from the "
                "environment."
            )

        project_root = Path(__file__).resolve().parents[1]
        self.temp_dir = temp_dir or project_root / "assets" / "temp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(
            (
                requests.exceptions.RequestException,
                requests.exceptions.Timeout,
            )
        ),
        reraise=True,
    )
    def generate_audio(self, text: str) -> str:
        """Convert text into speech and return the absolute MP3 file path."""
        if not self.api_key or not self.voice_id:
            raise ValueError(
                "Missing ElevenLabs credentials. Check ELEVENLABS_API_KEY and "
                "ELEVENLABS_VOICE_ID in your .env file."
            )

        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Text for TTS generation must not be empty.")

        url = f"{self.base_url}/{self.voice_id}"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.api_key,
        }
        payload = {
            "text": cleaned_text,
            "model_id": ELEVENLABS_MODEL_ID,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.0,
                "use_speaker_boost": True,
            },
        }

        logger.info(
            "Sending ElevenLabs TTS request for %s characters.", len(cleaned_text)
        )

        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException:
            logger.exception("ElevenLabs TTS request failed.")
            raise

        output_path = self._build_output_path()
        self._write_audio_file(response=response, output_path=output_path)

        logger.info("Saved generated audio to %s", output_path)
        return str(output_path.resolve())

    def _build_output_path(self) -> Path:
        """Build a unique MP3 output path in the temporary assets directory."""
        timestamp = time.time_ns()
        return self.temp_dir / f"audio_{timestamp}.mp3"

    def _write_audio_file(
        self,
        response: requests.Response,
        output_path: Path,
    ) -> None:
        """Stream ElevenLabs audio bytes into an MP3 file on disk."""
        temporary_output_path = output_path.with_suffix(f"{output_path.suffix}.tmp")

        try:
            with temporary_output_path.open("wb") as audio_file:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        audio_file.write(chunk)
            temporary_output_path.replace(output_path)
        except Exception:
            temporary_output_path.unlink(missing_ok=True)
            raise
