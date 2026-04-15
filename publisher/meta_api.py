"""Meta Graph API publisher for Facebook Page Reels."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Final

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_META_API_VERSION: Final[str] = "v20.0"
START_TIMEOUT_SECONDS: Final[int] = 30
TRANSFER_TIMEOUT_SECONDS: Final[int] = 120
FINISH_TIMEOUT_SECONDS: Final[int] = 30
STATUS_TIMEOUT_SECONDS: Final[int] = 30
FAILED_STATUS_MARKERS: Final[tuple[str, ...]] = ("error", "fail", "failed")


class MetaReelsPublisher:
    """Publish rendered MP4 videos to Meta Reels through Graph API."""

    def __init__(
        self,
        page_id: str | None = None,
        access_token: str | None = None,
        api_version: str | None = None,
        request_interval_seconds: float = 1.0,
    ) -> None:
        """Initialize the publisher with credentials from args or environment."""
        self.page_id = page_id or os.getenv("META_PAGE_ID")
        self.access_token = access_token or os.getenv("META_PAGE_ACCESS_TOKEN")
        self.api_version = (
            api_version
            or os.getenv("META_GRAPH_API_VERSION")
            or DEFAULT_META_API_VERSION
        )
        self.base_url = f"https://graph.facebook.com/{self.api_version}"
        self.request_interval_seconds = request_interval_seconds
        self._last_request_at = 0.0

        if not self.page_id or not self.access_token:
            logger.warning(
                "META_PAGE_ID or META_PAGE_ACCESS_TOKEN is missing from the "
                "environment."
            )

    def publish_reel(self, video_path: str, description: str) -> str:
        """Upload and publish one MP4 as a Meta Reel, returning the video ID."""
        self._require_credentials()

        video_file_path = Path(video_path)
        if not video_file_path.exists():
            raise FileNotFoundError(f"Video file was not found: {video_path}")
        if not video_file_path.is_file():
            raise ValueError(f"Video path is not a file: {video_path}")

        video_size = video_file_path.stat().st_size
        if video_size <= 0:
            raise ValueError(f"Video file is empty: {video_path}")

        logger.info(
            "Starting Meta Reels upload for %.2f MB.",
            video_size / (1024 * 1024),
        )

        video_id, upload_url = self._start_upload_session()
        self._transfer_video(
            upload_url=upload_url,
            video_file_path=video_file_path,
            video_size=video_size,
        )
        self._finish_upload(video_id=video_id, description=description)

        status_data = self.verify_upload_status(video_id)
        self._raise_for_failed_status(status_data)

        logger.info("Meta Reels upload completed for video ID: %s", video_id)
        return video_id

    def try_publish_reel(self, video_path: str, description: str) -> str | None:
        """Publish a Reel and return None instead of crashing scheduler callers."""
        try:
            return self.publish_reel(video_path=video_path, description=description)
        except Exception:
            logger.exception("Meta Reels publish failed.")
            return None

    def verify_upload_status(self, video_id: str) -> dict[str, Any] | None:
        """Fetch upload status for a Meta video ID, if the API permits it."""
        self._require_credentials()
        status_url = f"{self.base_url}/{video_id}"
        params = {
            "fields": "status",
            "access_token": self.access_token,
        }

        try:
            response = self._get(
                url=status_url,
                params=params,
                timeout=STATUS_TIMEOUT_SECONDS,
            )
            status_data = self._decode_json_response(response, phase="status")
        except (requests.exceptions.RequestException, RuntimeError):
            logger.warning(
                "Could not verify Meta upload status for video ID %s.",
                video_id,
                exc_info=True,
            )
            return None

        logger.info("Meta upload status for %s: %s", video_id, status_data)
        return status_data

    def _require_credentials(self) -> None:
        """Raise when required Meta credentials are missing."""
        if not self.page_id or not self.access_token:
            raise ValueError(
                "Missing Meta Graph API credentials. Check META_PAGE_ID and "
                "META_PAGE_ACCESS_TOKEN in your .env file."
            )

    def _start_upload_session(self) -> tuple[str, str]:
        """Start a Meta Reels upload session and return video ID plus upload URL."""
        init_url = f"{self.base_url}/{self.page_id}/video_reels"
        init_payload = {
            "upload_phase": "start",
            "access_token": self.access_token,
        }

        logger.info("Starting Meta Reels upload session.")
        response = self._post(
            url=init_url,
            data=init_payload,
            timeout=START_TIMEOUT_SECONDS,
        )
        init_data = self._decode_json_response(response, phase="start")

        video_id = init_data.get("video_id")
        upload_url = init_data.get("upload_url")

        if not isinstance(video_id, str) or not isinstance(upload_url, str):
            raise RuntimeError(
                f"Meta start upload response is missing video_id/upload_url: "
                f"{init_data}"
            )

        return video_id, upload_url

    def _transfer_video(
        self,
        upload_url: str,
        video_file_path: Path,
        video_size: int,
    ) -> None:
        """Transfer raw MP4 bytes to the upload URL returned by Meta."""
        upload_headers = {
            "Authorization": f"OAuth {self.access_token}",
            "offset": "0",
            "file_size": str(video_size),
        }

        logger.info("Transferring video bytes to Meta upload URL.")
        with video_file_path.open("rb") as video_file:
            self._post(
                url=upload_url,
                headers=upload_headers,
                data=video_file,
                timeout=TRANSFER_TIMEOUT_SECONDS,
            )

    def _finish_upload(self, video_id: str, description: str) -> None:
        """Finish and publish a Meta Reels upload session."""
        finish_url = f"{self.base_url}/{self.page_id}/video_reels"
        finish_payload = {
            "upload_phase": "finish",
            "video_id": video_id,
            "video_state": "PUBLISHED",
            "description": description,
            "access_token": self.access_token,
        }

        logger.info("Finishing and publishing Meta Reels upload.")
        response = self._post(
            url=finish_url,
            data=finish_payload,
            timeout=FINISH_TIMEOUT_SECONDS,
        )
        finish_data = self._decode_json_response(response, phase="finish")

        if finish_data.get("success") is False:
            raise RuntimeError(f"Meta finish upload failed: {finish_data}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=15),
        retry=retry_if_exception_type(
            (
                requests.exceptions.RequestException,
                requests.exceptions.Timeout,
            )
        ),
        reraise=True,
    )
    def _post(
        self,
        url: str,
        timeout: int,
        data: Any | None = None,
        headers: dict[str, str] | None = None,
    ) -> requests.Response:
        """POST to Meta with retry, throttling, timeout, and structured logging."""
        self._throttle()
        try:
            response = requests.post(
                url,
                data=data,
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException:
            logger.exception("Meta POST request failed for URL: %s", url)
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=15),
        retry=retry_if_exception_type(
            (
                requests.exceptions.RequestException,
                requests.exceptions.Timeout,
            )
        ),
        reraise=True,
    )
    def _get(
        self,
        url: str,
        params: dict[str, str],
        timeout: int,
    ) -> requests.Response:
        """GET from Meta with retry, throttling, timeout, and structured logging."""
        self._throttle()
        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException:
            logger.exception("Meta GET request failed for URL: %s", url)
            raise

    def _throttle(self) -> None:
        """Apply a small local rate limit between Meta API calls."""
        if self.request_interval_seconds <= 0:
            return

        elapsed_seconds = time.monotonic() - self._last_request_at
        wait_seconds = self.request_interval_seconds - elapsed_seconds
        if wait_seconds > 0:
            time.sleep(wait_seconds)

        self._last_request_at = time.monotonic()

    def _decode_json_response(
        self,
        response: requests.Response,
        phase: str,
    ) -> dict[str, Any]:
        """Decode a Meta JSON response and raise a useful error on bad payloads."""
        try:
            decoded_response = response.json()
        except ValueError as error:
            raise RuntimeError(
                f"Meta {phase} response was not valid JSON."
            ) from error

        if not isinstance(decoded_response, dict):
            raise RuntimeError(
                f"Meta {phase} response must be a JSON object: {decoded_response}"
            )

        return decoded_response

    def _raise_for_failed_status(self, status_data: dict[str, Any] | None) -> None:
        """Raise when the status payload clearly reports an upload failure."""
        if not status_data:
            return

        status_values = self._collect_status_values(status_data)
        for status_value in status_values:
            normalized_status = status_value.lower()
            if any(marker in normalized_status for marker in FAILED_STATUS_MARKERS):
                raise RuntimeError(f"Meta upload status indicates failure: {status_data}")

    def _collect_status_values(self, data: Any) -> list[str]:
        """Collect status-like string values from a nested Meta status payload."""
        if isinstance(data, str):
            return [data]

        if isinstance(data, dict):
            status_values: list[str] = []
            for key, value in data.items():
                if "status" in key.lower() or key.lower() in {"state", "phase"}:
                    status_values.extend(self._collect_status_values(value))
                elif isinstance(value, dict):
                    status_values.extend(self._collect_status_values(value))
            return status_values

        if isinstance(data, list):
            status_values = []
            for item in data:
                status_values.extend(self._collect_status_values(item))
            return status_values

        return []
