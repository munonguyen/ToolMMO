"""Tests for the Meta Reels publisher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import requests

from publisher.meta_api import MetaReelsPublisher


class FakeResponse:
    """Small fake response object matching the requests response API we use."""

    def __init__(self, payload: dict[str, Any], status_error: Exception | None = None):
        """Initialize fake response data."""
        self.payload = payload
        self.status_error = status_error

    def json(self) -> dict[str, Any]:
        """Return fake JSON data."""
        return self.payload

    def raise_for_status(self) -> None:
        """Raise an HTTP error when configured by the test."""
        if self.status_error:
            raise self.status_error


def test_publish_reel_runs_start_transfer_finish_and_status_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify the Meta Reels upload flow and request payloads."""
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"fake-video")
    post_calls: list[dict[str, Any]] = []
    get_calls: list[dict[str, Any]] = []

    def fake_post(
        url: str,
        data: Any | None = None,
        headers: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> FakeResponse:
        """Capture POST calls and return phase-specific fake responses."""
        body = data.read() if hasattr(data, "read") else data
        post_calls.append(
            {
                "url": url,
                "data": body,
                "headers": headers,
                "timeout": timeout,
            }
        )

        if data and isinstance(data, dict) and data.get("upload_phase") == "start":
            return FakeResponse(
                {
                    "video_id": "video-123",
                    "upload_url": "https://upload.facebook.test/video-123",
                }
            )
        if data and isinstance(data, dict) and data.get("upload_phase") == "finish":
            return FakeResponse({"success": True})
        return FakeResponse({"success": True})

    def fake_get(
        url: str,
        params: dict[str, str],
        timeout: int,
    ) -> FakeResponse:
        """Capture GET calls and return a ready status."""
        get_calls.append({"url": url, "params": params, "timeout": timeout})
        return FakeResponse({"status": {"video_status": "ready"}})

    monkeypatch.setattr("publisher.meta_api.requests.post", fake_post)
    monkeypatch.setattr("publisher.meta_api.requests.get", fake_get)

    publisher = MetaReelsPublisher(
        page_id="page-123",
        access_token="token-123",
        request_interval_seconds=0,
    )
    video_id = publisher.publish_reel(str(video_path), "Caption #AI")

    assert video_id == "video-123"
    assert len(post_calls) == 3
    assert len(get_calls) == 1
    assert post_calls[0]["data"]["upload_phase"] == "start"
    assert post_calls[0]["data"]["access_token"] == "token-123"
    assert post_calls[1]["url"] == "https://upload.facebook.test/video-123"
    assert post_calls[1]["data"] == b"fake-video"
    assert post_calls[1]["headers"] == {
        "Authorization": "OAuth token-123",
        "offset": "0",
        "file_size": str(len(b"fake-video")),
    }
    assert post_calls[1]["timeout"] == 120
    assert post_calls[2]["data"]["upload_phase"] == "finish"
    assert post_calls[2]["data"]["video_state"] == "PUBLISHED"
    assert post_calls[2]["data"]["description"] == "Caption #AI"
    assert get_calls[0]["params"]["fields"] == "status"


def test_publish_reel_rejects_missing_credentials(tmp_path: Path) -> None:
    """Verify missing Meta credentials fail before any upload work."""
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"fake-video")

    publisher = MetaReelsPublisher(
        page_id=None,
        access_token=None,
        request_interval_seconds=0,
    )
    publisher.page_id = None
    publisher.access_token = None

    with pytest.raises(ValueError, match="Missing Meta Graph API credentials"):
        publisher.publish_reel(str(video_path), "Caption")


def test_publish_reel_rejects_missing_video_file() -> None:
    """Verify a missing video file fails before network calls."""
    publisher = MetaReelsPublisher(
        page_id="page-123",
        access_token="token-123",
        request_interval_seconds=0,
    )

    with pytest.raises(FileNotFoundError, match="Video file was not found"):
        publisher.publish_reel("/missing/video.mp4", "Caption")


def test_try_publish_reel_returns_none_on_failure() -> None:
    """Verify scheduler-safe publishing logs and returns None on failure."""
    publisher = MetaReelsPublisher(
        page_id=None,
        access_token=None,
        request_interval_seconds=0,
    )
    publisher.page_id = None
    publisher.access_token = None

    assert publisher.try_publish_reel("/missing/video.mp4", "Caption") is None


def test_verify_upload_status_detects_failed_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed Meta status payloads are converted into runtime errors."""

    def fake_get(
        url: str,
        params: dict[str, str],
        timeout: int,
    ) -> FakeResponse:
        """Return a failed video status response."""
        return FakeResponse({"status": {"video_status": "upload_failed"}})

    monkeypatch.setattr("publisher.meta_api.requests.get", fake_get)

    publisher = MetaReelsPublisher(
        page_id="page-123",
        access_token="token-123",
        request_interval_seconds=0,
    )
    status_data = publisher.verify_upload_status("video-123")

    with pytest.raises(RuntimeError, match="status indicates failure"):
        publisher._raise_for_failed_status(status_data)


def test_verify_upload_status_returns_none_when_status_request_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify status check failure does not crash after publish succeeds."""

    def fake_get(
        url: str,
        params: dict[str, str],
        timeout: int,
    ) -> FakeResponse:
        """Raise an HTTP error from a fake status response."""
        return FakeResponse(
            {},
            status_error=requests.exceptions.HTTPError("status failed"),
        )

    monkeypatch.setattr("publisher.meta_api.requests.get", fake_get)

    publisher = MetaReelsPublisher(
        page_id="page-123",
        access_token="token-123",
        request_interval_seconds=0,
    )

    assert publisher.verify_upload_status("video-123") is None
