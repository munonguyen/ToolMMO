"""Tests for the scheduled pipeline entrypoint."""

from __future__ import annotations

import pytest

import main
from schemas.subtitle import SubtitleSegment
from schemas.video_plan import ViralVideoPlan


def make_plan() -> ViralVideoPlan:
    """Create a valid fake video plan for pipeline tests."""
    return ViralVideoPlan(
        topic="AI productivity",
        title="Stop wasting hours on repetitive work",
        voiceover_text="This is the exact script that should become audio.",
        visual_cues="Fast desktop workflow shots.",
        hashtags=["#AI", "#Productivity", "#Automation"],
        estimated_duration_seconds=55,
    )


class FakeVideoCrew:
    """Fake agent crew for orchestration tests."""

    def __init__(self, topic_hint: str) -> None:
        """Capture the topic hint."""
        self.topic_hint = topic_hint

    def generate_plan(self) -> ViralVideoPlan:
        """Return a deterministic video plan."""
        return make_plan()


class FakeTTSEngine:
    """Fake TTS engine for orchestration tests."""

    def generate_audio(self, text: str) -> str:
        """Return a deterministic fake audio path."""
        assert text == make_plan().voiceover_text
        return "/tmp/audio.mp3"


class FakeVideoEngine:
    """Fake video engine for orchestration tests."""

    def generate_video(
        self,
        audio_path: str,
        subtitles: list[SubtitleSegment] | None = None,
    ) -> str:
        """Return a deterministic fake video path."""
        assert audio_path == "/tmp/audio.mp3"
        assert subtitles == [
            SubtitleSegment(word="This", start=0.0, end=0.2),
            SubtitleSegment(word="works", start=0.2, end=0.6),
        ]
        return "/tmp/video.mp4"


class FakeSubtitleEngine:
    """Fake subtitle engine for orchestration tests."""

    def generate_subtitles(self, audio_path: str) -> list[SubtitleSegment]:
        """Return deterministic fake subtitle segments."""
        assert audio_path == "/tmp/audio.mp3"
        return [
            SubtitleSegment(word="This", start=0.0, end=0.2),
            SubtitleSegment(word="works", start=0.2, end=0.6),
        ]


class FakePublisher:
    """Fake successful publisher for orchestration tests."""

    def __init__(self) -> None:
        """Initialize capture fields."""
        self.calls: list[tuple[str, str]] = []

    def try_publish_reel(self, video_path: str, description: str) -> str | None:
        """Capture publish inputs and return a fake platform ID."""
        self.calls.append((video_path, description))
        return "meta-video-123"


def test_build_post_description() -> None:
    """Verify captions combine title and hashtags cleanly."""
    description = main.build_post_description(make_plan())

    assert description == (
        "Stop wasting hours on repetitive work\n\n#AI #Productivity #Automation"
    )


def test_run_pipeline_generates_audio_video_and_publishes() -> None:
    """Verify the full orchestration path with fake dependencies."""
    publisher = FakePublisher()
    settings = main.PipelineSettings(
        topic_hint="AI tools",
        publish_to_meta=True,
        scheduler_timezone="UTC",
        schedule_hour=19,
        schedule_minute=0,
        run_on_startup=False,
    )

    result = main.run_pipeline(
        settings=settings,
        video_crew_factory=FakeVideoCrew,
        tts_engine_factory=FakeTTSEngine,
        subtitle_engine_factory=FakeSubtitleEngine,
        video_engine_factory=FakeVideoEngine,
        publisher_factory=lambda: publisher,
    )

    assert result.audio_path == "/tmp/audio.mp3"
    assert result.subtitle_count == 2
    assert result.video_path == "/tmp/video.mp4"
    assert result.meta_video_id == "meta-video-123"
    assert publisher.calls == [
        (
            "/tmp/video.mp4",
            "Stop wasting hours on repetitive work\n\n#AI #Productivity #Automation",
        )
    ]


def test_run_pipeline_can_skip_meta_publish() -> None:
    """Verify rendering can complete without publishing."""
    settings = main.PipelineSettings(
        topic_hint="AI tools",
        publish_to_meta=False,
        scheduler_timezone="UTC",
        schedule_hour=19,
        schedule_minute=0,
        run_on_startup=False,
    )

    result = main.run_pipeline(
        settings=settings,
        video_crew_factory=FakeVideoCrew,
        tts_engine_factory=FakeTTSEngine,
        subtitle_engine_factory=FakeSubtitleEngine,
        video_engine_factory=FakeVideoEngine,
        publisher_factory=FakePublisher,
    )

    assert result.meta_video_id is None


def test_create_scheduler_registers_daily_job() -> None:
    """Verify APScheduler is configured with the daily pipeline job."""
    settings = main.PipelineSettings(
        topic_hint="AI tools",
        publish_to_meta=True,
        scheduler_timezone="UTC",
        schedule_hour=19,
        schedule_minute=30,
        run_on_startup=False,
    )

    scheduler = main.create_scheduler(settings)
    jobs = scheduler.get_jobs()

    assert len(jobs) == 1
    assert jobs[0].id == "viral_video_daily_pipeline"


def test_parse_int_env_rejects_out_of_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid schedule settings fail early with a useful error."""
    monkeypatch.setenv("SCHEDULE_HOUR", "24")

    with pytest.raises(ValueError, match="SCHEDULE_HOUR must be between 0 and 23"):
        main.parse_int_env("SCHEDULE_HOUR", default=19, minimum=0, maximum=23)


def test_validate_agent_credentials_rejects_missing_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the default AI crew fails fast when OpenAI key is absent."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Missing OPENAI_API_KEY"):
        main.validate_agent_credentials()
