"""Application entrypoint for the autonomous viral video pipeline."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv

from agents import VideoCrew, validate_agent_llm_credentials
from media_engine import SubtitleEngine, TTSEngine, VideoEngine
from publisher import MetaReelsPublisher
from schemas.subtitle import SubtitleSegment
from schemas.video_plan import ViralVideoPlan

logger = logging.getLogger(__name__)


class VideoCrewProtocol(Protocol):
    """Protocol for the agent crew dependency."""

    def generate_plan(self) -> ViralVideoPlan:
        """Generate a validated video production plan."""


class TTSEngineProtocol(Protocol):
    """Protocol for the text-to-speech dependency."""

    def generate_audio(self, text: str) -> str:
        """Generate an audio file from text and return its path."""


class VideoEngineProtocol(Protocol):
    """Protocol for the video renderer dependency."""

    def generate_video(
        self,
        audio_path: str,
        subtitles: Sequence[SubtitleSegment] | None = None,
    ) -> str:
        """Generate a video file from an audio path and return its path."""


class SubtitleEngineProtocol(Protocol):
    """Protocol for the subtitle generation dependency."""

    def generate_subtitles(self, audio_path: str) -> list[SubtitleSegment]:
        """Generate timed subtitles from an audio file path."""


class PublisherProtocol(Protocol):
    """Protocol for the social publisher dependency."""

    def try_publish_reel(self, video_path: str, description: str) -> str | None:
        """Publish a video and return a platform video ID if successful."""


@dataclass(frozen=True)
class PipelineSettings:
    """Runtime settings for pipeline execution and scheduling."""

    topic_hint: str
    publish_to_meta: bool
    scheduler_timezone: str
    schedule_hour: int
    schedule_minute: int
    run_on_startup: bool


@dataclass(frozen=True)
class PipelineRunResult:
    """Summary of one pipeline execution."""

    plan: ViralVideoPlan
    audio_path: str
    subtitle_count: int
    video_path: str
    meta_video_id: str | None


VideoCrewFactory = Callable[[str], VideoCrewProtocol]
TTSEngineFactory = Callable[[], TTSEngineProtocol]
SubtitleEngineFactory = Callable[[], SubtitleEngineProtocol]
VideoEngineFactory = Callable[[], VideoEngineProtocol]
PublisherFactory = Callable[[], PublisherProtocol]


def setup_logging() -> None:
    """Configure application logging to stdout and logs/app.log."""
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "app.log"),
        ],
    )


def load_pipeline_settings() -> PipelineSettings:
    """Load pipeline settings from environment variables."""
    return PipelineSettings(
        topic_hint=os.getenv("PIPELINE_TOPIC_HINT", "AI tools for productivity"),
        publish_to_meta=parse_bool(os.getenv("PUBLISH_TO_META", "true")),
        scheduler_timezone=os.getenv("SCHEDULER_TIMEZONE", "Asia/Ho_Chi_Minh"),
        schedule_hour=parse_int_env("SCHEDULE_HOUR", default=19, minimum=0, maximum=23),
        schedule_minute=parse_int_env(
            "SCHEDULE_MINUTE",
            default=0,
            minimum=0,
            maximum=59,
        ),
        run_on_startup=parse_bool(os.getenv("RUN_ON_STARTUP", "false")),
    )


def parse_bool(value: str) -> bool:
    """Parse a human-friendly boolean environment variable value."""
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_int_env(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    """Parse an integer environment variable within an inclusive range."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        parsed_value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error

    if not minimum <= parsed_value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return parsed_value


def build_post_description(video_plan: ViralVideoPlan) -> str:
    """Build the Meta post description from the generated video plan."""
    hashtags = " ".join(video_plan.hashtags)
    return f"{video_plan.title}\n\n{hashtags}".strip()


def validate_agent_credentials() -> None:
    """Validate credentials required before the default CrewAI agents run."""
    validate_agent_llm_credentials()


def run_pipeline(
    settings: PipelineSettings,
    video_crew_factory: VideoCrewFactory = VideoCrew,
    tts_engine_factory: TTSEngineFactory = TTSEngine,
    subtitle_engine_factory: SubtitleEngineFactory = SubtitleEngine,
    video_engine_factory: VideoEngineFactory = VideoEngine,
    publisher_factory: PublisherFactory = MetaReelsPublisher,
) -> PipelineRunResult:
    """Run one full Agent -> TTS -> Video -> Publisher pipeline execution."""
    logger.info("Starting viral video pipeline for topic: %s", settings.topic_hint)

    if video_crew_factory is VideoCrew:
        validate_agent_credentials()

    video_crew = video_crew_factory(settings.topic_hint)
    video_plan = video_crew.generate_plan()
    logger.info("Generated video plan: %s", video_plan.title)

    tts_engine = tts_engine_factory()
    audio_path = tts_engine.generate_audio(video_plan.voiceover_text)
    logger.info("Generated audio: %s", audio_path)

    logger.info("Generating subtitle timestamps with Whisper.")
    subtitle_engine = subtitle_engine_factory()
    subtitles = subtitle_engine.generate_subtitles(audio_path)
    logger.info("Generated %s subtitle segments.", len(subtitles))

    video_engine = video_engine_factory()
    video_path = video_engine.generate_video(audio_path, subtitles=subtitles)
    logger.info("Generated final video: %s", video_path)

    meta_video_id: str | None = None
    if settings.publish_to_meta:
        description = build_post_description(video_plan)
        publisher = publisher_factory()
        meta_video_id = publisher.try_publish_reel(video_path, description)
        if meta_video_id:
            logger.info("Published Meta Reel with video ID: %s", meta_video_id)
        else:
            logger.error("Meta publish failed. The rendered video remains at %s", video_path)
    else:
        logger.info("Meta publishing is disabled by PUBLISH_TO_META=false.")

    logger.info("Pipeline execution completed.")
    return PipelineRunResult(
        plan=video_plan,
        audio_path=audio_path,
        subtitle_count=len(subtitles),
        video_path=video_path,
        meta_video_id=meta_video_id,
    )


def run_scheduled_pipeline(settings: PipelineSettings) -> PipelineRunResult | None:
    """Run the pipeline from a scheduler job without crashing the scheduler."""
    try:
        return run_pipeline(settings=settings)
    except Exception:
        logger.exception("Scheduled viral video pipeline failed.")
        return None


def create_scheduler(settings: PipelineSettings) -> BackgroundScheduler:
    """Create and configure the APScheduler background scheduler."""
    scheduler = BackgroundScheduler(
        timezone=settings.scheduler_timezone,
        job_defaults={
            "coalesce": True,
            "max_instances": 1,
        },
    )
    scheduler.add_job(
        run_scheduled_pipeline,
        trigger="cron",
        hour=settings.schedule_hour,
        minute=settings.schedule_minute,
        args=[settings],
        id="viral_video_daily_pipeline",
        replace_existing=True,
    )
    return scheduler


def wait_until_shutdown(scheduler: BackgroundScheduler) -> None:
    """Keep the process alive until a SIGINT or SIGTERM is received."""
    should_stop = False

    def request_shutdown(signum: int, _frame: object) -> None:
        """Request a graceful scheduler shutdown from an OS signal."""
        nonlocal should_stop
        logger.info("Received signal %s. Shutting down scheduler.", signum)
        should_stop = True

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)

    try:
        while not should_stop:
            time.sleep(1)
    finally:
        scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped.")


def parse_args() -> argparse.Namespace:
    """Parse command-line flags for manual and scheduled execution."""
    parser = argparse.ArgumentParser(
        description="Run the autonomous viral video pipeline.",
    )
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run the pipeline one time immediately, without starting the scheduler.",
    )
    return parser.parse_args()


def main() -> None:
    """Load configuration and run either one pipeline execution or the scheduler."""
    load_dotenv()
    setup_logging()
    settings = load_pipeline_settings()
    args = parse_args()

    if args.run_once:
        run_scheduled_pipeline(settings)
        return

    scheduler = create_scheduler(settings)
    scheduler.start()
    logger.info(
        "Scheduler started. Daily pipeline runs at %02d:%02d %s.",
        settings.schedule_hour,
        settings.schedule_minute,
        settings.scheduler_timezone,
    )

    if settings.run_on_startup:
        run_scheduled_pipeline(settings)

    wait_until_shutdown(scheduler)


if __name__ == "__main__":
    main()
