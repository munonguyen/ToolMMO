"""MoviePy video renderer for combining background footage with voiceover."""

from __future__ import annotations

import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Final, Sequence

try:
    from moviepy import AudioFileClip, CompositeVideoClip, TextClip, VideoFileClip, vfx
except ImportError:  # pragma: no cover - compatibility for MoviePy 1.x
    from moviepy.editor import AudioFileClip, CompositeVideoClip, TextClip, VideoFileClip
    import moviepy.video.fx.all as vfx

from schemas.subtitle import SubtitleSegment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS: Final[set[str]] = {".mp4"}
DEFAULT_FPS: Final[int] = 30
DEFAULT_THREADS: Final[int] = 4
DEBUG_PRESET: Final[str] = "ultrafast"
DEFAULT_SUBTITLE_FONT: Final[str] = "Arial"
DEFAULT_SUBTITLE_FONT_SIZE: Final[int] = 80
DEFAULT_SUBTITLE_COLOR: Final[str] = "white"
DEFAULT_SUBTITLE_STROKE_COLOR: Final[str] = "black"
DEFAULT_SUBTITLE_STROKE_WIDTH: Final[int] = 3


class VideoEngine:
    """Render final short-form videos with a random background and voiceover."""

    def __init__(
        self,
        bg_dir: Path | None = None,
        output_dir: Path | None = None,
        subtitle_font: str | None = None,
    ) -> None:
        """Initialize video input and output directories."""
        project_root = Path(__file__).resolve().parents[1]
        self.bg_dir = bg_dir or project_root / "assets" / "backgrounds"
        self.output_dir = output_dir or project_root / "assets" / "outputs"
        default_font_path = project_root / "assets" / "fonts" / "Roboto-Black.ttf"
        self.subtitle_font = subtitle_font or os.getenv("SUBTITLE_FONT")
        if self.subtitle_font is None and default_font_path.exists():
            self.subtitle_font = str(default_font_path)
        if self.subtitle_font is None:
            self.subtitle_font = DEFAULT_SUBTITLE_FONT

        self.bg_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_random_background(self) -> Path:
        """Return one random MP4 background video path."""
        videos = sorted(
            path
            for path in self.bg_dir.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )

        if not videos:
            raise FileNotFoundError(
                f"No .mp4 background videos found in {self.bg_dir}. Add at least "
                "one background video before rendering."
            )

        return random.choice(videos)

    def generate_video(
        self,
        audio_path: str,
        subtitles: Sequence[SubtitleSegment] | None = None,
    ) -> str:
        """Combine audio, random background video, and optional subtitles."""
        logger.info("Starting video render with audio: %s", audio_path)

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio input file was not found: {audio_path}")

        audio_clip: Any | None = None
        background_clip: Any | None = None
        prepared_video_clip: Any | None = None
        subtitled_video_clip: Any | None = None
        final_video_clip: Any | None = None
        subtitle_clips: list[Any] = []

        try:
            background_path = self._get_random_background()
            logger.info("Selected background video: %s", background_path.name)

            audio_clip = AudioFileClip(audio_path)
            background_clip = VideoFileClip(str(background_path))

            target_duration = self._get_valid_duration(audio_clip, "audio")
            background_duration = self._get_valid_duration(background_clip, "background")

            prepared_video_clip = self._prepare_background_clip(
                background_clip=background_clip,
                background_duration=background_duration,
                target_duration=target_duration,
            )
            subtitled_video_clip, subtitle_clips = self._overlay_subtitles(
                video_clip=prepared_video_clip,
                subtitles=subtitles,
                target_duration=target_duration,
            )
            final_video_clip = self._attach_audio(
                video_clip=subtitled_video_clip,
                audio_clip=audio_clip,
            )

            output_path = self._build_output_path()
            logger.info("Rendering final video to %s", output_path)

            final_video_clip.write_videofile(
                str(output_path),
                fps=DEFAULT_FPS,
                codec="libx264",
                audio_codec="aac",
                threads=DEFAULT_THREADS,
                preset=DEBUG_PRESET,
                logger=None,
            )

            logger.info("Video render completed successfully.")
            return str(output_path.resolve())
        except Exception:
            logger.exception("Video rendering failed.")
            raise
        finally:
            self._close_clips(
                audio_clip,
                final_video_clip,
                subtitled_video_clip,
                *subtitle_clips,
                prepared_video_clip,
                background_clip,
            )

    def _prepare_background_clip(
        self,
        background_clip: Any,
        background_duration: float,
        target_duration: float,
    ) -> Any:
        """Loop or trim the background video to match the audio duration."""
        if background_duration < target_duration:
            logger.info(
                "Background video %.2fs is shorter than audio %.2fs; looping.",
                background_duration,
                target_duration,
            )
            return self._loop_clip(background_clip, target_duration)

        max_start_time = max(background_duration - target_duration, 0.0)
        start_time = random.uniform(0.0, max_start_time) if max_start_time else 0.0
        end_time = start_time + target_duration

        logger.info("Trimming background from %.2fs to %.2fs.", start_time, end_time)
        return self._subclip(background_clip, start_time, end_time)

    def _loop_clip(self, video_clip: Any, duration: float) -> Any:
        """Loop a clip using the installed MoviePy API."""
        if hasattr(video_clip, "with_effects") and hasattr(vfx, "Loop"):
            return video_clip.with_effects([vfx.Loop(duration=duration)])

        return video_clip.fx(vfx.loop, duration=duration)

    def _subclip(self, video_clip: Any, start_time: float, end_time: float) -> Any:
        """Trim a clip using the installed MoviePy API."""
        if hasattr(video_clip, "subclipped"):
            return video_clip.subclipped(start_time, end_time)

        return video_clip.subclip(start_time, end_time)

    def _attach_audio(self, video_clip: Any, audio_clip: Any) -> Any:
        """Attach the voiceover clip using the installed MoviePy API."""
        if hasattr(video_clip, "with_audio"):
            return video_clip.with_audio(audio_clip)

        return video_clip.set_audio(audio_clip)

    def _overlay_subtitles(
        self,
        video_clip: Any,
        subtitles: Sequence[SubtitleSegment] | None,
        target_duration: float,
    ) -> tuple[Any, list[Any]]:
        """Overlay timed subtitle text clips on top of a video clip."""
        if not subtitles:
            return video_clip, []

        logger.info("Rendering %s subtitle text clips.", len(subtitles))
        subtitle_clips: list[Any] = []

        for subtitle in subtitles:
            try:
                subtitle_clip = self._create_subtitle_clip(
                    subtitle=subtitle,
                    video_clip=video_clip,
                    target_duration=target_duration,
                )
            except Exception:
                logger.warning(
                    "Failed to create TextClip for subtitle %r. Check ImageMagick "
                    "and font configuration.",
                    subtitle.word,
                    exc_info=True,
                )
                continue

            if subtitle_clip is not None:
                subtitle_clips.append(subtitle_clip)

        if not subtitle_clips:
            logger.warning("No subtitle clips were created; rendering video without text.")
            return video_clip, []

        composite_clip = CompositeVideoClip([video_clip, *subtitle_clips])
        return self._set_duration(composite_clip, target_duration), subtitle_clips

    def _create_subtitle_clip(
        self,
        subtitle: SubtitleSegment,
        video_clip: Any,
        target_duration: float,
    ) -> Any | None:
        """Create one timed MoviePy TextClip for a subtitle segment."""
        text = subtitle.word.strip()
        if not text:
            return None

        start_time = max(float(subtitle.start), 0.0)
        end_time = min(float(subtitle.end), target_duration)
        if end_time <= start_time:
            return None

        text_clip = self._build_text_clip(text=text, video_clip=video_clip)
        text_clip = self._set_start(text_clip, start_time)
        text_clip = self._set_end(text_clip, end_time)
        return self._set_position(text_clip, self._subtitle_position(video_clip))

    def _build_text_clip(self, text: str, video_clip: Any) -> Any:
        """Build a TextClip using MoviePy 2.x or 1.x keyword names."""
        clip_size = self._subtitle_size(video_clip)
        try:
            return TextClip(
                text=text,
                font=self.subtitle_font,
                font_size=DEFAULT_SUBTITLE_FONT_SIZE,
                color=DEFAULT_SUBTITLE_COLOR,
                stroke_color=DEFAULT_SUBTITLE_STROKE_COLOR,
                stroke_width=DEFAULT_SUBTITLE_STROKE_WIDTH,
                method="caption",
                size=clip_size,
            )
        except TypeError:
            return TextClip(
                txt=text,
                font=self.subtitle_font,
                fontsize=DEFAULT_SUBTITLE_FONT_SIZE,
                color=DEFAULT_SUBTITLE_COLOR,
                stroke_color=DEFAULT_SUBTITLE_STROKE_COLOR,
                stroke_width=DEFAULT_SUBTITLE_STROKE_WIDTH,
                method="caption",
                size=clip_size,
            )

    def _subtitle_size(self, video_clip: Any) -> tuple[int, int | None] | None:
        """Return a subtitle width constraint based on the video dimensions."""
        width = getattr(video_clip, "w", None)
        if width is None:
            return None

        return int(width * 0.8), None

    def _subtitle_position(self, video_clip: Any) -> tuple[str, str | int]:
        """Return a Reels-style subtitle position near the lower middle."""
        height = getattr(video_clip, "h", None)
        if height is None:
            return "center", "center"

        return "center", int(height * 0.76)

    def _set_start(self, clip: Any, start_time: float) -> Any:
        """Set clip start time using the installed MoviePy API."""
        if hasattr(clip, "with_start"):
            return clip.with_start(start_time)

        return clip.set_start(start_time)

    def _set_end(self, clip: Any, end_time: float) -> Any:
        """Set clip end time using the installed MoviePy API."""
        if hasattr(clip, "with_end"):
            return clip.with_end(end_time)

        return clip.set_end(end_time)

    def _set_position(self, clip: Any, position: tuple[str, str | int]) -> Any:
        """Set clip position using the installed MoviePy API."""
        if hasattr(clip, "with_position"):
            return clip.with_position(position)

        return clip.set_position(position)

    def _set_duration(self, clip: Any, duration: float) -> Any:
        """Set clip duration using the installed MoviePy API."""
        if hasattr(clip, "with_duration"):
            return clip.with_duration(duration)

        return clip.set_duration(duration)

    def _build_output_path(self) -> Path:
        """Build a unique MP4 output path in the output assets directory."""
        timestamp = time.time_ns()
        return self.output_dir / f"final_video_{timestamp}.mp4"

    def _get_valid_duration(self, clip: Any, label: str) -> float:
        """Return a validated positive clip duration."""
        duration = getattr(clip, "duration", None)
        if duration is None or duration <= 0:
            raise ValueError(f"The {label} clip has an invalid duration: {duration}")

        return float(duration)

    def _close_clips(self, *clips: Any | None) -> None:
        """Close MoviePy clips while avoiding duplicate close calls."""
        closed_clip_ids: set[int] = set()

        for clip in clips:
            if clip is None or id(clip) in closed_clip_ids:
                continue

            close_method = getattr(clip, "close", None)
            if close_method is None:
                continue

            try:
                close_method()
            except Exception:
                logger.warning("Failed to close a MoviePy clip cleanly.", exc_info=True)
            finally:
                closed_clip_ids.add(id(clip))
