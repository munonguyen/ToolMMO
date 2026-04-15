"""Tests for the MoviePy video renderer wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from schemas.subtitle import SubtitleSegment
from media_engine.video import VideoEngine


class FakeAudioClip:
    """Fake audio clip with the minimal MoviePy surface used by VideoEngine."""

    def __init__(self, path: str) -> None:
        """Initialize a fake audio clip."""
        self.path = path
        self.duration = 5.0
        self.closed = False

    def close(self) -> None:
        """Mark the fake clip as closed."""
        self.closed = True


class FakeVideoClip:
    """Fake video clip with MoviePy 2-style methods."""

    instances: list["FakeVideoClip"] = []

    def __init__(self, path: str = "", duration: float = 10.0) -> None:
        """Initialize a fake video clip."""
        self.path = path
        self.duration = duration
        self.w = 1080
        self.h = 1920
        self.closed = False
        self.effects: list[Any] = []
        self.subclip_args: tuple[float, float] | None = None
        self.audio_clip: FakeAudioClip | None = None
        self.render_args: dict[str, Any] | None = None
        FakeVideoClip.instances.append(self)

    def with_effects(self, effects: list[Any]) -> "FakeVideoClip":
        """Return a looped fake clip."""
        looped_clip = FakeVideoClip(self.path, duration=5.0)
        looped_clip.effects = effects
        return looped_clip

    def subclipped(self, start_time: float, end_time: float) -> "FakeVideoClip":
        """Return a trimmed fake clip."""
        trimmed_clip = FakeVideoClip(self.path, duration=end_time - start_time)
        trimmed_clip.subclip_args = (start_time, end_time)
        return trimmed_clip

    def with_audio(self, audio_clip: FakeAudioClip) -> "FakeVideoClip":
        """Return a final fake clip with audio attached."""
        final_clip = FakeVideoClip(self.path, duration=self.duration)
        final_clip.audio_clip = audio_clip
        return final_clip

    def write_videofile(self, filename: str, **kwargs: Any) -> None:
        """Write a small fake MP4 file and capture render settings."""
        self.render_args = kwargs
        Path(filename).write_bytes(b"fake-mp4")

    def close(self) -> None:
        """Mark the fake clip as closed."""
        self.closed = True


class FakeTextClip:
    """Fake text clip with MoviePy 2-style timing methods."""

    instances: list["FakeTextClip"] = []

    def __init__(self, **kwargs: Any) -> None:
        """Capture TextClip construction kwargs."""
        self.kwargs = kwargs
        self.start_time: float | None = None
        self.end_time: float | None = None
        self.position: tuple[str, str | int] | None = None
        self.closed = False
        FakeTextClip.instances.append(self)

    def with_start(self, start_time: float) -> "FakeTextClip":
        """Capture start time."""
        self.start_time = start_time
        return self

    def with_end(self, end_time: float) -> "FakeTextClip":
        """Capture end time."""
        self.end_time = end_time
        return self

    def with_position(self, position: tuple[str, str | int]) -> "FakeTextClip":
        """Capture text position."""
        self.position = position
        return self

    def close(self) -> None:
        """Mark the fake clip as closed."""
        self.closed = True


class FakeCompositeClip:
    """Fake CompositeVideoClip used for subtitle overlay tests."""

    instances: list["FakeCompositeClip"] = []

    def __init__(self, clips: list[Any]) -> None:
        """Capture composed clips."""
        self.clips = clips
        self.duration: float | None = None
        self.closed = False
        FakeCompositeClip.instances.append(self)

    def with_duration(self, duration: float) -> "FakeCompositeClip":
        """Capture composite duration."""
        self.duration = duration
        return self

    def with_audio(self, audio_clip: FakeAudioClip) -> FakeVideoClip:
        """Return a fake final clip with audio attached."""
        final_clip = FakeVideoClip("composite", duration=self.duration or 0.0)
        final_clip.audio_clip = audio_clip
        return final_clip

    def close(self) -> None:
        """Mark the fake composite as closed."""
        self.closed = True


def test_get_random_background_raises_when_empty(tmp_path: Path) -> None:
    """Verify rendering fails clearly if no MP4 background exists."""
    engine = VideoEngine(bg_dir=tmp_path / "backgrounds", output_dir=tmp_path / "out")

    with pytest.raises(FileNotFoundError, match="No .mp4 background videos"):
        engine._get_random_background()


def test_generate_video_trims_long_background_and_writes_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify a long background is trimmed and rendered with expected settings."""
    FakeVideoClip.instances = []
    bg_dir = tmp_path / "backgrounds"
    output_dir = tmp_path / "outputs"
    audio_path = tmp_path / "audio.mp3"
    bg_dir.mkdir()
    audio_path.write_bytes(b"fake-audio")
    (bg_dir / "background.mp4").write_bytes(b"fake-background")

    monkeypatch.setattr("media_engine.video.AudioFileClip", FakeAudioClip)
    monkeypatch.setattr("media_engine.video.VideoFileClip", FakeVideoClip)
    monkeypatch.setattr("media_engine.video.random.uniform", lambda _start, _end: 2.0)

    engine = VideoEngine(bg_dir=bg_dir, output_dir=output_dir)
    output_file_path = engine.generate_video(str(audio_path))
    final_clip = FakeVideoClip.instances[-1]
    prepared_clip = FakeVideoClip.instances[-2]

    assert Path(output_file_path).is_absolute()
    assert Path(output_file_path).read_bytes() == b"fake-mp4"
    assert prepared_clip.subclip_args == (2.0, 7.0)
    assert final_clip.render_args is not None
    assert final_clip.render_args["fps"] == 30
    assert final_clip.render_args["codec"] == "libx264"
    assert final_clip.render_args["audio_codec"] == "aac"
    assert final_clip.render_args["threads"] == 4
    assert final_clip.render_args["preset"] == "ultrafast"
    assert all(clip.closed for clip in FakeVideoClip.instances)


def test_generate_video_loops_short_background(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify a short background is looped before audio attachment."""
    FakeVideoClip.instances = []
    bg_dir = tmp_path / "backgrounds"
    output_dir = tmp_path / "outputs"
    audio_path = tmp_path / "audio.mp3"
    bg_dir.mkdir()
    audio_path.write_bytes(b"fake-audio")
    (bg_dir / "background.mp4").write_bytes(b"fake-background")

    def fake_video_file_clip(path: str) -> FakeVideoClip:
        """Return a short fake video clip."""
        return FakeVideoClip(path, duration=2.0)

    monkeypatch.setattr("media_engine.video.AudioFileClip", FakeAudioClip)
    monkeypatch.setattr("media_engine.video.VideoFileClip", fake_video_file_clip)

    engine = VideoEngine(bg_dir=bg_dir, output_dir=output_dir)
    output_file_path = engine.generate_video(str(audio_path))
    looped_clip = FakeVideoClip.instances[1]

    assert Path(output_file_path).exists()
    assert looped_clip.effects


def test_generate_video_overlays_subtitles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify subtitles are converted into timed TextClips and composited."""
    FakeVideoClip.instances = []
    FakeTextClip.instances = []
    FakeCompositeClip.instances = []
    bg_dir = tmp_path / "backgrounds"
    output_dir = tmp_path / "outputs"
    audio_path = tmp_path / "audio.mp3"
    bg_dir.mkdir()
    audio_path.write_bytes(b"fake-audio")
    (bg_dir / "background.mp4").write_bytes(b"fake-background")

    monkeypatch.setattr("media_engine.video.AudioFileClip", FakeAudioClip)
    monkeypatch.setattr("media_engine.video.VideoFileClip", FakeVideoClip)
    monkeypatch.setattr("media_engine.video.TextClip", FakeTextClip)
    monkeypatch.setattr("media_engine.video.CompositeVideoClip", FakeCompositeClip)
    monkeypatch.setattr("media_engine.video.random.uniform", lambda _start, _end: 0.0)

    engine = VideoEngine(bg_dir=bg_dir, output_dir=output_dir, subtitle_font="Arial")
    output_file_path = engine.generate_video(
        str(audio_path),
        subtitles=[
            SubtitleSegment(word="Hello", start=0.0, end=0.5),
            SubtitleSegment(word="world", start=0.5, end=1.0),
        ],
    )
    first_text_clip = FakeTextClip.instances[0]
    composite_clip = FakeCompositeClip.instances[0]

    assert Path(output_file_path).exists()
    assert len(FakeTextClip.instances) == 2
    assert first_text_clip.kwargs["text"] == "Hello"
    assert first_text_clip.kwargs["font"] == "Arial"
    assert first_text_clip.kwargs["font_size"] == 80
    assert first_text_clip.kwargs["color"] == "white"
    assert first_text_clip.kwargs["stroke_color"] == "black"
    assert first_text_clip.kwargs["stroke_width"] == 3
    assert first_text_clip.kwargs["method"] == "caption"
    assert first_text_clip.kwargs["size"] == (864, None)
    assert first_text_clip.start_time == 0.0
    assert first_text_clip.end_time == 0.5
    assert first_text_clip.position == ("center", 1459)
    assert len(composite_clip.clips) == 3
    assert composite_clip.duration == 5.0
    assert all(text_clip.closed for text_clip in FakeTextClip.instances)
    assert composite_clip.closed
