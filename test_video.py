"""Manual sanity check for the MoviePy video render pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from media_engine import VideoEngine


def main() -> None:
    """Render a test video from the newest generated MP3 file."""
    print("Starting VideoEngine...", flush=True)
    engine = VideoEngine()

    temp_dir = Path("assets/temp")
    audio_files = sorted(temp_dir.glob("*.mp3"))

    if not audio_files:
        sys.exit(
            "ERROR: No .mp3 files found in assets/temp/. Run test_tts.py first."
        )

    test_audio_path = str(audio_files[-1])
    print(f"Audio input: {test_audio_path}", flush=True)

    try:
        output_file_path = engine.generate_video(test_audio_path)
    except Exception as error:
        sys.exit(f"ERROR: {error}")

    print("\n" + "=" * 50)
    print("SUCCESS: MoviePy rendered the final video")
    print("=" * 50)
    print(f"Output file: {output_file_path}")

    if os.path.exists(output_file_path):
        file_size = os.path.getsize(output_file_path)
        print(f"File size: {file_size / (1024 * 1024):.2f} MB")
        return

    sys.exit("ERROR: Render returned a path but the output file does not exist.")


if __name__ == "__main__":
    main()
