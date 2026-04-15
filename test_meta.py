"""Manual sanity check for publishing a rendered video to Meta Reels."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

from publisher import MetaReelsPublisher


def main() -> None:
    """Publish the newest MP4 in assets/outputs through Meta Graph API."""
    load_dotenv()

    print("Starting MetaReelsPublisher...", flush=True)
    publisher = MetaReelsPublisher()

    outputs_dir = Path("assets/outputs")
    video_files = sorted(outputs_dir.glob("*.mp4"))

    if not video_files:
        sys.exit(
            "ERROR: No .mp4 files found in assets/outputs/. Run test_video.py first."
        )

    test_video_path = str(video_files[-1])
    print(f"Video input: {test_video_path}", flush=True)

    test_description = (
        "This video was generated with Python and an AI agent pipeline.\n\n"
        "#AI #Python #Coding #AutoViral"
    )

    try:
        video_id = publisher.publish_reel(test_video_path, test_description)
    except Exception as error:
        sys.exit(f"ERROR: {error}")

    print("\n" + "=" * 50)
    print("SUCCESS: Published Reel to Meta Page")
    print("=" * 50)
    print(f"Video ID: {video_id}")


if __name__ == "__main__":
    main()
