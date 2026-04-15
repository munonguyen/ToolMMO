"""Manual sanity check for the CrewAI video plan pipeline."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from agents.video_crew import VideoCrew


def main() -> None:
    """Run a live CrewAI video plan generation test."""
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit(
            "OPENAI_API_KEY is missing. Add it to .env before running this script."
        )

    print("Starting Video Crew...")

    crew = VideoCrew(topic_hint="AI tools for productivity")

    try:
        video_plan = crew.generate_plan()
    except Exception as error:
        print(f"\nERROR: {error}")
        raise

    print("\n" + "=" * 50)
    print("SUCCESS: Generated a schema-valid Video Plan")
    print("=" * 50)
    print(f"Title: {video_plan.title}")
    print(f"Topic: {video_plan.topic}")
    print(f"Duration: {video_plan.estimated_duration_seconds}s")
    print(f"Hashtags: {', '.join(video_plan.hashtags)}")
    print(f"Visual Cues: {video_plan.visual_cues}")
    print(f"Voiceover Preview: {video_plan.voiceover_text[:100]}...")


if __name__ == "__main__":
    main()
