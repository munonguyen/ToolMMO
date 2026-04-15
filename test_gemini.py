"""Manual Gemini connectivity check for CrewAI agent LLM configuration."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from agents.video_crew import create_agent_llm, resolve_agent_llm_models


def main() -> None:
    """Call the configured Gemini model once and print a safe success message."""
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        sys.exit(
            "ERROR: GEMINI_API_KEY or GOOGLE_API_KEY is missing. Add a rotated key "
            "to .env before running this check."
        )

    model = resolve_agent_llm_models()[0]
    llm = create_agent_llm(model)
    response = llm.call(
        "Reply with exactly: Gemini connection OK",
    )

    print(f"Model: {model}")
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
