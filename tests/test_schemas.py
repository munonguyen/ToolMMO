"""Tests for shared Pydantic data contracts."""

from schemas import ViralVideoPlan, parse_director_output


def test_parse_director_output_accepts_valid_contract() -> None:
    """Validate a Director JSON payload that matches the required contract."""
    raw_output = """
    {
      "topic": "AI video automation",
      "title": "This AI workflow creates videos while you sleep",
      "voiceover_text": "Here is the hook. Then the story builds with clear pacing.",
      "visual_cues": "Fast moving startup desk shots with bold captions.",
      "hashtags": ["#AI", "#Automation", "#Video"],
      "estimated_duration_seconds": 60
    }
    """

    plan = parse_director_output(raw_output)

    assert isinstance(plan, ViralVideoPlan)
    assert plan.topic == "AI video automation"
    assert plan.hashtags == ["#AI", "#Automation", "#Video"]


def test_parse_director_output_rejects_unknown_fields() -> None:
    """Reject extra keys so agent drift is caught before media generation."""
    raw_output = """
    {
      "topic": "AI video automation",
      "title": "This AI workflow creates videos while you sleep",
      "voiceover_text": "Here is the hook. Then the story builds with clear pacing.",
      "visual_cues": "Fast moving startup desk shots with bold captions.",
      "hashtags": ["#AI", "#Automation", "#Video"],
      "estimated_duration_seconds": 60,
      "unexpected": "not allowed"
    }
    """

    try:
        parse_director_output(raw_output)
    except ValueError:
        return

    raise AssertionError("Director payload with unknown fields should fail.")
