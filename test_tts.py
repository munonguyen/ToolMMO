"""Manual sanity check for the ElevenLabs TTS pipeline."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from media_engine import TTSEngine


def main() -> None:
    """Generate one short test MP3 through ElevenLabs."""
    load_dotenv()

    print("Starting TTSEngine...", flush=True)
    engine = TTSEngine()

    test_text = (
        "Canh bao, neu ban dang dung AI de viet code, hay ap dung ngay cau truc "
        "Pydantic nay de khong bao gio bi loi parse du lieu nua!"
    )
    print(f"Input text: {test_text!r}", flush=True)

    try:
        output_file_path = engine.generate_audio(test_text)
    except Exception as error:
        sys.exit(f"ERROR: {error}")

    print("\n" + "=" * 50)
    print("SUCCESS: TTS pipeline generated an audio file")
    print("=" * 50)
    print(f"File path: {output_file_path}")

    if os.path.exists(output_file_path):
        file_size = os.path.getsize(output_file_path)
        print(f"File size: {file_size / 1024:.2f} KB")
        return

    sys.exit("ERROR: TTS returned a path but the file does not exist.")


if __name__ == "__main__":
    main()
