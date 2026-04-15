"""
Centralized configuration management using python-dotenv.
All environment variables and settings are loaded here.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)


class Config:
    """Application configuration from environment variables."""

    # Core Settings
    ENV = os.getenv("ENV", "development")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # OpenAI API
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        raise ValueError("❌ OPENAI_API_KEY not found in .env file")

    # ElevenLabs TTS
    ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
    ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID")
    ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"
    ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"

    if not ELEVENLABS_API_KEY or not ELEVENLABS_VOICE_ID:
        raise ValueError("❌ ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID must be set in .env")

    # Meta API (Facebook Reels)
    META_PAGE_ACCESS_TOKEN = os.getenv("META_PAGE_ACCESS_TOKEN")
    META_PAGE_ID = os.getenv("META_PAGE_ID")
    META_GRAPH_API_VERSION = "v19.0"
    META_GRAPH_API_BASE_URL = f"https://graph.instagram.com/{META_GRAPH_API_VERSION}"

    if not META_PAGE_ACCESS_TOKEN or not META_PAGE_ID:
        raise ValueError("❌ META_PAGE_ACCESS_TOKEN and META_PAGE_ID must be set in .env")

    # TikTok API
    TIKTOK_ACCESS_TOKEN = os.getenv("TIKTOK_ACCESS_TOKEN")
    TIKTOK_BUSINESS_ACCOUNT_ID = os.getenv("TIKTOK_BUSINESS_ACCOUNT_ID")
    TIKTOK_BASE_URL = "https://open.tiktok.com/oauth/api"

    if not TIKTOK_ACCESS_TOKEN or not TIKTOK_BUSINESS_ACCOUNT_ID:
        raise ValueError("❌ TIKTOK_ACCESS_TOKEN and TIKTOK_BUSINESS_ACCOUNT_ID must be set in .env")

    # File Paths
    PROJECT_ROOT = Path(__file__).parent
    ASSETS_DIR = PROJECT_ROOT / "assets"
    TEMP_DIR = ASSETS_DIR / "temp"
    BACKGROUNDS_DIR = ASSETS_DIR / "backgrounds"
    LOGS_DIR = PROJECT_ROOT / "logs"

    # Create directories if they don't exist
    for directory in [ASSETS_DIR, TEMP_DIR, BACKGROUNDS_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Logging Configuration
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_FILE = LOGS_DIR / "app.log"

    # Video Settings
    VIDEO_FPS = 30
    VIDEO_CODEC = "libx264"
    VIDEO_AUDIO_CODEC = "aac"
    VIDEO_THREADS = 4
    VIDEO_PRESET = "ultrafast"  # Use 'medium' for production
    VIDEO_RESOLUTION = (1080, 1920)  # Width x Height (vertical for Reels/TikTok)

    # Audio Settings
    AUDIO_SAMPLE_RATE = 22050
    AUDIO_FORMAT = "mp3"

    # API Retry Settings
    MAX_RETRIES = 3
    RETRY_BACKOFF_FACTOR = 2
    RETRY_ON_STATUS_CODES = [429, 500, 502, 503, 504]

    # Scheduler Settings
    SCHEDULER_TIMEZONE = "UTC"
    SCHEDULER_JOB_DEFAULTS = {"coalesce": True, "max_instances": 1}


def setup_logging() -> logging.Logger:
    """
    Configure logging for the application.

    Returns:
        logging.Logger: Configured logger instance
    """
    logging.basicConfig(
        level=getattr(logging, Config.LOG_LEVEL),
        format=Config.LOG_FORMAT,
        handlers=[
            logging.FileHandler(Config.LOG_FILE),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


# Initialize logger
logger = setup_logging()
logger.info(f"✅ Configuration loaded (ENV: {Config.ENV})")
