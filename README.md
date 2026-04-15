# 🎬 Fully Autonomous Viral Video System

A production-ready Python backend that automates the complete pipeline:  
**Trend Analysis → Scriptwriting → TTS Generation → Video Compositing → Publishing**

## 🏗️ Architecture

```
Tool MMO/
├── agents/                # CrewAI agents (TrendAnalyzer, ScriptWriter, Director)
├── media_engine/          # Audio generation (ElevenLabs) & video compositing (MoviePy)
├── publisher/             # Social media APIs (Meta Reels, TikTok)
├── assets/
│   ├── temp/             # Generated audio/video files
│   └── backgrounds/      # Background video library
├── logs/                 # Application logs
├── config.py             # Centralized configuration (from .env)
├── schemas.py            # Pydantic data models (contract between modules)
├── main.py              # APScheduler orchestration
├── requirements.txt      # Python dependencies
├── .env                 # Environment variables (DO NOT COMMIT)
└── .env.example         # Template for .env
```

## 🔧 Setup Instructions

### 1. Create Virtual Environment

```bash
python3.10 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and fill in:

- `OPENAI_API_KEY` — Your OpenAI API key
- `ELEVENLABS_API_KEY` & `ELEVENLABS_VOICE_ID` — ElevenLabs TTS credentials
- `META_PAGE_ACCESS_TOKEN` & `META_PAGE_ID` — Meta API credentials
- `TIKTOK_ACCESS_TOKEN` & `TIKTOK_BUSINESS_ACCOUNT_ID` — TikTok API credentials

### 4. Add Background Videos

Place `.mp4` files in `assets/backgrounds/`. These will be used as the video backdrop.

## 📊 Data Flow & Schemas

All modules communicate via Pydantic models defined in `schemas.py`:

1. **VideoScript** — Output from CrewAI Director agent
2. **AudioAsset** — Metadata for generated TTS audio
3. **VideoAsset** — Metadata for composed video
4. **PublishingResult** — Upload status to social platforms
5. **VideoProductionPipeline** — End-to-end tracking

## 🚀 Execution Plan

- **Step 1** ✅ — Project structure, requirements.txt, .env.example, schemas
- **Step 2** — CrewAI agents setup and JSON output validation
- **Step 3** — ElevenLabs TTS wrapper
- **Step 4** — MoviePy video rendering
- **Step 5** — Meta Reels API integration
- **Step 6** — APScheduler main orchestration

## 📝 Notes

- All external API calls must be wrapped in try-except with proper retry logic
- Type hints and docstrings are mandatory for all functions
- NO hardcoded credentials — use `.env` only
- Logging module is used throughout for debugging
