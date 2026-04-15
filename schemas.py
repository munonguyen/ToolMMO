"""
Data schemas for the Viral Video System.
All AI agents and modules communicate using these Pydantic models.
"""

from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field, validator


class VideoScript(BaseModel):
    """
    Output schema from the ScriptWriter agent.
    Represents the structured script with metadata.
    """
    topic: str = Field(..., description="The core trend or topic")
    title: str = Field(..., description="Catchy, engaging title for the post")
    voiceover_text: str = Field(
        ..., 
        description="The exact script to be spoken (45-60s), optimized for TTS with proper punctuation"
    )
    visual_cues: str = Field(
        ...,
        description="Detailed instructions for background video mood/style (e.g., 'fast-paced, energetic, neon colors')"
    )
    hashtags: List[str] = Field(
        default_factory=list,
        description="List of relevant hashtags (e.g., ['#trending', '#viral'])"
    )
    estimated_duration_seconds: int = Field(
        default=60,
        description="Estimated duration of the video in seconds"
    )

    @validator("voiceover_text")
    def validate_voiceover_length(cls, v: str) -> str:
        """Ensure voiceover is reasonable length for TTS."""
        words = len(v.split())
        if words < 50:
            raise ValueError("Voiceover should be at least 50 words (roughly 30 seconds of speech)")
        if words > 300:
            raise ValueError("Voiceover should not exceed 300 words (roughly 2 minutes of speech)")
        return v

    @validator("hashtags", pre=True)
    def validate_hashtags(cls, v: List[str]) -> List[str]:
        """Ensure hashtags are properly formatted."""
        if not v:
            return []
        return [tag if tag.startswith("#") else f"#{tag}" for tag in v]

    class Config:
        json_schema_extra = {
            "example": {
                "topic": "AI breakthroughs in healthcare",
                "title": "The Future of Medicine is Here",
                "voiceover_text": "Artificial intelligence is revolutionizing healthcare... (continues with 45-60 second script)",
                "visual_cues": "Fast-paced footage of hospital technology, data visualization, bright blues and greens",
                "hashtags": ["#AI", "#Healthcare", "#FutureOfMedicine"],
                "estimated_duration_seconds": 60
            }
        }


class AudioAsset(BaseModel):
    """
    Metadata for generated audio assets.
    """
    file_path: str = Field(..., description="Absolute path to the audio file")
    duration_seconds: float = Field(..., description="Duration of the audio in seconds")
    sample_rate: int = Field(default=22050, description="Sample rate in Hz")
    voice_id: str = Field(..., description="ElevenLabs voice ID used for generation")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "file_path": "/Users/munonguyen/Tool MMO/assets/temp/audio_20240415_143532.mp3",
                "duration_seconds": 58.5,
                "sample_rate": 22050,
                "voice_id": "21m00Tcm4TlvDq8ikWAM"
            }
        }


class VideoAsset(BaseModel):
    """
    Metadata for generated video assets.
    """
    file_path: str = Field(..., description="Absolute path to the video file")
    duration_seconds: float = Field(..., description="Duration of the video in seconds")
    resolution: str = Field(default="1080x1920", description="Video resolution (WxH)")
    fps: int = Field(default=30, description="Frames per second")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "file_path": "/Users/munonguyen/Tool MMO/assets/temp/video_20240415_143532.mp4",
                "duration_seconds": 60.0,
                "resolution": "1080x1920",
                "fps": 30
            }
        }


class PublishingResult(BaseModel):
    """
    Result of attempting to publish a video to a social platform.
    """
    platform: str = Field(..., description="Social media platform (e.g., 'meta', 'tiktok')")
    success: bool = Field(..., description="Whether the upload was successful")
    post_id: Optional[str] = Field(default=None, description="Platform's post/video ID if successful")
    error_message: Optional[str] = Field(default=None, description="Error details if failed")
    published_at: Optional[datetime] = Field(default=None)

    class Config:
        json_schema_extra = {
            "example": {
                "platform": "meta",
                "success": True,
                "post_id": "123456789_987654321",
                "error_message": None,
                "published_at": "2024-04-15T14:35:32Z"
            }
        }


class VideoProductionPipeline(BaseModel):
    """
    Complete record of a video's journey through the pipeline.
    """
    script: VideoScript
    audio: Optional[AudioAsset] = None
    video: Optional[VideoAsset] = None
    publishing_results: List[PublishingResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    status: str = Field(
        default="script_generated",
        description="Current stage: script_generated -> audio_generated -> video_generated -> publishing -> completed"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "script": {...},
                "audio": {...},
                "video": {...},
                "publishing_results": [...],
                "status": "publishing"
            }
        }
