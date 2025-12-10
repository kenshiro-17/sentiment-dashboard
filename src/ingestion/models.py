from enum import Enum
from datetime import datetime, timezone
from typing import Dict, Optional, Any
from pydantic import BaseModel, Field

class SocialPlatform(str, Enum):
    TWITTER = "twitter"
    REDDIT = "reddit"
    MOCK = "mock"

class PostData(BaseModel):
    post_id: str
    text: str
    source: SocialPlatform
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)
    raw_data: Dict[str, Any] = Field(default_factory=dict)

class ProcessedPost(PostData):
    sentiment_label: str  # Positive, Negative, Neutral
    sentiment_score: float # -1.0 to 1.0 or 0.0 to 1.0
    confidence: float
