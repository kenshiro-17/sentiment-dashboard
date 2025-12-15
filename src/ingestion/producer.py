import asyncio
import random
import uuid
from datetime import datetime, timezone
from typing import AsyncGenerator
from src.ingestion.models import PostData, SocialPlatform

MOCK_TEXTS = [
    "I love this new feature! It's amazing.",
    "This update is terrible, everything is broken.",
    "Just a normal day, nothing special.",
    "Bitcoin is going to the moon! 🚀",
    "Why is the service so slow today? #fail",
    "Great customer support, thanks!",
    "I'm neutral about this change.",
    "The UI looks decent but UX is bad.",
    "Python is the best language ever.",
    "I hate getting up early on Mondays."
]

class MockProducer:
    def __init__(self, rate_limit: int = 10):
        self.rate_limit = rate_limit  # Posts per second

    async def produce_posts(self) -> AsyncGenerator[PostData, None]:
        while True:
            post = self._generate_post()
            yield post
            await asyncio.sleep(1.0 / self.rate_limit)

    def _generate_post(self) -> PostData:
        return PostData(
            post_id=str(uuid.uuid4()),
            text=random.choice(MOCK_TEXTS),
            source=SocialPlatform.MOCK,
            timestamp=datetime.now(timezone.utc),
            metadata={"author": f"user_{random.randint(1000, 9999)}"},
            raw_data={}
        )

async def main():
    producer = MockProducer(rate_limit=2)
    async for post in producer.produce_posts():
        print(f"Generated: {post.text} ({post.post_id})")

if __name__ == "__main__":
    asyncio.run(main())
