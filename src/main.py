import asyncio
import logging
from logging.handlers import RotatingFileHandler
import os
from src.ingestion.producer import MockProducer
from src.processing.cleaner import clean_text
from src.processing.sentiment import SentimentAnalyzer
from src.storage.db import Database

# Create logs directory
os.makedirs("logs", exist_ok=True)

# Configure logging
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
log_file = "logs/pipeline.log"
handler = RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=5)
handler.setFormatter(log_formatter)

logger = logging.getLogger("Pipeline")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
# Add console handler as well
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)
logger.addHandler(console_handler)

async def process_queue(queue: asyncio.Queue, db: Database, analyzer: SentimentAnalyzer):
    while True:
        post = await queue.get()
        try:
            # 1. Clean
            cleaned_text = clean_text(post.text)
            
            # 2. Analyze
            label, score, confidence = analyzer.analyze(cleaned_text)
            
            # 3. Save
            post_data = {
                "post_id": post.post_id,
                "text": post.text, 
                "source": post.source.value,
                "timestamp": post.timestamp,
                "sentiment_label": label,
                "sentiment_score": score,
                "confidence": confidence
            }
            db.save_post(post_data)
            
            if queue.qsize() % 10 == 0:
                logger.info(f"Processed post: {post.post_id} -> {label} ({score:.4f})")
                
        except Exception as e:
            logger.error(f"Error processing post {post.post_id}: {e}", exc_info=True)
        finally:
            queue.task_done()

async def main():
    # Initialize components
    db = Database()
    logger.info("Initializing Sentiment Analyzer (this may take a moment to load models)...")
    analyzer = SentimentAnalyzer(use_transformer=True)
    producer = MockProducer(rate_limit=2) # Slowed down for local demo with heavy model
    queue = asyncio.Queue()

    logger.info("Starting pipeline...")

    # Start producer task
    async def produce():
        async for post in producer.produce_posts():
            await queue.put(post)
    
    producer_task = asyncio.create_task(produce())
    
    # Start consumer tasks (workers)
    # Reduced workers to 1 to avoid memory pressure with Transformer on local machine
    consumers = [asyncio.create_task(process_queue(queue, db, analyzer)) for _ in range(1)]

    # Keep running
    await asyncio.gather(producer_task, *consumers)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Pipeline stopped.")
