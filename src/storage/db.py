from sqlalchemy import create_engine, Column, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

Base = declarative_base()

class PostModel(Base):
    __tablename__ = 'posts'

    post_id = Column(String, primary_key=True)
    text = Column(Text)
    source = Column(String)
    timestamp = Column(DateTime)
    sentiment_label = Column(String)
    sentiment_score = Column(Float)
    confidence = Column(Float)

class Database:
    def __init__(self, db_url="sqlite:///sentiment.db"):
        self.engine = create_engine(db_url, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def save_post(self, post_data: dict):
        session = self.Session()
        try:
            post = PostModel(**post_data)
            session.merge(post) # merge handles upserts if PK exists
            session.commit()
        except Exception as e:
            session.rollback()
            print(f"Error saving post: {e}")
        finally:
            session.close()

    def get_recent_posts(self, limit=100):
        session = self.Session()
        try:
            posts = session.query(PostModel).order_by(PostModel.timestamp.desc()).limit(limit).all()
            return posts
        finally:
            session.close()

    def get_stats(self):
        session = self.Session()
        try:
            total = session.query(PostModel).count()
            return {"total_posts": total}
        finally:
            session.close()
