import sys
import os

# Add the project root directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import streamlit as st
import pandas as pd
import plotly.express as px
import time
from src.storage.db import Database, PostModel
from sqlalchemy.orm import Session
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Sentiment Dashboard",
    page_icon="📊",
    layout="wide",
)

# Initialize DB
@st.cache_resource
def get_db():
    return Database()

db = get_db()

st.title("Social Media Sentiment Analysis Dashboard 🚀")

# Auto-refresh logic
if st.button("Refresh Now"):
    st.rerun()

# Data fetching
def load_data():
    session = db.Session()
    try:
        # Load more data for robust analysis
        posts = session.query(PostModel).order_by(PostModel.timestamp.desc()).limit(1000).all()
        data = [
            {
                "timestamp": p.timestamp,
                "text": p.text,
                "source": p.source,
                "sentiment": p.sentiment_label,
                "score": p.sentiment_score,
                "confidence": p.confidence
            }
            for p in posts
        ]
        return pd.DataFrame(data)
    finally:
        session.close()

df = load_data()

if df.empty:
    st.warning("No data found. Start the ingestion pipeline!")
else:
    # Sidebar Filters
    st.sidebar.header("Filters")
    sentiment_filter = st.sidebar.multiselect(
        "Sentiment", ["Positive", "Negative", "Neutral"], default=["Positive", "Negative", "Neutral"]
    )
    source_filter = st.sidebar.multiselect(
        "Source", df["source"].unique(), default=df["source"].unique()
    )
    
    # Filter Data
    df_filtered = df[
        (df["sentiment"].isin(sentiment_filter)) & 
        (df["source"].isin(source_filter))
    ]

    # Metrics Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Posts", len(df_filtered))
    
    if not df_filtered.empty:
        avg_score = df_filtered["score"].mean()
        c2.metric("Avg Sentiment Score", f"{avg_score:.2f}")
    else:
        c2.metric("Avg Sentiment Score", "0.00")
    
    pos_count = len(df_filtered[df_filtered['sentiment'] == 'Positive'])
    c3.metric("Positive Posts", pos_count)
    
    neg_count = len(df_filtered[df_filtered['sentiment'] == 'Negative'])
    c4.metric("Negative Posts", neg_count)

    # Charts Row 1
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sentiment Distribution")
        if not df_filtered.empty:
            fig_pie = px.pie(df_filtered, names="sentiment", title="Sentiment Breakdown", hole=0.4, 
                            color="sentiment", color_discrete_map={"Positive": "green", "Negative": "red", "Neutral": "gray"})
            st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.subheader("Sentiment Trend")
        if not df_filtered.empty:
            # Resample to minute intervals for trend
            df_trend = df_filtered.copy()
            df_trend['timestamp'] = pd.to_datetime(df_trend['timestamp'])
            df_trend = df_trend.set_index('timestamp').resample('1min')['score'].mean().reset_index()
            fig_line = px.line(df_trend, x='timestamp', y='score', title="Avg Sentiment Over Time")
            st.plotly_chart(fig_line, use_container_width=True)

    # Charts Row 2
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Source Breakdown")
        if not df_filtered.empty:
            # Group by source and sentiment
            df_source = df_filtered.groupby(['source', 'sentiment']).size().reset_index(name='count')
            fig_bar = px.bar(df_source, x='source', y='count', color='sentiment', 
                             title="Sentiment by Source",
                             color_discrete_map={"Positive": "green", "Negative": "red", "Neutral": "gray"})
            st.plotly_chart(fig_bar, use_container_width=True)

    with col4:
        st.subheader("Confidence Distribution")
        if not df_filtered.empty:
            fig_hist = px.histogram(df_filtered, x="confidence", nbins=20, title="Model Confidence Scores")
            st.plotly_chart(fig_hist, use_container_width=True)

    # Actionable Insights Panel
    st.subheader("⚡ Actionable Insights")
    insight_col1, insight_col2 = st.columns(2)
    
    with insight_col1:
        st.markdown("#### Sentiment Shifts (Last 10 mins)")
        if not df_filtered.empty:
            df_filtered['timestamp'] = pd.to_datetime(df_filtered['timestamp'])
            now = df_filtered['timestamp'].max()
            ten_mins_ago = now - pd.Timedelta(minutes=10)
            twenty_mins_ago = now - pd.Timedelta(minutes=20)
            
            recent = df_filtered[df_filtered['timestamp'] >= ten_mins_ago]
            previous = df_filtered[(df_filtered['timestamp'] < ten_mins_ago) & (df_filtered['timestamp'] >= twenty_mins_ago)]
            
            if not recent.empty and not previous.empty:
                recent_score = recent['score'].mean()
                prev_score = previous['score'].mean()
                diff = recent_score - prev_score
                
                if abs(diff) > 0.1:
                    direction = "increased" if diff > 0 else "dropped"
                    color = "green" if diff > 0 else "red"
                    st.markdown(f"⚠️ Sentiment has **{direction}** by {abs(diff):.2f} points in the last 10 minutes.")
                else:
                    st.info("Sentiment is stable.")
            else:
                st.info("Not enough data for trend analysis.")

    with insight_col2:
        st.markdown("#### Emerging Topics")
        # Simple frequency check on recent vs previous
        # (This is a simplified version of trending topic detection)
        if not df_filtered.empty:
            # Re-using the wordcloud logic's text preparation could be better, but doing a simple split here
            from collections import Counter
            
            def get_top_words(dataframe):
                all_text = " ".join(dataframe['text'].tolist()).lower()
                # Remove common stop words (very basic list)
                stops = set(['the', 'is', 'in', 'at', 'of', 'on', 'and', 'a', 'to', 'it', 'this', 'for', 'with', 'i', 'my'])
                words = [w for w in all_text.split() if w not in stops and len(w) > 3]
                return Counter(words)

            if 'recent' in locals() and not recent.empty:
                recent_counts = get_top_words(recent)
                top_recent = recent_counts.most_common(3)
                
                if top_recent:
                    st.write("Top terms in last 10 mins:")
                    for word, count in top_recent:
                        st.markdown(f"- **{word}** ({count} mentions)")

    # Word Cloud
    st.subheader("Word Cloud (Top Sentiment Keywords)")
    if not df_filtered.empty:
        text = " ".join(df_filtered['text'].tolist())
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)

    # Recent Posts
    st.subheader("Recent Live Feed")
    for _, row in df_filtered.head(10).iterrows():
        color = "green" if row['sentiment'] == "Positive" else "red" if row['sentiment'] == "Negative" else "gray"
        st.markdown(f"""
        **[{row['source']}]** {row['timestamp'].strftime('%H:%M:%S')} 
        :{color}[{row['sentiment']}] ({row['score']:.2f}) - Conf: {row['confidence']:.2f} 
        {row['text']}
        ---
        """)

    # Auto-rerun every 5 seconds (reduced frequency for performance with heavy models if running locally)
    time.sleep(5)
    st.rerun()
