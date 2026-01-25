# Sentiment Analysis Dashboard

Real-time social media sentiment analysis with an interactive Streamlit dashboard.

## What it does

- Ingests social media posts (mock data generator, extensible to Twitter/Reddit)
- Analyzes sentiment using DistilBERT + VADER fallback
- Stores results in SQLite
- Live dashboard with trends, word clouds, and sentiment shift alerts

## Setup

### Requirements
- Python 3.9+

### Install
```bash
pip install -r requirements.txt
```

### Run

You need two terminals:

**Terminal 1 - Data pipeline:**
```bash
python -m src.main
```
First run downloads the model (~260MB).

**Terminal 2 - Dashboard:**
```bash
streamlit run src/dashboard/app.py
```

Open http://localhost:8501

### Docker

Or just use Docker:
```bash
docker-compose up --build
```

## Project Structure

```
src/
  ingestion/     # Data generation
  processing/    # Sentiment analysis (DistilBERT + VADER)
  storage/       # SQLite database
  dashboard/     # Streamlit UI
```

## How it works

1. Mock posts are generated async (or fetched from APIs)
2. Text is cleaned and fed to DistilBERT for classification
3. Low-confidence results fall back to VADER
4. Results stored with timestamp, displayed on dashboard

## Tests

```bash
python -m unittest tests/test_processing.py
```
