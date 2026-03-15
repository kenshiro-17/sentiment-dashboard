# Sentiment Analysis Dashboard

Real-time sentiment analysis pipeline with a Streamlit dashboard, SQLite persistence, and a hybrid model strategy that uses DistilBERT first and falls back to VADER when needed.

This project is useful as a compact end-to-end NLP demo: ingestion, model inference, storage, dashboarding, and tests all live in one repo.

## Core Features

- Mock social-post ingestion pipeline
- DistilBERT-based sentiment classification
- VADER fallback for lower-confidence or failed transformer runs
- SQLite storage for historical sentiment results
- Streamlit dashboard for trends and live inspection
- Docker support for running the pipeline and dashboard together

## Tech Stack

- Python 3.9+
- Streamlit
- Hugging Face Transformers
- NLTK VADER
- SQLite
- Docker Compose

## Repository Layout

```text
src/
  ingestion/       # Mock producers and input models
  processing/      # Transformer + VADER sentiment logic
  storage/         # SQLite persistence
  dashboard/       # Streamlit UI
  main.py          # Pipeline entrypoint
tests/             # Processing tests
Dockerfile
docker-compose.yml
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/kenshiro-17/sentiment-dashboard.git
cd sentiment-dashboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the pipeline

In one terminal:

```bash
python -m src.main
```

This starts the mock ingestion and sentiment-processing loop.

### 4. Run the dashboard

In another terminal:

```bash
streamlit run src/dashboard/app.py
```

Open:

- `http://localhost:8501`

## How It Works

1. Mock posts are generated asynchronously
2. Text is sent to the transformer classifier
3. If the transformer is unavailable or confidence is too low, the code falls back to VADER
4. Results are stored in SQLite with timestamps
5. Streamlit visualizes the stored results

## Docker

If you want the pipeline and dashboard together:

```bash
docker compose up --build
```

The compose file starts:

- the processing service
- the Streamlit dashboard service

## Verification

Run the tests:

```bash
python -m unittest tests/test_processing.py
```

Manual checks:

- confirm new rows appear in the database over time
- verify the dashboard updates when the pipeline runs
- confirm the dashboard loads without model-startup crashes

## Why This Repo Is Useful

This is a good compact reference for:

- transformer-plus-fallback design
- lightweight persistence
- dashboard-backed ML demos
- containerizing a small analytics pipeline

## Troubleshooting

### Model download is slow on first run

That is expected. The transformer model is downloaded the first time the pipeline starts.

### Dashboard opens but no data appears

Make sure `python -m src.main` is still running and writing records into the SQLite database.

### Transformer load fails

The repo already falls back to VADER, so the app should still keep working, though with simpler sentiment behavior.

## License

Add the project license here if you want downstream reuse terms to be explicit.
