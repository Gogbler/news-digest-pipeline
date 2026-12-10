# Automated News Gathering & Digest Pipeline

An end-to-end Python pipeline (`FastAPI` + `Pydantic` + `httpx` + `feedparser` + `BeautifulSoup`) that collects tech/startup news from multiple RSS and HTML sources, deduplicates stories into clusters, extracts structured summaries using an LLM, verifies facts against source text, and publishes a ready-to-use digest (`edition.md` and `edition.json`).

## Features

- **Day 1 — Multi-Source Ingestion & Deduplication**:
  - Modular `RSSConnector` and `HTMLNewsConnector` (`src/ingestion/connectors.py`).
  - HTML noise stripping (`<nav>`, `<script>`, `<style>`, ad blocks) and URL normalization (`utm_*`, `ref`, `fbclid`, etc.) (`src/ingestion/text_cleaner.py`).
  - Story clustering using normalized URLs + title/snippet token & sequence similarity (`src/ingestion/deduplicator.py`).
- **Day 2 — AI Extraction, Categorization & Fact Grounding**:
  - Strict Pydantic structured output (`LLMExtractionResult`) for 4 sections: `fundraising`, `talent_moves`, `startups_hiring`, `company_spotlight` (plus `irrelevant` filtering).
  - Anti-hallucination grounding check (`src/extraction/grounding.py`) verifying entities, numbers, and investors appear in source text, flagging `needs_review: true` when ungrounded.
  - Recency + multi-source signal + confidence ranking (`src/extraction/ranker.py`).
- **Day 3 — Digest Builder, Publishing API & Tests**:
  - Compiles `edition.md` and `edition.json` (`src/digest/builder.py`).
  - Persists editions in SQLite (`src/storage/sqlite_store.py`).
  - Exposes `POST /editions/generate` and `GET /editions/latest` (`src/api.py`).

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows (or source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env
```

### Run the API Server

```bash
uvicorn src.api:app --reload
```

- `POST http://127.0.0.1:8000/editions/generate?use_mock_llm=true` (omit `use_mock_llm=true` when `OPENAI_API_KEY` is configured)
- `GET http://127.0.0.1:8000/editions/latest`

### Run Tests (No API Key Required)

```bash
pytest -v
```

## Project Structure

- `src/models.py` — Pydantic schemas for articles, clusters, extractions, and editions
- `src/ingestion/` — Connectors, HTML/URL cleaners, and deduplicator
- `src/extraction/` — LLM client (OpenAI-compatible + mock), grounding verifier, and ranker
- `src/digest/` — `edition.md` and `edition.json` builders
- `src/storage/` — SQLite persistence
- `src/pipeline.py` — End-to-end orchestrator & run stats
- `src/api.py` — FastAPI publishing endpoints
- `tests/` — Mocked unit & integration tests with RSS/HTML fixtures
- `examples/` — Sample generated `edition.md` and `edition.json`
