from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from src.config import settings
from src.models import DigestEdition
from src.pipeline import run_pipeline
from src.storage.sqlite_store import SQLiteEditionStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

app = FastAPI(
    title="Automated News Gathering & Digest Pipeline",
    version="1.0.0",
    description="Collects tech/startup news, deduplicates stories, extracts structured summaries, and publishes digests.",
)


def get_store() -> SQLiteEditionStore:
    return SQLiteEditionStore(settings.database_path)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/editions/generate", response_model=DigestEdition)
async def generate_edition(
    use_mock_llm: bool = Query(default=False, description="Use deterministic mock LLM instead of live API"),
) -> DigestEdition:
    """Run the full pipeline and persist + return the newly generated draft edition."""
    store = get_store()
    return await run_pipeline(store=store, use_mock_llm=use_mock_llm)


@app.get("/editions/latest", response_model=DigestEdition)
def get_latest_edition() -> DigestEdition:
    """Retrieve the latest generated draft edition from SQLite."""
    edition = get_store().get_latest()
    if edition is None:
        raise HTTPException(status_code=404, detail="No editions generated yet. Call POST /editions/generate first.")
    return edition
