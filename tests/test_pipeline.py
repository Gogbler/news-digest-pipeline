from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.digest.builder import build_json, build_markdown
from src.extraction.grounding import verify_grounding
from src.extraction.llm_client import MockLLMClient
from src.ingestion.connectors import HTMLNewsConnector, RSSConnector
from src.ingestion.deduplicator import deduplicate_articles
from src.ingestion.text_cleaner import clean_html_text, normalize_url
from src.models import (
    FundraisingData,
    LLMExtractionResult,
    RawArticle,
    SectionType,
    StoryCluster,
)
from src.pipeline import run_pipeline
from src.storage.sqlite_store import SQLiteEditionStore

FIXTURES = Path(__file__).parent / "fixtures"


def test_normalize_url_and_clean_html() -> None:
    url = "https://www.Example.com/news/post/?utm_source=twitter&utm_medium=social&id=42#top"
    assert normalize_url(url) == "https://example.com/news/post?id=42"

    html = "<nav>Menu</nav><div class='ad-box'>Ad</div><p>Hello <b>World</b>!</p><script>x=1</script>"
    cleaned = clean_html_text(html)
    assert "Hello World" in cleaned
    assert "Menu" not in cleaned
    assert "Ad" not in cleaned
    assert "x=1" not in cleaned


def test_connectors_and_deduplication() -> None:
    rss = RSSConnector("TechStartups", "https://techstartups.example.com/feed")
    rss_articles = rss.parse_feed((FIXTURES / "sample_rss.xml").read_text(encoding="utf-8"))
    assert len(rss_articles) == 3

    html_conn = HTMLNewsConnector("NewsSite", "https://news.example.com")
    html_articles = html_conn.parse_html((FIXTURES / "sample_html.html").read_text(encoding="utf-8"))
    assert len(html_articles) == 3

    clusters = deduplicate_articles(rss_articles + html_articles, similarity_threshold=0.5)
    # AcmeAI appears in both RSS and HTML -> merged into 1 cluster
    assert len(clusters) == 5
    acme_cluster = next(c for c in clusters if "AcmeAI" in c.canonical_title)
    assert len(acme_cluster.source_urls) == 2


def test_grounding_flags_hallucinated_numbers_and_entities() -> None:
    article = RawArticle(
        title="AcmeAI raises $15M Series A",
        url="https://example.com/acme",
        published_at=datetime.now(timezone.utc),
        source_name="Test",
        clean_text="AcmeAI raised $15M in Series A funding.",
    )
    cluster = StoryCluster(
        cluster_id="c1",
        canonical_title=article.title,
        published_at=article.published_at,
        source_urls=[article.url],
        source_names=[article.source_name],
        articles=[article],
    )
    hallucinated = LLMExtractionResult(
        section=SectionType.FUNDRAISING,
        confidence=0.9,
        fundraising=FundraisingData(
            company="FakeCorp",
            round="Series B",
            amount="$99M",
            investors=["GhostVC"],
            summary="FakeCorp raised $99M.",
        ),
    )
    needs_review, notes = verify_grounding(cluster, hallucinated)
    assert needs_review is True
    assert len(notes) >= 3


def test_end_to_end_pipeline_with_mocks(tmp_path: Path) -> None:
    import asyncio
    rss = RSSConnector("TechStartups", "https://techstartups.example.com/feed")
    html_conn = HTMLNewsConnector("NewsSite", "https://news.example.com")
    articles = rss.parse_feed((FIXTURES / "sample_rss.xml").read_text(encoding="utf-8")) + html_conn.parse_html(
        (FIXTURES / "sample_html.html").read_text(encoding="utf-8")
    )

    store = SQLiteEditionStore(tmp_path / "test.db")
    edition = asyncio.run(
        run_pipeline(
            llm_client=MockLLMClient(),
            store=store,
            output_dir=tmp_path / "out",
            pre_fetched_articles=articles,
            similarity_threshold=0.5,
        )
    )

    assert edition.stats.items_fetched == 6
    assert edition.stats.duplicates_merged == 1
    assert edition.stats.items_filtered_out == 1  # pasta recipe dropped
    assert edition.stats.items_published == 4
    assert len(edition.fundraising) == 1
    assert len(edition.talent_moves) == 1
    assert len(edition.startups_hiring) == 1
    assert len(edition.company_spotlight) == 1

    md = build_markdown(edition)
    js = build_json(edition)
    assert "AcmeAI" in md
    assert '"edition_id"' in js
    assert store.get_latest() is not None


def test_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src import api, config

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "api.db"))
    monkeypatch.setattr(config.settings, "output_dir", str(tmp_path / "api_out"))

    async def fake_fetch(*args, **kwargs):
        rss = RSSConnector("TechStartups", "https://techstartups.example.com/feed")
        return rss.parse_feed((FIXTURES / "sample_rss.xml").read_text(encoding="utf-8"))

    monkeypatch.setattr("src.pipeline.fetch_all_sources", fake_fetch)

    client = TestClient(app)
    resp_404 = client.get("/editions/latest")
    assert resp_404.status_code == 404

    resp_gen = client.post("/editions/generate?use_mock_llm=true")
    assert resp_gen.status_code == 200
    data = resp_gen.json()
    assert data["stats"]["items_published"] == 2

    resp_latest = client.get("/editions/latest")
    assert resp_latest.status_code == 200
    assert resp_latest.json()["edition_id"] == data["edition_id"]
