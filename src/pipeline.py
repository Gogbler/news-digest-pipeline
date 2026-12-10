from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.config import settings
from src.digest.builder import write_edition_files
from src.extraction.grounding import verify_grounding
from src.extraction.llm_client import BaseLLMClient, MockLLMClient, OpenAICompatibleLLMClient
from src.extraction.ranker import rank_items, score_item
from src.ingestion.connectors import BaseConnector, default_connectors, fetch_all_sources
from src.ingestion.deduplicator import deduplicate_articles
from src.models import (
    DigestEdition,
    DigestItem,
    RawArticle,
    RunStats,
    SectionType,
)
from src.storage.sqlite_store import SQLiteEditionStore

logger = logging.getLogger(__name__)

# Approximate blended cost per 1M tokens for gpt-4o-mini-class models
COST_PER_1M_TOKENS_USD = 0.30


def get_llm_client(use_mock: bool = False) -> BaseLLMClient:
    if use_mock or not settings.openai_api_key:
        if not use_mock:
            logger.info("OPENAI_API_KEY not set; falling back to MockLLMClient.")
        return MockLLMClient()
    return OpenAICompatibleLLMClient(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.llm_model,
    )


async def run_pipeline(
    connectors: list[BaseConnector] | None = None,
    llm_client: BaseLLMClient | None = None,
    store: SQLiteEditionStore | None = None,
    output_dir: str | Path | None = None,
    similarity_threshold: float | None = None,
    pre_fetched_articles: list[RawArticle] | None = None,
    use_mock_llm: bool = False,
) -> DigestEdition:
    """Execute the full ingestion -> deduplication -> extraction -> grounding -> digest pipeline."""
    articles = (
        pre_fetched_articles
        if pre_fetched_articles is not None
        else await fetch_all_sources(connectors or default_connectors(settings.max_items_per_source))
    )

    threshold = similarity_threshold if similarity_threshold is not None else settings.dedup_similarity_threshold
    clusters = deduplicate_articles(articles, similarity_threshold=threshold)

    client = llm_client or get_llm_client(use_mock=use_mock_llm)
    total_tokens = 0
    filtered_out = 0
    digest_items: list[DigestItem] = []

    for cluster in clusters:
        try:
            extraction, tokens = await client.extract(cluster)
            total_tokens += tokens
        except Exception as exc:
            logger.warning("Extraction failed for cluster %s: %s", cluster.cluster_id, exc)
            filtered_out += 1
            continue

        if extraction.section == SectionType.IRRELEVANT:
            filtered_out += 1
            continue

        section_payload = {
            SectionType.FUNDRAISING: extraction.fundraising,
            SectionType.TALENT_MOVES: extraction.talent_moves,
            SectionType.STARTUPS_HIRING: extraction.startups_hiring,
            SectionType.COMPANY_SPOTLIGHT: extraction.company_spotlight,
        }.get(extraction.section)

        if section_payload is None:
            filtered_out += 1
            continue

        needs_review, grounding_notes = verify_grounding(cluster, extraction)
        item_score = score_item(cluster, extraction, needs_review)

        digest_items.append(
            DigestItem(
                cluster_id=cluster.cluster_id,
                section=extraction.section,
                title=cluster.canonical_title,
                published_at=cluster.published_at,
                source_urls=cluster.source_urls,
                source_names=cluster.source_names,
                needs_review=needs_review,
                grounding_notes=grounding_notes,
                score=item_score,
                data=section_payload,
            )
        )

    ranked = rank_items(digest_items)
    stats = RunStats(
        items_fetched=len(articles),
        clusters_created=len(clusters),
        duplicates_merged=max(0, len(articles) - len(clusters)),
        items_filtered_out=filtered_out,
        items_published=len(ranked),
        items_needing_review=sum(1 for i in ranked if i.needs_review),
        llm_tokens_used=total_tokens,
        llm_cost_estimate_usd=round((total_tokens / 1_000_000) * COST_PER_1M_TOKENS_USD, 6),
    )

    edition = DigestEdition(
        edition_id=f"ed-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}",
        generated_at=datetime.now(timezone.utc),
        stats=stats,
        fundraising=[i for i in ranked if i.section == SectionType.FUNDRAISING],
        talent_moves=[i for i in ranked if i.section == SectionType.TALENT_MOVES],
        startups_hiring=[i for i in ranked if i.section == SectionType.STARTUPS_HIRING],
        company_spotlight=[i for i in ranked if i.section == SectionType.COMPANY_SPOTLIGHT],
    )

    active_store = store or SQLiteEditionStore(settings.database_path)
    active_store.save(edition)
    write_edition_files(edition, output_dir or settings.output_dir)

    logger.info(
        "Run complete: fetched=%d, merged=%d, published=%d, tokens=%d ($%.6f)",
        stats.items_fetched,
        stats.duplicates_merged,
        stats.items_published,
        stats.llm_tokens_used,
        stats.llm_cost_estimate_usd,
    )
    return edition
