from __future__ import annotations

from datetime import datetime, timezone

from src.models import DigestItem, LLMExtractionResult, StoryCluster


def score_item(
    cluster: StoryCluster,
    extraction: LLMExtractionResult,
    needs_review: bool,
    now: datetime | None = None,
) -> float:
    """Rank items by recency, multi-source signal, and extraction confidence."""
    ref_now = now or datetime.now(timezone.utc)
    pub = cluster.published_at if cluster.published_at.tzinfo else cluster.published_at.replace(tzinfo=timezone.utc)
    age_hours = max(0.0, (ref_now - pub).total_seconds() / 3600.0)

    recency_score = max(0.0, 1.0 - (age_hours / 168.0))  # 1-week decay window
    multi_source_bonus = min(0.5, 0.15 * (len(cluster.source_urls) - 1))
    confidence_score = extraction.confidence
    review_penalty = -0.25 if needs_review else 0.0

    return round(recency_score + multi_source_bonus + confidence_score + review_penalty, 4)


def rank_items(items: list[DigestItem]) -> list[DigestItem]:
    """Sort digest items descending by score, then recency."""
    return sorted(items, key=lambda x: (x.score, x.published_at), reverse=True)
