from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher

from src.ingestion.text_cleaner import normalize_url
from src.models import RawArticle, StoryCluster

STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "in", "on", "of", "with", "by",
    "at", "from", "as", "is", "are", "was", "were", "be", "its", "new", "after",
    "raises", "announces", "launches", "joins", "hires",
}


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _similarity_score(a: RawArticle, b: RawArticle) -> float:
    """Compute similarity between two articles using title + text token overlap and sequence ratio."""
    title_seq = SequenceMatcher(None, a.title.lower(), b.title.lower()).ratio()

    tokens_a = _tokenize(a.title)
    tokens_b = _tokenize(b.title)
    if tokens_a and tokens_b:
        title_jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    else:
        title_jaccard = 0.0

    # Also check snippet overlap for cases where headlines are phrased differently
    body_a = _tokenize(a.clean_text[:300])
    body_b = _tokenize(b.clean_text[:300])
    body_jaccard = (len(body_a & body_b) / len(body_a | body_b)) if (body_a and body_b) else 0.0

    return max(title_seq, 0.7 * title_jaccard + 0.3 * body_jaccard)


def deduplicate_articles(
    articles: list[RawArticle],
    similarity_threshold: float = 0.55,
) -> list[StoryCluster]:
    """Deduplicate by normalized URL first, then cluster similar stories."""
    seen_urls: dict[str, RawArticle] = {}
    unique_articles: list[RawArticle] = []

    for article in articles:
        norm_url = normalize_url(article.url)
        if norm_url in seen_urls:
            continue
        seen_urls[norm_url] = article
        unique_articles.append(article.model_copy(update={"url": norm_url}))

    clusters: list[list[RawArticle]] = []
    for article in unique_articles:
        placed = False
        for group in clusters:
            representative = group[0]
            if _similarity_score(representative, article) >= similarity_threshold:
                group.append(article)
                placed = True
                break
        if not placed:
            clusters.append([article])

    story_clusters: list[StoryCluster] = []
    for group in clusters:
        # Pick the article with the richest clean_text as canonical
        canonical = max(group, key=lambda x: len(x.clean_text))
        latest_dt = max(a.published_at for a in group)
        source_urls = list(dict.fromkeys(a.url for a in group))
        source_names = list(dict.fromkeys(a.source_name for a in group))
        cluster_id = hashlib.sha256(canonical.url.encode("utf-8")).hexdigest()[:12]

        story_clusters.append(
            StoryCluster(
                cluster_id=cluster_id,
                canonical_title=canonical.title,
                published_at=latest_dt,
                source_urls=source_urls,
                source_names=source_names,
                articles=group,
            )
        )
    return story_clusters
