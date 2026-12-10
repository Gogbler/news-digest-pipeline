from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin

import feedparser
import httpx
from bs4 import BeautifulSoup

from src.ingestion.text_cleaner import clean_html_text, normalize_url
from src.models import RawArticle

logger = logging.getLogger(__name__)


def _parse_datetime(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        dt = parsedate_to_datetime(value)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


class BaseConnector(ABC):
    """Abstract base class for news source connectors."""

    def __init__(self, source_name: str, url: str, max_items: int = 15) -> None:
        self.source_name = source_name
        self.url = url
        self.max_items = max_items

    @abstractmethod
    async def fetch(self, client: httpx.AsyncClient) -> list[RawArticle]:
        """Fetch and parse articles from the source."""


class RSSConnector(BaseConnector):
    """Connector for RSS and Atom feeds."""

    async def fetch(self, client: httpx.AsyncClient) -> list[RawArticle]:
        resp = await client.get(self.url, timeout=15.0, follow_redirects=True)
        resp.raise_for_status()
        return self.parse_feed(resp.text)

    def parse_feed(self, feed_xml: str) -> list[RawArticle]:
        parsed = feedparser.parse(feed_xml)
        articles: list[RawArticle] = []
        for entry in parsed.entries[: self.max_items]:
            title = clean_html_text(entry.get("title", ""))
            link = normalize_url(entry.get("link", ""))
            if not title or not link:
                continue

            raw_body = ""
            if entry.get("content"):
                raw_body = entry.content[0].get("value", "")
            elif entry.get("summary"):
                raw_body = entry.get("summary", "")
            elif entry.get("description"):
                raw_body = entry.get("description", "")

            clean_text = clean_html_text(raw_body) or title
            published_raw = entry.get("published") or entry.get("updated")
            articles.append(
                RawArticle(
                    title=title,
                    url=link,
                    published_at=_parse_datetime(published_raw),
                    source_name=self.source_name,
                    clean_text=clean_text,
                )
            )
        return articles


class HTMLNewsConnector(BaseConnector):
    """Configurable connector for HTML news/blog/jobs listing pages."""

    def __init__(
        self,
        source_name: str,
        url: str,
        item_selector: str = "article",
        title_selector: str = "h2, h3, a",
        link_selector: str = "a",
        summary_selector: str | None = "p",
        max_items: int = 15,
    ) -> None:
        super().__init__(source_name=source_name, url=url, max_items=max_items)
        self.item_selector = item_selector
        self.title_selector = title_selector
        self.link_selector = link_selector
        self.summary_selector = summary_selector

    async def fetch(self, client: httpx.AsyncClient) -> list[RawArticle]:
        resp = await client.get(self.url, timeout=15.0, follow_redirects=True)
        resp.raise_for_status()
        return self.parse_html(resp.text)

    def parse_html(self, html: str) -> list[RawArticle]:
        soup = BeautifulSoup(html, "html.parser")
        articles: list[RawArticle] = []
        for item in soup.select(self.item_selector)[: self.max_items]:
            title_el = item.select_one(self.title_selector)
            link_el = item.select_one(self.link_selector)
            if not title_el or not link_el or not link_el.get("href"):
                continue

            title = clean_html_text(title_el.get_text())
            href = urljoin(self.url, str(link_el["href"]))
            url = normalize_url(href)
            if not title or not url:
                continue

            summary_text = ""
            if self.summary_selector:
                summary_el = item.select_one(self.summary_selector)
                if summary_el:
                    summary_text = clean_html_text(summary_el.get_text())

            clean_text = summary_text or clean_html_text(str(item)) or title
            articles.append(
                RawArticle(
                    title=title,
                    url=url,
                    published_at=datetime.now(timezone.utc),
                    source_name=self.source_name,
                    clean_text=clean_text,
                )
            )
        return articles


def default_connectors(max_items: int = 15) -> list[BaseConnector]:
    """Default 3+ sources: 2 RSS feeds + 1 HTML news page."""
    return [
        RSSConnector(
            source_name="TechCrunch Startups",
            url="https://techcrunch.com/category/startups/feed/",
            max_items=max_items,
        ),
        RSSConnector(
            source_name="Crunchbase News",
            url="https://news.crunchbase.com/feed/",
            max_items=max_items,
        ),
        HTMLNewsConnector(
            source_name="Hacker News",
            url="https://news.ycombinator.com/news",
            item_selector="tr.athing",
            title_selector="span.titleline > a",
            link_selector="span.titleline > a",
            summary_selector=None,
            max_items=max_items,
        ),
    ]


async def fetch_all_sources(connectors: list[BaseConnector]) -> list[RawArticle]:
    """Fetch articles from all configured connectors, isolating per-source failures."""
    all_articles: list[RawArticle] = []
    headers = {"User-Agent": "NewsDigestPipeline/1.0 (+https://example.com)"}
    async with httpx.AsyncClient(headers=headers) as client:
        for connector in connectors:
            try:
                items = await connector.fetch(client)
                logger.info("Fetched %d items from %s", len(items), connector.source_name)
                all_articles.extend(items)
            except Exception as exc:
                logger.warning("Failed to fetch from %s: %s", connector.source_name, exc)
    return all_articles
