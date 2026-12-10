from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

import httpx

from src.models import (
    CompanySpotlightData,
    FundraisingData,
    LLMExtractionResult,
    SectionType,
    StartupsHiringData,
    StoryCluster,
    TalentMoveData,
)

SYSTEM_PROMPT = """You are an expert tech & startup news analyst.
Given a story cluster (one or more articles about the same event), classify it into ONE of:
- fundraising: startup/company raising capital (extract company, round, amount, investors, summary)
- talent_moves: executive/leadership/notable talent hire or departure (extract person, previous_role, new_role, summary)
- startups_hiring: startup actively hiring or announcing open roles (extract company, stage, notable_roles, apply_or_source_url)
- company_spotlight: rich product/company launch or deep-dive (extract company, what_they_do, why_it_matters)
- irrelevant: off-topic, consumer gadget review, or non-startup/tech-ecosystem noise

Rules:
1. Only extract facts explicitly stated in the provided text. Do NOT invent numbers, investors, or roles.
2. If a field is not mentioned, use "Undisclosed" (or empty list for lists).
3. Return valid JSON matching the exact schema."""


class BaseLLMClient(ABC):
    @abstractmethod
    async def extract(self, cluster: StoryCluster) -> tuple[LLMExtractionResult, int]:
        """Extract structured data from a story cluster. Returns (result, tokens_used)."""


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Calls any OpenAI-compatible /chat/completions endpoint with strict JSON output."""

    def __init__(self, api_key: str, base_url: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def extract(self, cluster: StoryCluster) -> tuple[LLMExtractionResult, int]:
        schema = LLMExtractionResult.model_json_schema()
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Title: {cluster.canonical_title}\n"
                        f"Source URLs: {', '.join(cluster.source_urls)}\n\n"
                        f"Articles:\n{cluster.combined_text[:6000]}"
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "news_extraction", "schema": schema},
            },
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        tokens = int(data.get("usage", {}).get("total_tokens", 0))
        parsed = LLMExtractionResult.model_validate(json.loads(content))
        return parsed, tokens


class MockLLMClient(BaseLLMClient):
    """Deterministic offline mock for unit tests and local demos without API keys."""

    async def extract(self, cluster: StoryCluster) -> tuple[LLMExtractionResult, int]:
        text = f"{cluster.canonical_title} {cluster.combined_text}"
        lower = text.lower()
        tokens = max(120, len(text.split()) * 2)

        if any(k in lower for k in ("raised", "raises", "funding", "series a", "series b", "seed round")):
            amount_match = re.search(r"\$\d+(?:\.\d+)?\s?(?:[MBK]|million|billion)", text, re.I)
            round_match = re.search(r"(Pre-Seed|Seed|Series [A-F])", text, re.I)
            company = cluster.canonical_title.split()[0].strip(",.:")
            return (
                LLMExtractionResult(
                    section=SectionType.FUNDRAISING,
                    confidence=0.9,
                    relevance_reason="Funding announcement",
                    fundraising=FundraisingData(
                        company=company,
                        round=round_match.group(1) if round_match else "Undisclosed",
                        amount=amount_match.group(0) if amount_match else "Undisclosed",
                        investors=[],
                        summary=cluster.canonical_title,
                    ),
                ),
                tokens,
            )

        if any(k in lower for k in ("appoints", "joins ", "as cto", "as ceo", "named ceo", "named cto", "vp of", "steps down")):
            company = cluster.canonical_title.split()[0].strip(",.:")
            return (
                LLMExtractionResult(
                    section=SectionType.TALENT_MOVES,
                    confidence=0.88,
                    relevance_reason="Leadership/talent move",
                    talent_moves=TalentMoveData(
                        person=company,
                        previous_role="Undisclosed",
                        new_role="Executive",
                        summary=cluster.canonical_title,
                    ),
                ),
                tokens,
            )

        if any(k in lower for k in ("is hiring", "hiring", "open roles", "apply now", "careers")):
            company = cluster.canonical_title.split()[0].strip(",.:")
            return (
                LLMExtractionResult(
                    section=SectionType.STARTUPS_HIRING,
                    confidence=0.85,
                    relevance_reason="Startup hiring announcement",
                    startups_hiring=StartupsHiringData(
                        company=company,
                        stage="Undisclosed",
                        notable_roles=["Software Engineer"],
                        apply_or_source_url=cluster.source_urls[0],
                    ),
                ),
                tokens,
            )

        if any(k in lower for k in ("recipe", "horoscope", "celebrity", "sports")):
            return (
                LLMExtractionResult(
                    section=SectionType.IRRELEVANT,
                    confidence=0.95,
                    relevance_reason="Off-topic content",
                ),
                tokens,
            )

        company = cluster.canonical_title.split()[0].strip(",.:")
        return (
            LLMExtractionResult(
                section=SectionType.COMPANY_SPOTLIGHT,
                confidence=0.82,
                relevance_reason="Tech/startup product or company spotlight",
                company_spotlight=CompanySpotlightData(
                    company=company,
                    what_they_do=cluster.canonical_title,
                    why_it_matters="Notable activity in the tech and startup ecosystem.",
                ),
            ),
            tokens,
        )
