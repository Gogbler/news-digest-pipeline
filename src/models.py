from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Union

from pydantic import BaseModel, Field


class SectionType(str, Enum):
    FUNDRAISING = "fundraising"
    TALENT_MOVES = "talent_moves"
    STARTUPS_HIRING = "startups_hiring"
    COMPANY_SPOTLIGHT = "company_spotlight"
    IRRELEVANT = "irrelevant"


class RawArticle(BaseModel):
    """Normalized article record produced by Day 1 ingestion."""

    title: str
    url: str
    published_at: datetime
    source_name: str
    clean_text: str


class StoryCluster(BaseModel):
    """Group of deduplicated articles covering the same event."""

    cluster_id: str
    canonical_title: str
    published_at: datetime
    source_urls: list[str]
    source_names: list[str]
    articles: list[RawArticle]

    @property
    def combined_text(self) -> str:
        return "\n\n---\n\n".join(
            f"[{a.source_name}] {a.title}\n{a.clean_text}" for a in self.articles
        )


class FundraisingData(BaseModel):
    company: str
    round: str = "Undisclosed"
    amount: str = "Undisclosed"
    investors: list[str] = Field(default_factory=list)
    summary: str


class TalentMoveData(BaseModel):
    person: str
    previous_role: str = "Undisclosed"
    new_role: str
    summary: str


class StartupsHiringData(BaseModel):
    company: str
    stage: str = "Undisclosed"
    notable_roles: list[str] = Field(default_factory=list)
    apply_or_source_url: str


class CompanySpotlightData(BaseModel):
    company: str
    what_they_do: str
    why_it_matters: str


class LLMExtractionResult(BaseModel):
    """Strict structured output expected from the LLM."""

    section: SectionType
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    relevance_reason: str = ""
    fundraising: FundraisingData | None = None
    talent_moves: TalentMoveData | None = None
    startups_hiring: StartupsHiringData | None = None
    company_spotlight: CompanySpotlightData | None = None


class DigestItem(BaseModel):
    """Verified, ranked item ready for digest publishing."""

    cluster_id: str
    section: SectionType
    title: str
    published_at: datetime
    source_urls: list[str]
    source_names: list[str]
    needs_review: bool = False
    grounding_notes: list[str] = Field(default_factory=list)
    score: float = 0.0
    data: Union[
        FundraisingData,
        TalentMoveData,
        StartupsHiringData,
        CompanySpotlightData,
    ]


class RunStats(BaseModel):
    items_fetched: int = 0
    clusters_created: int = 0
    duplicates_merged: int = 0
    items_filtered_out: int = 0
    items_published: int = 0
    items_needing_review: int = 0
    llm_tokens_used: int = 0
    llm_cost_estimate_usd: float = 0.0


class DigestEdition(BaseModel):
    edition_id: str
    generated_at: datetime
    stats: RunStats
    fundraising: list[DigestItem] = Field(default_factory=list)
    talent_moves: list[DigestItem] = Field(default_factory=list)
    startups_hiring: list[DigestItem] = Field(default_factory=list)
    company_spotlight: list[DigestItem] = Field(default_factory=list)
